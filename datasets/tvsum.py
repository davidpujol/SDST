# Copyright (c) Ye Liu. Licensed under the BSD 3-Clause License.

import random

import clip
import nncore
import torch
import torchvision.transforms as T
from nncore.dataset import DATASETS, Dataset
from nncore.parallel import DataContainer
import einops

from .constants import TVSUM_SPLITS

_MEAN = (0.48145466, 0.4578275, 0.40821073)
_STD = (0.26862954, 0.26130258, 0.27577711)


@DATASETS.register()
class TVSum(Dataset):

    SPLITS = TVSUM_SPLITS

    def __init__(self,
                 domain,
                 label_path,
                 video_path=None,
                 cache_path=None,
                 query_path=None,
                 use_cache=False):
        self.pipeline = T.Compose([T.Normalize(_MEAN, _STD)])

        self.label = nncore.load(label_path)

        self.vid = {
            k: [s for s in self.SPLITS[domain][k] if s in self.label]
            for k in ('train', 'val')
        }

        self.label_path = label_path
        self.video_path = video_path
        self.cache_path = cache_path
        self.query_path = query_path
        self.use_cache = use_cache
        self.fps = 0.5

        self.state = 'train'

    def __len__(self):
        return len(self.vid[self.state])

    def __getitem__(self, idx):
        vid = self.vid[self.state][idx]

        data = dict()
        data = self.bind_video(vid, data)
        data = self.bind_query(vid, data)
        data = self.bind_saliency(vid, data)

        data['label'] = DataContainer(self.label[vid], cpu_only=True)
        
        return data

    def set_state(self, state):
        self.state = 'train' if state == 'train' else 'val'

    def bind_video(self, vid, data):
        if self.use_cache:
            # Fixed by me
            video = nncore.load(nncore.join(self.cache_path, f'{vid}.npz'))
            visual_feats_interm_pooled = video['visual_feats_interm_pooled']   # visual_feats_interm_pooled: shape (tgt_vid_len, d_model)
            visual_feats_interm_pooled = einops.rearrange(visual_feats_interm_pooled, 't k c -> k t c') # vision_interm_embs: shape (depth, tgt_vid_len, d_model)
            visual_feats_interm_pooled = torch.from_numpy(visual_feats_interm_pooled)            
        else:
            video = nncore.load(nncore.join(self.video_path, f'{vid}.npz'))
            video = torch.from_numpy(video).float() / 255
            video = self.pipeline(video).view(video.size(0), -1)
        
        duration = visual_feats_interm_pooled.shape[1] / self.fps
        data['duration'] = DataContainer(duration, cpu_only=True)
        data['visual_feats_interm_pooled'] = DataContainer(visual_feats_interm_pooled, pad_value=float('inf'))
        return data

    def bind_query(self, vid, data):
        if self.use_cache:
            query = nncore.load(nncore.join(self.query_path, f'{vid}.npz'))
            
            text_feats = query['text_feats']   # text_feats: shape (depth, L, C) C = 1024
            text_feats = torch.from_numpy(text_feats)
        else:
            query = self.label[vid]['title']
            query = clip.tokenize(query, truncate=True)[0]
        data['txt_feats'] = DataContainer(text_feats, pad_value=float('inf'))
        return data

    def bind_saliency(self, vid, data):
        saliency = torch.Tensor(self.label[vid]['anno'])
        
        # We have 20 opinions per frame, so minimum value is 20 and maximum is 80
        # Thus, we normalize between 0 and 1
        saliency = (saliency.sum(dim=1) - 20) / 80  
        assert abs(data['visual_feats_interm_pooled'].data.size(1) - saliency.size(0)) < 5
        num_clips = min(data['visual_feats_interm_pooled'].data.size(1), saliency.size(0))
        data['visual_feats_interm_pooled']._data = data['visual_feats_interm_pooled']._data[:, :num_clips]
        saliency = saliency[:num_clips]
        binary = (saliency > saliency.median()).long()  # shape: (num_clips,)
        pos_clip = random.sample(binary.nonzero()[:, 0].tolist(), 1)
        pos_clip = torch.LongTensor(pos_clip)

        data['saliency'] = DataContainer(saliency)
        data['pos_clip'] = DataContainer(pos_clip)


        # ADDED BY ME!!!
        # One possible way is to define a threshold that converts the binaries to boundaries
        # Define a threshold for action segmentation
        #threshold = 0.5  # Adjust as needed
        #binary = (saliency > threshold).long()
                
        # Convert binary saliency into action boundaries
        change_points = torch.where(binary[:-1] != binary[1:])[0] + 1  # Find transition points
        boundaries = []

        if binary[0] == 1:
            boundaries.append([0, change_points[0].item() if len(change_points) > 0 else num_clips])

        for i in range(0, len(change_points) - 1, 2):
            boundaries.append([change_points[i].item(), change_points[i + 1].item()])

        if len(change_points) % 2 == 1 and binary[-1] == 1:
            boundaries.append([change_points[-1].item(), num_clips])

        boundary = torch.Tensor(boundaries)

        # Ensure valid boundary limits
        max_time = data['visual_feats_interm_pooled'].data.size(1) / self.fps
        boundary = boundary.clamp(min=0, max=max_time)

        inds = boundary[:, 1] - boundary[:, 0] < 0
        for idx in inds.nonzero()[:, 0]:
            boundary[idx] = boundary[idx].roll(1)

        # Discard very small segments (below the frame rate)
        inds = boundary[:, 1] - boundary[:, 0] < 1 / self.fps
        for idx in inds.nonzero()[:, 0]:
            center = boundary[idx].sum() / 2
            center = center.clamp(min=0.5 / self.fps, max=max_time - 0.5 / self.fps)
            boundary[idx, 0] = center - 0.5 / self.fps
            boundary[idx, 1] = center + 0.5 / self.fps
        
        data['boundary'] = DataContainer(boundary, pad_value=float('inf'))

        return data

    def evaluate(self, blobs, k=5, **kwargs):
        assert len(blobs) == len(self)

        collected = []

        for i in range(20):
            video_ap = []

            for blob in blobs:
                print(blob['saliency'])
                import time
                time.sleep(10)
                inds = torch.argsort(blob['saliency'], descending=True).cpu()

                label = torch.Tensor(blob['label']['anno'])[:, i]
                label = torch.where(label > label.median(), 1.0, .0)
                label = label[inds].tolist()[:k]

                if (num_gt := sum(label)) == 0:
                    video_ap.append(0)
                    continue

                hits = ap = rec = 0
                prc = 1

                for j, gt in enumerate(label):
                    hits += gt

                    _rec = hits / num_gt
                    _prc = hits / (j + 1)

                    ap += (_rec - rec) * (prc + _prc) / 2
                    rec, prc = _rec, _prc

                video_ap.append(ap)

            collected.append(sum(video_ap) / len(video_ap))

        mean_ap = sum(collected) / len(collected)
        results = dict(mAP=round(mean_ap, 5))

        return results
