# Copyright (c) Ye Liu. Licensed under the BSD 3-Clause License.

import random

import clip
import nncore
import torch
from nncore.dataset import DATASETS
from nncore.parallel import DataContainer

from .constants import YOUTUBE_SPLITS
from .tvsum import TVSum


@DATASETS.register()
class YouTubeHighlights(TVSum):

    SPLITS = YOUTUBE_SPLITS

    def bind_query(self, vid, data):
        if self.use_cache:
            query = nncore.load(nncore.join(self.query_path, f'{vid}.npz'))
            
            text_feats = query['text_feats']   # text_feats: shape (depth, L, C) C = 1024
            text_feats = torch.from_numpy(text_feats)
        else:
            query = self.label[vid]['info'][5]
            query = clip.tokenize(query, truncate=True)[0]
        data['txt_feats'] = DataContainer(text_feats, pad_value=float('inf'))
        return data

    def bind_saliency(self, vid, data):
        saliency = (torch.Tensor(self.label[vid]['match']) + 1) / 2
        assert data['visual_feats_interm_pooled'].data.size(1) == saliency.size(0)

        pos_clip = random.sample((saliency > 0.5).nonzero()[:, 0].tolist(), 1)
        pos_clip = torch.LongTensor(pos_clip)

        data['saliency'] = DataContainer(saliency)
        data['pos_clip'] = DataContainer(pos_clip)
        
        
        
        # ADDED BY ME!!!
        # One possible way is to define a threshold that converts the binaries to boundaries
        # Define a threshold for action segmentation
        threshold = 0.5  # Adjust as needed
        binary = (saliency > threshold).long()
                
        # Convert binary saliency into action boundaries
        change_points = torch.where(binary[:-1] != binary[1:])[0] + 1  # Find transition points
        boundaries = []

        num_clips = data['visual_feats_interm_pooled'].data.size(1)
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

    def evaluate(self, blobs, **kwargs):
        assert len(blobs) == len(self)

        collected = []

        for blob in blobs:
            inds = torch.argsort(blob['saliency'], descending=True).cpu()

            label = [1 if s > 0 else 0 for s in blob['label']['match']]
            label = torch.Tensor(label)[inds].tolist()

            if (num_gt := sum(label)) == 0:
                collected.append(0)
                continue

            hits = ap = rec = 0
            prc = 1

            for i, gt in enumerate(label):
                hits += gt

                _rec = hits / num_gt
                _prc = hits / (i + 1)

                ap += (_rec - rec) * (prc + _prc) / 2
                rec, prc = _rec, _prc

            collected.append(ap)

        mean_ap = sum(collected) / len(collected)
        results = dict(mAP=round(mean_ap, 5))

        return results
