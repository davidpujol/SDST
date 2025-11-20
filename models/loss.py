# Copyright (c) Ye Liu. Licensed under the BSD 3-Clause License.

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from nncore.nn import LOSSES, Parameter, build_loss
from .matcher import build_matcher
from .segment_ops import segment_cw_to_t1t2, segment_iou, segment_t1t2_to_cw, segment_giou
import einops
from .dn_components import accuracy

@LOSSES.register()
class SampledNCELoss(nn.Module):

    def __init__(self,
                 temperature=0.07,
                 max_scale=100,
                 learnable=False,
                 direction=('row', 'col'),
                 loss_weight=1.0):
        super(SampledNCELoss, self).__init__()

        scale = torch.Tensor([math.log(1 / temperature)])

        if learnable:
            self.scale = Parameter(scale)
        else:
            self.register_buffer('scale', scale)

        self.temperature = temperature
        self.max_scale = max_scale
        self.learnable = learnable
        self.direction = (direction, ) if isinstance(direction, str) else direction
        self.loss_weight = loss_weight

    def extra_repr(self):
        return ('temperature={}, max_scale={}, learnable={}, direction={}, loss_weight={}'
                .format(self.temperature, self.max_scale, self.learnable, self.direction,
                        self.loss_weight))

    def forward(self, i_sim, video_emb, video_msk, saliency, pos_clip):
        batch_inds = torch.arange(video_emb.size(0), device=video_emb.device)

        pos_scores = saliency[batch_inds, pos_clip].unsqueeze(-1)
        loss_msk = (saliency <= pos_scores) * video_msk

        scale = self.scale.exp().clamp(max=self.max_scale)
        i_sim = i_sim * scale + torch.where(loss_msk > 0, .0, float('-inf'))    # All those with a negative mask are set to -inf

        loss = 0

        if 'row' in self.direction:
            i_met = F.log_softmax(i_sim, dim=1)[batch_inds, pos_clip]
            loss = loss - i_met.sum() / i_met.size(0)

        if 'col' in self.direction:
            j_sim = i_sim.t()
            j_met = F.log_softmax(j_sim, dim=1)[pos_clip, batch_inds]
            loss = loss - j_met.sum() / j_met.size(0)

        loss = loss * self.loss_weight
        return loss

@LOSSES.register()
class BundleLoss(nn.Module):

    def __init__(self,
                 loss_cls=None,
                 loss_reg=None,
                 loss_actionness=None,
                 loss_sal=None,
                 loss_video_cal=None,
                 loss_layer_cal=None):
        super(BundleLoss, self).__init__()

        self._loss_cls = build_loss(loss_cls)
        self._loss_reg = build_loss(loss_reg)
        self._loss_actionness = build_loss(loss_actionness)
        self._loss_sal = build_loss(loss_sal)
        self._loss_video_cal = build_loss(loss_video_cal)
        self._loss_layer_cal = build_loss(loss_layer_cal)


        weight_cls = loss_cls['loss_weight'] if loss_cls is not None else 0
        weight_reg = loss_reg['loss_weight'] if loss_reg is not None else 0
        self.matcher = build_matcher(cost_class=weight_cls, cost_seg=weight_reg, cost_iou=weight_reg)
            
        # foreground and background classification
        self.foreground_label = 0
        self.background_label = 1
        self.eos_coef = 0.03
        empty_weight = torch.ones(2)
        empty_weight[-1] = self.eos_coef  # lower weight for background (index 1, foreground index 0)
        self.register_buffer('empty_weight', empty_weight)    
          
        self.step = 0

    def loss_cls(self, data, output, indices, sufix, log=True, aux_outputs=None, num_segments=0):
        """Classification loss
        targets dicts must contain the key "labels" containing a tensor of dim [nb_target_segments]
        
        data['boundary'] has shape B, (n1+n2+...),2 where (n1+n2+...) is the total number of segments (with possible padding inf)
        """
        if aux_outputs is None:
            assert 'out_class' in data
            src_logits = data['out_class']  # B, num_queries, C where C=2
        else:
            src_logits = aux_outputs['out_class']
            
        idx = self._get_src_permutation_idx(indices)
        
        target_classes = torch.full(src_logits.shape[:2], self.background_label, dtype=torch.int64, device=src_logits.device)   # B, num_queries (the default values is 0, the no-action class)
        target_classes[idx] = self.foreground_label  # Mark as the first class (action-class)
        
        loss_cls = F.cross_entropy(src_logits.transpose(1, 2).float(), target_classes, self.empty_weight, reduction="none")
        loss_cls = loss_cls.mean()
        output['loss_cls' + sufix] = loss_cls

        if log:
            output['class_error'] = 100 - accuracy(src_logits[idx], self.foreground_label)[0]
            
        return output


    def loss_reg(self, data, output, indices, sufix, aux_outputs=None, num_segments=0):
        """Compute the losses related to the segmentes, the L1 regression loss and the IoU loss
           targets dicts must contain the key "segments" containing a tensor of dim [nb_target_segments, 2]
           The target segments are expected in format (center, width), normalized by the video length.
        """
        idx = self._get_src_permutation_idx(indices)

        if aux_outputs is None:
            assert 'out_coord' in data
            src_segments = data['out_coord'][idx]   # B * selected_num_queries, 2
        else:
            src_segments = aux_outputs['out_coord'][idx]
        
        # Filter out all the GT segments that are not padding, and normalize and compute the center-width format
        tgt_seg = torch.cat([t[i] / d for t, d, (_, i) in zip(data['boundary'], data['duration'], indices)], dim=0)  # B * selected_num_queries, 2
        tgt_seg = segment_t1t2_to_cw(tgt_seg)   # shape: batch_ngt, 2

        loss_segment = F.l1_loss(src_segments, tgt_seg, reduction='none') #self._loss_reg(src_segments, tgt_seg)
        output['loss_reg' + sufix] = loss_segment.mean() #* 4.0
        
        loss_iou = 1 - torch.diag(segment_giou(
            segment_cw_to_t1t2(src_segments),
            segment_cw_to_t1t2(tgt_seg)))  # B*selected_num_queries
        
        output['loss_iou' + sufix] = loss_iou.mean()
        
        
        return output


    def loss_actionness_all(self, data, output, indices, sufix, aux_outputs=None, num_segments=0):
        """Compute the actionness regression loss
           targets dicts must contain the key "segments" containing a tensor of dim [nb_target_segments, 2]
           The target segments are expected in format (center, width), normalized by the video length.
        """
        
        # IMPORTANT: FOR NOW DON'T APPLY INTERMEDIATE LOSSES HERE...
        
        if aux_outputs is None:
            assert 'out_coord' in data
            assert 'out_iou' in data
            src_segments = einops.rearrange(data['out_coord'], 'b q c -> (b q) c')  # B * num_queries, 2
            pred_actionness = data['out_iou']   # B * num_queries * 1
        else:
            src_segments = einops.rearrange(aux_outputs['out_coord'], 'b q c -> (b q) c')
            pred_actionness = aux_outputs['out_iou']
        
        b,q,_ = data['out_iou'].shape

        sizes = [v[~(v == float('inf')).any(dim=-1)].size(0) for v in data['boundary']]
        tgt_seg = torch.cat([v[:s]/d for v, d, s in zip(data['boundary'], data['duration'], sizes)])  # (segs_batch_elem1 + segs_batch_elem2 + ...) , 2 = batch_ngt, 2
        
        iou_mat = segment_iou(segment_cw_to_t1t2(src_segments), tgt_seg)    #shape: B * num_queries, batch_ngt
        iou_mat = iou_mat.view(b, q, -1).cpu()   # [bs, nq, batch_ngt]

        gt_iou = torch.cat([c[i].max(dim=-1)[0] for i, c in enumerate(iou_mat.split(sizes, -1))], 0)  # shape: B * num_queries   TODO: Fixed by me

        pred_actionness = data['out_iou']   # B * num_queries * 1
        pred_actionness = einops.rearrange(pred_actionness, 'b q c -> (b q) c').squeeze(-1)
        loss_actionness = self._loss_actionness(pred_actionness.flatten(-1), gt_iou.view(-1).detach().to(pred_actionness.device))
        
        output['loss_actionness' + sufix] = loss_actionness

        return output


    def loss_actionness_positives(self, data, output, indices, sufix, aux_outputs=None, num_segments=0):
        """Compute the actionness regression loss
           targets dicts must contain the key "segments" containing a tensor of dim [nb_target_segments, 2]
           The target segments are expected in format (center, width), normalized by the video length.
        """
        
        idx = self._get_src_permutation_idx(indices)

        if aux_outputs is None:
            assert 'out_coord' in data
            src_segments = data['out_coord'][idx]   # B * selected_num_queries, 2
        else:
            src_segments = aux_outputs['out_coord'][idx]
        
        # Filter out all the GT segments that are not padding, and normalize and compute the center-width format
        tgt_seg = torch.cat([t[i] / d for t, d, (_, i) in zip(data['boundary'], data['duration'], indices)], dim=0)  # B * selected_num_queries, 2
        tgt_seg = segment_t1t2_to_cw(tgt_seg)   # shape: batch_ngt, 2

        # Compute the IOU of each of the matched queries with its corresponding GT segment
        iou_scores = torch.diag(segment_iou(
            segment_cw_to_t1t2(src_segments),
            segment_cw_to_t1t2(tgt_seg)))  # B*selected_num_queries
        
        
        pred_actionness = data['out_iou'][idx].squeeze(-1)   # selected_queries
        loss_actionness = self._loss_actionness(pred_actionness, iou_scores.detach().to(pred_actionness.device))
        
        output['loss_actionness' + sufix] = loss_actionness
        
        return output


    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        # permute targets following indices
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx
    
    def loss_sal(self, data, output, sufix, aux_outputs=None):
        pred_sal_scores = data['pred_sal_scores'][-1]   # Apply the loss only on the last saliency score
        video_emb = data['video_emb']
        video_msk = data['video_msk']

        saliency = data['saliency']
        pos_clip = data['pos_clip'][:, 0]
        
        # 1) Apply the SampledNCE ranking loss
        output['loss_sal' + sufix] = self._loss_sal(pred_sal_scores, 
                                                    video_emb, 
                                                    video_msk, 
                                                    saliency,
                                                    pos_clip)
        return output


    def loss_cal(self, data, output, sufix, aux_outputs=None):
        pos_clip = data['pos_clip'][:, 0]

        batch_inds = torch.arange(pos_clip.size(0), device=pos_clip.device)

        coll_v_emb, coll_q_emb = [], []
        for v_emb, q_emb in zip(data['coll_v'], data['coll_q']):
            v_emb_pos = v_emb[batch_inds, pos_clip]
            q_emb_pos = q_emb[:, 0]

            coll_v_emb.append(v_emb_pos)
            coll_q_emb.append(q_emb_pos)

        v_emb = torch.stack(coll_v_emb)
        q_emb = torch.stack(coll_q_emb)
        
        output['loss_video_cal' + sufix] = self._loss_video_cal(v_emb, q_emb)

        v_emb = torch.stack(coll_v_emb, dim=1)
        q_emb = torch.stack(coll_q_emb, dim=1)
        output['loss_layer_cal' + sufix] = self._loss_layer_cal(v_emb, q_emb)

        return output
    
    def loss_reconstruction(self, data, output, sufix, aux_outputs=None):
        if 'mask_dict' in data:
            mask_dict = data['mask_dict']
            
            output_known_class, output_known_coord, _ = mask_dict['output_known_lbs_bboxes']
            known_labels, known_bboxs = mask_dict['known_lbs_bboxes']
            map_known_indice = mask_dict['map_known_indice']

            known_indice = mask_dict['known_indice']

            batch_idx = mask_dict['batch_idx']
            bid = batch_idx[known_indice]
            
            if 'aux_outputs' in data:
                # Compute the reconstruction loss for all the levels
                
                for i in range(len(output_known_class)):
                    output_known_class_aux = output_known_class[i]  # B, noisy_gt_object_i, 2
                    output_known_coord_aux = output_known_coord[i]  # B, noisy_gt_objects_i, 2
                    # known_labels has shape(noisy_gt_objects_1 + noisy_gt_objects_2 + ...)
                    # known_bboxs has shape(noisy_gt_objects_1 + noisy_gt_objects_2 + ...), 2

                    if len(output_known_class_aux) > 0:
                        output_known_class_aux = output_known_class_aux[(bid, map_known_indice)]   # B*num_queries, 2
                        output_known_coord_aux = output_known_coord_aux[(bid, map_known_indice)]   # B*num_queries, 2

                    # Compute the regressoin loss
                    loss_reg = F.l1_loss(output_known_coord_aux, known_bboxs, reduction='none').mean()
                    
                    loss_iou = 1 - torch.diag(segment_giou(
                        segment_cw_to_t1t2(output_known_coord_aux),
                        segment_cw_to_t1t2(known_bboxs)))
                    loss_iou = loss_iou.mean()
                    
                    output['loss_reconstr_reg_interm_'+str(i)+sufix] = loss_reg
                    output['loss_reconstr_iou_interm_'+str(i)+sufix] = loss_iou                 
            else:
                # Compute it only for the last one
            
                # Keep only the final representation, and not all the intermediate ones
                output_known_class = output_known_class[-1]  # B, noisy_gt_object_i, 2
                output_known_coord = output_known_coord[-1]  # B, noisy_gt_objects_i, 2

                if len(output_known_class) > 0:
                    output_known_class = output_known_class[(bid, map_known_indice)]   # B, num_queries, 1
                    output_known_coord = output_known_coord[(bid, map_known_indice)]   # B, num_queries, 2
                
                # Compute the regressoin loss
                loss_reg = F.l1_loss(output_known_coord, known_bboxs, reduction='none').mean()
                
                loss_iou = 1 - torch.diag(segment_giou(
                    segment_cw_to_t1t2(output_known_coord),
                    segment_cw_to_t1t2(known_bboxs)))
                loss_iou = loss_iou.mean()
                
                output['loss_reconstr_reg'+sufix] = loss_reg
                output['loss_reconstr_iou'+sufix] = loss_iou 
            
        return output


    def get_loss(self, data, output, indices, aux_outputs=None, sufix='', losses=[], num_segments=0):
        if self._loss_reg is not None and 'loss_reg' in losses:
            output = self.loss_reg(data, output, indices, sufix=sufix, aux_outputs=aux_outputs, num_segments=num_segments)
            
        if self._loss_cls is not None and 'loss_cls' in losses:
            output = self.loss_cls(data, output, indices, sufix=sufix, aux_outputs=aux_outputs, num_segments=num_segments)
        
        if self._loss_actionness is not None and 'loss_actionness' in losses:
            output = self.loss_actionness_all(data, output, indices, sufix=sufix, aux_outputs=aux_outputs, num_segments=num_segments)

        if self._loss_sal is not None and 'loss_sal' in losses:
            output = self.loss_sal(data, output, sufix=sufix, aux_outputs=aux_outputs)

        if (self._loss_video_cal is not None or self._loss_layer_cal is not None) and 'loss_cal' in losses:
            output = self.loss_cal(data, output, sufix=sufix, aux_outputs=aux_outputs)

        if 'loss_reconstruction' in losses:
            output = self.loss_reconstruction(data, output, sufix=sufix, aux_outputs=aux_outputs)

        return output

    def forward(self, data, output, use_dn_detr=True):
        if self.train:
            self.step += 1
        
        num_segments = sum([v[~(v == float('inf')).any(dim=-1)].size(0) for v in data['boundary']])
        
        # Compute the matcher indices, and also the main model losses
        indices = self.matcher(data, output)
        loss_names = ['loss_cls', 'loss_reg', 'loss_actionness', 'loss_sal', 'loss_cal']
        
        if use_dn_detr:
            loss_names.append('loss_reconstruction')
            
        output = self.get_loss(data, output, indices, losses=loss_names, num_segments=num_segments)
        
        if 'aux_outputs' in data:
            aux_outputs = data['aux_outputs']
            for i, aux in enumerate(aux_outputs):
                indices = self.matcher(data, output, aux_outputs=aux)
                
                losses = []
                if self._loss_cls is not None:
                    losses.append('loss_cls')
                if self._loss_reg is not None:
                    losses.append('loss_reg')
                output = self.get_loss(data, output, indices, aux_outputs=aux, sufix=f'_interm_{i}', losses=losses, num_segments=num_segments)
        
        return output
    
