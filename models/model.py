# Copyright (c) Ye Liu. Licensed under the BSD 3-Clause License.
import torch
import torch.nn as nn
import torch.nn.functional as F
from nncore.nn import MODELS, build_loss, build_model
from .segment_ops import segment_cw_to_t1t2
import copy
import einops

from .transformer_dn import Transformer
from models.ops.roi_align import ROIAlign
from .dn_components import inverse_sigmoid, prepare_for_dn, dn_post_process

_CLIP_ARCHS = {
    'ViT-B/32': (768, 512, 50),
    'ViT-B/16': (768, 512, 197),
    'ViT-L/14': (1024, 768, 50),
    'ViT-L/14-336px': (1024, 768, 577),
    'internVideo-1B': (768, 1024, 50), # In this version, we don't take the CLS. We apply a learnable pooling that outputs a dimension 768. Problem: The pooling was only learned for the last level
}


class MLP(nn.Module):
    """ Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k)
                                    for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.dropout(F.relu(layer(x)), 0.0) if i < self.num_layers - 1 else layer(x)
        return x

@MODELS.register()
class R2Tuning(nn.Module):

    def __init__(self,
                 arch='ViT-B/32',
                 dims=256,
                 diff_model_per_layer=False,
                 iter_update=True,
                 use_aux_loss=False,
                 use_learnable_tgt=False,
                 num_queries=30,
                 use_dn_detr=False,
                 adapter_cfg=None,
                 pooling_cfg=None,
                 loss_cfg=None):
        super(R2Tuning, self).__init__()
        self.cfg = _CLIP_ARCHS[arch]
        self.adapter = build_model(adapter_cfg, dims, self.cfg[:2])
        self.use_aux_loss = use_aux_loss
        self.iter_update = iter_update
        self.use_learnable_tgt = use_learnable_tgt
        self.use_dn_detr = use_dn_detr
        self.dims = dims

        self.pooling = build_model(pooling_cfg, dims)
        self.loss = build_loss(loss_cfg)
        
        # Modules related to the decoder
        self.num_queries = num_queries
        self.query_dim = 2
        self.num_classes = 2    # 1 action class and 1 "no_object" class
        self.decoder = Transformer(return_intermediate_dec=True,
                        d_model=dims,
                        nhead=8, 
                        num_queries=self.num_queries,
                        dropout=0.5,
                        activation="relu",
                        query_scale_type='cond_elewise',
                        diff_model_per_layer=diff_model_per_layer,  # Was this working fine?? (before set to False by default)
                        dim_feedforward=dims,   
                        num_decoder_layers=4,
                        two_stage='none',  
                        embed_init_tgt=use_learnable_tgt,)
        
        self.refpoint_embed = nn.Embedding(self.num_queries, self.query_dim)    # Default init is normal(0,1).  
        self.label_enc = nn.Embedding(self.num_classes + 1, self.dims-1)  # # for indicator
        
        if self.use_learnable_tgt:
            self.tgt_embed = nn.Embedding(self.num_queries, dims-1)
        
        self.pos = build_model(adapter_cfg['pos_cfg'], dims=dims)

        # Other modules that were already there
        self.class_head = nn.Linear(dims, self.num_classes) # This includes the action classes and a no-object class
        self.coord_head = MLP(dims, dims, 2, 3)
        
        # Modules for actionness
        self.roi_size = 16
        self.roi_scale = 0
        self.roi_extractor = ROIAlign(self.roi_size, self.roi_scale)
        self.actionness_pred = nn.Sequential(
                nn.Linear(self.roi_size * dims, dims),
                nn.ReLU(inplace=True),
                nn.Linear(dims, dims),
                nn.ReLU(inplace=True),
                nn.Linear(dims, 1),
                nn.Sigmoid()
            )
        
        self.diff_model_per_layer = diff_model_per_layer
        if self.diff_model_per_layer:
            # Replicate to every layer so that we can apply intermediate losses
            self.class_heads = nn.ModuleList([copy.deepcopy(self.class_head) for _ in range(adapter_cfg['k'])])
            self.coord_heads = nn.ModuleList([copy.deepcopy(self.coord_head) for _ in range(adapter_cfg['k'])])
        else:
            self.class_heads = self.class_head
            self.coord_heads = self.coord_head

        if self.iter_update:
            self.decoder.decoder.bbox_embed = self.coord_heads
        
        
        if self.decoder.two_stage != 'none':
            # We need this to be able to do RoI-based proposals
            self.decoder.enc_out_class_embed = copy.deepcopy(self.class_head)
            self.decoder.enc_out_bbox_embed = copy.deepcopy(self.coord_head)
            
            
    def train(self, mode=True):
        super(R2Tuning, self).train(mode=mode)
        if hasattr(self, 'clip'):
            self.clip.eval()

    def _to_roi_align_format(self, rois, T, scale_factor=1):
        '''Convert RoIs to RoIAlign format.
        Params:
            RoIs: normalized segments coordinates, shape (batch_size, num_segments, 2)
            T: length of the video feature sequence
        '''
        # transform to absolute axis
        B, N = rois.shape[:2]
        rois_center = rois[:, :, 0:1]
        rois_size = rois[:, :, 1:2] * scale_factor
        rois_abs = torch.cat(
            (rois_center - rois_size/2, rois_center + rois_size/2), dim=2) * T
        # expand the RoIs
        rois_abs = torch.clamp(rois_abs, min=0, max=T)  # (N, T, 2)
        # add batch index
        batch_ind = torch.arange(0, B).view((B, 1, 1)).to(rois_abs.device)
        batch_ind = batch_ind.repeat(1, N, 1)
        rois_abs = torch.cat((batch_ind, rois_abs), dim=2)
        # NOTE: stop gradient here to stablize training
        return rois_abs.view((B*N, 3)).detach()


    def forward(self, data, mode='test'):
        # visual_feats_cls: B, K1, T, C where C is 1408
        # visual_feats_mean: B, C where C is 1408
        # visual_feats_interm_pooled: B, K1, T, C' where C' is 768
        # txt_feats: B, K2, L, C
        # txt_feats_pooled: B, C     
        
        # Default features to used. Those extracted with the AdaptivePooling
        visual_feats = data['visual_feats_interm_pooled']
        txt_feats = data['txt_feats']
        txt_feats = txt_feats[:, :, 1:]   # Discard the CLS token
        
        
        # video: B, K1, T, C1
        # query: B, K2, L, C2
        video_msk = torch.where(visual_feats[:,0,:,0].isfinite(), 1, 0)    # B, T, 1 (1 for valid, 0 for invalid)
        query_msk = torch.where(txt_feats[:,0,:,0].isfinite(), 1, 0)   # B, L, 1    (1 for valid, 0 for invalid)

        visual_feats[~visual_feats.isfinite()] = 0    # B, K1, T, C
        txt_feats[~txt_feats.isfinite()] = 0    # B, K2, L, C

        b, k1, t, _ = visual_feats.size()
        b, k2, l, _ = txt_feats.size()

        video_emb = visual_feats.float()
        query_emb = txt_feats.float()

        pos_clip = None
        video_emb_raw, video_emb, query_emb, coll_v, coll_q, coll_last, coll_decoder = self.adapter(video_emb,
                                                                                                    query_emb,
                                                                                                    video_msk, 
                                                                                                    query_msk,
                                                                                                    pos_clip)
        embedweight = self.refpoint_embed.weight
        pos_embed = self.pos(coll_last[0])
        

        # ----------------- Predict the saliency scores -----------------
        pred_sal_scores = []
        for i in range(len(coll_last)):
            last_i = coll_last[i].float()
            query_i = self.pooling(coll_q[i].float(), query_msk)    # B, C
            pred_sal_scores.append(F.cosine_similarity(last_i, query_i, dim=-1))
        
        # ---------------------------------------------------------------
        tgt_all_embed = None
        attn_mask = None
        
        # Default from the original paper
        dn_args = {'targets': data, 
                    'scalar': 5, 
                    'label_noise_scale':0.0, # We don't want to add noise to the labels since we only have the class "action" 
                    'box_noise_scale':0.4, 
                    'num_patterns':0}
        
        if self.use_learnable_tgt:
            tgt_all_embed = self.tgt_embed.weight
        else:            
            # If we use pure query selection, then both the references and the target must be initialized to None
            # If we use mixed query selection, then the target must be initialized to the learnable ones, while the references are None
            tgt_all_embed = None
        
        if self.decoder.two_stage == 'dino':
            refanchor = None
        else:
            refanchor = embedweight


        is_not_test = mode != 'test'  
        tgt_all_embed, embedweight, attn_mask, mask_dict = prepare_for_dn(dn_args, tgt_all_embed, refanchor,b, is_not_test, self.num_queries, self.num_classes, self.dims, self.label_enc)
        
        
        coll_tgt, reference = self.decoder(memory_list = coll_decoder, 
                                           coll_v = coll_v,
                                           coll_q=coll_q,
                                           txt_msk=~(query_msk.bool()),
                                           mask=video_msk, 
                                           refpoint_embed=embedweight,  
                                           pos_embed=pos_embed,
                                           tgt = tgt_all_embed,
                                           att_mask = attn_mask,) 
        
        # coll_tgt has shape (K, B, num_queries_extended, C)
        
        # DAB-DETR
        reference_before_sigmoid = inverse_sigmoid(reference)
        outputs_coords = []
        for lvl in range(coll_tgt.shape[0]):
            if self.diff_model_per_layer:
                tmp = self.coord_heads[lvl](coll_tgt[lvl])
            else:
                tmp = self.coord_heads(coll_tgt[lvl])
                
            tmp[..., :self.query_dim] += reference_before_sigmoid[lvl]
            outputs_coord = tmp.sigmoid()
            outputs_coords.append(outputs_coord)
        out_coord = torch.stack(outputs_coords)
        
        
        # Apply the classification head to all the layers
        if self.diff_model_per_layer:
            out_class = torch.stack([head(coll_tgt[i].float()) for i, head in enumerate(self.class_heads)], dim=0)    # K, B, num_queries, num_classes (including no-class)
        else:
            out_class = torch.stack([self.class_heads(coll_tgt[i].float()) for i in range(coll_tgt.shape[0])], dim=0)    # K, B, num_queries, num_classes (including no-class)
        
        # Perform RoIAlign (following TadTR) and predict the IOU
        b, n = out_coord[-1].shape[:2]  # B, num_queries
        origin_feat = einops.rearrange(coll_last[-1], 'b t c -> b c t') # Take the last memory (so final video representation) -> shape: B, C, T

        rois = self._to_roi_align_format(
            out_coord[-1].float(), origin_feat.shape[2], scale_factor=1.5)
        roi_features = self.roi_extractor(origin_feat, rois)
        roi_features = roi_features.view((b, n, -1))
        pred_actionness = self.actionness_pred(roi_features)
        
        # dn post process
        out_class, out_coord, pred_actionness = dn_post_process(out_class, out_coord, pred_actionness, mask_dict)

        with torch.autocast('cuda', enabled=False):
            video_emb = video_emb.float()
            query_emb = self.pooling(query_emb.float(), query_msk)
            
            output = dict(_avg_factor=b)

            if mode != 'test':
                data['coll_v'] = [e.float() for e in coll_v]
                data['coll_q'] = [self.pooling(e.float(), query_msk) for e in coll_q]
                data['coll_last'] = [e.float() for e in coll_last]

                data['video_emb'] = video_emb
                data['query_emb'] = query_emb
                data['video_msk'] = video_msk
                
                # Add the saliency scores
                data['pred_sal_scores'] = pred_sal_scores
                
                data['out_class'] = out_class[-1]
                data['out_coord'] = out_coord[-1]
                data['out_iou'] = pred_actionness
                data['mask_dict'] = mask_dict
                
                
                if self.use_aux_loss:
                    aux = self._set_aux_loss(out_class[:-1], out_coord[:-1])
                    data['aux_outputs'] = aux

                output = self.loss(data, output, use_dn_detr=self.use_dn_detr)

            if mode != 'train':
                assert b == 1, 'batch size larger than 1 is not supported for inference'
                output['_out'] = dict(label=data.get('label', [None])[0])

                saliency = pred_sal_scores[-1][0]    # num_queries (Take the final prediciton of the saliency scores)
                output['_out']['saliency'] = saliency

                # Select only the action class
                out_class = out_class[-1].softmax(-1)[0,:,0] # num_queries, num_classes (num_classes = 2 given the action and no-object class)
                
                actionness = (out_class * pred_actionness[0,:,0]).sqrt().unsqueeze(-1)    # num_queries TODO: I fixed the pred_actionnes from [0,:] to [0,:,0] to avoid a bug that created a matrix of shape n_queries x n_queries
                output['_out']['actionness'] = actionness
                
                # Transform the coord_head output to the original coordinates
                boundary = segment_cw_to_t1t2(out_coord[-1])[0] # In the range [0, 1] in the format start-end
                
                # Clamp the boundary to the range [0, 1]
                boundary = boundary.clamp(min=0, max=1)
                
                boundary = boundary * data['duration'][0]   # In the range [0, T] and shape: num_queries, 2
                boundary = torch.cat((boundary, actionness), dim=-1)  # num_queries, 3 TODO: Why does the actionness has shape num_queries x 30??
                output['_out']['boundary'] = boundary
        return output
    
    
    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_coord):
        # this is a workaround to make torchscript happy, as torchscript
        # doesn't support dictionary with non-homogeneous values, such
        # as a dict having both a Tensor and a list.
        return [{'out_class': a, 'out_coord': b}
                for a, b in zip(outputs_class, outputs_coord)]