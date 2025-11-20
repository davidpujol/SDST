# Copyright (c) Ye Liu. Licensed under the BSD 3-Clause License.

import torch
import torch.nn as nn
from nncore.nn import MODELS, build_model
import torch


@MODELS.register()
class R2Block(nn.Module):

    def __init__(self,
                 dims,
                 in_dims,
                 k=4,
                 dropout=0.5,
                 use_tef=True,
                 pos_cfg=None,
                 tem_cfg=None,
                 tem_post_cfg=None):
        super(R2Block, self).__init__()

        self.video_map = nn.Sequential(
            nn.LayerNorm((in_dims[0] + 2) if use_tef else in_dims[0]),
            nn.Dropout(dropout),
            nn.Linear((in_dims[0] + 2) if use_tef else in_dims[0], dims),
            nn.ReLU(inplace=True),
            nn.LayerNorm(dims),
            nn.Dropout(dropout),
            nn.Linear(dims, dims))

        self.query_map = nn.Sequential(
            nn.LayerNorm(in_dims[1]),
            nn.Dropout(dropout),
            nn.Linear(in_dims[1], dims),
            nn.ReLU(inplace=True),
            nn.LayerNorm(dims),
            nn.Dropout(dropout),
            nn.Linear(dims, dims))
        
        
        if k > 1:
            self.gate = nn.Parameter(torch.zeros([k - 1]))

        self.scale = nn.Parameter(torch.zeros([k]))

        self.pos = build_model(pos_cfg, dims=dims)
        self.tem = build_model(tem_cfg, dims=dims)
        
        self.dims = dims
        self.in_dims = in_dims
        self.k = k
        self.dropout = dropout
        self.use_tef = use_tef
        
        
    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, video_emb, query_emb, video_msk, query_msk, pos_clip=None):
        # video_emb: B * K1 * T * C
        # query_emb: B * K2 * L * C
        
        # Filter out all but the last k layers (DEFAULT)
        video_emb = video_emb[:, -self.k:]
        query_emb = query_emb[:, -self.k:]

        video_emb_raw = video_emb.clone()   # B * K1 * T * C
        
        # Reverse the ordering of the layers
        video_emb = torch.flip(video_emb, [1])
        query_emb = torch.flip(query_emb, [1])
        
        b, k1, t, _ = video_emb.size()
        b, k2, l, _ = query_emb.size()
        
        if self.use_tef:
            tef_s = torch.arange(0, 1, 1 / t, device=video_emb.device)  # T
            tef_e = tef_s + 1.0 / t
            tef = torch.stack((tef_s, tef_e), dim=1)    # T * 2
            tef = tef.unsqueeze(0).unsqueeze(0).repeat(b, k1, 1, 1) # B * K1 * T * 2
            video_emb = torch.cat((video_emb, tef[:, :, :video_emb.size(2)]), dim=-1)   # B * K1 * T * (C + 2)

        coll_v, coll_q, coll_last, coll_decoder, last = [], [], [], [], None
        for i in range(self.k - 1, -1, -1):
            # Apply two seperate projections
            v_emb = self.video_map(video_emb[:, i])  # B * T * C            
            q_emb = self.query_map(query_emb[:, i])  # B * L * C

            coll_v.append(v_emb)
            coll_q.append(q_emb)

            # We dont have spatial granularity, but as we have seen, this works similarly to "just" adding the textual query
            v_pool = v_emb.view(b * t, self.dims).unsqueeze(1)  # BT * 1 * C
            q_pool = q_emb.repeat_interleave(t, dim=0)  # BT * L * C
            q_pool = q_pool.amax(dim=1, keepdim=True)  # BT * 1 * C
            
            v_emb = v_pool + q_pool * self.scale[i].tanh()
            v_emb = v_emb.view(b, t, self.dims)  # B * T * C

            if i < self.k - 1:
                gate = self.gate[i].sigmoid()
                v_emb = gate * v_emb + (1 - gate) * last
                
            v_pe = self.pos(v_emb)
            last = self.tem(v_emb, q_emb, q_pe=v_pe, q_mask=video_msk, k_mask=query_msk)
            
            coll_last.append(last)
            coll_decoder.append(last)
            
        return video_emb_raw, last, q_emb, coll_v, coll_q, coll_last, coll_decoder