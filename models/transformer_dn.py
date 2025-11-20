# ------------------------------------------------------------------------
# DAB-DETR
# Copyright (c) 2022 IDEA. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Modified from Conditional DETR (https://github.com/Atten4Vis/ConditionalDETR)
# Copyright (c) 2021 Microsoft. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
# Modified from DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
# ------------------------------------------------------------------------
import math
import torch
import torch.nn.functional as F
from torch import nn
from .attention_aux import MultiheadAttention
from .dn_components import inverse_sigmoid
from .ops.temporal_deform_attn import DeformAttnOursKeyBased


class DropPath(nn.Module):
    """
    DropPath operation introducted in [1].

    Args:
        p (float, optional): Probability of the path to be dropped. Default:
            ``0.1``.

    References:
        1. Larsson et al. (https://arxiv.org/abs/1605.07648)
    """

    def __init__(self, p=0.1):
        super(DropPath, self).__init__()
        self._p = p

    def __repr__(self):
        return '{}(p={})'.format(self.__class__.__name__, self._p)

    def forward(self, x):
        return self.drop_path(x, self._p, self.training)

    def drop_path(self, x, p=0.1, training=False):
        """
        DropPath operation introducted in [1].

        Args:
            p (float, optional): Probability of the path to be dropped. Default:
                ``0.1``.
            training (bool, optional): Whether the module is in training mode. If
                ``False``, this method would return the inputs directly.

        References:
            1. Larsson et al. (https://arxiv.org/abs/1605.07648)
        """
        if p == 0 or not training:
            return x
        prob = 1 - p
        size = (x.size(0), ) + (1, ) * (x.dim() - 1)
        rand = prob + torch.rand(size, dtype=x.dtype, device=x.device)
        return x / prob * rand.floor()


class MLP(nn.Module):
    """ Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x

class Permute(nn.Module):
    """
    A PyTorch module to permute the dimensions of a tensor.

    Args:
        dims (Tuple[int]): The desired ordering of dimensions.
    """
    def __init__(self, dims):
        super(Permute, self).__init__()
        self.dims = dims

    def forward(self, x):
        """
        Permute the dimensions of the input tensor.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The permuted tensor.
        """
        return x.permute(*self.dims)


def gen_sineembed_for_position(pos_tensor, d_model=256):
    # n_query, bs, 2 = pos_tensor.size()
    # sineembed_tensor = torch.zeros(n_query, bs, 256)
    
    scale = 2 * math.pi
    dim_t = torch.arange(d_model // 2, dtype=torch.float32, device=pos_tensor.device)
    dim_t = 10000 ** (2 * (dim_t // 2) / (d_model // 2))
    x_embed = pos_tensor[:, :, 0] * scale
    y_embed = pos_tensor[:, :, 1] * scale
    pos_x = x_embed[:, :, None] / dim_t
    pos_y = y_embed[:, :, None] / dim_t
    pos_x = torch.stack((pos_x[:, :, 0::2].sin(), pos_x[:, :, 1::2].cos()), dim=3).flatten(2)
    pos_y = torch.stack((pos_y[:, :, 0::2].sin(), pos_y[:, :, 1::2].cos()), dim=3).flatten(2)
    if pos_tensor.size(-1) == 2:
        pos = torch.cat((pos_y, pos_x), dim=2)
    elif pos_tensor.size(-1) == 4:
        w_embed = pos_tensor[:, :, 2] * scale
        pos_w = w_embed[:, :, None] / dim_t
        pos_w = torch.stack((pos_w[:, :, 0::2].sin(), pos_w[:, :, 1::2].cos()), dim=3).flatten(2)

        h_embed = pos_tensor[:, :, 3] * scale
        pos_h = h_embed[:, :, None] / dim_t
        pos_h = torch.stack((pos_h[:, :, 0::2].sin(), pos_h[:, :, 1::2].cos()), dim=3).flatten(2)

        pos = torch.cat((pos_y, pos_x, pos_w, pos_h), dim=2)
    else:
        raise ValueError("Unknown pos_tensor shape(-1):{}".format(pos_tensor.size(-1)))
    return pos


class Transformer(nn.Module):

    def __init__(self, d_model=512, nhead=8, num_queries=300,
                 num_decoder_layers=4, dim_feedforward=2048, dropout=0.1,
                 activation="relu", return_intermediate_dec=False, query_scale_type='cond_elewise',
                 diff_model_per_layer=False, two_stage='none', embed_init_tgt=False):

        super().__init__()
        # Deformable transformer decoder layer
        num_feature_levels = 1
        decoder_layer = DeformableTransformerDecoderLayer(d_model, dim_feedforward,
                                                          dropout, activation, num_feature_levels, nhead, 4, inject_txt=True)
        
        self.decoder = DeformableTransformerDecoder(decoder_layer, num_decoder_layers, return_intermediate_dec, diff_model_per_layer=diff_model_per_layer,)

        self.level_embed = nn.Parameter(torch.Tensor(num_feature_levels, d_model))

        self._reset_parameters()
        assert query_scale_type in ['cond_elewise', 'cond_scalar', 'fix_elewise']

        self.d_model = d_model
        self.nhead = nhead
        self.dec_layers = num_decoder_layers
        self.num_queries = num_queries

        # -----------------------------------------
        # This is to implement the region of interest...
        self.two_stage = two_stage
        self.embed_init_tgt = embed_init_tgt
        if self.two_stage == 'dino':
            self.enc_output = nn.Linear(d_model, d_model)
            self.enc_output_norm = nn.LayerNorm(d_model)
            
            self.enc_out_class_embed = None
            self.enc_out_bbox_embed = None
            
        # -----------------------------------------

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def get_valid_ratio(self, mask):
        _, T = mask.shape
        valid_T = torch.sum(~mask, 1)
        valid_ratio = valid_T.float() / T
        return valid_ratio    # shape=(bs)

    # Adaptation of the DINO code to a 1D scenario
    def gen_encoder_output_proposals_1d(self, memory, memory_padding_mask, temporal_shapes):
        N_, S_, C_ = memory.shape
        proposals = []
        _cur = 0
        
        # Notice that in our case we only have one level, so this will just do 1 iteration
        for lvl, T_ in enumerate(temporal_shapes):
            mask_flatten_ = memory_padding_mask[:, _cur:(_cur + T_)].view(N_, T_, 1)    # In practice this just selects all the mask
            valid_T = torch.sum(~mask_flatten_[:, :, 0], 1) # shape=(N) where N is the batch size

            # Temporal grid
            grid_t = torch.linspace(0, T_ - 1, T_, dtype=torch.float32, device=memory.device)   # shape=(T) -> So this generates T proposals
            grid = grid_t.unsqueeze(-1) # shape=(T, 1)

            # Scale adjustment
            scale = valid_T.unsqueeze(-1).view(N_, 1, 1)
            grid = (grid.unsqueeze(0).expand(N_, -1, -1) + 0.5) / scale
            w = torch.ones_like(grid) * 0.05 * (2.0 ** lvl)
            proposal = torch.cat((grid, w), -1).view(N_, -1, 2)
            proposals.append(proposal)
            _cur += T_
        
        output_proposals = torch.cat(proposals, 1)

        # Ensure valid range
        output_proposals_valid = ((output_proposals > 0.01) & (output_proposals < 0.99)).all(-1, keepdim=True)
        output_proposals = torch.log(output_proposals / (1 - output_proposals))
        output_proposals = output_proposals.masked_fill(memory_padding_mask.unsqueeze(-1), float('inf'))
        output_proposals = output_proposals.masked_fill(~output_proposals_valid, float('inf'))

        # Normalize output memory
        output_memory = memory
        output_memory = output_memory.masked_fill(memory_padding_mask.unsqueeze(-1), float(0))
        output_memory = output_memory.masked_fill(~output_proposals_valid, float(0))
        output_memory = self.enc_output_norm(self.enc_output(output_memory))
        return output_memory, output_proposals


    def forward(self, memory_list, coll_v, coll_q, txt_msk, mask, refpoint_embed, pos_embed, tgt=None, att_mask=None):
        # mask: shape(B, T)
        # refpoint_embed: shape(B,  scalar * max_num_GT_queries_in_batch_element + original_learnable_queries, 2)
        # pos_embed: shape(B, T, C)
        # memory_list: List of K elements of shape (B, T, C)
        # tgt: shape(B, scalar * max_num_GT_queries_in_batch_element + original_learnable_queries, C)
        
        bs, t,  c = memory_list[0].shape
        
        memory = memory_list  # List of k elements of shape B, T, C
        temporal_lens = [t]
        spatial_shapes = torch.as_tensor(temporal_lens, dtype=torch.long, device=tgt.device)
        level_start_index = torch.cat((spatial_shapes.new_zeros((1, )), spatial_shapes.cumsum(0)[:-1])) 
        
        mask = (1-mask).bool() # mark as 1 for padding and 0 for valid
        valid_ratios = self.get_valid_ratio(mask).unsqueeze(-1) # (bs, nlevels) = (bs, 1)

        
        if self.two_stage == 'dino':
            # Here we do ROI-based proposals for all the ones that are not based on GT noising
            output_memory, output_proposals = self.gen_encoder_output_proposals_1d(memory[-1], mask, spatial_shapes)

            # hack implementation for two-stage Deformable DETR
            enc_outputs_class = self.enc_out_class_embed(output_memory) # TODO: We need to have access to this
            enc_outputs_coord_unact = self.enc_out_bbox_embed(output_memory) + output_proposals

            topk = self.num_queries # Initialize the same number of queries, and select the top k
            topk_proposals = torch.topk(enc_outputs_class[..., 0], topk, dim=1)[1]  # Select the top k
            topk_coords_unact = torch.gather(enc_outputs_coord_unact, 1, topk_proposals.unsqueeze(-1).repeat(1, 1, 2))
            refpoint_embed_ = topk_coords_unact.detach()
            
            # gather tgt of the top k proposals
            tgt_ = torch.gather(output_memory, 1, topk_proposals.unsqueeze(-1).repeat(1, 1, self.d_model)).detach()

            if not self.embed_init_tgt:
                # PURE QUERY SELECTION
                # In this case, we only have the tgt embeddings of the noisy samples. We need to use the top k proposals to initialize the actual learnable ones
                tgt=torch.cat([tgt,tgt_],dim=1)
            else:
                # MIXED QUERY SELECTION
                # In this case, we use the learnable tgt states, so the only learnable part are the references, and thus the PE
                pass
            
            # In this case, do use the reference points of the top k proposals to initialize the actual learnable ones
            refpoint_embed=torch.cat([refpoint_embed,refpoint_embed_],dim=1)
            
            
            reference_points = refpoint_embed.sigmoid() # B, scalar * max_num_GT_queries_in_batch_element + original_learnable_queries, 2
        else:
            # Prepare the input (DEFAULT SCENARIO)
            reference_points = refpoint_embed.sigmoid() # B, scalar * max_num_GT_queries_in_batch_element + original_learnable_queries, 2
                

        hs, references = self.decoder(tgt, reference_points, memory, coll_v, coll_q, txt_msk,
                                        spatial_shapes, level_start_index, valid_ratios, 
                                        query_pos=None, 
                                        src_padding_mask=mask, attn_mask=att_mask)
        return hs, references
    

class DeformableTransformerDecoder(nn.Module):

    def __init__(self, decoder_layer, num_layers, return_intermediate=False, 
                    d_model=256, query_dim=2, query_scale_type='cond_elewise',
                    diff_model_per_layer=False,
                    ):
    
        super().__init__()
        
        self.decoder_layer = decoder_layer  # shared
                                         
        self.num_layers = num_layers
        self.return_intermediate = return_intermediate
        
        self.query_dim = query_dim

        assert query_scale_type in ['cond_elewise', 'cond_scalar', 'fix_elewise']
        self.query_scale_type = query_scale_type
        if query_scale_type == 'cond_elewise':
            self.query_scale = MLP(d_model, d_model, d_model, 2)
        elif query_scale_type == 'cond_scalar':
            self.query_scale = MLP(d_model, d_model, 1, 2)
        else:
            raise NotImplementedError("Unknown query_scale_type: {}".format(query_scale_type))
        
        self.ref_point_head = MLP(query_dim // 2 * d_model, d_model, d_model, 2)
        
        self.bbox_embed = None
        self.d_model = d_model
        self.diff_model_per_layer = diff_model_per_layer
        
    def forward(self, tgt, reference_points, src, coll_v, coll_q, txt_msk, src_spatial_shapes,       
                src_level_start_index, src_valid_ratios,
                query_pos=None, src_padding_mask=None, attn_mask=None):
        # memory: List of K elements of shape (T, bs, C)
        # Note that refpoints is already sigmoided
        output = tgt

        intermediate = []
        intermediate_reference_points = [reference_points]
        assert query_pos is None

        for layer_id, memory in enumerate(src):
            
            assert reference_points.shape[-1] == 2
            reference_points_input = reference_points[:, :, None] * src_valid_ratios[:, None,:, None]
            
            query_sine_embed = gen_sineembed_for_position(reference_points_input[:, :, 0, :]) # bs, nq, 256*2 
            raw_query_pos = self.ref_point_head(query_sine_embed) # bs, nq, 256
            pos_scale = self.query_scale(output) if layer_id != 0 else 1
            query_pos = pos_scale * raw_query_pos
            
            txt_emb = coll_q[layer_id]
            output = self.decoder_layer(output, query_pos, reference_points_input, memory, src_spatial_shapes, src_level_start_index,
                           src_padding_mask, self_attn_mask=attn_mask, txt_emb = txt_emb)

            # iter update
            if self.bbox_embed is not None:
                if self.diff_model_per_layer:
                    tmp = self.bbox_embed[layer_id](output)
                else:
                    tmp = self.bbox_embed(output)
                
                tmp[..., :self.query_dim] += inverse_sigmoid(reference_points)
                new_reference_points = tmp[..., :self.query_dim].sigmoid()
                    
                reference_points = new_reference_points.detach()

            if self.return_intermediate:
                intermediate.append(output)
                intermediate_reference_points.append(reference_points)
        
        
        if self.return_intermediate:
            return torch.stack(intermediate), torch.stack(intermediate_reference_points)

        return output, reference_points



class DeformableTransformerDecoderLayer(nn.Module):
    def __init__(self, d_model=256, d_ffn=1024,
                 dropout=0.1, activation="relu",
                 n_levels=4, n_heads=8, n_points=4, inject_txt=False):
        super().__init__()

        # cross attention
        self.cross_attn = DeformAttnOursKeyBased(d_model, n_levels, n_heads, n_points) 

        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=True)

        # self attention
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=True)

        # ffn
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.activation = _get_activation_fn(activation)
        self.dropout3 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout4 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model, elementwise_affine=True)

        self.droppath = DropPath(p=0.25)
        
        self.n_heads = n_heads
        self.n_levels = n_levels
        
        
        # -----------------------------------------
        # Added by me to optionally inject the textual information via CA
        self.inject_txt = inject_txt
        if self.inject_txt:
            self.cross_attn_txt = MultiheadAttention(d_model, n_heads, dropout=dropout, add_bias_kv=True, add_zero_attn=True) 
            self.norm_txt = nn.LayerNorm(d_model, elementwise_affine=True)
        

    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward_ffn(self, tgt):
        tgt2 = self.linear2(self.dropout3(self.activation(self.linear1(tgt))))
        tgt = tgt + self.droppath(tgt2)
        tgt = self.norm3(tgt)
        return tgt

    def forward(self, tgt, query_pos, reference_points, src, src_spatial_shapes, level_start_index, src_padding_mask=None, self_attn_mask=None, txt_emb=None):
        # The references have shape B, scalar * max_num_GT_queries_in_batch_element + original_learnable_queries, 2
        # The pred_sal_scores have shape B, T

        # 1) CA to inject textual information
        if self.inject_txt and txt_emb is not None:
            tgt2 = self.cross_attn_txt(tgt.transpose(0,1), txt_emb.transpose(0,1), txt_emb.transpose(0,1))[0].transpose(0,1)

            tgt = tgt + self.droppath(tgt2)
            tgt = self.norm_txt(tgt)

        # 2) SA
        q = k = self.with_pos_embed(tgt, query_pos)
        
        tgt2 = self.self_attn(q.transpose(0, 1), k.transpose(0, 1), tgt.transpose(0, 1), attn_mask=self_attn_mask)[0].transpose(0, 1)
        tgt = tgt + self.droppath(tgt2)
        tgt = self.norm2(tgt)

        # 3) Deformable cross attention
        tgt2, _ = self.cross_attn(self.with_pos_embed(tgt, query_pos),
                            reference_points,
                            src, src_spatial_shapes, level_start_index, src_padding_mask)
        tgt = tgt + self.droppath(tgt2)
        tgt = self.norm1(tgt)

        # 4) ffn
        tgt = self.forward_ffn(tgt)

        return tgt


def sinusoidal_positional_encoding(x):
        B,N,C = x.shape
        
        # Initialize positional encoding tensor of shape (N, C)
        pe = torch.zeros(N, C).to(x.device)

        # Position indices (0 to N-1)
        position = torch.arange(0, N, dtype=torch.float32).unsqueeze(1)
        # Compute the scaling factor for each dimension
        div_term = 10000 ** (torch.arange(0, C, 2).float() / C)

        # Apply sin to even indices and cos to odd indices
        pe[:, 0::2] = torch.sin(position / div_term)
        pe[:, 1::2] = torch.cos(position / div_term)

        # Expand pe to shape (B, N, C) by repeating it across the batch dimension
        pe = pe.unsqueeze(0).repeat(B, 1, 1)
        return pe

    
def _get_activation_fn(activation):
    """Return an activation function given a string"""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    if activation == "prelu":
        return nn.PReLU()
    if activation == "selu":
        return F.selu
    raise RuntimeError(F"activation should be relu/gelu, not {activation}.")
