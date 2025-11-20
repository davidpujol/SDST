# ------------------------------------------------------------------------
# DN-DETR
# Copyright (c) 2022 IDEA. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]


import torch
import torch.nn.functional as F
from .segment_ops import segment_t1t2_to_cw


@torch.no_grad()
def accuracy(output, target, topk=(1,)):
    """Computes the precision@k for the specified values of k
    output: (#items, #classes)
    target: int,
    """
    maxk = max(topk)
    num_items = output.size(0)

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target)

    res = []
    for k in topk:
        correct_k = correct[:k].view(-1).float().sum(0)
        res.append(correct_k.mul_(100.0 / num_items))
    return res


def sigmoid_focal_loss(inputs, targets, num_boxes=None, alpha: float = 0.25, gamma: float = 2):
    """
    Loss used in RetinaNet for dense detection: https://arxiv.org/abs/1708.02002.
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
        alpha: (optional) Weighting factor in range (0,1) to balance
                positive vs negative examples. Default = -1 (no weighting).
        gamma: Exponent of the modulating factor (1 - p_t) to
               balance easy vs hard examples.
    Returns:
        Loss tensor
    """
    prob = inputs.sigmoid()
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = prob * targets + (1 - prob) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)

    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss

    return loss

def inverse_sigmoid(x, eps=1e-3):
    x = x.clamp(min=0, max=1)
    x1 = x.clamp(min=eps)
    x2 = (1 - x).clamp(min=eps)
    return torch.log(x1/x2)


def prepare_for_dn(dn_args, tgt, embedweight, batch_size, training, num_queries, num_classes, hidden_dim, label_enc):
    """
    The major difference from DN-DAB-DETR is that the author process pattern embedding pattern embedding in its detector
    forward function and use learnable tgt embedding, so we change this function a little bit.
    :param dn_args: targets, scalar, label_noise_scale, box_noise_scale, num_patterns
    :param embedweight: positional anchor queries
    :param batch_size: bs
    :param training: if it is training or inference
    :param num_queries: number of queires
    :param num_classes: number of classes
    :param hidden_dim: transformer hidden dim
    :param label_enc: encode labels in dn
    :return:
    """
    targets = dn_args['targets']
    scalar = dn_args['scalar']
    label_noise_scale = dn_args['label_noise_scale']
    box_noise_scale = dn_args['box_noise_scale']
    num_patterns = dn_args['num_patterns']
    

    if num_patterns == 0:
        num_patterns = 1
    
    
    refpoint_emb = embedweight
    indicator0 = torch.zeros([num_queries * num_patterns, 1]).cuda()
    
    # sometimes the target is empty, add a zero part of label_enc to avoid unused parameters
    if tgt is not None:
        tgt = torch.cat([tgt, indicator0], dim=1) + label_enc.weight[0][0]*torch.tensor(0).cuda()
        
    if training:
        sizes = [v[~(v == float('inf')).any(dim=-1)].size(0) for v in targets['boundary']]  # Sizes of the non-inf (non-padding) elements
        known = [torch.ones(s).cuda() for s in sizes]  # Known labels
        know_idx = [torch.nonzero(t) for t in known]  # Known indices (TODO: Note that this is an array of tensors like tensor([[0]]]) or tensor([[0,1]])
        known_num = [sum(k) for k in known]  # Number of known labels

        # you can uncomment this to use fix number of dn queries
        # if int(max(known_num))>0:
        #     scalar=scalar//int(max(known_num))
        
        # can be modified to selectively denosie some label or boxes; also known label prediction
        unmask_bbox = unmask_label = torch.cat(known) # All ones
        boxes = torch.cat([v[:s]/d for v, d, s in zip(targets['boundary'], targets['duration'], sizes)])  # (segs_batch_elem1 + segs_batch_elem2 + ...) , 2 = batch_ngt, 2
        boxes = segment_t1t2_to_cw(boxes)  # shape: batch_ngt, 2    (in center width format)
        labels = torch.zeros(boxes.shape[0]).long().cuda()   # selected_num_queries_batch (all zeros since they are all "actions")
        
        batch_idx = torch.cat([torch.full_like(k, i) for i, k in enumerate(known)])  # Batch indices
        # --------------------------------------------------

        known_indice = torch.nonzero(unmask_label + unmask_bbox)    # Indices of all the non zeros (so from 1 to # queries)
        known_indice = known_indice.view(-1)

        # add noise
        known_indice = known_indice.repeat(scalar, 1).view(-1)
        known_labels = labels.repeat(scalar, 1).view(-1)
        known_bid = batch_idx.repeat(scalar, 1).view(-1)
        known_bboxs = boxes.repeat(scalar, 1)
        known_labels_expaned = known_labels.clone()
        known_bbox_expand = known_bboxs.clone()

        # noise on the label
        if label_noise_scale > 0:
            p = torch.rand_like(known_labels_expaned.float())
            chosen_indice = torch.nonzero(p < (label_noise_scale)).view(-1)  # usually half of bbox noise
            new_label = torch.randint_like(chosen_indice, 0, num_classes)  # randomly put a new one here
            known_labels_expaned.scatter_(0, chosen_indice, new_label)
            
        # noise on the box
        if box_noise_scale > 0:
            # add noise to the bbox (shifting only the center, since we have 2 dimensions)
            diff = torch.zeros_like(known_bbox_expand)
            diff[:,0] = known_bbox_expand[:,1] / 2  # At most shift by half of the width on each direction
            diff[:,1] = known_bbox_expand[:,1]  # We will allow to scale the shift to (1-lambda)*width and (1+lambda)*width
            
            known_bbox_expand += torch.mul((torch.rand_like(known_bbox_expand) * 2 - 1.0),
                                           diff).cuda() * box_noise_scale
            known_bbox_expand = known_bbox_expand.clamp(min=0.0, max=1.0)

        # add dn part indicator
        m = known_labels_expaned.long().to('cuda')
        input_label_embed = label_enc(m)
        
        # add dn part indicator
        indicator1 = torch.ones([input_label_embed.shape[0], 1]).cuda() # Indicating this is a dn embedding
        input_label_embed = torch.cat([input_label_embed, indicator1], dim=1)
        
        input_bbox_embed = inverse_sigmoid(known_bbox_expand)
        single_pad = int(max(known_num))    # Max number of known labels in a batch element
        pad_size = int(single_pad * scalar) # Scalar is the number of times we add noise
        padding_bbox = torch.zeros(pad_size, 2).cuda()  # scalar * max_num_GT_queries_in_batch_element, 2
        padding_label = torch.zeros(pad_size, hidden_dim).cuda()
        
        if refpoint_emb is None:
            input_query_bbox = padding_bbox.repeat(batch_size, 1, 1)
        else:
            input_query_bbox = torch.cat([padding_bbox, refpoint_emb], dim=0).repeat(batch_size, 1, 1)  # bs, scalar * max_num_GT_queries_in_batch_element + original_learnable_queries, 2

        if tgt is None:
            input_query_label = padding_label.repeat(batch_size, 1, 1)
        else:
            input_query_label = torch.cat([padding_label, tgt], dim=0).repeat(batch_size, 1, 1)
            
        # map in order
        map_known_indice = torch.tensor([]).to('cuda')
        if len(known_num):
            map_known_indice = torch.cat([torch.tensor(range(int(num.item()))) for num in known_num])  # [1,2, 1,2,3]
            map_known_indice = torch.cat([map_known_indice + single_pad * i for i in range(scalar)]).long()
        if len(known_bid):
            input_query_bbox[(known_bid.long(), map_known_indice)] = input_bbox_embed
            input_query_label[(known_bid.long(), map_known_indice)] = input_label_embed
        
        # Note: We initialize the attention mask regarless of the initialization of the tgt. If we use ROI, we will compute them later but this attention mask still applies.
        tgt_size = pad_size + num_queries * num_patterns
        attn_mask = torch.ones(tgt_size, tgt_size).to('cuda') < 0
        
        # match query cannot see the reconstruct
        attn_mask[pad_size:, :pad_size] = True
        
        # reconstruct cannot see each other
        for i in range(scalar):
            if i == 0:
                attn_mask[single_pad * i:single_pad * (i + 1), single_pad * (i + 1):pad_size] = True
            if i == scalar - 1:
                attn_mask[single_pad * i:single_pad * (i + 1), :single_pad * i] = True
            else:
                attn_mask[single_pad * i:single_pad * (i + 1), single_pad * (i + 1):pad_size] = True
                attn_mask[single_pad * i:single_pad * (i + 1), :single_pad * i] = True
        mask_dict = {
            'known_indice': torch.as_tensor(known_indice).long(),
            'batch_idx': torch.as_tensor(batch_idx).long(),
            'map_known_indice': torch.as_tensor(map_known_indice).long(),
            'known_lbs_bboxes': (known_labels, known_bboxs),
            'know_idx': know_idx,
            'pad_size': pad_size
        }
    else:  # no dn for inference
        input_query_label = tgt.repeat(batch_size, 1, 1)
        input_query_bbox = refpoint_emb.repeat(batch_size, 1, 1)
        attn_mask = None
        mask_dict = None
    
    # input_query_bbox has shape(B, scalar * max_num_GT_queries_in_batch_element + original_learnable_queries, 2)
    # attn_mask has shape(scalar * max_num_GT_queries_in_batch_element + original_learnable_queries, scalar * max_num_GT_queries_in_batch_element + original_learnable_queries)
    
    return input_query_label, input_query_bbox, attn_mask, mask_dict


def dn_post_process(outputs_class, outputs_coord, outputs_actionness, mask_dict):
    """
    post process of dn after output from the transformer
    put the dn part in the mask_dict
    """
    if mask_dict and mask_dict['pad_size'] > 0:
        output_known_class = outputs_class[:, :, :mask_dict['pad_size'], :]
        output_known_coord = outputs_coord[:, :, :mask_dict['pad_size'], :]
        output_known_actionness = outputs_actionness[:, :mask_dict['pad_size'], :]  # Only has one level (so one dimension less at dim 0)
        outputs_class = outputs_class[:, :, mask_dict['pad_size']:, :]
        outputs_coord = outputs_coord[:, :, mask_dict['pad_size']:, :]
        outputs_actionness = outputs_actionness[:, mask_dict['pad_size']:, :]
        mask_dict['output_known_lbs_bboxes']=(output_known_class,output_known_coord, output_known_actionness)
    return outputs_class, outputs_coord, outputs_actionness