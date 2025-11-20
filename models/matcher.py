# ------------------------------------------------------------------------
# TadTR: End-to-end Temporal Action Detection with Transformer
# ------------------------------------------------------------------------
# Modified from Deformable DETR (https://github.com/fundamentalvision/Deformable-DETR)
# Copyright (c) 2020 SenseTime. All Rights Reserved.
# ------------------------------------------------------------------------
# Modified from DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.
# ------------------------------------------------------------------------

# Modified from DETR (https://github.com/facebookresearch/detr)
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved.

import torch
from scipy.optimize import linear_sum_assignment
from torch import nn

from .segment_ops import segment_cw_to_t1t2, segment_iou, segment_t1t2_to_cw, segment_giou
import torch.nn.functional as F

class HungarianMatcher(nn.Module):
    """This class computes an assignment between the targets and the predictions of the network
    For efficiency reasons, the targets don't include the no_object. Because of this, in general,
    there are more predictions than targets. In this case, we do a 1-to-1 matching of the best predictions,
    while the others are un-matched (and thus treated as non-objects).
    """

    def __init__(self, cost_class: float = 1, cost_seg: float = 1, cost_iou: float = 1):
        """Creates the matcher
        Params:
            cost_class: This is the relative weight of the classification error in the matching cost
            cost_seg: This is the relative weight of the L1 error of the segment coordinates in the matching cost
            cost_iou: This is the relative weight of the iou loss of the segment in the matching cost
        """
        super().__init__()
        self.cost_class = cost_class
        self.cost_seg = cost_seg
        self.cost_iou = cost_iou
        assert cost_class != 0 or cost_seg!= 0 or cost_iou != 0, "all costs cant be 0"

        self.foreground_label = 0
        self.background_label = 1
        

    @torch.no_grad()
    def forward(self, data, outputs, aux_outputs=None):
        """ Performs the matching
        Params:
            outputs: This is a dict that contains at least these entries:
                 "out_class": Tensor of dim [batch_size, num_queries, num_classes] with the classification logits
                 "out_coord": Tensor of dim [batch_size, num_queries, 2] with the predicted segment coordinates

            targets: This is a list of targets (len(targets) = batch_size), where each target is a dict containing:
                 "labels": Tensor of dim [num_target_segments] (where num_target_segments is the number of ground-truth
                           objects in the target) containing the class labels
                 "segments": Tensor of dim [num_target_segments, 2] containing the target segment coordinates

        Returns:
            A list of size batch_size, containing tuples of (index_i, index_j) where:
                - index_i is the indices of the selected predictions (in order)
                - index_j is the indices of the corresponding selected targets (in order)
            For each batch element, it holds:
                len(index_i) = len(index_j) = min(num_queries, num_target_segments)
        """
        bs, num_queries = data["out_class"].shape[:2]    

        if aux_outputs is None:
            # We flatten to compute the cost matrices in a batch
            out_prob = data["out_class"].flatten(0, 1).softmax(-1)  #  [batch_size * num_queries, num_classes] where num_classes = 1
            out_seg = data["out_coord"].flatten(0, 1)  # [batch_size * num_queries, 2]
        else:
            out_prob = aux_outputs["out_class"].flatten(0, 1).softmax(-1)
            out_seg = aux_outputs["out_coord"].flatten(0, 1)


        # Compute how many non-inf (padding) segments there are for every batch element (B, (n1+n2+...), 2)
        sizes = [v[~(v == float('inf')).any(dim=-1)].size(0) for v in data['boundary']]
        tgt_seg = torch.cat([v[:s] / d for v, d, s in zip(data['boundary'], data['duration'], sizes)])  # (segs_batch_elem1 + segs_batch_elem2 + ...) , 2 = batch_ngt, 2
        tgt_seg = segment_t1t2_to_cw(tgt_seg)   # shape: batch_ngt, 2

        # Compute the classification cost. Contrary to the loss, we don't use the NLL,
        # but approximate it in 1 - prob[target class].
        # The 1 is a constant that doesn't change the matching, it can be omitted.
        tgt_ids = torch.full([tgt_seg.shape[0]], self.foreground_label, dtype=torch.int64)  # Foreground has class 1, and background class 0
        cost_class = -out_prob[:, tgt_ids]  # [batch_size * num_queries, total #spans in the batch]

        # Compute the L1 cost between segments
        cost_seg = torch.cdist(out_seg.float(), tgt_seg.float(), p=1)   # [bs * nq, batch_ngt]

        # Compute the iou cost betwen segments
        cost_iou = -segment_giou(segment_cw_to_t1t2(out_seg), segment_cw_to_t1t2(tgt_seg))   # [bs * nq, batch_ngt]

        # Final cost matrix, [bs x nq, batch_ngt]
        C = self.cost_seg * cost_seg + self.cost_class * cost_class + self.cost_iou * cost_iou

        C = C.view(bs, num_queries, -1).cpu()   # [bs, nq, batch_ngt]

        indices = [linear_sum_assignment(c[i]) for i, c in enumerate(C.split(sizes, -1))]
        return [(torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64)) for i, j in indices]


def build_matcher(cost_class, cost_seg, cost_iou):
    return HungarianMatcher(cost_class=cost_class, cost_seg=cost_seg, cost_iou=cost_iou)