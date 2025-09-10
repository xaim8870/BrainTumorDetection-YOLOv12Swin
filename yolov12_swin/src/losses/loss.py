import torch
import torch.nn as nn
import math
from torchvision.ops import box_iou  # If needed; else import from utils

from ..utils.utils import xywh_to_xyxy, ciou_loss, select_level_for_box  # Import from utils


# ----------------------------
# Loss with assignment (anchor-free)
# ----------------------------
class DetectionLoss(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.num_classes = num_classes
        self.bce = nn.BCEWithLogitsLoss(reduction='mean')
        self.sigmoid = nn.Sigmoid()

    def forward(self, outputs, targets):
        # outputs: [(cls[B,C,H,W], reg[B,4,H,W], obj[B,1,H,W])]*3
        device = outputs[0][0].device
        B = outputs[0][0].shape[0]
        levels = len(outputs)

        # Build targets per level
        tcls = []
        tbox = []
        tobj = []
        pos_masks = []

        for li, (cls_map, reg_map, obj_map) in enumerate(outputs):
            B, C, H, W = cls_map.shape
            tcls_l = torch.zeros((B, self.num_classes, H, W), device=device)
            tbox_l = torch.zeros((B, 4, H, W), device=device)
            tobj_l = torch.zeros((B, 1, H, W), device=device)
            pos_l = torch.zeros((B, 1, H, W), dtype=torch.bool, device=device)

            # assign targets
            for b in range(B):
                if len(targets[b]) == 0:
                    continue
                gts = targets[b].to(device)  # (N,5) [cls,cx,cy,w,h]
                for gt in gts:
                    cls_id, cx, cy, w, h = int(gt[0].item()), gt[1], gt[2], gt[3], gt[4]
                    assign_level = select_level_for_box(w, h)  # 0/1/2
                    if assign_level != li:
                        continue
                    gi = int((cx * W).clamp(0, W-1).item())
                    gj = int((cy * H).clamp(0, H-1).item())

                    pos_l[b, 0, gj, gi] = True
                    tobj_l[b, 0, gj, gi] = 1.0

                    # one-hot cls
                    tcls_l[b, :, gj, gi] = 0
                    if 0 <= cls_id < self.num_classes:
                        tcls_l[b, cls_id, gj, gi] = 1.0

                    # target box is normalized xywh
                    tbox_l[b, :, gj, gi] = torch.tensor([cx, cy, w, h], device=device)

            tcls.append(tcls_l)
            tbox.append(tbox_l)
            tobj.append(tobj_l)
            pos_masks.append(pos_l)

        # compute losses
        l_obj, l_cls, l_box = 0.0, 0.0, 0.0
        for li, (cls_map, reg_map, obj_map) in enumerate(outputs):
            pos = pos_masks[li]
            B, C, H, W = cls_map.shape

            # Objectness loss on all cells
            l_obj += self.bce(obj_map, tobj[li])

            # Classification loss only on positives
            if pos.any():
                cls_pos = cls_map.permute(0,2,3,1)[pos.squeeze(1)]  # (Npos, C)
                tcls_pos = tcls[li].permute(0,2,3,1)[pos.squeeze(1)]  # (Npos, C)
                l_cls += self.bce(cls_pos, tcls_pos)

                # Box regression (CIoU) on positives
                reg_pos_raw = reg_map.permute(0,2,3,1)[pos.squeeze(1)]  # (Npos, 4)
                # decode: use sigmoid to constrain [0,1]
                reg_pos = torch.sigmoid(reg_pos_raw)
                tbox_pos = tbox[li].permute(0,2,3,1)[pos.squeeze(1)]    # (Npos, 4)
                l_box += ciou_loss(reg_pos, tbox_pos).mean()
            else:
                # no positives on this level
                pass

        # weights similar to YOLO family
        loss = 1.0*l_obj + 0.5*l_cls + 5.0*l_box
        return loss, {'l_obj': float(l_obj), 'l_cls': float(l_cls), 'l_box': float(l_box)}
