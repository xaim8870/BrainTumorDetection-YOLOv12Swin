import torch
from torchvision.ops import nms

from ..utils.utils import xywh_to_xyxy  # Import if needed

# ----------------------------
# Inference: decode + NMS
# ----------------------------
@torch.no_grad()
def infer_and_nms(outputs, conf_thres=0.05, iou_thres=0.5, num_classes=2):
    # returns per-image list: [ (boxes_xyxy_norm, scores, labels) ]
    B = outputs[0][0].shape[0]
    per_image = []
    for b in range(B):
        all_boxes = []
        all_scores = []
        all_labels = []

        for (cls_map, reg_map, obj_map) in outputs:
            # shapes: [B,C,H,W], [B,4,H,W], [B,1,H,W]
            cls_map_b = torch.sigmoid(cls_map[b])  # [C,H,W]
            reg_map_b = torch.sigmoid(reg_map[b])  # [4,H,W] normalized xywh
            obj_map_b = torch.sigmoid(obj_map[b][0])  # [H,W]

            C, H, W = cls_map_b.shape
            # Flatten H*W
            reg_flat = reg_map_b.view(4, -1).permute(1,0)  # [N,4]
            obj_flat = obj_map_b.view(-1)                  # [N]
            cls_flat = cls_map_b.view(C, -1).permute(1,0)  # [N,C]

            # scores = obj * class
            scores = obj_flat.unsqueeze(1) * cls_flat       # [N,C]

            # threshold
            ys, xs = torch.where(scores > conf_thres)
            if ys.numel() == 0:
                continue
            chosen_scores = scores[ys, xs]
            chosen_boxes_xywh = reg_flat[ys]  # normalized
            # convert to xyxy normalized
            chosen_boxes_xyxy = xywh_to_xyxy(chosen_boxes_xywh)

            # NMS per class
            for c in range(C):
                idx_c = xs == c
                if idx_c.sum() == 0:
                    continue
                b_c = chosen_boxes_xyxy[idx_c]
                s_c = chosen_scores[idx_c]
                # torchvision.ops.nms expects absolute coords; we can use normalized but consistent scaling
                keep = nms(b_c, s_c, iou_thres)
                all_boxes.append(b_c[keep])
                all_scores.append(s_c[keep])
                all_labels.append(torch.full((len(keep),), c, dtype=torch.long, device=s_c.device))

        if len(all_boxes):
            all_boxes = torch.cat(all_boxes, dim=0)
            all_scores = torch.cat(all_scores, dim=0)
            all_labels = torch.cat(all_labels, dim=0)
        else:
            all_boxes = torch.zeros((0,4), device=outputs[0][0].device)
            all_scores = torch.zeros((0,), device=outputs[0][0].device)
            all_labels = torch.zeros((0,), dtype=torch.long, device=outputs[0][0].device)

        per_image.append((all_boxes, all_scores, all_labels))
    return per_image
