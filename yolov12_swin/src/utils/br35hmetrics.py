# src/utils/br35hmetrics.py (fully patched)

import torch
import numpy as np
from torchvision.ops import nms

def compute_iou(box1, box2, is_anchor=False):
    box1_x1 = box1[..., 0] - box1[..., 2] / 2
    box1_y1 = box1[..., 1] - box1[..., 3] / 2
    box1_x2 = box1[..., 0] + box1[..., 2] / 2
    box1_y2 = box1[..., 1] + box1[..., 3] / 2

    if is_anchor:
        box2_x1 = -box2[..., 0] / 2
        box2_y1 = -box2[..., 1] / 2
        box2_x2 = box2[..., 0] / 2
        box2_y2 = box2[..., 1] / 2
    else:
        box2_x1 = box2[..., 0] - box2[..., 2] / 2
        box2_y1 = box2[..., 1] - box2[..., 3] / 2
        box2_x2 = box2[..., 0] + box2[..., 2] / 2
        box2_y2 = box2[..., 1] + box2[..., 3] / 2

    inter_x1 = torch.max(box1_x1, box2_x1)
    inter_y1 = torch.max(box1_y1, box2_y1)
    inter_x2 = torch.min(box1_x2, box2_x2)
    inter_y2 = torch.min(box1_y2, box2_y2)

    inter_area = torch.clamp(inter_x2 - inter_x1, min=0) * torch.clamp(inter_y2 - inter_y1, min=0)
    box1_area = (box1_x2 - box1_x1) * (box1_y2 - box1_y1)
    box2_area = (box2_x2 - box2_x1) * (box2_y2 - box2_y1)

    union = box1_area + box2_area - inter_area + 1e-6
    iou = inter_area / union
    return iou.clamp(0, 1).view(-1, box2.shape[0])

def build_yolo_targets(targets_list, anchors, grid_size, num_classes, device, scale_index):
    B = len(targets_list)
    A = anchors.shape[0]  # Should be 3 per scale
    H = W = grid_size
    target = torch.full((B, A, H, W, 5 + num_classes), -1.0, device=device)

    for b, boxes in enumerate(targets_list):
        if len(boxes) == 0:
            continue
        boxes = torch.tensor(boxes, dtype=torch.float32, device=device)
        for box in boxes:
            class_id, x_center, y_center, width, height = box
            if not (0 <= x_center <= 1 and 0 <= y_center <= 1 and width > 0 and height > 0):
                continue
            i = int(x_center * W)
            j = int(y_center * H)
            ious = compute_iou(
                torch.tensor([[x_center, y_center, width, height]], device=device),
                anchors,  # This is already the sliced anchors for the current scale!
                is_anchor=True
            )
            best_anchor = ious.argmax().item()  # This will be 0,1,2 (per scale local)

            for di in [-1, 0, 1]:
                for dj in [-1, 0, 1]:
                    ni = i + di
                    nj = j + dj
                    if 0 <= ni < W and 0 <= nj < H:
                        if target[b, best_anchor, nj, ni, 4] != 1.0:
                            target[b, best_anchor, nj, ni, 0:4] = box[1:5]
                            target[b, best_anchor, nj, ni, 4] = 1.0
                            target[b, best_anchor, nj, ni, 5 + int(class_id)] = 1.0
                            break
                else:
                    continue
                break
    return target

def nms(boxes, scores, iou_threshold=0.6):
    if len(boxes) == 0:
        return torch.tensor([], dtype=torch.long, device=boxes.device)
    return torch.ops.torchvision.nms(boxes, scores, iou_threshold)

def compute_metrics(predictions, targets, anchors, num_classes=1, is_training=True):
    all_preds = []
    all_gts = []
    device = predictions[0].device
    num_anchors_per_scale = 3
    conf_threshold = 0.05 if is_training else 0.5

    for scale_idx, (pred, tgt) in enumerate(zip(predictions, targets)):
        if len(pred.shape) == 4:
            B, C, H, W = pred.shape
            pred = pred.view(B, num_anchors_per_scale, 5 + num_classes, H, W).permute(0, 1, 3, 4, 2).contiguous()
        elif len(pred.shape) != 5:
            raise ValueError(f"Expected 4D or 5D prediction tensor, got shape {pred.shape}")

        B, A, H, W, _ = pred.shape
        pred = pred.sigmoid().reshape(B, A*H*W, 5 + num_classes)
        tgt = tgt.reshape(B, A*H*W, 5 + num_classes)

        conf = pred[..., 4]
        mask = conf > conf_threshold
        print(f"Scale {scale_idx}: {mask.sum().item()} predictions above threshold")

        grid_x, grid_y = torch.meshgrid(torch.arange(W, device=device), torch.arange(H, device=device), indexing='xy')
        grid_x = grid_x.repeat(A, 1, 1).view(1, A*H*W)
        grid_y = grid_y.repeat(A, 1, 1).view(1, A*H*W)

        cx = (grid_x + torch.sigmoid(pred[..., 0])) / W
        cy = (grid_y + torch.sigmoid(pred[..., 1])) / H
        w = torch.exp(pred[..., 2]).clamp(max=10.0) * anchors[scale_idx * A:(scale_idx + 1) * A, 0].repeat_interleave(H*W) / 224.0
        h = torch.exp(pred[..., 3]).clamp(max=10.0) * anchors[scale_idx * A:(scale_idx + 1) * A, 1].repeat_interleave(H*W) / 224.0

        class_scores = pred[..., 5:5+num_classes]
        class_ids = class_scores.argmax(dim=-1)

        pred_boxes = torch.stack([cx, cy, w, h, conf, class_ids.float()], dim=-1)
        for b in range(B):
            batch_mask = mask[b]
            if batch_mask.sum() == 0:
                all_preds.append(torch.empty((0, 6), device=device))
            else:
                batch_preds = pred_boxes[b][batch_mask]
                batch_boxes = torch.stack([
                    batch_preds[:, 0] - batch_preds[:, 2] / 2,
                    batch_preds[:, 1] - batch_preds[:, 3] / 2,
                    batch_preds[:, 0] + batch_preds[:, 2] / 2,
                    batch_preds[:, 1] + batch_preds[:, 3] / 2
                ], dim=-1)
                batch_scores = batch_preds[:, 4]
                keep = nms(batch_boxes, batch_scores, iou_threshold=0.6)
                all_preds.append(batch_preds[keep])

            gt_mask = tgt[b, :, 4] == 1
            num_gts = gt_mask.sum().item()
            if num_gts > 0:
                gt_boxes = tgt[b][gt_mask][..., :4]
                gt_classes = tgt[b][gt_mask][..., 5:5+num_classes].argmax(dim=-1)
                all_gts.append(torch.cat([gt_boxes, gt_classes.unsqueeze(-1).float()], dim=-1))
            else:
                all_gts.append(torch.empty((0, 5), device=device))

    all_preds = torch.cat(all_preds, dim=0) if all_preds else torch.empty((0, 6), device=device)
    all_gts = torch.cat(all_gts, dim=0) if all_gts else torch.empty((0, 5), device=device)
    print(f"Total predictions: {len(all_preds)}, Total ground truths: {len(all_gts)}")

    tp = 0
    fp = 0
    ious = []
    if len(all_preds) > 0 and len(all_gts) > 0:
        for gt in all_gts:
            iou = compute_iou(gt[:4].unsqueeze(0), all_preds[:, :4], is_anchor=False)
            max_iou, idx = iou.max(dim=1) if iou.numel() > 0 else (torch.tensor(0.0, device=device), torch.tensor(-1, device=device))
            if max_iou >= 0.5 and idx >= 0 and all_preds[idx, 5] == gt[4]:
                tp += 1
                all_preds = torch.cat([all_preds[:idx], all_preds[idx+1:]], dim=0) if len(all_preds) > 1 else torch.empty((0, 6), device=device)
            if max_iou > 0:
                ious.append(max_iou.item())

    fp = len(all_preds)
    fn = len(all_gts) - tp
    num_no_tumor_images = sum(1 for tgt in targets for t in tgt if t.shape[0] == 0)
    tn = num_no_tumor_images if len(all_preds) == 0 else 0

    precision = min(tp / (tp + fp + 1e-6), 1.0)
    recall = min(tp / (tp + fn + 1e-6), 1.0)
    accuracy = min((tp + tn) / (tp + fp + fn + num_no_tumor_images + 1e-6), 1.0)
    f1 = min(2 * (precision * recall) / (precision + recall + 1e-6), 1.0) if (precision + recall) > 0 else 0.0
    mAP50 = sum(i >= 0.5 for i in ious) / max(1, len(ious)) if ious else 0.0
    mAP5095 = sum(i >= t for t in np.arange(0.5, 1.0, 0.05) for i in ious) / max(1, len(ious) * 10) if ious else 0.0

    return {
        'precision': precision, 'recall': recall, 'accuracy': accuracy,
        'f1': f1, 'mAP50': mAP50, 'mAP50-95': mAP5095
    }
