import torch
import torch.nn as nn
import torch.nn.functional as F
from src.utils.br35hmetrics_noaug import build_yolo_targets

class YOLOv12Loss(nn.Module):
    def __init__(self, num_classes, lambda_coord=2.5, lambda_noobj=0.5, lambda_obj=2.0, alpha=0.25, gamma=2.0):
        super().__init__()
        self.num_classes = num_classes
        self.lambda_coord = lambda_coord
        self.lambda_noobj = lambda_noobj
        self.lambda_obj = lambda_obj
        self.alpha = alpha
        self.gamma = gamma

    def focal_loss(self, pred, target):
        bce = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        pt = torch.where(target == 1, torch.sigmoid(pred), 1 - torch.sigmoid(pred))
        loss = self.alpha * (1 - pt) ** self.gamma * bce
        return loss.sum()

    def forward(self, predictions, targets_list, anchors, grid_sizes):
        device = predictions[0].device
        total_loss = 0.0
        loss_dict = {"coord": 0.0, "wh": 0.0, "obj": 0.0, "noobj": 0.0, "cls": 0.0}

        for scale_idx, (pred, grid_size) in enumerate(zip(predictions, grid_sizes)):
            A = 3  # Anchors per scale (fixed to match CustomYOLOv12)
            C = 5 + self.num_classes
            scale_anchors = anchors[scale_idx * A:(scale_idx + 1) * A]
            target = build_yolo_targets(targets_list, scale_anchors, grid_size, self.num_classes, device, scale_idx)

            B, _, H, W = pred.shape
            pred = pred.view(B, A, C, H, W).permute(0, 1, 3, 4, 2).contiguous()

            pred_xy = torch.sigmoid(pred[..., 0:2])
            pred_wh = pred[..., 2:4]
            pred_obj = torch.sigmoid(pred[..., 4])
            pred_cls = torch.sigmoid(pred[..., 5:])

            target_xy = target[..., 0:2]
            target_wh = target[..., 2:4]
            target_obj = target[..., 4]
            target_cls = target[..., 5:]

            obj_mask = target_obj == 1
            noobj_mask = target_obj == -1

            coord_loss = self.lambda_coord * F.mse_loss(pred_xy[obj_mask], target_xy[obj_mask], reduction='sum') / B
            wh_loss = self.lambda_coord * F.mse_loss(pred_wh[obj_mask], target_wh[obj_mask], reduction='sum') / B
            obj_loss = self.lambda_obj * self.focal_loss(pred_obj[obj_mask], target_obj[obj_mask]) / B
            noobj_loss = self.lambda_noobj * self.focal_loss(pred_obj[noobj_mask], torch.zeros_like(pred_obj[noobj_mask])) / B
            cls_loss = self.focal_loss(pred_cls[obj_mask], target_cls[obj_mask]) / B

            scale_loss = coord_loss + wh_loss + obj_loss + noobj_loss + cls_loss
            total_loss += scale_loss

            loss_dict["coord"] += coord_loss.item()
            loss_dict["wh"] += wh_loss.item()
            loss_dict["obj"] += obj_loss.item()
            loss_dict["noobj"] += noobj_loss.item()
            loss_dict["cls"] += cls_loss.item()

        return total_loss, loss_dict