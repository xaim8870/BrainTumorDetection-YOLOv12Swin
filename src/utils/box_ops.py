import torch

def xywh2xyxy(boxes):
    """
    Convert boxes from [x, y, w, h] to [x_min, y_min, x_max, y_max].
    Args:
        boxes (torch.Tensor): Shape (N, 4) with [x, y, w, h].
    Returns:
        torch.Tensor: Shape (N, 4) with [x_min, y_min, x_max, y_max].
    """
    x, y, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    x_min = x - w / 2
    y_min = y - h / 2
    x_max = x + w / 2
    y_max = y + h / 2
    return torch.stack([x_min, y_min, x_max, y_max], dim=-1).to(boxes.device)

def compute_iou(boxes1, boxes2):
    """
    Compute IoU between two sets of boxes.
    Args:
        boxes1 (torch.Tensor): Shape (N, 4) with [x_min, y_min, x_max, y_max].
        boxes2 (torch.Tensor): Shape (M, 4) with [x_min, y_min, x_max, y_max].
    Returns:
        torch.Tensor: Shape (N, M) with IoU values.
    """
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])

    inter_xmin = torch.max(boxes1[:, None, 0], boxes2[:, 0])
    inter_ymin = torch.max(boxes1[:, None, 1], boxes2[:, 1])
    inter_xmax = torch.min(boxes1[:, None, 2], boxes2[:, 2])
    inter_ymax = torch.min(boxes1[:, None, 3], boxes2[:, 3])

    inter_w = torch.clamp(inter_xmax - inter_xmin, min=0)
    inter_h = torch.clamp(inter_ymax - inter_ymin, min=0)
    inter_area = inter_w * inter_h

    union_area = area1[:, None] + area2 - inter_area
    iou = inter_area / (union_area + 1e-6)
    return iou