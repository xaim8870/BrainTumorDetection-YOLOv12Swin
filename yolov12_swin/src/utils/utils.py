import torch
import math
IMG_SIZE = 512  # or pass as argument
STRIDES = [8, 16, 32]
LEVEL_RANGES = [(0, 64), (64, 128), (128, 1e9)]

def xywh_norm_to_xyxy_abs(box, img_size=512):
    # box: [cx,cy,w,h] normalized [0,1] -> xyxy in absolute pixels
    cx, cy, w, h = box
    x1 = (cx - w/2) * img_size
    y1 = (cy - h/2) * img_size
    x2 = (cx + w/2) * img_size
    y2 = (cy + h/2) * img_size
    return torch.tensor([x1, y1, x2, y2], dtype=torch.float32)

def xywh_to_xyxy(box):
    # box: [cx,cy,w,h] normalized (tensor)
    cx, cy, w, h = box.unbind(-1)
    x1 = cx - w/2
    y1 = cy - h/2
    x2 = cx + w/2
    y2 = cy + h/2
    return torch.stack([x1, y1, x2, y2], dim=-1)

def ciou_loss(pred_xywh, tgt_xywh, eps=1e-7):
    # pred/tgt: (...,4) normalized xywh
    px, py, pw, ph = pred_xywh.unbind(-1)
    tx, ty, tw, th = tgt_xywh.unbind(-1)

    # convert to xyxy
    pxyxy = xywh_to_xyxy(pred_xywh)
    txyxy = xywh_to_xyxy(tgt_xywh)

    # IoU
    inter_x1 = torch.max(pxyxy[...,0], txyxy[...,0])
    inter_y1 = torch.max(pxyxy[...,1], txyxy[...,1])
    inter_x2 = torch.min(pxyxy[...,2], txyxy[...,2])
    inter_y2 = torch.min(pxyxy[...,3], txyxy[...,3])
    inter_w = (inter_x2 - inter_x1).clamp(min=0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0)
    inter = inter_w * inter_h

    p_area = (pxyxy[...,2]-pxyxy[...,0]).clamp(min=0) * (pxyxy[...,3]-pxyxy[...,1]).clamp(min=0)
    t_area = (txyxy[...,2]-txyxy[...,0]).clamp(min=0) * (txyxy[...,3]-txyxy[...,1]).clamp(min=0)
    union = p_area + t_area - inter + eps
    iou = inter / union

    # center distance
    pcx, pcy = px, py
    tcx, tcy = tx, ty
    rho2 = (pcx - tcx)**2 + (pcy - tcy)**2

    # enclosing box
    c_x1 = torch.min(pxyxy[...,0], txyxy[...,0])
    c_y1 = torch.min(pxyxy[...,1], txyxy[...,1])
    c_x2 = torch.max(pxyxy[...,2], txyxy[...,2])
    c_y2 = torch.max(pxyxy[...,3], txyxy[...,3])
    cw = (c_x2 - c_x1).clamp(min=eps)
    ch = (c_y2 - c_y1).clamp(min=eps)
    c2 = cw**2 + ch**2 + eps

    # aspect ratio consistency
    v = (4 / (math.pi**2)) * torch.pow(torch.atan((tw / th).clamp(min=eps)) - torch.atan((pw / ph).clamp(min=eps)), 2)
    with torch.no_grad():
        alpha = v / (1 - iou + v + eps)
    ciou = iou - (rho2 / c2 + alpha * v)
    return (1 - ciou).clamp(min=0, max=2)  # ciou loss
def select_level_for_box(w_norm, h_norm, img_size=IMG_SIZE):
    size_px = img_size * torch.max(w_norm, h_norm)
    if size_px < LEVEL_RANGES[0][1]:
        return 0  # P3
    elif size_px < LEVEL_RANGES[1][1]:
        return 1  # P4
    else:
        return 2  # P5








