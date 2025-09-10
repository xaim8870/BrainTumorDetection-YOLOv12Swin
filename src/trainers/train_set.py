"""
# -*- coding: utf-8 -*-
import os, json, math, random, csv, time, warnings
warnings.filterwarnings("ignore", category=UserWarning)

import cv2
import numpy as np
from glob import glob
from collections import defaultdict, deque

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision.ops import nms, box_iou

from tqdm.auto import tqdm

# Speed on A100
torch.backends.cudnn.benchmark = True

# ----------------------------
# Your YOLOv12-Swin Model
# ----------------------------
from yolo_v12_swin import YOLOv12Swin  # <- your architecture file

# ----------------------------
# Utilities
# ----------------------------
IMG_SIZE = 512
STRIDES = [8, 16, 32]  # P3,P4,P5
LEVEL_RANGES = [(0, 64), (64, 128), (128, 1e9)]  # by max(w,h) in pixels -> map to P3,P4,P5

def xywh_norm_to_xyxy_abs(box, img_size=IMG_SIZE):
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

# ----------------------------
# Dataset (YOLO txt)
# ----------------------------
class YoloDataset(Dataset):
    def __init__(self, root_dir, split="train", img_size=IMG_SIZE):
        self.img_size = img_size
        # Recursive inside yes/no folders
        self.img_files = sorted(glob(os.path.join(root_dir, "images", split, "**", "*.jpg"), recursive=True))
        self.label_files = [f.replace("images", "labels").replace(".jpg", ".txt") for f in self.img_files]
        print(f"Loaded {len(self.img_files)} images for split='{split}'")

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        img_path = self.img_files[idx]
        lbl_path = self.label_files[idx]

        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"Image not found: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_size, self.img_size))

        # normalize to [0,1], CHW
        img_t = torch.from_numpy(img).permute(2,0,1).float() / 255.0

        targets = []
        if os.path.exists(lbl_path):
            with open(lbl_path) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) != 5 and len(parts) != 6:
                        # allow format "cls cx cy w h" or "cls cx cy w h (ignored)"
                        continue
                    cls, cx, cy, w, h = map(float, parts[:5])
                    # clamp to [0,1]
                    cx = max(0.0, min(1.0, cx)); cy = max(0.0, min(1.0, cy))
                    w  = max(1e-6, min(1.0, w));  h  = max(1e-6, min(1.0, h))
                    targets.append([int(cls), cx, cy, w, h])
        t = torch.tensor(targets, dtype=torch.float32) if targets else torch.zeros((0,5), dtype=torch.float32)
        return img_t, t

def collate_fn(batch):
    imgs, tlist = list(zip(*batch))
    imgs = torch.stack(imgs, dim=0)
    return imgs, list(tlist)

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

# ----------------------------
# mAP / PR / F1 evaluation
# ----------------------------
def compute_ap(recall, precision):
    # voc-style integration
    # 11-pt not used; we integrate with numerical method
    mrec = np.concatenate(([0.], recall, [1.]))
    mpre = np.concatenate(([0.], precision, [0.]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i-1] = np.maximum(mpre[i-1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])
    return ap

@torch.no_grad()
def evaluate(model, loader, device, num_classes=2, iou_thres_list=None):
    model.eval()
    if iou_thres_list is None:
        iou_thres_list = [0.5 + 0.05*i for i in range(10)]  # 0.50:0.95

    # Collect all predictions and gts per-image
    all_stats = []  # list of (correct, scores, labels)
    # For confusion-like summary
    tp_per_class = np.zeros(num_classes, dtype=np.int64)
    fp_per_class = np.zeros(num_classes, dtype=np.int64)
    fn_per_class = np.zeros(num_classes, dtype=np.int64)

    for imgs, targets in tqdm(loader, desc="Validating", leave=False):
        imgs = imgs.to(device, non_blocking=True)
        with torch.amp.autocast(device_type='cuda', enabled=(device=='cuda')):
            outputs = model(imgs)
        preds = infer_and_nms(outputs, conf_thres=0.05, iou_thres=0.6, num_classes=num_classes)

        # prepare gt per image
        for b in range(len(imgs)):
            gts = targets[b]  # (N,5) [cls,cx,cy,w,h]
            gt_cls = gts[:,0].cpu().numpy().astype(int) if len(gts) else np.array([], dtype=int)
            gt_boxes = xywh_to_xyxy(gts[:,1:]).cpu() if len(gts) else torch.zeros((0,4))
            p_boxes, p_scores, p_labels = preds[b]
            if len(p_boxes)==0 and len(gt_boxes)==0:
                continue

            # match at iou=0.5 for P/R/F1
            if len(p_boxes) and len(gt_boxes):
                ious = box_iou(p_boxes.cpu(), gt_boxes).numpy()  # [Np,Ng]
                # greedy matching
                matched_gt = set()
                matched_pred = set()
                pairs = []
                for _ in range(min(ious.shape)):
                    i, j = divmod(ious.argmax(), ious.shape[1])
                    if ious[i,j] < 0.5:
                        break
                    if (i not in matched_pred) and (j not in matched_gt) and (p_labels[i].item()==gt_cls[j]):
                        matched_pred.add(i); matched_gt.add(j)
                        pairs.append((i,j))
                    ious[i,:] = -1; ious[:,j] = -1

                # counts for confusion-ish
                for c in range(num_classes):
                    tp = sum(1 for (i,j) in pairs if gt_cls[j]==c)
                    fp = int(((p_labels.cpu().numpy()==c).sum())) - tp
                    fn = int(((gt_cls==c).sum())) - tp
                    tp_per_class[c] += tp
                    fp_per_class[c] += max(0, fp)
                    fn_per_class[c] += max(0, fn)
            else:
                # either only preds or only gts
                for c in range(num_classes):
                    if len(gt_boxes)==0:
                        fp_per_class[c] += int((p_labels.cpu().numpy()==c).sum())
                    if len(p_boxes)==0:
                        fn_per_class[c] += int((gt_cls==c).sum())

            # prepare stats for AP over IoU thresholds
            Np = len(p_boxes)
            if Np:
                # For each IoU threshold compute correctness of each prediction
                correct = np.zeros((Np, len(iou_thres_list)), dtype=bool)
                if len(gt_boxes):
                    ious_all = box_iou(p_boxes.cpu(), gt_boxes).numpy()
                    gt_used = np.zeros((len(gt_boxes), len(iou_thres_list)), dtype=bool)
                    for pi in range(Np):
                        ious_pi = ious_all[pi]
                        gi = ious_pi.argmax()
                        for t_idx, thr in enumerate(iou_thres_list):
                            if ious_pi[gi] >= thr and (not gt_used[gi, t_idx]) and (p_labels[pi].item()==gt_cls[gi]):
                                correct[pi, t_idx] = True
                                gt_used[gi, t_idx] = True
                all_stats.append((correct, p_scores.cpu().numpy(), p_labels.cpu().numpy().astype(int)))

    # Compute AP per class, then aggregate
    aps_50_95 = []
    ap50_list = []
    precision_list = []
    recall_list = []

    for c in range(num_classes):
        # gather class predictions
        cls_scores = np.concatenate([s[1][s[2]==c] for s in all_stats if (s[2]==c).any()], axis=0) if any((s[2]==c).any() for s in all_stats) else np.array([])
        cls_correct = np.concatenate([s[0][s[2]==c] for s in all_stats if (s[2]==c).any()], axis=0) if any((s[2]==c).any() for s in all_stats) else np.zeros((0,len(iou_thres_list)), dtype=bool)

        n_gt = int(fn_per_class[c] + tp_per_class[c])  # TP + FN
        if cls_scores.size == 0:
            # no predictions for this class
            precision_list.append(0.0)
            recall_list.append(0.0)
            ap50_list.append(0.0)
            aps_50_95.append(0.0)
            continue

        # sort by confidence
        order = np.argsort(-cls_scores)
        cls_scores = cls_scores[order]
        cls_correct = cls_correct[order]

        # cumulative tp/fp for IoU=0.5 to compute PR
        tp = cls_correct[:,0].astype(np.float32)
        fp = 1 - tp
        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        precision = tp_cum / (tp_cum + fp_cum + 1e-9)
        recall = tp_cum / (n_gt + 1e-9)

        precision_list.append(float(precision[-1]) if precision.size else 0.0)
        recall_list.append(float(recall[-1]) if recall.size else 0.0)
        ap50 = compute_ap(recall, precision) if recall.size and precision.size else 0.0
        ap50_list.append(float(ap50))

        # AP across 0.50:0.95
        ap_ = []
        for ti in range(len(iou_thres_list)):
            tp = cls_correct[:,ti].astype(np.float32)
            fp = 1 - tp
            tp_cum = np.cumsum(tp)
            fp_cum = np.cumsum(fp)
            precision = tp_cum / (tp_cum + fp_cum + 1e-9)
            recall = tp_cum / (n_gt + 1e-9)
            ap_.append(compute_ap(recall, precision) if recall.size and precision.size else 0.0)
        aps_50_95.append(float(np.mean(ap_)) if len(ap_) else 0.0)

    # aggregate
    P = float(np.mean(precision_list)) if precision_list else 0.0
    R = float(np.mean(recall_list)) if recall_list else 0.0
    F1 = (2*P*R/(P+R+1e-9)) if (P+R)>0 else 0.0
    mAP50 = float(np.mean(ap50_list)) if ap50_list else 0.0
    mAP50_95 = float(np.mean(aps_50_95)) if aps_50_95 else 0.0

    # save a tiny confusion image
    try:
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(4,3))
        ax = fig.add_subplot(111)
        data = np.array([tp_per_class, fp_per_class, fn_per_class]).T
        im = ax.imshow(data, aspect='auto')
        ax.set_xticks([0,1,2]); ax.set_xticklabels(['TP','FP','FN'])
        ax.set_yticks(range(num_classes)); ax.set_yticklabels([f'Class {i}' for i in range(num_classes)])
        for i in range(num_classes):
            for j in range(3):
                ax.text(j, i, int(data[i,j]), ha='center', va='center', color='w')
        ax.set_title('Detection Summary')
        fig.colorbar(im, ax=ax)
        plt.tight_layout()
        plt.savefig('confusion_summary.png', dpi=150)
        plt.close(fig)
    except Exception:
        pass

    return {
        'precision': P, 'recall': R, 'f1': F1,
        'map50': mAP50, 'map50_95': mAP50_95,
        'tp_per_class': tp_per_class.tolist(),
        'fp_per_class': fp_per_class.tolist(),
        'fn_per_class': fn_per_class.tolist()
    }

# ----------------------------
# Training
# ----------------------------
def train_yolo(root_dir,
               num_classes=2,
               epochs=20,
               batch_size=16,
               lr=3e-4,
               weight_decay=5e-4,
               device='cuda'):

    device = 'cuda' if (device=='cuda' and torch.cuda.is_available()) else 'cpu'

    train_set = YoloDataset(root_dir, split='train', img_size=IMG_SIZE)
    val_set   = YoloDataset(root_dir, split='val',   img_size=IMG_SIZE)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=min(8, os.cpu_count() or 2),
                              pin_memory=True, collate_fn=collate_fn, drop_last=False)
    val_loader   = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                              num_workers=min(8, os.cpu_count() or 2),
                              pin_memory=True, collate_fn=collate_fn, drop_last=False)

    model = YOLOv12Swin(num_classes=num_classes).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, steps_per_epoch=max(1,len(train_loader)), epochs=epochs
    )
    scaler = torch.amp.GradScaler('cuda', enabled=(device=='cuda'))

    criterion = DetectionLoss(num_classes=num_classes)

    history = []
    best_map = -1.0

    for epoch in range(1, epochs+1):
        model.train()
        running = 0.0
        loss_parts = defaultdict(float)

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False)
        for imgs, targets in pbar:
            imgs = imgs.to(device, non_blocking=True)
            # targets is list of [N_i,5] tensors on CPU; keep them on CPU until used in loss (moved inside)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type='cuda', enabled=(device=='cuda')):
                outputs = model(imgs)
                loss, parts = criterion(outputs, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running += float(loss)
            for k,v in parts.items():
                loss_parts[k] += v
            pbar.set_postfix({
                "loss": f"{running/(pbar.n+1e-9):.4f}",
                "l_obj": f"{loss_parts['l_obj']/(pbar.n+1e-9):.3f}",
                "l_cls": f"{loss_parts['l_cls']/(pbar.n+1e-9):.3f}",
                "l_box": f"{loss_parts['l_box']/(pbar.n+1e-9):.3f}",
                "lr": f"{scheduler.get_last_lr()[0]:.2e}"
            })
        pbar.close()

        # Validate
        metrics = evaluate(model, val_loader, device, num_classes=num_classes)
        line = (f"Epoch {epoch:03d}/{epochs} | "
                f"TrainLoss: {running/len(train_loader):.4f} | "
                f"P: {metrics['precision']:.3f} R: {metrics['recall']:.3f} F1: {metrics['f1']:.3f} | "
                f"mAP@50: {metrics['map50']:.3f} | mAP@50-95: {metrics['map50_95']:.3f}")
        print(line)

        # Save history
        record = {
            'epoch': epoch,
            'train_loss': float(running/len(train_loader)),
            **metrics
        }
        history.append(record)

        # Save best checkpoint by mAP@50-95
        if metrics['map50_95'] > best_map:
            best_map = metrics['map50_95']
            torch.save(model.state_dict(), "best_yolov12swin.pth")

    # Save final model
    torch.save(model.state_dict(), "last_yolov12swin.pth")

    # Save history CSV and JSON
    keys = ['epoch','train_loss','precision','recall','f1','map50','map50_95']
    with open('training_history.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for r in history:
            writer.writerow({k: r.get(k) for k in keys})
    with open('training_history.json', 'w') as f:
        json.dump(history, f, indent=2)

    print("✅ Training finished.")
    print("• Best weights: best_yolov12swin.pth")
    print("• Last  weights: last_yolov12swin.pth")
    print("• History files: training_history.csv, training_history.json")
    print("• Confusion summary image (TP/FP/FN): confusion_summary.png")

# ----------------------------
# Run training (Colab A100)
# ----------------------------
if __name__ == "__main__":
    train_yolo(
        root_dir="/content/New-Augmneted-Dataset",  # NOTE: your folder name spelling
        num_classes=2,
        epochs=100,
        batch_size=16,      # safe for A100 40GB; lower if OOM
        lr=3e-4,
        weight_decay=5e-4,
        device="cuda"
    )
"""