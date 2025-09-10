import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import torch
import numpy as np
from tqdm.auto import tqdm
from torchvision.ops import box_iou, nms  # If not already imported

from src.inference.inference import infer_and_nms  # Import infer_and_nms
from src.utils.utils import xywh_to_xyxy  # If needed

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
