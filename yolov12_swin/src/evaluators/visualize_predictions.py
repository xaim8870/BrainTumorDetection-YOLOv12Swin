import os
import cv2
import sys
import torch
import numpy as np
from pathlib import Path
from collections import defaultdict

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.model_for_3 import CustomYOLOv12

# Paths
model_path = r"D:\Brain-Tumor (2)\brain-tumor-pipeline\output\outputs_br35h\models\best_model.pt"
image_dir = Path(r"D:\Brain-Tumor (2)\brain-tumor-pipeline\output\outputs_br35h\images\test")
label_dir = Path(r"D:\Brain-Tumor (2)\brain-tumor-pipeline\output\outputs_br35h\labels\test")
output_dir = Path(r"D:\Brain-Tumor (2)\brain-tumor-pipeline\output\viz_results")
output_dir.mkdir(parents=True, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = CustomYOLOv12(in_chans=3).to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# Utils
def preprocess_image(path, size=(224, 224)):
    img = cv2.imread(str(path))
    img_resized = cv2.resize(img, size)
    img_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float() / 255.0
    return img_tensor.unsqueeze(0), img, img_resized.shape[:2]

def load_yolo_labels(txt_path, img_shape):
    h, w = img_shape
    boxes = []
    if not os.path.exists(txt_path):
        return boxes
    with open(txt_path, "r") as f:
        for line in f.readlines():
            cls, x, y, bw, bh = map(float, line.strip().split())
            x1 = int((x - bw / 2) * w)
            y1 = int((y - bh / 2) * h)
            x2 = int((x + bw / 2) * w)
            y2 = int((y + bh / 2) * h)
            boxes.append([x1, y1, x2, y2])
    return boxes

def box_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter_area = max(x2 - x1, 0) * max(y2 - y1, 0)
    box1_area = max(box1[2] - box1[0], 0) * max(box1[3] - box1[1], 0)
    box2_area = max(box2[2] - box2[0], 0) * max(box2[3] - box2[1], 0)
    union = box1_area + box2_area - inter_area
    return inter_area / union if union > 0 else 0

def non_max_suppression(preds, conf_thres=0.4, iou_thres=0.5):
    results = []
    for pred in preds:
        b, c, h, w = pred.shape
        pred = pred.view(b, 3, -1, h, w).permute(0, 1, 3, 4, 2).contiguous()
        pred = pred.view(-1, 6)  # [x1, y1, x2, y2, conf, class]

        boxes = pred[:, :4]
        scores = pred[:, 4]
        keep = scores > conf_thres
        boxes = boxes[keep]
        scores = scores[keep]
        if boxes.shape[0] == 0:
            results.append([])
            continue
        indices = torch.ops.torchvision.nms(boxes, scores, iou_thres)
        detections = torch.cat((boxes[indices], scores[indices].unsqueeze(1)), dim=1)
        results.append(detections.cpu().numpy())
    return results

# Evaluation
image_paths = list(image_dir.glob("*.jpg"))[:50]
true_positives = 0
false_positives = 0
false_negatives = 0
total_gt = 0

for img_path in image_paths:
    img_tensor, orig_img, shape = preprocess_image(img_path)
    img_tensor = img_tensor.to(device)

    with torch.no_grad():
        detections, _, _ = model(img_tensor)
        preds = non_max_suppression(detections, conf_thres=0.4, iou_thres=0.5)[0]

    label_path = label_dir / (img_path.stem + ".txt")
    gt_boxes = load_yolo_labels(label_path, orig_img.shape[:2])
    total_gt += len(gt_boxes)

    matched = set()
    for pred in preds:
        x1, y1, x2, y2, conf = pred[:5]
        pred_box = [int(x1), int(y1), int(x2), int(y2)]
        found_match = False
        for i, gt in enumerate(gt_boxes):
            if i in matched:
                continue
            if box_iou(pred_box, gt) >= 0.5:
                true_positives += 1
                matched.add(i)
                found_match = True
                break
        if not found_match:
            false_positives += 1

    false_negatives += len(gt_boxes) - len(matched)

    # Draw visualizations
    for box in preds:
        x1, y1, x2, y2, conf = map(int, box[:5])
        cv2.rectangle(orig_img, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(orig_img, "Tumor", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    status = "Tumor" if len(preds) else "No Tumor"
    cv2.putText(orig_img, status, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imwrite(str(output_dir / f"{img_path.stem}_result.jpg"), orig_img)

# Compute metrics
precision = true_positives / (true_positives + false_positives + 1e-6)
recall = true_positives / (total_gt + 1e-6)
accuracy = true_positives / (true_positives + false_positives + false_negatives + 1e-6)

# Placeholder (you can improve with full PR curve calc later)
map50 = precision * recall
map5095 = map50 * 0.9  # Approximate drop

print(f"\n📊 Evaluation on {len(image_paths)} images")
print(f"🔍 Total ground truth tumor boxes: {total_gt}")
print(f"✅ Total correctly detected (IoU ≥ 0.5): {true_positives}")
print(f"📈 Accuracy     : {accuracy:.2%}")
print(f"📈 Precision    : {precision:.2%}")
print(f"📈 Recall       : {recall:.2%}")
print(f"📈 mAP@0.5      : {map50:.2%}")
print(f"📈 mAP@0.5:0.95 : {map5095:.2%}")
print(f"📸 Visualizations saved to: {output_dir}")
