import torch
import cv2
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
import json
import csv
from glob import glob
from tqdm import tqdm
import numpy as np

# Imports (assuming your project structure)
from src.models.model import YOLOv12Swin  # Your model file
from src.inference.inference import infer_and_nms  # Your inference file
from src.utils.utils import xywh_to_xyxy, xywh_norm_to_xyxy_abs  # For box conversion
from src.evaluators.evaluation import evaluate  # Your evaluation function
from src.losses.loss import DetectionLoss  # Your loss function
from src.dataloaders.dataset import collate_fn  # For DataLoader

# Paths (update if needed)
model_path = r"D:\Brain-Tumor (2)\brain-tumor-pipeline\runs\best_yolov12swin.pth"
test_images_dir = r"D:\Brain-Tumor (2)\brain-tumor-pipeline\datasets\New-Augmneted-Dataset\images\test"
test_labels_dir = r"D:\Brain-Tumor (2)\brain-tumor-pipeline\datasets\New-Augmneted-Dataset\labels\test"  # Assume labels here; update if different
output_dir = r"D:\Brain-Tumor (2)\brain-tumor-pipeline\runs\tumor_visualizations3"

# Create output folder
os.makedirs(output_dir, exist_ok=True)

# Load model
num_classes = 1
model = YOLOv12Swin(num_classes=num_classes)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

# Criterion for loss
criterion = DetectionLoss(num_classes=num_classes)

# Get all test images and corresponding labels
test_images = sorted(glob(os.path.join(test_images_dir, '*.jpg')))
test_labels = [os.path.join(test_labels_dir, os.path.basename(f).replace('.jpg', '.txt')) for f in test_images]
print(f"Found {len(test_images)} test images. Visualizing and evaluating...")

# Function to load targets from label file (adapted from dataset)
def load_targets(lbl_path):
    targets = []
    if os.path.exists(lbl_path):
        with open(lbl_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls, cx, cy, w, h = map(float, parts[:5])
                targets.append([int(cls), cx, cy, w, h])
    return torch.tensor(targets, dtype=torch.float32) if targets else torch.zeros((0,5), dtype=torch.float32)

# Prepare batch for evaluation (simulate DataLoader batch)
imgs = []
targets_list = []
for img_path, lbl_path in zip(test_images, test_labels):
    img = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (512, 512))
    img_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float() / 255.0
    imgs.append(img_tensor)
    targets_list.append(load_targets(lbl_path))

imgs = torch.stack(imgs).to(device)
targets = targets_list  # List of tensors

# Compute metrics on entire test set
test_metrics = evaluate(model, [(imgs, targets)], device, criterion, num_classes=num_classes, iou_thres_list=None)  # Wrap in list to mimic loader

# Save metrics
metrics_path_json = os.path.join(output_dir, 'test_metrics.json')
metrics_path_csv = os.path.join(output_dir, 'test_metrics.csv')
with open(metrics_path_json, 'w') as f:
    json.dump(test_metrics, f, indent=2)
with open(metrics_path_csv, 'w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=test_metrics.keys())
    writer.writeheader()
    writer.writerow(test_metrics)
print(f"Test Metrics: {test_metrics}")
print(f"Saved to {metrics_path_json} and {metrics_path_csv}")

# Visualize with progress bar
for img_path, lbl_path in tqdm(zip(test_images, test_labels), desc="Visualizing Images", total=len(test_images)):
    # Load original image
    img = cv2.imread(img_path)
    orig_h, orig_w = img.shape[:2]

    # Preprocess for inference (single image)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (512, 512))
    img_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float() / 255.0
    img_tensor = img_tensor.unsqueeze(0).to(device)

    # Inference
    with torch.no_grad():
        outputs = model(img_tensor)
    preds = infer_and_nms(outputs, conf_thres=0.5, iou_thres=0.5, num_classes=num_classes)

    detected = False
    for b in range(len(preds)):
        boxes, scores, labels = preds[b]
        if len(boxes) > 0:
            detected = True
        for box, score, label in zip(boxes, scores, labels):
            x1, y1, x2, y2 = box.cpu().numpy()
            x1, y1, x2, y2 = int(x1 * orig_w), int(y1 * orig_h), int(x2 * orig_w), int(y2 * orig_h)
            color = (0, 255, 0)  # Green for Predicted Tumor
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
            label_text = f"Pred Tumor {score:.2f}"
            cv2.putText(img, label_text, (x1, y1 - 15), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)

    # Draw ground truth boxes (red)
    gt_targets = load_targets(lbl_path)
    for gt in gt_targets:
        cls_id, cx, cy, w, h = gt
        if cls_id == 0:  # Tumor
            gt_box = xywh_norm_to_xyxy_abs([cx, cy, w, h], img_size=orig_w)  # Assume square orig; adjust if not
            x1, y1, x2, y2 = map(int, gt_box.numpy())
            color = (0, 0, 255)  # Red for GT Tumor
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2, lineType=cv2.LINE_AA)  # Anti-aliased for better look
            cv2.putText(img, "GT Tumor", (x1, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    if not detected and len(gt_targets) == 0:
        cv2.putText(img, "No Tumor (Pred & GT)", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 0, 0), 3)
    elif not detected and len(gt_targets) > 0:
        cv2.putText(img, "Missed Tumor!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)  # Highlight FN
    elif detected and len(gt_targets) == 0:
        cv2.putText(img, "False Positive Tumor!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)  # Highlight FP

    # Save
    save_path = os.path.join(output_dir, os.path.basename(img_path).replace('.jpg', '_test_viz.jpg'))
    cv2.imwrite(save_path, img)

print(f"✅ Test visualizations saved to: {output_dir}")