import glob
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from configs.Br35H_config import Br35HConfig

config = Br35HConfig
label_files = glob.glob(os.path.join(config.TRAIN_LABELS_DIR, "*.txt"))
image_files = glob.glob(os.path.join(config.TRAIN_IMAGES_DIR, "*.jpg"))
empty_labels = 0
valid_labels = 0
total_boxes = 0
invalid_labels = 0

for lbl in label_files:
    with open(lbl, 'r') as f:
        lines = f.read().strip()
        if not lines:
            empty_labels += 1
            continue
        valid_box = False
        for line in lines.split('\n'):
            parts = line.split()
            if len(parts) != 5:
                invalid_labels += 1
                continue
            try:
                class_id, x, y, w, h = map(float, parts)
                if 0 <= x <= 1 and 0 <= y <= 1 and 0 <= w <= 1 and 0 <= h <= 1:
                    total_boxes += 1
                    valid_box = True
                else:
                    invalid_labels += 1
            except ValueError:
                invalid_labels += 1
        if valid_box:
            valid_labels += 1

# Check for missing label files
image_names = {os.path.splitext(os.path.basename(f))[0] for f in image_files}
label_names = {os.path.splitext(os.path.basename(f))[0] for f in label_files}
missing_labels = image_names - label_names

print(f"Total images: {len(image_files)}")
print(f"Total label files: {len(label_files)}")
print(f"Images missing labels: {len(missing_labels)}")
if missing_labels:
    print(f"Sample missing labels: {list(missing_labels)[:10]}")
print(f"Empty labels (no-tumor?): {empty_labels}/{len(label_files)} ({empty_labels/len(label_files)*100:.2f}%)")
print(f"Valid labels (tumor): {valid_labels}/{len(label_files)} ({valid_labels/len(label_files)*100:.2f}%)")
print(f"Total valid bounding boxes: {total_boxes}")
print(f"Invalid annotations: {invalid_labels}")