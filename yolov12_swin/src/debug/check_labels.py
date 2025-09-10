import os

image_dir = "D:/Brain-Tumor (2)/brain-tumor-pipeline/data/datasets/Br35-dataset/processed/images/train"
label_dir = "D:/Brain-Tumor (2)/brain-tumor-pipeline/data/datasets/Br35-dataset/processed/labels/train"

images = sorted([f for f in os.listdir(image_dir) if f.endswith('.jpg')])
missing_labels = []
empty_labels = []
valid_labels = []
total_boxes = 0

for img in images:
    label_path = os.path.join(label_dir, img.replace('.jpg', '.txt'))
    if not os.path.exists(label_path):
        missing_labels.append(img)
    else:
        with open(label_path, 'r') as f:
            lines = [line.strip() for line in f if line.strip()]
            if not lines:
                empty_labels.append(img)
            else:
                valid_labels.append(img)
                total_boxes += len(lines)

print(f"Total images: {len(images)}")
print(f"Missing labels: {len(missing_labels)}")
if missing_labels:
    print(f"Examples: {missing_labels[:5]}")
print(f"Empty labels: {len(empty_labels)}")
if empty_labels:
    print(f"Examples: {empty_labels[:5]}")
print(f"Valid labels: {len(valid_labels)}")
print(f"Total boxes: {total_boxes}")