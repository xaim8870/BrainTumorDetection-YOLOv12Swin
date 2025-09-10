import os
import numpy as np
import os

label_dir = r"D:\Brain-Tumor (2)\brain-tumor-pipeline\data\datasets\Br35-dataset\processed\labels\train"
invalid_files = []
for label_file in os.listdir(label_dir):
    if not label_file.endswith(".txt") or "_aug" in label_file:
        continue
    with open(os.path.join(label_dir, label_file), "r") as f:
        lines = f.readlines()
    for line in lines:
        try:
            class_id, x_center, y_center, width, height = map(float, line.strip().split())
            x_min = x_center - width / 2
            x_max = x_center + width / 2
            y_min = y_center - height / 2
            y_max = y_center + height / 2
            if x_min < 0 or x_max > 1 or y_min < 0 or y_max > 1:
                invalid_files.append((label_file, line.strip()))
        except ValueError:
            invalid_files.append((label_file, "Invalid format: " + line.strip()))
print(f"Found {len(invalid_files)} invalid labels:")
for file, line in invalid_files[:10]:  # Print first 10 for brevity
    print(f"{file}: {line}")
