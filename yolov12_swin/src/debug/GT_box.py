import matplotlib.pyplot as plt
import numpy as np
import json

# ✅ Load your saved anchors
anchors_raw = np.load(r"D:\Brain-Tumor (2)\brain-tumor-pipeline\src\debug\computed_anchors.npy")
anchors_norm = anchors_raw / 224.0

# ✅ Load GT sizes by parsing your annotation JSON again
json_path = r"D:\Brain-Tumor (2)\brain-tumor-pipeline\data\datasets\Br35H\Br35H-Mask-RCNN\TRAIN\annotations_train.json"
with open(json_path) as f:
    data = json.load(f)

w_list = []
h_list = []
for img_entry in data.values():
    for region in img_entry.get("regions", []):
        shape = region.get("shape_attributes", {})
        xs = shape.get("all_points_x", [])
        ys = shape.get("all_points_y", [])
        if xs and ys:
            x_min, x_max = min(xs), max(xs)
            y_min, y_max = min(ys), max(ys)
            w = (x_max - x_min) / 224.0
            h = (y_max - y_min) / 224.0
            w_list.append(w)
            h_list.append(h)

# ✅ Convert to array
w_arr = np.array(w_list)
h_arr = np.array(h_list)

# ✅ Plot
plt.figure(figsize=(8, 6))
plt.scatter(w_arr, h_arr, alpha=0.5, s=10, c='blue', label='GT Boxes')
plt.scatter(anchors_norm[:, 0], anchors_norm[:, 1], c='red', marker='x', s=100, label='Anchors')

plt.xlabel('Width (normalized)')
plt.ylabel('Height (normalized)')
plt.title('GT Boxes vs Anchors')
plt.legend()
plt.grid(True)
plt.show()
