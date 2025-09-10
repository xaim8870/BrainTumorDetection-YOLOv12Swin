# Example script (run once to check stats)
import json
import numpy as np
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from configs.Br35H_config import Br35HConfig

def analyze_gt_sizes_via_polygon(json_path, img_size=(224, 224)):
    with open(json_path) as f:
        data = json.load(f)

    w_list, h_list = [], []
    total_regions = 0

    for img_key, img_entry in data.items():
        regions = img_entry.get("regions", [])
        total_regions += len(regions)
        for region in regions:
            shape = region.get("shape_attributes", {})
            xs = shape.get("all_points_x", [])
            ys = shape.get("all_points_y", [])
            if xs and ys:
                x_min, x_max = min(xs), max(xs)
                y_min, y_max = min(ys), max(ys)
                w = (x_max - x_min) / img_size[0]
                h = (y_max - y_min) / img_size[1]
                w_list.append(w)
                h_list.append(h)
            # Only warn if region is empty
            else:
                print(f"[WARN] Empty points in {img_key}")

    w_arr = np.array(w_list)
    h_arr = np.array(h_list)

    print(f"✅ Processed {len(data)} images, {total_regions} regions.")
    print(f"Width: mean={w_arr.mean():.4f}, min={w_arr.min():.4f}, max={w_arr.max():.4f}")
    print(f"Height: mean={h_arr.mean():.4f}, min={h_arr.min():.4f}, max={h_arr.max():.4f}")

    return w_list, h_list

if __name__ == "__main__":
    analyze_gt_sizes_via_polygon(Br35HConfig.ANNOT_TRAIN, Br35HConfig.IMG_SIZE)
