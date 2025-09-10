import os
import glob
from tqdm import tqdm

def validate_annotations(label_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    label_paths = glob.glob(os.path.join(label_dir, "*.txt"))
    
    for label_path in tqdm(label_paths, desc="Validating annotations"):
        valid_lines = []
        with open(label_path, 'r') as f:
            lines = f.readlines()
            for line in lines:
                try:
                    class_id, x_center, y_center, width, height = map(float, line.strip().split())
                    x_center = min(max(x_center, 0.0), 1.0)
                    y_center = min(max(y_center, 0.0), 1.0)
                    width = min(max(width, 0.0), 1.0)
                    height = min(max(height, 0.0), 1.0)
                    if width > 0 and height > 0:
                        valid_lines.append(f"{int(class_id)} {x_center} {y_center} {width} {height}\n")
                except ValueError:
                    continue
        
        output_path = os.path.join(output_dir, os.path.basename(label_path))
        with open(output_path, 'w') as f:
            f.writelines(valid_lines)

if __name__ == "__main__":
    data_root = os.path.join(os.path.dirname(__file__), "data", "datasets", "Br35-dataset", "processed", "labels")
    for split in ["train", "val", "test"]:
        label_dir = os.path.join(data_root, split)
        output_dir = os.path.join(data_root, f"{split}_validated")
        validate_annotations(label_dir, output_dir)