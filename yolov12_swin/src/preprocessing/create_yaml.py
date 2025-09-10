import yaml
from pathlib import Path

# Define dataset root
dataset_root = Path(r"D:\Brain-Tumor (2)\brain-tumor-pipeline\datasets\New-Augmneted-Dataset")

# Define structure for YOLO
data_yaml = {
    "path": str(dataset_root),  # dataset root
    "train": "images/train",    # train images
    "val": "images/val",        # val images
    "test": "images/test",      # test images
    "names": {
        0: "Tumor",
        1: "No Tumor"
    }
}

# Save tumor.yaml file
yaml_path = dataset_root / "tumor.yaml"
with open(yaml_path, "w") as f:
    yaml.dump(data_yaml, f, default_flow_style=False)

print(f"✅ tumor.yaml created at: {yaml_path.resolve()}")
