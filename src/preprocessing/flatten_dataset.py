import os
import shutil

# Base dataset folder
base_path = r"D:\Brain-Tumor (2)\brain-tumor-pipeline\datasets\New-Augmneted-Dataset"

# Subfolders to process
splits = ["train", "val", "test"]
types = ["images", "labels"]

for t in types:
    for split in splits:
        split_path = os.path.join(base_path, t, split)

        # yes and no subfolders
        for sub in ["yes", "no"]:
            sub_path = os.path.join(split_path, sub)

            if os.path.exists(sub_path):
                for file in os.listdir(sub_path):
                    src = os.path.join(sub_path, file)
                    dst = os.path.join(split_path, file)
                    shutil.move(src, dst)

                # remove empty yes/no folder
                os.rmdir(sub_path)

print("✅ Dataset successfully flattened for YOLO training!")
