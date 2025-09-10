import os
import cv2
import torch
from torch.utils.data import Dataset
from glob import glob
import numpy as np

IMG_SIZE = 512  # Or make this a parameter

class YoloDataset(Dataset):
    def __init__(self, root_dir, split="train", img_size=IMG_SIZE):
        self.img_size = img_size
        # Recursive inside yes/no folders
        self.img_files = sorted(glob(os.path.join(root_dir, "images", split, "**", "*.jpg"), recursive=True))
        self.label_files = [f.replace("images", "labels").replace(".jpg", ".txt") for f in self.img_files]
        print(f"Loaded {len(self.img_files)} images for split='{split}'")

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        img_path = self.img_files[idx]
        lbl_path = self.label_files[idx]

        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"Image not found: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_size, self.img_size))

        # normalize to [0,1], CHW
        img_t = torch.from_numpy(img).permute(2,0,1).float() / 255.0

        targets = []
        if os.path.exists(lbl_path):
            with open(lbl_path) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) != 5 and len(parts) != 6:
                        # allow format "cls cx cy w h" or "cls cx cy w h (ignored)"
                        continue
                    cls, cx, cy, w, h = map(float, parts[:5])
                    # clamp to [0,1]
                    cx = max(0.0, min(1.0, cx)); cy = max(0.0, min(1.0, cy))
                    w  = max(1e-6, min(1.0, w));  h  = max(1e-6, min(1.0, h))
                    targets.append([int(cls), cx, cy, w, h])
        t = torch.tensor(targets, dtype=torch.float32) if targets else torch.zeros((0,5), dtype=torch.float32)
        return img_t, t
def collate_fn(batch):
    imgs, tlist = list(zip(*batch))
    imgs = torch.stack(imgs, dim=0)
    return imgs, list(tlist)
