import os
import torch
from torch.utils.data import Dataset
import cv2
import numpy as np

class CustomYOLODataset(Dataset):
    def __init__(self, image_dir, label_dir, img_size=(224, 224)):
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.img_size = img_size

        self.image_paths = sorted([
            f for f in os.listdir(image_dir) if f.endswith(".jpg")
        ])

        self.base_names = [os.path.splitext(f)[0] for f in self.image_paths]
        print(f"[Dataset] Loaded {len(self.base_names)} samples from: {self.image_dir}")

    def __len__(self):
        return len(self.base_names)

    def __getitem__(self, idx):
        base_name = self.base_names[idx]
        img_path = os.path.join(self.image_dir, base_name + ".jpg")

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Failed to read image: {img_path}")
        img = cv2.resize(img, self.img_size)
        img = torch.tensor(img, dtype=torch.float32).unsqueeze(0) / 255.0  # [1, H, W]
        image = img.repeat(4, 1, 1)  # [4, H, W]

        # Load detection labels
        label_path = os.path.join(self.label_dir, base_name + ".txt")
        boxes = []
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f.readlines():
                    parts = list(map(float, line.strip().split()))
                    boxes.append(parts)
        boxes = torch.tensor(boxes).float() if boxes else torch.zeros((0, 5))

        # Load segmentation mask
        mask_path = os.path.join(self.image_dir.replace("images", "masks"), base_name + ".png")
        if os.path.exists(mask_path):
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            mask = cv2.resize(mask, self.img_size, interpolation=cv2.INTER_NEAREST)
            mask = torch.tensor(mask, dtype=torch.float32) / 255.0  # [H, W], values in [0, 1]
        else:
            mask = torch.zeros(self.img_size, dtype=torch.float32)

        # Classification label (dummy)
        class_label = torch.tensor(1).long()

        return image, {
            'boxes': boxes,
            'class_label': class_label,
            'filename': base_name + ".jpg",
            'masks': mask
        }
