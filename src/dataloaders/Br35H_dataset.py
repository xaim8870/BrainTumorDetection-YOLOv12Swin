# src/dataloader/Br35H_dataset.py
import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import albumentations as A
from albumentations.pytorch import ToTensorV2
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="albumentations.check_version")


class Br35HDataset(Dataset):
    def __init__(self, image_dir: str, label_dir: str, transform=None):
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.transform = transform

        self.images = sorted([f for f in os.listdir(image_dir) if f.endswith(".jpg")])
        if not self.images:
            raise ValueError(f"No images found in {image_dir}")

        self.missing_labels = []
        self.empty_labels = []
        self.valid_labels = []
        for img in self.images:
            label_path = os.path.join(self.label_dir, img.replace(".jpg", ".txt"))
            if not os.path.exists(label_path):
                self.missing_labels.append(img)
            else:
                with open(label_path, "r") as f:
                    lines = [line.strip() for line in f if line.strip()]
                    if not lines:
                        self.empty_labels.append(img)
                    else:
                        self.valid_labels.append(img)

        print(
            f"Dataset Stats: {len(self.images)} images, "
            f"{len(self.missing_labels)} missing labels, "
            f"{len(self.empty_labels)} empty labels, "
            f"{len(self.valid_labels)} valid labels"
        )
        if self.missing_labels:
            print(f"Examples of missing labels: {self.missing_labels[:5]}")
        if self.empty_labels:
            print(f"Examples of empty labels: {self.empty_labels[:5]}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.images[idx])
        label_path = os.path.join(self.label_dir, self.images[idx].replace(".jpg", ".txt"))

        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"Failed to load image: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Load YOLO bboxes (normalized cx, cy, w, h) and keep only in-bounds
        boxes = []
        if os.path.exists(label_path):
            with open(label_path, "r") as f:
                for line in f:
                    try:
                        class_id, xc, yc, w, h = map(float, line.strip().split())
                    except ValueError:
                        continue
                    if w > 0 and h > 0 and \
                       (xc - w/2) >= 0 and (xc + w/2) <= 1 and \
                       (yc - h/2) >= 0 and (yc + h/2) <= 1:
                        boxes.append([class_id, xc, yc, w, h])

        # Apply transforms safely
        if self.transform:
            try:
                class_labels = [int(b[0]) for b in boxes] if boxes else []
                augmented = self.transform(image=img, bboxes=boxes, class_labels=class_labels)
                img = augmented["image"]
                new_boxes = []
                for b in augmented["bboxes"]:
                    class_id, xc, yc, w, h = b
                    # Clamp centers so the box stays inside [0,1]
                    xc = min(max(xc, w / 2), 1 - w / 2)
                    yc = min(max(yc, h / 2), 1 - h / 2)
                    if w > 0 and h > 0 and \
                       (xc - w/2) >= 0 and (xc + w/2) <= 1 and \
                       (yc - h/2) >= 0 and (yc + h/2) <= 1:
                        new_boxes.append([class_id, xc, yc, w, h])
                boxes = new_boxes
            except Exception as e:
                print(f"Augmentation failed for {img_path}: {e}")
                img = cv2.resize(img, (224, 224))
                img = img / 255.0
                img = torch.tensor(img).permute(2, 0, 1).float()
                boxes = []

        # Ensure tensor image
        if not isinstance(img, torch.Tensor):
            img = torch.tensor(img).permute(2, 0, 1).float() / 255.0
        elif img.ndim == 3 and img.shape[0] != 3:
            img = img.permute(2, 0, 1)

        # Return list-of-lists for targets (your training code expects that)
        return img, boxes


def create_dataloaders(config):
    # One bbox_params used everywhere; disable strict internal checks and do our own
    bbox_params = A.BboxParams(
        format="yolo",
        label_fields=["class_labels"],
        min_area=0.0,
        min_visibility=0.0,
        check_each_transform=False
    )

    train_transforms = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=10, p=0.5, border_mode=cv2.BORDER_CONSTANT),
        A.RandomBrightnessContrast(p=0.3),
        A.LongestMaxSize(max_size=224),
        A.PadIfNeeded(min_height=224, min_width=224, border_mode=cv2.BORDER_CONSTANT, value=0),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ], bbox_params=bbox_params)

    val_transforms = A.Compose([
        A.LongestMaxSize(max_size=224),
        A.PadIfNeeded(min_height=224, min_width=224, border_mode=cv2.BORDER_CONSTANT, value=0),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ], bbox_params=bbox_params)

    train_dataset = Br35HDataset(
        image_dir=os.path.join(config.IMAGE_DIR, "train"),
        label_dir=os.path.join(config.LABEL_DIR, "train"),
        transform=train_transforms
    )

    # Upweight tumor images
    weights = [2.33 if img in train_dataset.valid_labels else 1.0 for img in train_dataset.images]
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

    val_dataset = Br35HDataset(
        image_dir=os.path.join(config.IMAGE_DIR, "val"),
        label_dir=os.path.join(config.LABEL_DIR, "val"),
        transform=val_transforms
    )
    test_dataset = Br35HDataset(
        image_dir=os.path.join(config.IMAGE_DIR, "test"),
        label_dir=os.path.join(config.LABEL_DIR, "test"),
        transform=val_transforms
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        sampler=sampler,
        num_workers=config.NUM_WORKERS,
        pin_memory=True,
        drop_last=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader
