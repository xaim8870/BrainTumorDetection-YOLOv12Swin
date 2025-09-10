import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

class Br35HDataset(Dataset):
    def __init__(self, image_dir: str, label_dir: str):
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.images = sorted([f for f in os.listdir(image_dir) if f.endswith('.jpg')])
        if not self.images:
            raise ValueError(f"No images found in {image_dir}")

        self.missing_labels = []
        self.empty_labels = []
        self.valid_labels = []
        for img in self.images:
            label_path = os.path.join(self.label_dir, img.replace('.jpg', '.txt'))
            if not os.path.exists(label_path):
                self.missing_labels.append(img)
            else:
                with open(label_path, 'r') as f:
                    lines = [line.strip() for line in f if line.strip()]
                    if not lines:
                        self.empty_labels.append(img)
                    else:
                        self.valid_labels.append(img)

        print(f"Dataset Stats: {len(self.images)} images, "
              f"{len(self.missing_labels)} missing labels, "
              f"{len(self.empty_labels)} empty labels, "
              f"{len(self.valid_labels)} valid labels")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.images[idx])
        label_path = os.path.join(self.label_dir, self.images[idx].replace('.jpg', '.txt'))

        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"Failed to load image: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (224, 224))
        img = torch.tensor(img).permute(2, 0, 1).float() / 255.0

        boxes = []
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f:
                    try:
                        class_id, x_center, y_center, width, height = map(float, line.strip().split())
                        if width > 0 and height > 0:
                            boxes.append([class_id, x_center, y_center, width, height])
                    except ValueError:
                        continue

        return img, boxes
def custom_collate_fn(batch):
    imgs = [item[0] for item in batch]
    targets_list = [item[1] for item in batch]
    imgs = torch.stack(imgs, dim=0)
    return imgs, targets_list

def create_dataloaders(config):
    train_dataset = Br35HDataset(
        image_dir=os.path.join(config.IMAGE_DIR, 'train'),
        label_dir=os.path.join(config.LABEL_DIR, 'train')
    )

    weights = [0.5 if img in train_dataset.empty_labels else 1.0 for img in train_dataset.images]
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

    val_dataset = Br35HDataset(
        image_dir=os.path.join(config.IMAGE_DIR, 'val'),
        label_dir=os.path.join(config.LABEL_DIR, 'val')
    )
    test_dataset = Br35HDataset(
        image_dir=os.path.join(config.IMAGE_DIR, 'test'),
        label_dir=os.path.join(config.LABEL_DIR, 'test')
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        sampler=sampler,
        num_workers=config.NUM_WORKERS,
        pin_memory=True,
        drop_last=True,
        collate_fn=custom_collate_fn
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True,
        collate_fn=custom_collate_fn
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True,
        collate_fn=custom_collate_fn
    )

    return train_loader, val_loader, test_loader
