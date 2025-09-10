import os
import json
import csv
import time
import warnings
warnings.filterwarnings("ignore", category=UserWarning)

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from ..models.model import YOLOv12Swin  # Import model
from ..dataloaders.dataset import YoloDataset, collate_fn  # Import dataset
from ..losses.loss import DetectionLoss  # Import loss
from ..evaluators.evaluation import evaluate  # Import evaluate
from ..dataloaders.dataset import IMG_SIZE # Import IMG_SIZE
from collections import defaultdict

def train_yolo(root_dir,
               num_classes=2,
               epochs=20,
               batch_size=16,
               lr=3e-4,
               weight_decay=5e-4,
               device='cuda'):
    device = 'cuda' if (device=='cuda' and torch.cuda.is_available()) else 'cpu'

    train_set = YoloDataset(root_dir, split='train', img_size=IMG_SIZE)
    val_set   = YoloDataset(root_dir, split='val',   img_size=IMG_SIZE)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=min(8, os.cpu_count() or 2),
                              pin_memory=True, collate_fn=collate_fn, drop_last=False)
    val_loader   = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                              num_workers=min(8, os.cpu_count() or 2),
                              pin_memory=True, collate_fn=collate_fn, drop_last=False)

    model = YOLOv12Swin(num_classes=num_classes).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, steps_per_epoch=max(1,len(train_loader)), epochs=epochs
    )
    scaler = torch.amp.GradScaler('cuda', enabled=(device=='cuda'))

    criterion = DetectionLoss(num_classes=num_classes)

    history = []
    best_map = -1.0

    for epoch in range(1, epochs+1):
        model.train()
        running = 0.0
        loss_parts = defaultdict(float)

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False)
        for imgs, targets in pbar:
            imgs = imgs.to(device, non_blocking=True)
            # targets is list of [N_i,5] tensors on CPU; keep them on CPU until used in loss (moved inside)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type='cuda', enabled=(device=='cuda')):
                outputs = model(imgs)
                loss, parts = criterion(outputs, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running += float(loss)
            for k,v in parts.items():
                loss_parts[k] += v
            pbar.set_postfix({
                "loss": f"{running/(pbar.n+1e-9):.4f}",
                "l_obj": f"{loss_parts['l_obj']/(pbar.n+1e-9):.3f}",
                "l_cls": f"{loss_parts['l_cls']/(pbar.n+1e-9):.3f}",
                "l_box": f"{loss_parts['l_box']/(pbar.n+1e-9):.3f}",
                "lr": f"{scheduler.get_last_lr()[0]:.2e}"
            })
        pbar.close()

        # Validate
        metrics = evaluate(model, val_loader, device, num_classes=num_classes)
        line = (f"Epoch {epoch:03d}/{epochs} | "
                f"TrainLoss: {running/len(train_loader):.4f} | "
                f"P: {metrics['precision']:.3f} R: {metrics['recall']:.3f} F1: {metrics['f1']:.3f} | "
                f"mAP@50: {metrics['map50']:.3f} | mAP@50-95: {metrics['map50_95']:.3f}")
        print(line)

        # Save history
        record = {
            'epoch': epoch,
            'train_loss': float(running/len(train_loader)),
            **metrics
        }
        history.append(record)

        # Save best checkpoint by mAP@50-95
        if metrics['map50_95'] > best_map:
            best_map = metrics['map50_95']
            torch.save(model.state_dict(), "best_yolov12swin.pth")

    # Save final model
    torch.save(model.state_dict(), "last_yolov12swin.pth")

    # Save history CSV and JSON
    keys = ['epoch','train_loss','precision','recall','f1','map50','map50_95']
    with open('training_history.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for r in history:
            writer.writerow({k: r.get(k) for k in keys})
    with open('training_history.json', 'w') as f:
        json.dump(history, f, indent=2)

    print("✅ Training finished.")
    print("• Best weights: best_yolov12swin.pth")
    print("• Last  weights: last_yolov12swin.pth")
    print("• History files: training_history.csv, training_history.json")
    print("• Confusion summary image (TP/FP/FN): confusion_summary.png")

# ----------------------------
# Run training (Colab A100)
# ----------------------------
if __name__ == "__main__":
    train_yolo(
        root_dir=r"D:\Brain-Tumor (2)\brain-tumor-pipeline\datasets\New-Augmneted-Dataset",  # NOTE: your folder name spelling
        num_classes=2,
        epochs=100,
        batch_size=4,      # safe for A100 40GB; lower if OOM
        lr=3e-4,
        weight_decay=5e-4,
        device="cuda"
    )
