import os
import sys
import warnings
import torch
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import cv2
from tqdm import tqdm
from typing import Any
from torch.amp import GradScaler, autocast
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from torch.optim.lr_scheduler import CyclicLR

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.models.model import CustomYOLOv12
from src.utils.yolo_loss import YOLOv12FocalLoss as YOLOv12Loss
from src.dataloader.Br35H_dataset import create_dataloaders
from src.utils.br35hmetrics import compute_metrics, build_yolo_targets

warnings.filterwarnings("ignore", category=UserWarning, module="albumentations")


def plot_image_with_bboxes(img: np.ndarray, preds: np.ndarray, targets: torch.Tensor, config: Any, threshold: float = 0.5, title: str = '') -> None:
    img = img.transpose((1, 2, 0))
    img = np.ascontiguousarray(img)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
    img = img * std + mean
    img = np.clip(img, 0, 1)
    img = (img * 255).astype(np.uint8)

    for pred in preds:
        if pred[4] > threshold:
            x_center, y_center, w, h = pred[:4]
            x1 = int((x_center - w / 2) * img.shape[1])
            y1 = int((y_center - h / 2) * img.shape[0])
            x2 = int((x_center + w / 2) * img.shape[1])
            y2 = int((y_center + h / 2) * img.shape[0])
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

    for target in targets:
        x_center, y_center, w, h = target[1:5]
        x1 = int((x_center - w / 2) * img.shape[1])
        y1 = int((y_center - h / 2) * img.shape[0])
        x2 = int((x_center + w / 2) * img.shape[1])
        y2 = int((y_center + h / 2) * img.shape[0])
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)

    os.makedirs(config.OUTPUT_ROOT, exist_ok=True)
    plt.imshow(img)
    plt.title(title)
    plt.axis('off')
    plt.savefig(os.path.join(config.OUTPUT_ROOT, f'{title}.png'), bbox_inches='tight')
    plt.close()


def safe_average(metrics_list, key):
    values = [m[key] for m in metrics_list if key in m and m[key] > 0]
    return np.mean(values) if values else 0.0


def train_yolov12_swin(config: Any) -> None:
    device = config.DEVICE
    anchors = torch.tensor(np.load(config.ANCHOR_PATH), dtype=torch.float32).to(device)

    model = CustomYOLOv12(num_classes_detection=config.NUM_CLASSES_DETECTION, in_chans=3, anchors=anchors).to(device)
    loss_fn = YOLOv12Loss(num_classes=config.NUM_CLASSES_DETECTION)
    optimizer = optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    scaler = GradScaler('cuda')

    train_loader, val_loader, _ = create_dataloaders(config)
    scheduler = CyclicLR(optimizer, base_lr=config.LEARNING_RATE/10, max_lr=config.LEARNING_RATE, step_size_up=5*len(train_loader), mode='triangular2')

    os.makedirs(config.MODEL_DIR, exist_ok=True)
    os.makedirs(config.OUTPUT_ROOT, exist_ok=True)

    train_metrics = {'loss': [], 'precision': [], 'recall': [], 'accuracy': [], 'f1': [], 'mAP50': [], 'mAP50-95': []}
    val_metrics = {'loss': [], 'precision': [], 'recall': [], 'accuracy': [], 'f1': [], 'mAP50': [], 'mAP50-95': []}
    best_val_loss = float('inf')
    patience_counter = 0

    try:
        for epoch in range(1, config.EPOCHS + 1):
            model.train()
            train_loss = 0
            train_batch_metrics = []
            anchors_per_scale = anchors.shape[0] // 3
            C_per_anchor = 5 + config.NUM_CLASSES_DETECTION
            valid_batches = 0

            pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{config.EPOCHS}")
            for i, (imgs, targets_list) in enumerate(pbar):
                imgs = imgs.to(device)
                valid_batches += 1
                with autocast(device_type='cuda'):
                    preds, _, _ = model(imgs)
                    grid_sizes = [p.shape[2] for p in preds]
                    yolo_targets = [
                        build_yolo_targets(targets_list, anchors[j * anchors_per_scale:(j + 1) * anchors_per_scale],
                                           grid_sizes[j], config.NUM_CLASSES_DETECTION, device, scale_index=j)
                        for j in range(3)
                    ]

                    loss = 0
                    valid_scale = False
                    for j, (p, t) in enumerate(zip(preds, yolo_targets)):
                        if t.shape[0] == 0:
                            continue
                        valid_scale = True
                        B, C, H, W = p.shape
                        p = p.view(B, anchors_per_scale, C_per_anchor, H, W).permute(0, 1, 3, 4, 2).contiguous()
                        loss_part, _ = loss_fn(p, t, anchors[j * anchors_per_scale:(j + 1) * anchors_per_scale])
                        loss += loss_part

                    if not valid_scale:
                        continue

                scaler.scale(loss / config.ACCUMULATION_STEPS).backward()
                if (i + 1) % config.ACCUMULATION_STEPS == 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scheduler.step()
                    scaler.update()
                    optimizer.zero_grad()

                train_loss += loss.item()
                batch_metrics = compute_metrics(preds, yolo_targets, anchors, num_classes=config.NUM_CLASSES_DETECTION, is_training=True)
                if batch_metrics:
                    train_batch_metrics.append(batch_metrics)

                del preds, yolo_targets, loss
                pbar.set_postfix({'train_loss': train_loss / valid_batches})

            train_metrics['loss'].append(train_loss / max(valid_batches, 1))
            for key in train_metrics:
                if key != 'loss':
                    train_metrics[key].append(safe_average(train_batch_metrics, key))

            model.eval()
            val_loss = 0
            val_batch_metrics = []
            valid_val_batches = 0

            with torch.no_grad():
                for i, (imgs, targets_list) in enumerate(val_loader):
                    imgs = imgs.to(device)
                    valid_val_batches += 1
                    with autocast(device_type='cuda'):
                        preds, _, _ = model(imgs)
                        grid_sizes = [p.shape[2] for p in preds]
                        yolo_targets = [
                            build_yolo_targets(targets_list, anchors[j * anchors_per_scale:(j + 1) * anchors_per_scale],
                                               grid_sizes[j], config.NUM_CLASSES_DETECTION, device, scale_index=j)
                            for j in range(3)
                        ]

                        loss = 0
                        valid_scale = False
                        for j, (p, t) in enumerate(zip(preds, yolo_targets)):
                            if t.shape[0] == 0:
                                continue
                            valid_scale = True
                            B, C, H, W = p.shape
                            p = p.view(B, anchors_per_scale, C_per_anchor, H, W).permute(0, 1, 3, 4, 2).contiguous()
                            loss_part, _ = loss_fn(p, t, anchors[j * anchors_per_scale:(j + 1) * anchors_per_scale])
                            loss += loss_part

                        if not valid_scale:
                            continue

                    val_loss += loss.item()
                    batch_metrics = compute_metrics(preds, yolo_targets, anchors, num_classes=config.NUM_CLASSES_DETECTION, is_training=False)
                    if batch_metrics:
                        val_batch_metrics.append(batch_metrics)

                    del preds, yolo_targets, loss

            val_metrics['loss'].append(val_loss / max(valid_val_batches, 1) if valid_val_batches > 0 else float('inf'))
            for key in val_metrics:
                if key != 'loss':
                    val_metrics[key].append(safe_average(val_batch_metrics, key))

            print(f"Epoch {epoch:02d}: Train Loss = {train_metrics['loss'][-1]:.4f}, "
                  f"Val Loss = {val_metrics['loss'][-1]:.4f}, "
                  f"mAP50 = {val_metrics['mAP50'][-1]:.4f}, "
                  f"mAP50-95 = {val_metrics['mAP50-95'][-1]:.4f}, "
                  f"Precision = {val_metrics['precision'][-1]:.4f}, "
                  f"Recall = {val_metrics['recall'][-1]:.4f}, "
                  f"F1 = {val_metrics['f1'][-1]:.4f}, "
                  f"Accuracy = {val_metrics['accuracy'][-1]:.4f}")

            if valid_val_batches > 0 and val_metrics['loss'][-1] < best_val_loss:
                best_val_loss = val_metrics['loss'][-1]
                torch.save(model.state_dict(), os.path.join(config.MODEL_DIR, "yolov12swin_best.pth"))
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= config.PATIENCE:
                    print("Early stopping.")
                    break

            if epoch % 5 == 0 or epoch == config.EPOCHS:
                torch.save(model.state_dict(), os.path.join(config.MODEL_DIR, f"yolov12swin_epoch{epoch}.pth"))

        # Save metrics
        metrics_df = pd.DataFrame({
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"val_{k}": v for k, v in val_metrics.items()}
        })
        metrics_df.to_csv(os.path.join(config.OUTPUT_ROOT, "training_metrics_summary.csv"), index=False)

        # Plot graphs
        for metric in ['loss', 'precision', 'recall', 'accuracy', 'f1', 'mAP50', 'mAP50-95']:
            plt.figure()
            plt.plot(metrics_df[f'train_{metric}'], label='Train')
            plt.plot(metrics_df[f'val_{metric}'], label='Val')
            plt.title(metric.upper())
            plt.xlabel("Epoch")
            plt.ylabel(metric)
            plt.legend()
            plt.grid(True)
            plt.savefig(os.path.join(config.OUTPUT_ROOT, f"{metric}.png"))
            plt.close()

        # Confusion matrix
        y_true, y_pred = [], []
        model.eval()
        with torch.no_grad():
            for imgs, targets_list in val_loader:
                imgs = imgs.to(device)
                preds, _, _ = model(imgs)
                for b in range(len(targets_list)):
                    y_true.append(1 if len(targets_list[b]) > 0 else 0)
                    pred = preds[0][b].sigmoid().view(3, 7, 7, -1)
                    conf_scores = pred[..., 4].view(-1)
                    y_pred.append(1 if conf_scores.max().item() > 0.5 else 0)

        cm = confusion_matrix(y_true[:len(y_pred)], y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Tumor", "Tumor"])
        disp.plot(cmap='Blues')
        plt.title("Confusion Matrix")
        plt.savefig(os.path.join(config.OUTPUT_ROOT, "confusion_matrix.png"))
        plt.close()

    except KeyboardInterrupt:
        print("Training interrupted. Saving final model state...")
        torch.save(model.state_dict(), os.path.join(config.MODEL_DIR, "yolov12swin_interrupted.pth"))


if __name__ == "__main__":
    from configs.Br35H_config import Br35HConfig
    train_yolov12_swin(Br35HConfig)
