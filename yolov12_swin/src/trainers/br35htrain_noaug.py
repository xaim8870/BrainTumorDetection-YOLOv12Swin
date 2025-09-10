import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np

from src.models.model import CustomYOLOv12
from src.dataloader.Br35H_dataset_noaug import Br35HDataset, custom_collate_fn, create_dataloaders
from src.utils.br35hmetrics_noaug import compute_metrics
from src.utils.yolo_loss_no_aug import YOLOv12Loss
from configs.Br35H_config import Br35HConfig

def plot_image_with_bboxes(img, pred_boxes, gt_boxes, config, title=""):
    img = img.transpose(1, 2, 0) * 255.0
    img = img.astype(np.uint8).copy()
    h, w = img.shape[:2]
    
    plt.figure(figsize=(6, 6))
    plt.imshow(img)
    
    for box in gt_boxes:
        if len(box) >= 4:
            x_center, y_center, width, height = box[:4]
            x1 = (x_center - width / 2) * w
            y1 = (y_center - height / 2) * h
            x2 = (x_center + width / 2) * w
            y2 = (y_center + height / 2) * h
            plt.gca().add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color='red', linewidth=2))
    
    for box in pred_boxes:
        if box[4] > 0.05:
            x_center, y_center, width, height = box[:4]
            x1 = (x_center - width / 2) * w
            y1 = (y_center - height / 2) * h
            x2 = (x_center + width / 2) * w
            y2 = (y_center + height / 2) * h
            plt.gca().add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, color='green', linewidth=2))
    
    plt.title(title)
    plt.savefig(os.path.join(config.OUTPUT_ROOT, f"{title}.png"))
    plt.close()

def train_yolov12_swin(config):
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    os.makedirs(config.OUTPUT_ROOT, exist_ok=True)

    train_loader, val_loader, test_loader = create_dataloaders(config)
    model = CustomYOLOv12(in_chans=3, num_classes_detection=config.NUM_CLASSES_DETECTION).to(config.DEVICE)
    criterion = YOLOv12Loss(num_classes=config.NUM_CLASSES_DETECTION).to(config.DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    writer = SummaryWriter(log_dir="runs_noaug")

    anchors = torch.tensor(np.load(config.ANCHOR_PATH), dtype=torch.float32).to(config.DEVICE)
    grid_sizes = [28, 14, 7]
    best_map50 = 0
    patience_counter = 0

    for epoch in range(1, config.EPOCHS + 1):
        model.train()
        running_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{config.EPOCHS}")
        cls_targets, cls_preds = [], []

        for i, (imgs, targets_list) in enumerate(pbar):
            imgs = imgs.to(config.DEVICE)
            print(f"Batch {i}: {imgs.shape}, {len(targets_list)} images, boxes per image: {[len(boxes) for boxes in targets_list]}")
            predictions, _, _ = model(imgs)

            loss, loss_dict = criterion(predictions, targets_list, anchors, grid_sizes)
            loss = loss / config.ACCUMULATION_STEPS
            loss.backward()

            if (i + 1) % config.ACCUMULATION_STEPS == 0:
                optimizer.step()
                optimizer.zero_grad()

            running_loss += loss.item() * config.ACCUMULATION_STEPS
            pbar.set_postfix(loss=loss.item() * config.ACCUMULATION_STEPS)

            if i < 5 and any(len(t) > 0 for t in targets_list):
                for b in range(min(imgs.shape[0], 4)):
                    if len(targets_list[b]) > 0:
                        pred = predictions[0][b].sigmoid().cpu().numpy()
                        pred_boxes = []
                        for a in range(3):  # 3 anchors per scale
                            for x in range(grid_sizes[0]):
                                for y in range(grid_sizes[0]):
                                    conf = pred[a, 4, x, y]
                                    if conf > 0.05:
                                        cx = (x + pred[a, 0, x, y]) / grid_sizes[0]
                                        cy = (y + pred[a, 1, x, y]) / grid_sizes[0]
                                        w = np.exp(pred[a, 2, x, y]) * anchors[a, 0] / 224.0
                                        h = np.exp(pred[a, 3, x, y]) * anchors[a, 1] / 224.0
                                        class_id = pred[5:, x, y].argmax()
                                        pred_boxes.append([cx, cy, w, h, conf, class_id])
                        plot_image_with_bboxes(imgs[b].cpu().numpy(), pred_boxes, targets_list[b], config, title=f"train_epoch{epoch}_batch{i}_img{b}")

            for b, tgt in enumerate(targets_list):
                cls_targets.extend([int(t[0]) for t in tgt] if len(tgt) > 0 else [0])
                if len(predictions[0][b]) > 0:
                    pred = predictions[0][b].sigmoid().cpu().numpy()
                    max_conf = pred[:, 4, :, :].max()
                    cls_preds.append(1 if max_conf > 0.05 else 0)
                else:
                    cls_preds.append(0)

        avg_loss = running_loss / len(train_loader)
        writer.add_scalar("Train/Loss", avg_loss, epoch)

        model.eval()
        val_loss = 0
        val_metrics = {'precision': 0, 'recall': 0, 'accuracy': 0, 'f1': 0, 'mAP50': 0, 'mAP50-95': 0}
        with torch.no_grad():
            for imgs, targets_list in val_loader:
                imgs = imgs.to(config.DEVICE)
                predictions, _, _ = model(imgs)
                loss, _ = criterion(predictions, targets_list, anchors, grid_sizes)
                val_loss += loss.item()
                metrics = compute_metrics(predictions, targets_list, anchors, grid_sizes, config.NUM_CLASSES_DETECTION)
                for k, v in metrics.items():
                    val_metrics[k] += v

        val_loss /= len(val_loader)
        for k in val_metrics:
            val_metrics[k] /= len(val_loader)
        writer.add_scalar("Val/Loss", val_loss, epoch)
        writer.add_scalar("Val/mAP50", val_metrics['mAP50'], epoch)
        writer.add_scalar("Val/Precision", val_metrics['precision'], epoch)
        writer.add_scalar("Val/Recall", val_metrics['recall'], epoch)
        writer.add_scalar("Val/F1", val_metrics['f1'], epoch)

        print(f"Epoch {epoch}/{config.EPOCHS} - Train Loss: {avg_loss:.4f}, Val Loss: {val_loss:.4f}, "
              f"mAP50: {val_metrics['mAP50']:.4f}, Precision: {val_metrics['precision']:.4f}, "
              f"Recall: {val_metrics['recall']:.4f}, F1: {val_metrics['f1']:.4f}")

        torch.save(model.state_dict(), os.path.join(config.MODEL_DIR, "last_model_noaug.pth"))
        if val_metrics['mAP50'] > best_map50:
            best_map50 = val_metrics['mAP50']
            torch.save(model.state_dict(), os.path.join(config.MODEL_DIR, "best_model_noaug.pth"))
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config.PATIENCE:
                print("Early stopping.")
                break

        if epoch == config.EPOCHS:
            cm = confusion_matrix(cls_targets, cls_preds)
            plt.figure(figsize=(6, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
            plt.title(f"Confusion Matrix (Epoch {epoch})")
            plt.xlabel("Predicted")
            plt.ylabel("True")
            cm_path = os.path.join(config.OUTPUT_ROOT, f"confusion_matrix_epoch_{epoch}_noaug.png")
            plt.savefig(cm_path)
            plt.close()
            print(f"Confusion matrix saved to {cm_path}")

    writer.close()
    print("✅ Training complete (non-augmented pipeline).")

if __name__ == "__main__":
    config = Br35HConfig()
    train_yolov12_swin(config)