# run_training.py (at project root)
import torch
from src.trainers.train import train_yolo

if __name__ == "__main__":
    train_yolo(
        root_dir="./datasets/New-Augmneted-Dataset",  # Relative path from project root
        num_classes=2,
        epochs=100,
        batch_size=16,
        lr=3e-4,
        weight_decay=5e-4,
        device="cuda" if torch.cuda.is_available() else "cpu"
    )