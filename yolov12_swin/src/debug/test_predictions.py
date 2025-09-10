import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
import torch
from torch.utils.data import DataLoader
import numpy as np
from src.dataloader.Br35H_dataset import create_dataloaders
from src.models.model import CustomYOLOv12
from configs.Br35H_config import Br35HConfig

def test_predictions():
    config = Br35HConfig()
    train_loader, val_loader, test_loader = create_dataloaders(config)
    
    model = CustomYOLOv12().to(config.DEVICE)  # Simplified initialization
    model.eval()
    
    anchors = np.load(config.ANCHOR_PATH)
    print(f"Anchors: {anchors.shape}")
    
    with torch.no_grad():
        for batch_idx, (imgs, targets_list) in enumerate(test_loader):
            if batch_idx >= 2:  # Limit to 2 batches
                break
            imgs = imgs.to(config.DEVICE)
            print(f"Batch {batch_idx} image shape: {imgs.shape}")
            
            preds, _, _ = model(imgs)
            print(f"Batch {batch_idx} prediction shapes: {[p.shape for p in preds]}")
            
            for i, targets in enumerate(targets_list):
                print(f"Batch {batch_idx} target {i} shape: {targets.shape}")

if __name__ == "__main__":
    test_predictions()