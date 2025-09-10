import torch
import numpy as np
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from configs.Br35H_config import Br35HConfig
from src.dataloader.Br35H_dataset import create_dataloaders
from src.models.model import CustomYOLOv12

def main():
    config = Br35HConfig
    model = CustomYOLOv12(num_classes_detection=config.NUM_CLASSES_DETECTION, in_chans=3, anchors=None).to(config.DEVICE)
    anchors = torch.tensor(np.load(config.ANCHOR_PATH), dtype=torch.float32).to(config.DEVICE)
    model.anchors = anchors
    _, val_loader, _ = create_dataloaders(config)
    imgs, targets_list = next(iter(val_loader))
    imgs = imgs.to(config.DEVICE)
    with torch.no_grad():
        preds, _, _ = model(imgs)
        print(f"Input image shape: {imgs.shape}")
        print(f"Number of prediction tensors: {len(preds) if isinstance(preds, list) else 1}")
        print(f"Raw prediction shapes: {[p.shape for p in preds] if isinstance(preds, list) else preds.shape}")
        # Reshape 4D to 5D: [B, C, H, W] -> [B, A, H, W, 5+num_classes]
        num_anchors = anchors.shape[0] // len(preds) if isinstance(preds, list) else 1
        num_classes = config.NUM_CLASSES_DETECTION
        reshaped_preds = [
            p.view(p.size(0), num_anchors, 5 + num_classes, p.size(2), p.size(3)).permute(0, 1, 3, 4, 2)
            for p in preds
        ] if isinstance(preds, list) else preds.view(preds.size(0), num_anchors, 5 + num_classes, preds.size(2), preds.size(3)).permute(0, 1, 3, 4, 2)
        print(f"Reshaped prediction shapes: {[p.shape for p in reshaped_preds] if isinstance(reshaped_preds, list) else reshaped_preds.shape}")
        print(f"Sample prediction (sigmoid, first 5x5 grid): {reshaped_preds[0][0, :, :5, :5, :5].sigmoid()}")
        print(f"Target shapes: {[t.shape for t in targets_list]}")

if __name__ == '__main__':
    main()