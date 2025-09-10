import os
import sys
import yaml
import torch
import numpy as np
from sklearn.cluster import KMeans

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from configs.Br35H_config import Br35HConfig
from src.dataloader.Br35H_dataset import Br35HDataset

def compute_anchors(n_clusters=9):
    with open(os.path.join(Br35HConfig.OUTPUT_ROOT, "dataset.yaml"), "r") as f:
        dataset_yaml = yaml.safe_load(f)

    dataset = Br35HDataset(dataset_yaml, "train", Br35HConfig.IMG_SIZE, augment=False)

    boxes = []
    for item in dataset:
        _, target = item
        for box in target["detection"]:
            w = box[2].item()
            h = box[3].item()
            boxes.append([w, h])

    boxes = np.array(boxes)
    boxes = boxes[boxes[:, 0] > 0]  # Remove degenerate boxes
    boxes = boxes * Br35HConfig.IMG_SIZE  # Scale to img size

    kmeans = KMeans(n_clusters=n_clusters, random_state=0).fit(boxes)
    anchors = kmeans.cluster_centers_

    anchors = anchors[np.argsort(anchors[:, 0] * anchors[:, 1])]  # sort by area

    print(f"✅ Computed anchors:\n{anchors}")

    # Save
    anchor_path = os.path.join(Br35HConfig.OUTPUT_ROOT, "computed_anchors.npy")
    np.save(anchor_path, anchors)
    print(f"✅ Saved anchors to: {anchor_path}")

anchors = np.load("computed_anchors.npy")
print("Computed anchors:\n", anchors)

if __name__ == "__main__":
    compute_anchors()
