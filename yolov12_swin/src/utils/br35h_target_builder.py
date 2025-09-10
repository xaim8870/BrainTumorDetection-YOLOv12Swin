# src/utils/br35h_target_builder.py
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
import numpy as np
from tqdm import tqdm
from PIL import Image
from sklearn.cluster import KMeans
from configs.Br35H_config import Br35HConfig

def read_labels_and_sizes(image_dir, label_dir):
    all_boxes = []
    for file in tqdm(os.listdir(image_dir), desc="Processing images"):
        if not file.endswith(('.jpg', '.png', '.jpeg')):
            continue
        img_path = os.path.join(image_dir, file)
        label_path = os.path.join(label_dir, file.replace(".jpg", ".txt").replace(".jpeg", ".txt").replace(".png", ".txt"))
        if not os.path.exists(label_path):
            continue
        img = Image.open(img_path)
        w, h = img.size
        with open(label_path, 'r') as f:
            for line in f.readlines():
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                _, x_center, y_center, bw, bh = map(float, parts)
                abs_w = bw * w
                abs_h = bh * h
                all_boxes.append([abs_w, abs_h])
    return all_boxes

def kmeans_anchors(boxes, k=9, seed=42):
    if len(boxes) == 0:
        print("⚠️ No boxes found for anchor generation!")
        return np.zeros((k, 2))
    kmeans = KMeans(n_clusters=k, random_state=seed, n_init=10)
    kmeans.fit(boxes)
    anchors = kmeans.cluster_centers_
    anchors = anchors[np.argsort(anchors[:, 0] * anchors[:, 1])]
    print(f"Debug: Generated anchors shape: {anchors.shape}, Anchors: {anchors}")
    return anchors

def build_anchor_file_and_save_yaml():
    print("🔍 Collecting bounding boxes for anchor generation...")
    train_boxes = read_labels_and_sizes(Br35HConfig.TRAIN_IMAGES_DIR, Br35HConfig.TRAIN_LABELS_DIR)
    val_boxes = read_labels_and_sizes(Br35HConfig.VAL_IMAGES_DIR, Br35HConfig.VAL_LABELS_DIR)
    test_boxes = read_labels_and_sizes(Br35HConfig.TEST_IMAGES_DIR, Br35HConfig.TEST_LABELS_DIR)
    all_boxes = train_boxes + val_boxes + test_boxes
    if not all_boxes:
        raise ValueError("No valid bounding boxes found in the dataset!")
    anchors = kmeans_anchors(np.array(all_boxes))
    np.save(Br35HConfig.ANCHOR_PATH, anchors)
    print(f"✅ Anchors saved to {Br35HConfig.ANCHOR_PATH}")
    print(f"Final anchors shape: {anchors.shape}")

if __name__ == "__main__":
    build_anchor_file_and_save_yaml()