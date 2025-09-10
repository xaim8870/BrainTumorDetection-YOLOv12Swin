import numpy as np
import os
from sklearn.cluster import KMeans
from glob import glob

def generate_anchors(label_dir, num_anchors=9, image_size=224):
    boxes = []
    for label_file in glob(os.path.join(label_dir, "*.txt")):
        with open(label_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    w, h = float(parts[3]), float(parts[4])
                    if w > 0 and h > 0:
                        boxes.append([w * image_size, h * image_size])
    
    if not boxes:
        print("Warning: No valid boxes found. Using default anchors.")
        return np.array([[10, 13], [16, 30], [33, 23], 
                         [30, 61], [62, 45], [59, 119], 
                         [116, 90], [156, 198], [373, 326]])

    boxes = np.array(boxes)
    kmeans = KMeans(n_clusters=num_anchors, random_state=0).fit(boxes)
    anchors = kmeans.cluster_centers_
    anchors = anchors[np.argsort(anchors[:, 0] * anchors[:, 1])]
    return anchors

if __name__ == "__main__":
    label_dir = r"D:\Brain-Tumor (2)\brain-tumor-pipeline\data\datasets\Br35-dataset\processed\labels\train"
    output_path = r"D:\Brain-Tumor (2)\brain-tumor-pipeline\data\datasets\Br35-dataset\processed\anchors_fixed.npy"
    anchors = generate_anchors(label_dir, num_anchors=9)
    np.save(output_path, anchors)
    print(f"Anchors saved to {output_path}: {anchors}")