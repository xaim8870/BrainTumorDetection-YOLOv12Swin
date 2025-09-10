# src/dataloader/yolo_labeler.py

import os
import cv2
import numpy as np
from tqdm import tqdm
yaml = __import__('yaml')


def mask_to_yolo_bbox(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bboxes = []
    h, w = mask.shape

    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        xc = (x + bw / 2) / w
        yc = (y + bh / 2) / h
        bw /= w
        bh /= h
        bboxes.append((0, xc, yc, bw, bh))  # Class 0 = tumor
    return bboxes


def generate_yolo_labels(config_path):
    with open(config_path, 'r') as file:
        cfg = yaml.safe_load(file)

    mask_dir = cfg['mask_output_folder']
    label_dir = cfg['label_output_folder']
    os.makedirs(label_dir, exist_ok=True)

    for mask_file in tqdm(sorted(os.listdir(mask_dir)), desc="Generating YOLO labels"):
        mask_path = os.path.join(mask_dir, mask_file)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = (mask > 127).astype(np.uint8)

        bboxes = mask_to_yolo_bbox(mask)

        label_path = os.path.join(label_dir, mask_file.replace('.png', '.txt'))
        with open(label_path, 'w') as f:
            for bbox in bboxes:
                f.write("{} {:.6f} {:.6f} {:.6f} {:.6f}\n".format(*bbox))


if __name__ == '__main__':
    generate_yolo_labels('configs/brats2020.yaml')
