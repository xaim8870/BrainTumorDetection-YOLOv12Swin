import os
import random
import shutil
import glob
import cv2
import numpy as np
import yaml
from tqdm import tqdm
from sklearn.cluster import KMeans
import albumentations as A
import matplotlib.pyplot as plt

# --- CONFIG ---
random.seed(42)
IMG_SIZE = 224
AUG_PER_IMAGE = 2
ROOT = "D:/Brain-Tumor (2)/brain-tumor-pipeline/data/datasets/Br35-dataset"
IMAGES_DIR = os.path.join(ROOT, "processed/images")
LABELS_DIR = os.path.join(ROOT, "processed/labels")
OUTPUT_ROOT = os.path.join(ROOT, "processed")
YAML_PATH = os.path.join(OUTPUT_ROOT, "dataset.yaml")
ANCHOR_PATH = os.path.join(OUTPUT_ROOT, "anchors.npy")

# --- AUGMENTATION PIPELINE ---
augment = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.5),
    A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.05, rotate_limit=10, p=0.5, border_mode=cv2.BORDER_CONSTANT),
    A.HueSaturationValue(p=0.3),
    A.CLAHE(p=0.2)
], bbox_params=A.BboxParams(format='yolo', label_fields=['category_ids'], min_visibility=0.3, min_area=0.001))

# --- CLEAR DIRECTORIES ---
def clear_output_dirs():
    for dir_path in [IMAGES_DIR, LABELS_DIR]:
        if os.path.exists(dir_path):
            shutil.rmtree(dir_path)
        os.makedirs(dir_path, exist_ok=True)
    for split in ["train", "val", "test"]:
        os.makedirs(os.path.join(IMAGES_DIR, split), exist_ok=True)
        os.makedirs(os.path.join(LABELS_DIR, split), exist_ok=True)

# --- SPLIT ---
def split_dataset(image_list, split_ratio=(0.7, 0.2, 0.1)):
    random.shuffle(image_list)
    total = len(image_list)
    train_end = int(total * split_ratio[0])
    val_end = train_end + int(total * split_ratio[1])
    return image_list[:train_end], image_list[train_end:val_end], image_list[val_end:]

# --- LOAD YOLO LABEL ---
def load_yolo_labels(label_path):
    bboxes = []
    if label_path and os.path.exists(label_path):
        with open(label_path, "r") as f:
            lines = [l.strip() for l in f if l.strip()]
            for line in lines:
                parts = line.split()
                if len(parts) == 5:
                    try:
                        cls, xc, yc, w, h = map(float, parts)
                        xc = min(max(xc, 0.0), 1.0)
                        yc = min(max(yc, 0.0), 1.0)
                        w = min(max(w, 0.0), 1.0)
                        h = min(max(h, 0.0), 1.0)
                        if w > 0 and h > 0:
                            bboxes.append([xc, yc, w, h])
                    except ValueError:
                        pass
    return bboxes

# --- SAVE IMAGE + LABEL ---
def save_img_lbl(img, bboxes, img_dst_path, lbl_dst_path):
    if os.path.exists(img_dst_path):
        return False
    cv2.imwrite(img_dst_path, img)
    # Verify image size
    saved_img = cv2.imread(img_dst_path)
    if saved_img.shape[:2] != (IMG_SIZE, IMG_SIZE):
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        cv2.imwrite(img_dst_path, img)
    with open(lbl_dst_path, "w") as f_out:
        for box in bboxes:
            f_out.write(f"0 {' '.join(map(str, box))}\n")
    return True

# --- PROCESS & AUGMENT ---
def process_and_augment(img_path, label_path, split, base_name, is_tumor=True, aug_index=None):
    image = cv2.imread(img_path)
    if image is None:
        return False
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    bboxes = load_yolo_labels(label_path) if is_tumor else []

    # Generate unique filename
    suffix = f"_aug{aug_index}" if aug_index is not None else ""
    img_dst = os.path.join(IMAGES_DIR, split, f"{base_name}{suffix}.jpg")
    lbl_dst = os.path.join(LABELS_DIR, split, f"{base_name}{suffix}.txt")

    # Save original or no-tumor image
    if aug_index is None:
        return save_img_lbl(image, bboxes, img_dst, lbl_dst)

    # Save augmented tumor image
    try:
        transformed = augment(image=image, bboxes=bboxes, category_ids=[0]*len(bboxes))
        aug_img = transformed['image']
        aug_boxes = transformed['bboxes']
        # Clip augmented boxes
        aug_boxes = [[min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0), min(max(w, 0.0), 1.0), min(max(h, 0.0), 1.0)] 
                     for x, y, w, h in aug_boxes if w > 0 and h > 0]
        return save_img_lbl(aug_img, aug_boxes, img_dst, lbl_dst)
    except Exception:
        return False

# --- PROCESS ALL IMAGES ---
def copy_and_process_data(images, label_dir, split_dict, is_tumor=True):
    saved_count = 0
    for img_name in tqdm(images, desc=f"Processing {'tumor' if is_tumor else 'no-tumor'}"):
        img_path = os.path.join(ROOT, "images" if is_tumor else "no", img_name)
        label_name = img_name.rsplit(".", 1)[0] + ".txt"
        label_path = os.path.join(label_dir, label_name) if is_tumor else None
        base_name = img_name.rsplit(".", 1)[0]
        for split in ["train", "val", "test"]:
            if img_name in split_dict[split]:
                if process_and_augment(img_path, label_path, split, base_name, is_tumor, aug_index=None):
                    saved_count += 1
                if is_tumor:
                    for i in range(1, AUG_PER_IMAGE + 1):
                        if process_and_augment(img_path, label_path, split, base_name, is_tumor, aug_index=i):
                            saved_count += 1
    return saved_count

# --- UPSAMPLE NO-TUMOR ---
def upsample_no_tumor_images(split_dict, count_target):
    new_split = {"train": [], "val": [], "test": []}
    for split in ["train", "val", "test"]:
        images = split_dict[split]
        if not images:
            continue
        target = count_target[split]
        repeated = []
        while len(repeated) < target:
            repeated += random.sample(images, min(len(images), target - len(repeated)))
        new_split[split] = [(img, f"{img.rsplit('.', 1)[0]}_{i}.jpg") for i, img in enumerate(repeated[:target])]
    return new_split

# --- COLLECT BOXES FOR ANCHORS ---
def collect_boxes():
    boxes = []
    for split in ["train", "val", "test"]:
        label_dir = os.path.join(LABELS_DIR, split)
        for fname in os.listdir(label_dir):
            with open(os.path.join(label_dir, fname), "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        try:
                            _, xc, yc, w, h = map(float, parts)
                            boxes.append([w * IMG_SIZE, h * IMG_SIZE])
                        except ValueError:
                            pass
    return np.array(boxes)

# --- KMEANS ANCHORS ---
def kmeans_anchors(boxes, k=12):  # Increased to 12 for better coverage
    if boxes.size == 0:
        raise ValueError("No bounding boxes found!")
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10).fit(boxes)
    anchors = kmeans.cluster_centers_
    anchors = anchors[np.argsort(anchors[:, 0] * anchors[:, 1])]
    return anchors

def visualize_anchors(boxes, anchors):
    plt.figure(figsize=(6,6))
    plt.scatter(boxes[:, 0], boxes[:, 1], alpha=0.3, label='GT Boxes')
    plt.scatter(anchors[:, 0], anchors[:, 1], color='red', label='Anchors')
    plt.xlabel("Width (px)")
    plt.ylabel("Height (px)")
    plt.legend()
    plt.title("Anchor Clusters")
    plt.grid()
    plt.savefig(os.path.join(OUTPUT_ROOT, "anchor_clusters.png"))
    plt.close()

# --- YAML ---
def generate_yaml(anchors):
    yaml_dict = {
        "train": os.path.join(IMAGES_DIR, "train"),
        "val": os.path.join(IMAGES_DIR, "val"),
        "test": os.path.join(IMAGES_DIR, "test"),
        "nc": 1,
        "names": ["tumor"],
        "anchors": anchors.tolist()
    }
    with open(YAML_PATH, "w") as f:
        yaml.dump(yaml_dict, f)

# --- MAIN ---
def main():
    clear_output_dirs()

    tumor_images = sorted(os.listdir(os.path.join(ROOT, "images")))
    no_tumor_images = sorted(os.listdir(os.path.join(ROOT, "no")))
    tumor_split = dict(zip(["train", "val", "test"], split_dataset(tumor_images)))
    no_split = dict(zip(["train", "val", "test"], split_dataset(no_tumor_images)))

    tumor_counts = {k: len(tumor_split[k]) * (1 + AUG_PER_IMAGE) for k in tumor_split}
    no_balanced_split = upsample_no_tumor_images(no_split, tumor_counts)

    tumor_saved = copy_and_process_data(tumor_images, os.path.join(ROOT, "labels"), tumor_split, is_tumor=True)
    no_tumor_saved = 0
    for split in ["train", "val", "test"]:
        for orig_name, new_name in tqdm(no_balanced_split[split], desc=f"Processing no-tumor ({split})"):
            img_path = os.path.join(ROOT, "no", orig_name)
            base_name = new_name.rsplit(".", 1)[0]
            if process_and_augment(img_path, None, split, base_name, is_tumor=False):
                no_tumor_saved += 1

    boxes = collect_boxes()
    anchors = kmeans_anchors(boxes)
    np.save(ANCHOR_PATH, anchors)
    visualize_anchors(boxes, anchors)
    generate_yaml(anchors)

if __name__ == "__main__":
    main()