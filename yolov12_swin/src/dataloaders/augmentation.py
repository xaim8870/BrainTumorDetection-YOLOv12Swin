import os
import cv2
import numpy as np
import albumentations as A

def pre_augment_dataset(image_dir, label_dir, output_image_dir, output_label_dir, num_augs=2, split="train"):
    os.makedirs(output_image_dir, exist_ok=True)
    os.makedirs(output_label_dir, exist_ok=True)

    # Use conservative augmentations for validation and test to avoid excessive clipping
    transform = A.Compose([
        A.Resize(224, 224),
        A.HorizontalFlip(p=0.5 if split == "train" else 0.0),  # No flipping for val/test
        A.RandomCrop(width=210, height=210, p=0.2 if split == "train" else 0.0),  # Minimal crop for train
        A.Affine(
            scale=(0.95, 1.05),
            translate_percent=(-0.05, 0.05),
            rotate=(-5, 5),
            p=0.5 if split == "train" else 0.0  # No affine for val/test
        ),
        A.RandomBrightnessContrast(p=0.3 if split == "train" else 0.0),
        A.HueSaturationValue(p=0.2 if split == "train" else 0.0),
        A.MotionBlur(p=0.2 if split == "train" else 0.0),
    ], bbox_params=A.BboxParams(
        format='yolo',
        label_fields=['class_labels'],
        min_area=0.00001,
        min_visibility=0.4,  # Discard heavily clipped boxes
        check_each_transform=True
    ))

    total_images = 0
    total_tumor_images = 0
    total_augmented = 0
    failed_augmentations = 0

    for img_file in os.listdir(image_dir):
        if not img_file.endswith('.jpg'):
            continue
        total_images += 1
        img_path = os.path.join(image_dir, img_file)
        label_path = os.path.join(label_dir, img_file.replace('.jpg', '.txt'))

        img = cv2.imread(img_path)
        if img is None:
            print(f"Failed to load image: {img_path}")
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        boxes = []
        class_labels = []
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f:
                    try:
                        class_id, x_center, y_center, width, height = map(float, line.strip().split())
                        # Pre-clamp to ensure valid input
                        x_center = min(max(x_center, width/2), 1 - width/2)
                        y_center = min(max(y_center, height/2), 1 - height/2)
                        if width > 0 and height > 0 and x_center - width/2 >= 0 and x_center + width/2 <= 1 and y_center - height/2 >= 0 and y_center + height/2 <= 1:
                            boxes.append([x_center, y_center, width, height])
                            class_labels.append(int(class_id))
                    except ValueError:
                        print(f"Invalid label format in {label_path}: {line.strip()}")
                        continue
        if boxes:
            total_tumor_images += 1

        # Save original image and label
        cv2.imwrite(os.path.join(output_image_dir, img_file), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        if boxes:
            with open(os.path.join(output_label_dir, img_file.replace('.jpg', '.txt')), 'w') as f:
                for box, cls in zip(boxes, class_labels):
                    f.write(f"{cls} {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}\n")
        else:
            # Create empty label file for no-tumor images
            with open(os.path.join(output_label_dir, img_file.replace('.jpg', '.txt')), 'w') as f:
                pass

        # Generate augmented versions (only for train split)
        if split == "train":
            for i in range(num_augs):
                try:
                    transformed = transform(image=img, bboxes=boxes, class_labels=class_labels)
                    aug_img = transformed['image']
                    aug_boxes = transformed['bboxes']
                    aug_labels = transformed['class_labels']

                    aug_img_file = img_file.replace('.jpg', f'_aug{i+1}.jpg')
                    aug_label_file = aug_img_file.replace('.jpg', '.txt')

                    cv2.imwrite(os.path.join(output_image_dir, aug_img_file), cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR))
                    if aug_boxes:
                        with open(os.path.join(output_label_dir, aug_label_file), 'w') as f:
                            for box, cls in zip(aug_boxes, aug_labels):
                                x_center, y_center, width, height = box
                                if x_center - width/2 >= 0 and x_center + width/2 <= 1 and y_center - height/2 >= 0 and y_center + height/2 <= 1:
                                    f.write(f"{cls} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
                                else:
                                    print(f"Invalid augmented box in {aug_label_file}: {box}")
                    else:
                        # Create empty label file for no-tumor augmented images
                        with open(os.path.join(output_label_dir, aug_label_file), 'w') as f:
                            pass
                    total_augmented += 1
                except Exception as e:
                    print(f"Augmentation failed for {img_path}, aug {i+1}: {e}")
                    failed_augmentations += 1

    print(f"{split.capitalize()} split augmentation complete: {total_images} images processed, "
          f"{total_tumor_images} tumor images, {total_augmented} augmented images created, "
          f"{failed_augmentations} augmentation failures")

if __name__ == "__main__":
    base_dir = r"D:\Brain-Tumor (2)\brain-tumor-pipeline\data\datasets\Br35-dataset"
    splits = ["train", "val", "test"]
    for split in splits:
        image_dir = os.path.join(base_dir, "processed", "images", split)
        label_dir = os.path.join(base_dir, "processed", "labels", split)
        output_image_dir = os.path.join(base_dir, "processed_v2", "images", split)
        output_label_dir = os.path.join(base_dir, "processed_v2", "labels", split)
        num_augs = 2 if split == "train" else 0  # Only augment train split
        pre_augment_dataset(image_dir, label_dir, output_image_dir, output_label_dir, num_augs=num_augs, split=split)