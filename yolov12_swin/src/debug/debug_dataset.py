import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.dataloader.Br35H_dataset import Br35HDataset
from configs.Br35H_config import Br35HConfig
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Define minimal transforms
transforms = A.Compose([
    A.Resize(height=224, width=224, p=1.0),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2()
], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels'], min_area=0.00001, min_visibility=0.05))

# Initialize dataset
config = Br35HConfig
dataset = Br35HDataset(
    image_dir=os.path.join(config.IMAGE_DIR, 'train'),
    label_dir=os.path.join(config.LABEL_DIR, 'train'),
    transform=transforms
)

# Test first 100 images
total_images = min(100, len(dataset))
images_with_boxes = 0
total_boxes = 0
for i in range(total_images):
    img, boxes = dataset[i]
    print(f"Image {i} ({dataset.images[i]}): {len(boxes)} boxes")
    if boxes:
        print(f"Boxes: {boxes}")
        images_with_boxes += 1
        total_boxes += len(boxes)

print(f"Summary: {images_with_boxes}/{total_images} images have boxes, {total_boxes} total boxes")