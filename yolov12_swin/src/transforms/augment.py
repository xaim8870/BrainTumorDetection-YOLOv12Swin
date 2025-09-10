import torchvision.transforms.functional as F
import random

class RandomFlip:
    def __call__(self, sample):
        image, mask, boxes = sample["image"], sample["mask"], sample["boxes"]
        if random.random() > 0.5:
            image = F.hflip(image)
            mask = F.hflip(mask)
            # Optional: flip YOLO boxes too if needed
        return {"image": image, "mask": mask, "boxes": boxes}

class ToTensor:
    def __call__(self, sample):
        image, mask, boxes = sample["image"], sample["mask"], sample["boxes"]
        return {
            "image": F.to_tensor(image),
            "mask": F.to_tensor(mask),
            "boxes": boxes
        }
