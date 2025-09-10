import torch

def custom_collate_fn(batch):
    images = []
    targets = {
        'boxes': [],
        'class_label': [],
        'filename': [],
        'masks': []  # Added masks key
    }

    for img, target in batch:
        images.append(img)
        targets['boxes'].append(target['boxes'])            # List of (N_i, 5)
        targets['class_label'].append(target['class_label'])  # Tensor scalar
        targets['filename'].append(target['filename'])      # String
        targets['masks'].append(target['masks'])           # Tensor [H, W]

    images = torch.stack(images, dim=0)                     # (B, 4, H, W)
    targets['class_label'] = torch.stack(targets['class_label'])  # (B,)
    targets['masks'] = torch.stack(targets['masks'])       # (B, H, W)

    return images, targets