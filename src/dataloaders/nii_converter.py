import os
import nibabel as nib
import numpy as np
from PIL import Image
import yaml
from pathlib import Path
import cv2

def normalize_image(img, clip_range):
    img = np.clip(img, clip_range[0], clip_range[1])
    img = (img - clip_range[0]) / (clip_range[1] - clip_range[0])
    return (img * 255).astype(np.uint8)

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def convert_nii_to_png(config_path, dataset_dir, output_img_dir, output_mask_dir):
    config = load_config(config_path)
    modality = config["modalities"][0]
    mask_type = config["mask_folder"]
    clip_range = config["intensity_clip"]
    resize = tuple(config["output_size"])
    axis = config["slice_axis"]

    patients = sorted(os.listdir(os.path.join(dataset_dir, modality)))
    print(f"Found {len(patients)} patients.")

    for pid in patients:
        image_path = os.path.join(dataset_dir, modality, pid)
        mask_path = os.path.join(dataset_dir, mask_type, pid)

        img = nib.load(image_path).get_fdata()
        mask = nib.load(mask_path).get_fdata()

        for i in range(img.shape[axis]):
            img_slice = np.take(img, i, axis=axis)
            mask_slice = np.take(mask, i, axis=axis)

            img_slice = normalize_image(img_slice, clip_range)
            mask_slice = (mask_slice > 0).astype(np.uint8) * 255

            img_resized = cv2.resize(img_slice, resize)
            mask_resized = cv2.resize(mask_slice, resize, interpolation=cv2.INTER_NEAREST)

            slice_id = f"{pid.replace('.nii.gz', '')}_slice_{i}"
            Image.fromarray(img_resized).save(os.path.join(output_img_dir, f"{slice_id}.png"))
            Image.fromarray(mask_resized).save(os.path.join(output_mask_dir, f"{slice_id}.png"))

    print(f"Saved slices to {output_img_dir} and {output_mask_dir}")
