import numpy as np
anchors = np.array([
    [22.08, 19.64],  # Small scale
    [30.83, 28.21],  # Small scale
    [41.20, 31.10],  # Small scale
    [36.80, 42.04],  # Medium scale
    [49.91, 38.77],  # Medium scale
    [50.63, 50.46],  # Medium scale
    [64.36, 45.85],  # Large scale
    [52.12, 64.25],  # Large scale
    [65.24, 58.71]   # Large scale
])
np.save(r'D:\Brain-Tumor (2)\brain-tumor-pipeline\data\datasets\Br35-dataset\processed\anchors_fixed.npy', anchors)

