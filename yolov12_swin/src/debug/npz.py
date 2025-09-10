import numpy as np
metrics = np.load("D:\\Brain-Tumor (2)\\brain-tumor-pipeline\\output\\outputs_br35h_new\\training_metrics.npz")
for key in metrics:
    print(f"{key}: {metrics[key]}")