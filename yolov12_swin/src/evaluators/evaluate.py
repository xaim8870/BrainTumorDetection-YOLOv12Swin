# evaluate.py

import os
import numpy as np
import matplotlib.pyplot as plt
from configs.Br35H_config import Br35HConfig

def plot_metrics(metrics_path):
    if not os.path.exists(metrics_path):
        raise FileNotFoundError(f"Metrics file not found: {metrics_path}")
    
    data = np.load(metrics_path)

    epochs = list(range(1, len(data["train_loss"]) + 1))

    plt.figure(figsize=(14, 10))

    # --- Loss ---
    plt.subplot(2, 2, 1)
    plt.plot(epochs, data["train_loss"], label="Train Loss")
    plt.plot(epochs, data["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss Curve")
    plt.legend()
    plt.grid(True)

    # --- Precision ---
    plt.subplot(2, 2, 2)
    plt.plot(epochs, data["precision"], label="Precision")
    plt.xlabel("Epoch")
    plt.ylabel("Precision")
    plt.title("Precision Curve")
    plt.grid(True)

    # --- Recall ---
    plt.subplot(2, 2, 3)
    plt.plot(epochs, data["recall"], label="Recall", color="orange")
    plt.xlabel("Epoch")
    plt.ylabel("Recall")
    plt.title("Recall Curve")
    plt.grid(True)

    # --- mAP50 ---
    plt.subplot(2, 2, 4)
    plt.plot(epochs, data["map50"], label="mAP@0.5", color="green")
    plt.xlabel("Epoch")
    plt.ylabel("mAP@0.5")
    plt.title("mAP@0.5 Curve")
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(os.path.join(os.path.dirname(metrics_path), "training_metrics_plot.png"))
    plt.show()
    print(f"📈 Plot saved to: training_metrics_plot.png")

if __name__ == "__main__":
    metrics_file = os.path.join(Br35HConfig.OUTPUT_ROOT, "training_metrics.npz")
    plot_metrics(metrics_file)
