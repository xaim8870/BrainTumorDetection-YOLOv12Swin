import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from tqdm import tqdm

# Path to JSON (update if needed)
json_path = r"D:\Brain-Tumor (2)\brain-tumor-pipeline\runs\training_history.json"  # Assume after retraining
output_dir = r"D:\Brain-Tumor (2)\brain-tumor-pipeline\runs\metric_plots"

# Create output folder
os.makedirs(output_dir, exist_ok=True)

# Load JSON into DataFrame
with open(json_path, 'r') as f:
    history = json.load(f)
df = pd.DataFrame(history)

# Set Seaborn style for attractive plots
sns.set(style="whitegrid", palette="muted", font_scale=1.2)

# Function to plot and save a metric (separate plots)
def plot_metric(metric, ylabel, color, is_train=True):
    prefix = 'train_' if is_train else 'val_'
    full_metric = prefix + metric
    if full_metric not in df.columns:
        return  # Skip if metric missing
    plt.figure(figsize=(12, 7))
    sns.lineplot(x='epoch', y=full_metric, data=df, color=color, linewidth=2.5)
    plt.title('Brain Tumor Detection using Custom Yolov12_SwinTransformer', fontsize=16, fontweight='bold')
    plt.xlabel('Epoch', fontsize=14)
    plt.ylabel(ylabel, fontsize=14)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.tight_layout()
    save_path = os.path.join(output_dir, f"{prefix}{metric}_vs_epoch.png")
    plt.savefig(save_path, dpi=300)
    plt.close()

# List of metrics to plot (for progress bar)
metrics = [
    ('loss', 'Training Loss', 'red', True),
    ('accuracy', 'Training Accuracy', 'blue', True),
    ('precision', 'Training Precision', 'green', True),
    ('recall', 'Training Recall', 'orange', True),
    ('f1', 'Training F1 Score', 'purple', True),
    ('map50', 'Training mAP@50', 'cyan', True),
    ('map50_95', 'Training mAP@50-95', 'magenta', True),
    ('loss', 'Validation Loss', 'red', False),
    ('accuracy', 'Validation Accuracy', 'blue', False),
    ('precision', 'Validation Precision', 'green', False),
    ('recall', 'Validation Recall', 'orange', False),
    ('f1', 'Validation F1 Score', 'purple', False),
    ('map50', 'Validation mAP@50', 'cyan', False),
    ('map50_95', 'Validation mAP@50-95', 'magenta', False)
]

# Plot with progress bar
for metric, ylabel, color, is_train in tqdm(metrics, desc="Generating Plots"):
    plot_metric(metric, ylabel, color, is_train)

print(f"✅ All metric plots saved to: {output_dir}")