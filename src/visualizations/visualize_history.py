# visualize_history.py (run with: python visualize_history.py)

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Paths (update if needed)
csv_path = r"D:\Brain-Tumor (2)\brain-tumor-pipeline\runs\New-code-swin\training_history.csv"
output_dir = r"D:\Brain-Tumor (2)\brain-tumor-pipeline\runs\New-code-swin\visualizations"

# Create output folder if it doesn't exist
os.makedirs(output_dir, exist_ok=True)

# Load the CSV data
df = pd.read_csv(csv_path)

# Set Seaborn style for attractive plots (modern, clean look)
sns.set(style="whitegrid", palette="muted", font_scale=1.2)

# Function to create and save a plot for a single metric
def plot_metric(metric, ylabel, color):
    plt.figure(figsize=(12, 7))  # Larger size for better visibility
    sns.lineplot(x='epoch', y=metric, data=df, marker='o', color=color, linewidth=2.5)
    plt.title('Brain Tumor Detection using Custom Yolov12_SwinTransformer', fontsize=16, fontweight='bold')
    plt.xlabel('Epoch', fontsize=14)
    plt.ylabel(ylabel, fontsize=14)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.tight_layout()
    
    # Save the plot
    save_path = os.path.join(output_dir, f"{metric}_vs_epoch.png")
    plt.savefig(save_path, dpi=300)  # High resolution
    plt.close()  # Close to free memory

# Generate plots for each metric with distinct colors
plot_metric('train_loss', 'Train Loss', color='red')
plot_metric('precision', 'Precision', color='green')
plot_metric('recall', 'Recall', color='blue')
plot_metric('f1', 'F1 Score', color='purple')
plot_metric('map50', 'mAP@50', color='orange')
plot_metric('map50_95', 'mAP@50-95', color='cyan')

print(f"✅ All plots saved to: {output_dir}")