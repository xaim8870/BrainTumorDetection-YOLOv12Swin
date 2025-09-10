# plot_metrics.py
import numpy as np
import os
import json
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from configs.Br35H_config import Br35HConfig

metrics = np.load(os.path.join(Br35HConfig.OUTPUT_ROOT, "training_metrics.npz"))
train_loss = metrics['train_loss']
val_loss = metrics['val_loss']
precision = metrics['precision']
recall = metrics['recall']
map50 = metrics['map50']
map5095 = metrics['map5095']
tp = metrics['tp']
fp = metrics['fp']
fn = metrics['fn']
tn = metrics['tn']

charts_config = [
    {
        "type": "line",
        "data": {
            "labels": list(range(1, len(train_loss) + 1)),
            "datasets": [
                {
                    "label": "Train Loss",
                    "data": train_loss.tolist(),
                    "borderColor": "#1f77b4",
                    "fill": False
                },
                {
                    "label": "Validation Loss",
                    "data": val_loss.tolist(),
                    "borderColor": "#ff7f0e",
                    "fill": False
                }
            ]
        },
        "options": {
            "title": {
                "display": True,
                "text": "Training and Validation Loss"
            },
            "scales": {
                "x": {
                    "title": {
                        "display": True,
                        "text": "Epoch"
                    }
                },
                "y": {
                    "title": {
                        "display": True,
                        "text": "Loss"
                    }
                }
            }
        }
    },
    {
        "type": "line",
        "data": {
            "labels": list(range(1, len(precision) + 1)),
            "datasets": [
                {
                    "label": "Precision",
                    "data": precision.tolist(),
                    "borderColor": "#2ca02c",
                    "fill": False
                },
                {
                    "label": "Recall",
                    "data": recall.tolist(),
                    "borderColor": "#d62728",
                    "fill": False
                },
                {
                    "label": "mAP50",
                    "data": map50.tolist(),
                    "borderColor": "#9467bd",
                    "fill": False
                },
                {
                    "label": "mAP50-95",
                    "data": map5095.tolist(),
                    "borderColor": "#8c564b",
                    "fill": False
                }
            ]
        },
        "options": {
            "title": {
                "display": True,
                "text": "Precision, Recall, mAP50, mAP50-95"
            },
            "scales": {
                "x": {
                    "title": {
                        "display": True,
                        "text": "Epoch"
                    }
                },
                "y": {
                    "title": {
                        "display": True,
                        "text": "Metric Value"
                    }
                }
            }
        }
    },
    {
        "type": "bar",
        "data": {
            "labels": ["True Positive", "False Positive", "False Negative", "True Negative"],
            "datasets": [
                {
                    "label": "Confusion Matrix (Last Epoch)",
                    "data": [tp[-1], fp[-1], fn[-1], tn[-1]],
                    "backgroundColor": ["#2ca02c", "#d62728", "#ff7f0e", "#1f77b4"]
                }
            ]
        },
        "options": {
            "title": {
                "display": True,
                "text": "Confusion Matrix (Last Epoch)"
            },
            "scales": {
                "x": {
                    "title": {
                        "display": True,
                        "text": "Category"
                    }
                },
                "y": {
                    "title": {
                        "display": True,
                        "text": "Count"
                    }
                }
            }
        }
    }
]

with open(os.path.join(Br35HConfig.OUTPUT_ROOT, "charts_config.json"), 'w') as f:
    json.dump(charts_config, f, indent=2)

print(f"✅ Charts configuration saved to {os.path.join(Br35HConfig.OUTPUT_ROOT, 'charts_config.json')}")