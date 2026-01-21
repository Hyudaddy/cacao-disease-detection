"""
Merge Model Metrics - Combine MobileNetV2 with Group 2 Models

This script merges:
1. MobileNetV2 metrics (already evaluated locally)
2. Group 2 models metrics (evaluated in Google Colab)

Into a single model_metrics.json file for the Streamlit dashboard.
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# Paths
DATA_DIR = Path(__file__).parent.parent / "data"
MOBILENET_METRICS = DATA_DIR / "model_metrics.json"  # Current file with MobileNetV2
GROUP2_METRICS = DATA_DIR / "model_metrics_group2.json"  # From Colab
OUTPUT_METRICS = DATA_DIR / "model_metrics_all.json"  # Combined output
MODELS_DIR = Path(__file__).parent.parent / "models"

def merge_metrics():
    """Merge MobileNetV2 and Group 2 model metrics."""
    print("="*70)
    print("MERGING MODEL METRICS")
    print("="*70)
    
    # Load MobileNetV2 metrics
    if MOBILENET_METRICS.exists():
        with open(MOBILENET_METRICS, 'r') as f:
            mobilenet_data = json.load(f)
        print(f"✓ Loaded MobileNetV2 metrics: {len(mobilenet_data)} model(s)")
    else:
        print("⚠️  MobileNetV2 metrics not found!")
        mobilenet_data = []
    
    # Load Group 2 metrics
    if GROUP2_METRICS.exists():
        with open(GROUP2_METRICS, 'r') as f:
            group2_data = json.load(f)
        print(f"✓ Loaded Group 2 metrics: {len(group2_data)} model(s)")
    else:
        print("❌ Group 2 metrics not found!")
        print(f"   Expected at: {GROUP2_METRICS}")
        print("\n   Please download model_metrics_group2.json from Google Colab")
        print("   and place it in the data/ folder.")
        return
    
    # Merge logic to avoid duplicates
    merged_dict = {}
    
    # Process Group 2 results first
    for m in group2_data:
        merged_dict[m['model_key']] = m
    
    # Process MobileNetV2 specifically from its new results file if it exists
    mobilenet_results_path = DATA_DIR / "mobilenetv2_training_results.json"
    if mobilenet_results_path.exists():
        print(f"🔄 Loading fresh MobileNetV2 metrics from {mobilenet_results_path.name}...")
        try:
            with open(mobilenet_results_path, 'r') as f:
                res = json.load(f)
            
            # Format to match our metrics structure
            m2_metrics = {
                "model_name": "MobileNetV2",
                "model_key": "mobilenetv2",
                "model_path": str(MODELS_DIR / "MobileNetV2.h5"),
                "accuracy": res.get("val_accuracy", res.get("accuracy", 0)),
                "precision_macro": res.get("classification_report", {}).get("macro avg", {}).get("precision", 0),
                "recall_macro": res.get("classification_report", {}).get("macro avg", {}).get("recall", 0),
                "f1_macro": res.get("classification_report", {}).get("macro avg", {}).get("f1-score", 0),
                "per_class": {},
                "confusion_matrix": res.get("confusion_matrix", [])
            }
            
            # Add per-class
            report = res.get("classification_report", {})
            for cls_name in ["Black_Pod_Final", "Frosty_Final", "Healthy_Final", "Witches_Final"]:
                if cls_name in report:
                    m2_metrics["per_class"][cls_name] = {
                        "precision": report[cls_name].get("precision", 0),
                        "recall": report[cls_name].get("recall", 0),
                        "f1": report[cls_name].get("f1-score", 0),
                        "support": int(report[cls_name].get("support", 0))
                    }
            
            merged_dict["mobilenetv2"] = m2_metrics
        except Exception as e:
            print(f"⚠️ Error loading MobileNetV2 results: {e}")

    # Process other local data if not already merged
    for m in mobilenet_data:
        key = m['model_key']
        if key not in merged_dict:
            merged_dict[key] = m

    all_metrics = list(merged_dict.values())
    
    # Sort by accuracy (highest first)
    all_metrics.sort(key=lambda x: x.get("accuracy", 0), reverse=True)
    
    # Save combined metrics
    with open(OUTPUT_METRICS, 'w') as f:
        json.dump(all_metrics, f, indent=2)
    
    print(f"\n✅ Combined metrics saved to: {OUTPUT_METRICS}")
    print(f"   Total models: {len(all_metrics)}")
    
    # Also update the main model_metrics.json
    with open(MOBILENET_METRICS, 'w') as f:
        json.dump(all_metrics, f, indent=2)
    
    print(f"✅ Updated main metrics file: {MOBILENET_METRICS}")
    
    print("\n" + "="*70)
    print("FINAL MODEL RANKING")
    print("="*70)
    for idx, metrics in enumerate(all_metrics, 1):
        print(f"{idx}. {metrics['model_name']:20s} - "
              f"Accuracy: {metrics['accuracy']*100:5.2f}% | "
              f"F1: {metrics['f1_macro']*100:5.2f}%")
    # Generate comparison plot
    plot_metric_comparison(all_metrics)
    
    print("\n🎉 All done! You can now run the Streamlit app with all 7 models:")
    print("   streamlit run scripts/app.py")

def plot_metric_comparison(model_metrics):
    """Create and save a bar chart comparing metrics across all 7 models."""
    metric_names = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score"]

    model_labels = [m.get("model_name", m.get("model_key", "Unknown")) for m in model_metrics]
    values = {
        metric: [m.get(metric, 0) for m in model_metrics]
        for metric in metric_names
    }

    x = np.arange(len(model_labels))
    width = 0.18

    plt.style.use("seaborn-v0_8")
    fig, ax = plt.subplots(figsize=(12, 6))

    for idx, (metric, label) in enumerate(zip(metric_names, metric_labels)):
        ax.bar(x + idx * width, values[metric], width=width, label=label)

    ax.set_xticks(x + width * (len(metric_names) - 1) / 2)
    ax.set_xticklabels(model_labels, rotation=20, ha="right")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_title("7-Model Comparison Across Core Metrics")
    ax.legend(loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    plot_path = DATA_DIR / "model_comparison_metrics.png"
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"📊 Comparison plot saved to: {plot_path}")

if __name__ == "__main__":
    merge_metrics()
