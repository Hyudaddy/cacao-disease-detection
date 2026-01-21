"""Comprehensive evaluation script for all configured cacao disease models.

This script loads a sample of the dataset, evaluates each trained model, and
writes aggregate metrics to JSON along with a comparison plot. The resulting
artifacts are consumed by the Streamlit dashboard for Objective 4.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Ensure project root is on the path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from config import (  # noqa: E402
    CLASS_LABELS,
    CLASS_NAMES,
    DATASET_PATH,
    IMG_SIZE,
    MODEL_COMPARISON_PLOT,
    MODEL_FILES,
    MODEL_METRICS_JSON,
    MODEL_DISPLAY_NAMES,
)

# Tunable constants
MAX_IMAGES_PER_CLASS = 300  # Limit to avoid overwhelming memory during evaluation
BATCH_SIZE = 32


# Stub for custom layers that may be present in saved models
class CustomScaleLayer(layers.Layer):
    """No-op stub for CustomScaleLayer used during training."""
    def __init__(self, scale=1.0, **kwargs):
        super().__init__(**kwargs)
        self.scale = scale
    def call(self, inputs):
        # Handle both single tensor and list of tensors
        if isinstance(inputs, (list, tuple)):
            # If multiple inputs, return the first one unchanged
            return inputs[0]
        return inputs * self.scale
    def get_config(self):
        config = super().get_config()
        config.update({"scale": self.scale})
        return config


def load_model_safely(model_path: Path) -> keras.Model:
    """Load a Keras model with compile=False and custom object scope."""
    with keras.utils.custom_object_scope({"CustomScaleLayer": CustomScaleLayer}):
        return keras.models.load_model(model_path, compile=False)


def load_dataset(max_images_per_class: int = MAX_IMAGES_PER_CLASS) -> Tuple[np.ndarray, np.ndarray]:
    """Load a balanced subset of the dataset for evaluation."""
    dataset_path = Path(DATASET_PATH)
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset path not found: {dataset_path}. Update DATASET_PATH in config.py."
        )

    images: List[np.ndarray] = []
    labels: List[int] = []

    for class_name in CLASS_NAMES:
        class_dir = dataset_path / class_name
        label = CLASS_LABELS[class_name]

        if not class_dir.exists():
            print(f"⚠️  Warning: directory not found for class '{class_name}' -> {class_dir}")
            continue

        image_files = [
            f for f in class_dir.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]

        if max_images_per_class is not None:
            image_files = image_files[:max_images_per_class]

        print(f"📁 Loading {len(image_files)} images for class '{class_name}'")

        for image_path in image_files:
            try:
                with Image.open(image_path).convert("RGB") as img:
                    img = img.resize((IMG_SIZE, IMG_SIZE))
                    img_array = np.asarray(img, dtype=np.float32) / 255.0
                    images.append(img_array)
                    labels.append(label)
            except Exception as exc:  # pragma: no cover - defensive logging
                print(f"   ✗ Error reading {image_path}: {exc}")

    if not images:
        raise RuntimeError("No images were loaded. Ensure the dataset directory is populated.")

    images_array = np.stack(images)
    labels_array = np.asarray(labels, dtype=np.int32)

    print(f"✅ Loaded {images_array.shape[0]} images with shape {images_array.shape[1:]}" )
    return images_array, labels_array


def evaluate_single_model(model_path: Path, images: np.ndarray, labels: np.ndarray) -> Dict:
    """Evaluate a single Keras model and compute performance metrics."""
    display_name = MODEL_DISPLAY_NAMES.get(model_path.stem.lower(), model_path.stem)
    print(f"\n🔍 Evaluating model: {display_name} ({model_path})")

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model = load_model_safely(model_path)
    predictions = model.predict(images, batch_size=BATCH_SIZE, verbose=0)
    predicted_labels = np.argmax(predictions, axis=1)

    accuracy = accuracy_score(labels, predicted_labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels,
        predicted_labels,
        labels=list(range(len(CLASS_NAMES))),
        zero_division=0,
        average=None,
    )
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        labels,
        predicted_labels,
        zero_division=0,
        average="macro",
    )

    per_class_metrics = {
        CLASS_NAMES[i]: {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        }
        for i in range(len(CLASS_NAMES))
    }

    cmatrix = confusion_matrix(labels, predicted_labels, labels=list(range(len(CLASS_NAMES))))

    metrics = {
        "model_name": display_name,
        "model_path": str(model_path),
        "accuracy": float(accuracy),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "per_class": per_class_metrics,
        "confusion_matrix": cmatrix.tolist(),
    }

    print(
        f"   → Accuracy: {accuracy:.4f} | "
        f"Precision (macro): {precision_macro:.4f} | "
        f"Recall (macro): {recall_macro:.4f} | F1 (macro): {f1_macro:.4f}"
    )
    return metrics


def plot_metric_comparison(model_metrics: List[Dict]) -> None:
    """Create and save a bar chart comparing key metrics across models."""
    metric_names = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score"]

    model_labels = [metrics["model_name"] for metrics in model_metrics]
    values = {
        metric: [metrics[metric] for metrics in model_metrics]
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
    ax.set_title("Model Comparison Across Core Metrics")
    ax.legend(loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    MODEL_COMPARISON_PLOT.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(MODEL_COMPARISON_PLOT, dpi=150)
    plt.close(fig)

    print(f"📊 Comparison plot saved to: {MODEL_COMPARISON_PLOT}")


def main() -> None:
    """Run evaluation across all configured models."""
    images, labels = load_dataset()

    model_metrics: List[Dict] = []
    for model_key, model_path in MODEL_FILES.items():
        try:
            metrics = evaluate_single_model(Path(model_path), images, labels)
            metrics["model_key"] = model_key
            model_metrics.append(metrics)
        except Exception as exc:
            print(f"❌ Failed to evaluate {model_key}: {exc}")

    if not model_metrics:
        raise RuntimeError("No model metrics were generated. Check logs for details.")

    MODEL_METRICS_JSON.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_METRICS_JSON.open("w", encoding="utf-8") as json_file:
        json.dump(model_metrics, json_file, indent=2)
    print(f"📝 Metrics JSON saved to: {MODEL_METRICS_JSON}")

    plot_metric_comparison(model_metrics)


if __name__ == "__main__":
    main()
