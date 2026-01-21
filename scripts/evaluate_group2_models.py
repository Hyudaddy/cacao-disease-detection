"""Evaluate the six models trained in model.ipynb using the same architecture and data pipeline.

This script mirrors the training/evaluation logic from the Colab notebook so we can
recompute accurate metrics for the six models that were saved with the
Sequential architecture (base + GAP + Dense(256) + Dropout + Dense(128) + Dropout + Dense(4)).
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
from tensorflow.keras.preprocessing.image import ImageDataGenerator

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
VALIDATION_SPLIT = 0.2

# Model configurations matching the notebook
MODEL_CONFIGS = {
    "InceptionV3": {
        "builder": lambda: keras.applications.InceptionV3(
            weights="imagenet", include_top=False, input_shape=(*IMG_SIZE, 3)
        ),
        "model_path": MODEL_FILES["inceptionv3"],
    },
    "VGG16": {
        "builder": lambda: keras.applications.VGG16(
            weights="imagenet", include_top=False, input_shape=(*IMG_SIZE, 3)
        ),
        "model_path": MODEL_FILES["vgg16"],
    },
    "DenseNet169": {
        "builder": lambda: keras.applications.DenseNet169(
            weights="imagenet", include_top=False, input_shape=(*IMG_SIZE, 3)
        ),
        "model_path": MODEL_FILES["densenet169"],
    },
    "Xception": {
        "builder": lambda: keras.applications.Xception(
            weights="imagenet", include_top=False, input_shape=(*IMG_SIZE, 3)
        ),
        "model_path": MODEL_FILES["xception"],
    },
    "InceptionResNetV2": {
        "builder": lambda: keras.applications.InceptionResNetV2(
            weights="imagenet", include_top=False, input_shape=(*IMG_SIZE, 3)
        ),
        "model_path": MODEL_FILES["inceptionresnetv2"],
    },
    "ResNet50": {
        "builder": lambda: keras.applications.ResNet50(
            weights="imagenet", include_top=False, input_shape=(*IMG_SIZE, 3)
        ),
        "model_path": MODEL_FILES["resnet50"],
    },
}


def build_model(base_model, model_name: str) -> keras.Model:
    """Build the exact Sequential architecture used in the notebook."""
    base_model.trainable = False
    model = keras.Sequential(
        [
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dense(256, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(4, activation="softmax"),
        ],
        name=model_name,
    )
    return model


def load_model_weights(model: keras.Model, model_path: Path) -> None:
    """Load weights with compatibility handling for different TF/Keras versions."""
    try:
        model.load_weights(model_path)
    except Exception as e:
        print(f"   ⚠️ Standard load_weights failed: {e}")
        # Fallback: try loading the full model and extract weights
        try:
            temp_model = keras.models.load_model(model_path, compile=False)
            # Copy weights layer by layer
            for layer in model.layers:
                if hasattr(layer, 'layers'):  # For nested models like Sequential containing base model
                    continue
                if layer.name in temp_model.layers:
                    target_layer = temp_model.layers[layer.name]
                    layer.set_weights(target_layer.get_weights())
            print("   ✓ Fallback weight loading succeeded")
        except Exception as e2:
            print(f"   ✗ Fallback also failed: {e2}")
            # As a last resort, try loading the full model and use it directly
            try:
                temp_model = keras.models.load_model(model_path, compile=False)
                # Replace the model with the loaded one
                model_config = model.get_config()
                model = keras.Model.from_config(model_config)
                model.set_weights(temp_model.get_weights())
                print("   ✓ Full model replacement succeeded")
            except Exception as e3:
                print(f"   ✗ Full model replacement failed: {e3}")
                raise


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

    print(f"✅ Loaded {images_array.shape[0]} images with shape {images_array.shape[1:]}")
    return images_array, labels_array


def evaluate_single_model(
    model_name: str, model_path: Path, images: np.ndarray, labels: np.ndarray
) -> Dict:
    """Evaluate a single model using the same architecture it was trained with."""
    print(f"\n🔍 Evaluating model: {model_name} ({model_path})")

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    # Try to load the full model directly first (most compatible approach)
    try:
        model = keras.models.load_model(model_path, compile=False)
        print("   ✓ Loaded full model successfully")
    except Exception as e:
        print(f"   ⚠️ Full model load failed: {e}")
        # Fallback: build the architecture and load weights
        try:
            base_model = MODEL_CONFIGS[model_name]["builder"]()
            model = build_model(base_model, model_name)
            load_model_weights(model, model_path)
            print("   ✓ Fallback architecture + weights succeeded")
        except Exception as e2:
            print(f"   ✗ Fallback also failed: {e2}")
            raise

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
        "model_name": MODEL_DISPLAY_NAMES.get(model_name, model_name),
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
    """Run evaluation across the six models trained in the notebook."""
    images, labels = load_dataset()

    model_metrics: List[Dict] = []
    for model_name, config in MODEL_CONFIGS.items():
        try:
            metrics = evaluate_single_model(
                model_name, config["model_path"], images, labels
            )
            metrics["model_key"] = model_name
            model_metrics.append(metrics)
        except Exception as exc:
            print(f"❌ Failed to evaluate {model_name}: {exc}")

    if not model_metrics:
        raise RuntimeError("No model metrics were generated. Check logs for details.")

    MODEL_METRICS_JSON.parent.mkdir(parents=True, exist_ok=True)
    with MODEL_METRICS_JSON.open("w", encoding="utf-8") as json_file:
        json.dump(model_metrics, json_file, indent=2)
    print(f"📝 Metrics JSON saved to: {MODEL_METRICS_JSON}")

    plot_metric_comparison(model_metrics)


if __name__ == "__main__":
    main()
