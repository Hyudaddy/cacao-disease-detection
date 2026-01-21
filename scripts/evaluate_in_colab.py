"""
FIXED Evaluation Script for Google Colab - All 6 Transfer Learning Models
Run this in the same Google Colab environment where you trained the models

FIXES:
- Properly applies custom_object_scope when loading ALL models
- Handles InceptionResNetV2 and ResNet50 loading issues
- More robust error handling

This script will:
1. Load the dataset from your Google Drive
2. Evaluate all 6 models (InceptionV3, VGG16, DenseNet169, Xception, InceptionResNetV2, ResNet50)
3. Generate model_metrics.json with comprehensive metrics
4. Save the results to your Google Drive
"""

# ============================================================================
# STEP 1: Mount Google Drive and Setup
# ============================================================================
from google.colab import drive
import os
import json
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers as keras_layers

# Define CustomScaleLayer to handle models that use it
class CustomScaleLayer(keras_layers.Layer):
    """Custom layer that may be present in some saved models."""
    def __init__(self, scale=1.0, **kwargs):
        super().__init__(**kwargs)
        self.scale = scale
    
    def call(self, inputs):
        # Handle both single tensor and list of tensors
        if isinstance(inputs, (list, tuple)):
            return inputs[0] * self.scale
        return inputs * self.scale
    
    def get_config(self):
        config = super().get_config()
        config.update({"scale": self.scale})
        return config

# Mount Google Drive
drive.mount('/content/drive')

# IMPORTANT: Update these paths to match your setup
DATASET_PATH = '/content/drive/MyDrive/Data_set'  # Your dataset location
MODELS_PATH = '/content/drive/MyDrive/cacao_models'  # Where your .h5 files are saved
OUTPUT_PATH = '/content/drive/MyDrive/cacao_results'  # Where to save the metrics

# Create output directory
os.makedirs(OUTPUT_PATH, exist_ok=True)

# ============================================================================
# STEP 2: Configuration
# ============================================================================
IMG_SIZE = 224
MAX_IMAGES_PER_CLASS = 300
BATCH_SIZE = 32

CLASS_NAMES = ["Black_Pod_Final", "Frosty_Final", "Healthy_Final", "Witches_Final"]
CLASS_LABELS = {
    "Black_Pod_Final": 0,
    "Frosty_Final": 1,
    "Healthy_Final": 2,
    "Witches_Final": 3
}

MODEL_CONFIGS = {
    "InceptionV3": {
        "path": os.path.join(MODELS_PATH, "InceptionV3.h5"),
        "display_name": "InceptionV3"
    },
    "VGG16": {
        "path": os.path.join(MODELS_PATH, "VGG16.h5"),
        "display_name": "VGG16"
    },
    "DenseNet169": {
        "path": os.path.join(MODELS_PATH, "DenseNet169.h5"),
        "display_name": "DenseNet169"
    },
    "Xception": {
        "path": os.path.join(MODELS_PATH, "Xception.h5"),
        "display_name": "Xception"
    },
    "InceptionResNetV2": {
        "path": os.path.join(MODELS_PATH, "InceptionResNetV2.h5"),
        "display_name": "InceptionResNetV2"
    },
    "ResNet50": {
        "path": os.path.join(MODELS_PATH, "ResNet50.h5"),
        "display_name": "ResNet50"
    }
}

# ============================================================================
# STEP 3: Load Dataset
# ============================================================================
def load_dataset(max_images_per_class=MAX_IMAGES_PER_CLASS):
    """Load a balanced subset of the dataset for evaluation."""
    print("="*70)
    print("LOADING DATASET")
    print("="*70)
    
    images = []
    labels = []
    
    for class_name in CLASS_NAMES:
        class_dir = os.path.join(DATASET_PATH, class_name)
        label = CLASS_LABELS[class_name]
        
        if not os.path.exists(class_dir):
            print(f"⚠️  Warning: directory not found for class '{class_name}' -> {class_dir}")
            continue
        
        image_files = [
            f for f in os.listdir(class_dir) 
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ]
        
        if max_images_per_class is not None:
            image_files = image_files[:max_images_per_class]
        
        print(f"📁 Loading {len(image_files)} images for class '{class_name}'")
        
        for filename in image_files:
            filepath = os.path.join(class_dir, filename)
            try:
                img = Image.open(filepath).convert('RGB')
                img = img.resize((IMG_SIZE, IMG_SIZE))
                img_array = np.array(img, dtype=np.float32) / 255.0
                images.append(img_array)
                labels.append(label)
            except Exception as e:
                print(f"   ✗ Error reading {filename}: {e}")
    
    if not images:
        raise RuntimeError("No images were loaded. Check your dataset path.")
    
    images_array = np.stack(images)
    labels_array = np.array(labels, dtype=np.int32)
    
    print(f"\n✅ Loaded {images_array.shape[0]} images with shape {images_array.shape[1:]}")
    print("="*70 + "\n")
    return images_array, labels_array

# ============================================================================
# STEP 4: Evaluate Single Model (FIXED VERSION)
# ============================================================================
def evaluate_single_model(model_key, model_config, images, labels):
    """Evaluate a single model and compute performance metrics."""
    display_name = model_config["display_name"]
    model_path = model_config["path"]
    
    print(f"\n🔍 Evaluating model: {display_name}")
    print(f"   Path: {model_path}")
    
    if not os.path.exists(model_path):
        print(f"   ❌ Model file not found!")
        return None
    
    try:
        # ✅ FIXED: Load the model with custom object scope
        print(f"   Loading model with custom object scope...")
        with keras.utils.custom_object_scope({'CustomScaleLayer': CustomScaleLayer}):
            model = keras.models.load_model(model_path, compile=False)
        print(f"   ✓ Loaded model successfully")
        
        # Make predictions
        print(f"   Making predictions...")
        predictions = model.predict(images, batch_size=BATCH_SIZE, verbose=0)
        predicted_labels = np.argmax(predictions, axis=1)
        
        # Calculate metrics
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
        
        # Per-class metrics
        per_class_metrics = {
            CLASS_NAMES[i]: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i in range(len(CLASS_NAMES))
        }
        
        # Confusion matrix
        cmatrix = confusion_matrix(
            labels, 
            predicted_labels, 
            labels=list(range(len(CLASS_NAMES)))
        )
        
        metrics = {
            "model_name": display_name,
            "model_key": model_key.lower(),
            "model_path": model_path,
            "accuracy": float(accuracy),
            "precision_macro": float(precision_macro),
            "recall_macro": float(recall_macro),
            "f1_macro": float(f1_macro),
            "per_class": per_class_metrics,
            "confusion_matrix": cmatrix.tolist(),
        }
        
        print(f"   ✓ Accuracy: {accuracy:.4f} | "
              f"Precision: {precision_macro:.4f} | "
              f"Recall: {recall_macro:.4f} | "
              f"F1: {f1_macro:.4f}")
        
        return metrics
        
    except Exception as e:
        print(f"   ❌ Failed to evaluate: {e}")
        import traceback
        traceback.print_exc()
        return None

# ============================================================================
# STEP 5: Main Evaluation
# ============================================================================
def main():
    print("\n" + "="*70)
    print("EVALUATING ALL 6 TRANSFER LEARNING MODELS (FIXED VERSION)")
    print("="*70 + "\n")
    
    # Load dataset
    images, labels = load_dataset()
    
    # Evaluate all models
    all_metrics = []
    successful_models = 0
    failed_models = []
    
    for model_key, model_config in MODEL_CONFIGS.items():
        metrics = evaluate_single_model(model_key, model_config, images, labels)
        if metrics is not None:
            all_metrics.append(metrics)
            successful_models += 1
        else:
            failed_models.append(model_key)
    
    if not all_metrics:
        print("\n❌ No models were successfully evaluated!")
        return
    
    # Sort by accuracy
    all_metrics.sort(key=lambda x: x["accuracy"], reverse=True)
    
    # Save to JSON
    output_file = os.path.join(OUTPUT_PATH, "model_metrics_group2.json")
    with open(output_file, 'w') as f:
        json.dump(all_metrics, f, indent=2)
    
    print("\n" + "="*70)
    print("EVALUATION SUMMARY")
    print("="*70)
    print(f"✅ Successfully evaluated: {successful_models}/{len(MODEL_CONFIGS)} models\n")
    
    for metrics in all_metrics:
        print(f"{metrics['model_name']:20s} - "
              f"Accuracy: {metrics['accuracy']*100:5.2f}% | "
              f"F1: {metrics['f1_macro']*100:5.2f}%")
    
    if failed_models:
        print(f"\n❌ Failed models: {', '.join(failed_models)}")
    
    print("="*70)
    
    print(f"\n✅ Metrics saved to: {output_file}")
    print("\n📥 NEXT STEP: Download this file and place it in your local:")
    print("   c:\\Users\\hewer\\Desktop\\Cacao_Disease_detection\\data\\model_metrics_group2.json")
    print("\nThen merge it with MobileNetV2 metrics to get all 7 models!")

# ============================================================================
# RUN THE EVALUATION
# ============================================================================
if __name__ == "__main__":
    main()