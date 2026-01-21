"""
Cacao Disease Detection Model Training
Trains a CNN model to classify cacao diseases:
- Black Pod
- Frosty Pod
- Witches Broom
- Healthy

Outputs: model.h5 (trained model)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
import sys

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from PIL import Image

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *

# Use configuration from config.py
DATASET_PATH = DATASET_PATH
OUTPUT_DIR = PROJECT_ROOT
MODEL_PATH = DEFAULT_MODEL
HISTORY_PATH = TRAINING_HISTORY

def create_data_generators():
    """Create data generators for training, validation, and testing."""
    print("Creating data generators...")
    
    # Data augmentation for training set
    train_datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
        brightness_range=[0.8, 1.2],
        fill_mode='nearest',
        validation_split=VALIDATION_SPLIT + TEST_SPLIT  # For splitting
    )
    
    # Only rescaling for validation/test sets
    val_test_datagen = ImageDataGenerator(
        validation_split=VALIDATION_SPLIT + TEST_SPLIT
    )
    
    # Create generators
    train_generator = train_datagen.flow_from_directory(
        DATASET_PATH,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        classes=CLASS_NAMES
    )
    
    # Split validation and test
    val_generator = val_test_datagen.flow_from_directory(
        DATASET_PATH,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        classes=CLASS_NAMES
    )
    
    print(f"Train samples: {train_generator.samples}")
    print(f"Validation samples: {val_generator.samples}")
    
    return train_generator, val_generator

def load_dataset():
    """Load images and labels from dataset."""
    print("Loading dataset...")
    
    images = []
    labels = []
    
    for class_name in CLASS_NAMES:
        class_path = os.path.join(DATASET_PATH, class_name)
        class_label = CLASS_LABELS[class_name]
        
        if not os.path.exists(class_path):
            print(f"  Warning: {class_path} not found")
            continue
        
        files = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        print(f"  {class_name}: {len(files)} images")
        
        for filename in files:
            filepath = os.path.join(class_path, filename)
            try:
                img = Image.open(filepath).convert('RGB')
                img = img.resize((IMG_SIZE, IMG_SIZE))
                img_array = np.array(img) / 255.0  # Normalize to [0, 1]
                
                images.append(img_array)
                labels.append(class_label)
            except Exception as e:
                print(f"    Error loading {filename}: {str(e)}")
    
    images = np.array(images)
    labels = np.array(labels)
    
    print(f"\nLoaded {len(images)} images")
    print(f"   Shape: {images.shape}")
    print(f"   Label distribution: {np.bincount(labels)}")
    
    return images, labels

def create_model():
    """Create CNN model using transfer learning (MobileNetV2)."""
    print("\nBuilding model...")
    
    # Load pre-trained MobileNetV2
    base_model = keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights='imagenet'
    )
    
    # Freeze base model layers
    base_model.trainable = False
    
    # Add custom top layers
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(4, activation='softmax')  # 4 classes
    ])
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print(f"Model created")
    print(f"   Total parameters: {model.count_params():,}")
    
    return model, base_model

def train_model_with_generators(model, base_model, train_generator, val_generator, class_weights=None):
    """Train the model with data augmentation."""
    print("\nStarting training...\n")
    
    # Callbacks
    early_stop = EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=1
    )
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-7,
        verbose=1
    )
    
    checkpoint = ModelCheckpoint(
        MODEL_PATH,
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
    
    # Phase 1: Train with frozen base model
    print("Phase 1: Training top layers (base model frozen)...")
    history1 = model.fit(
        train_generator,
        epochs=20,
        validation_data=val_generator,
        callbacks=[early_stop, reduce_lr, checkpoint],
        class_weight=class_weights,
        verbose=1
    )
    
    # Phase 2: Fine-tune with unfrozen base model
    print("\nPhase 2: Fine-tuning (unfreezing base model)...")
    base_model.trainable = True
    
    # Freeze early layers, unfreeze later layers
    for layer in base_model.layers[:-30]:
        layer.trainable = False
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-5),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    history2 = model.fit(
        train_generator,
        epochs=30,
        validation_data=val_generator,
        callbacks=[early_stop, reduce_lr, checkpoint],
        class_weight=class_weights,
        verbose=1
    )
    
    # Combine histories
    combined_history = {
        'loss': history1.history['loss'] + history2.history['loss'],
        'accuracy': history1.history['accuracy'] + history2.history['accuracy'],
        'val_loss': history1.history['val_loss'] + history2.history['val_loss'],
        'val_accuracy': history1.history['val_accuracy'] + history2.history['val_accuracy']
    }
    
    return combined_history

def evaluate_model(model, X_test, y_test):
    """Evaluate model on test set."""
    print("\nEvaluating model on test set...")
    
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    
    return test_loss, test_accuracy

def plot_history(history):
    """Plot training history."""
    print("\nPlotting training history...")
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Accuracy
    axes[0].plot(history['accuracy'], label='Train Accuracy', linewidth=2)
    axes[0].plot(history['val_accuracy'], label='Val Accuracy', linewidth=2)
    axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Loss
    axes[1].plot(history['loss'], label='Train Loss', linewidth=2)
    axes[1].plot(history['val_loss'], label='Val Loss', linewidth=2)
    axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    history_plot_path = os.path.join(OUTPUT_DIR, "training_history.png")
    plt.savefig(history_plot_path, dpi=100, bbox_inches='tight')
    print(f"History plot saved: {history_plot_path}")
    plt.close()

def save_metadata():
    """Save model metadata."""
    metadata = {
        "model_name": "Cacao Disease Detection CNN",
        "classes": list(CLASS_LABELS.keys()),
        "input_size": IMG_SIZE,
        "architecture": "MobileNetV2 + Custom Layers",
        "training_config": {
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "validation_split": VALIDATION_SPLIT,
            "test_split": TEST_SPLIT
        }
    }
    
    metadata_path = os.path.join(OUTPUT_DIR, "model_metadata.json")
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"✅ Metadata saved: {metadata_path}")

def main():
    """Main training pipeline."""
    print("=" * 70)
    print("CACAO DISEASE DETECTION MODEL TRAINING")
    print("=" * 70)
    
    # Create data generators
    train_generator, val_generator = create_data_generators()
    
    # Calculate class weights to handle imbalance
    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(train_generator.classes),
        y=train_generator.classes
    )
    class_weights_dict = dict(enumerate(class_weights))
    
    print(f"\nClass Weights for Imbalance Correction:")
    for i, weight in class_weights_dict.items():
        class_name = CLASS_NAMES[i]
        print(f"   {class_name}: {weight:.2f}")
    
    # Create and train model
    model, base_model = create_model()
    history = train_model_with_generators(model, base_model, train_generator, val_generator, class_weights_dict)
    
    # Evaluate
    # Note: For a more accurate test set evaluation, we would need a separate test generator
    
    # Plot and save
    plot_history(history)
    save_metadata()
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE!")
    print("=" * 70)
    print(f"Model saved: {MODEL_PATH}")
    print(f"History saved: {HISTORY_PATH}")
    print(f"Plot saved: {os.path.join(OUTPUT_DIR, 'training_history.png')}")
    print("=" * 70)

if __name__ == "__main__":
    main()
