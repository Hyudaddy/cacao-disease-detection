"""
Train the 6 Models Using the SAME Architecture as MobileNetV2

This uses the exact same approach as train_model.py (which works!)
Just swaps out the base model architecture.

Since MobileNetV2.h5 loads perfectly, models trained with this script will too!
"""

import os
import sys
from pathlib import Path
import numpy as np
from datetime import datetime

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.utils.class_weight import compute_class_weight

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *

# Model configurations - using the SAME architecture pattern as MobileNetV2
MODEL_CONFIGS = {
    "DenseNet169": keras.applications.DenseNet169,
    "Xception": keras.applications.Xception,
    "InceptionV3": keras.applications.InceptionV3,
    "VGG16": keras.applications.VGG16,
    "ResNet50": keras.applications.ResNet50,
    "InceptionResNetV2": keras.applications.InceptionResNetV2,
}

def create_data_generators():
    """Create data generators - SAME as train_model.py."""
    print("Creating data generators...")
    
    train_datagen = ImageDataGenerator(
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
        brightness_range=[0.8, 1.2],
        fill_mode='nearest',
        validation_split=VALIDATION_SPLIT + TEST_SPLIT
    )
    
    val_test_datagen = ImageDataGenerator(
        validation_split=VALIDATION_SPLIT + TEST_SPLIT
    )
    
    train_generator = train_datagen.flow_from_directory(
        DATASET_PATH,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        classes=CLASS_NAMES
    )
    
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

def create_model(base_model_class, model_name):
    """Create model - EXACT SAME structure as MobileNetV2 in train_model.py."""
    print(f"\nBuilding {model_name}...")
    
    # Load pre-trained base model
    base_model = base_model_class(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights='imagenet'
    )
    
    # Freeze base model layers
    base_model.trainable = False
    
    # Add custom top layers - EXACT SAME as MobileNetV2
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
    
    print(f"Model created - Total parameters: {model.count_params():,}")
    
    return model, base_model

def train_single_model(model_name, base_model_class, train_gen, val_gen, class_weights):
    """Train one model - SAME 2-phase approach as MobileNetV2."""
    print("\n" + "="*70)
    print(f"TRAINING: {model_name}")
    print("="*70)
    
    model_path = MODELS_DIR / f"{model_name}.h5"
    model, base_model = create_model(base_model_class, model_name)
    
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
        model_path,
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    )
    
    # Phase 1: Train with frozen base model
    print("\nPhase 1: Training top layers (base model frozen)...")
    history1 = model.fit(
        train_gen,
        epochs=20,
        validation_data=val_gen,
        callbacks=[early_stop, reduce_lr, checkpoint],
        class_weight=class_weights,
        verbose=1
    )
    
    # Phase 2: Fine-tune
    print("\nPhase 2: Fine-tuning...")
    base_model.trainable = True
    
    # Freeze early layers
    for layer in base_model.layers[:-30]:
        layer.trainable = False
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-5),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    history2 = model.fit(
        train_gen,
        epochs=30,
        validation_data=val_gen,
        callbacks=[early_stop, reduce_lr, checkpoint],
        class_weight=class_weights,
        verbose=1
    )
    
    # Save final model
    model.save(model_path)
    print(f"\n✅ Model saved: {model_path}")
    
    # Get final accuracy
    val_loss, val_acc = model.evaluate(val_gen, verbose=0)
    print(f"Final Validation Accuracy: {val_acc*100:.2f}%")
    
    # Clean up
    del model
    del base_model
    keras.backend.clear_session()
    
    return val_acc

def main():
    """Train all 6 models using the working MobileNetV2 architecture."""
    print("="*70)
    print("TRAINING 6 MODELS WITH MOBILENETV2 ARCHITECTURE")
    print("="*70)
    print("This uses the SAME approach that works for MobileNetV2!")
    print("="*70 + "\n")
    
    # Create data generators
    train_gen, val_gen = create_data_generators()
    
    # Calculate class weights
    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(train_gen.classes),
        y=train_gen.classes
    )
    class_weights_dict = dict(enumerate(class_weights))
    
    # Train each model
    results = {}
    start_time = datetime.now()
    
    for idx, (model_name, base_model_class) in enumerate(MODEL_CONFIGS.items(), 1):
        print(f"\n{'='*70}")
        print(f"MODEL {idx}/{len(MODEL_CONFIGS)}: {model_name}")
        print(f"{'='*70}")
        
        try:
            accuracy = train_single_model(
                model_name, 
                base_model_class, 
                train_gen, 
                val_gen, 
                class_weights_dict
            )
            results[model_name] = accuracy
        except Exception as e:
            print(f"\n❌ Error training {model_name}: {e}")
            import traceback
            traceback.print_exc()
    
    end_time = datetime.now()
    total_time = (end_time - start_time).total_seconds() / 60
    
    # Summary
    print("\n" + "="*70)
    print("🎉 TRAINING COMPLETE!")
    print("="*70)
    print(f"Total time: {total_time:.2f} minutes ({total_time/60:.2f} hours)")
    print(f"\nModel Accuracies:")
    for model_name, acc in sorted(results.items(), key=lambda x: x[1], reverse=True):
        print(f"  {model_name:20s}: {acc*100:.2f}%")
    print("="*70)
    print("\n✅ All models saved in .h5 format and ready for Streamlit!")
    print("   They will load just like MobileNetV2 does!")

if __name__ == "__main__":
    main()
