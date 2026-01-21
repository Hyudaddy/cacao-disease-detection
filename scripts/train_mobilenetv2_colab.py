"""
Solo Training Script for MobileNetV2 in Google Colab
Uses the SAME architecture as the other 6 models (InceptionV3, VGG16, etc.)

Run this in Google Colab to train MobileNetV2 with the same approach,
ensuring all 7 models have compatible formats.
"""

from google.colab import drive
import os
import numpy as np
from datetime import datetime
import json

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix

# Mount Google Drive
drive.mount('/content/drive')

# IMPORTANT: Update these paths to match your setup
DATASET_PATH = '/content/drive/MyDrive/Data_set'  # Your dataset location
MODELS_SAVE_PATH = '/content/drive/MyDrive/cacao_models'  # Where to save the model
RESULTS_PATH = '/content/drive/MyDrive/cacao_results'  # Where to save results

# Create directories
os.makedirs(MODELS_SAVE_PATH, exist_ok=True)
os.makedirs(RESULTS_PATH, exist_ok=True)

# Configuration - SAME as the other 6 models
CONFIG = {
    'img_size': (224, 224),
    'batch_size': 32,
    'epochs': 30,
    'validation_split': 0.2,
    'learning_rate': 0.0001,
    'categories': ['Healthy_Final', 'Black_Pod_Final', 'Frosty_Final', 'Witches_Final']
}

print("="*70)
print("TRAINING MOBILENETV2 WITH SAME ARCHITECTURE AS OTHER 6 MODELS")
print("="*70)
print(f"Dataset: {DATASET_PATH}")
print(f"Model will be saved to: {MODELS_SAVE_PATH}")
print("="*70 + "\n")

# ============================================================================
# STEP 1: Prepare Data Generators
# ============================================================================
print("="*70)
print("PREPARING DATA FROM LOCAL STORAGE")
print("="*70)

# Data augmentation for training
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest',
    validation_split=CONFIG['validation_split']
)

# Only rescaling for validation
val_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=CONFIG['validation_split']
)

# Create generators
train_generator = train_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=CONFIG['img_size'],
    batch_size=CONFIG['batch_size'],
    class_mode='categorical',
    subset='training',
    shuffle=True
)

validation_generator = val_datagen.flow_from_directory(
    DATASET_PATH,
    target_size=CONFIG['img_size'],
    batch_size=CONFIG['batch_size'],
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

print(f"\n✓ Training samples: {train_generator.samples}")
print(f"✓ Validation samples: {validation_generator.samples}")
print(f"✓ Number of classes: {train_generator.num_classes}")
print(f"✓ Class indices: {train_generator.class_indices}")
print("="*70 + "\n")

# ============================================================================
# STEP 2: Build Model - SAME architecture as other 6 models
# ============================================================================
def build_model():
    """Build MobileNetV2 with the SAME architecture as other models."""
    print("Building MobileNetV2 model...")
    
    # Load pre-trained MobileNetV2 base
    base_model = keras.applications.MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=(*CONFIG['img_size'], 3)
    )
    
    # Freeze base model layers
    base_model.trainable = False
    
    # Build model with SAME layers as other 6 models
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(4, activation='softmax')  # 4 classes
    ], name='MobileNetV2')
    
    # Compile
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=CONFIG['learning_rate']),
        loss='categorical_crossentropy',
        metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall()]
    )
    
    print(f"✓ Model built successfully")
    print(f"  • Total parameters: {model.count_params():,}")
    trainable_params = sum([tf.size(w).numpy() for w in model.trainable_weights])
    print(f"  • Trainable parameters: {trainable_params:,}\n")
    
    return model

# ============================================================================
# STEP 3: Train Model
# ============================================================================
print("="*70)
print("TRAINING: MobileNetV2")
print("="*70)
print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

model = build_model()

# Callbacks
callbacks = [
    EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=3,
        min_lr=1e-7,
        verbose=1
    )
]

# Train
start_time = datetime.now()
history = model.fit(
    train_generator,
    validation_data=validation_generator,
    epochs=CONFIG['epochs'],
    callbacks=callbacks,
    verbose=1
)
end_time = datetime.now()
training_time = (end_time - start_time).total_seconds() / 60

# ============================================================================
# STEP 4: Save Model
# ============================================================================
model_path = os.path.join(MODELS_SAVE_PATH, "MobileNetV2.h5")
print(f"\n💾 Saving model to Google Drive...")
model.save(model_path)
print(f"✓ Model saved: {model_path}")

# ============================================================================
# STEP 5: Evaluate
# ============================================================================
print("\n" + "="*70)
print("EVALUATION METRICS")
print("="*70)

# Evaluate on validation set
print("Calculating metrics on validation set...")
val_loss, val_acc, val_precision, val_recall = model.evaluate(validation_generator, verbose=0)

# Predictions for confusion matrix
validation_generator.reset()
predictions = model.predict(validation_generator, verbose=0)
y_pred = np.argmax(predictions, axis=1)
y_true = validation_generator.classes

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)

# Classification report
class_names = list(train_generator.class_indices.keys())
report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)

# Display metrics
print(f"\n📊 OVERALL METRICS:")
print(f"  • Accuracy:  {val_acc*100:.2f}%")
print(f"  • Precision: {val_precision:.4f}")
print(f"  • Recall:    {val_recall:.4f}")
print(f"  • F1-Score:  {report['weighted avg']['f1-score']:.4f}")
print(f"  • Loss:      {val_loss:.4f}")

print(f"\n📋 PER-CLASS METRICS:")
for class_name in class_names:
    metrics = report[class_name]
    print(f"\n  {class_name.upper()}:")
    print(f"    - Precision: {metrics['precision']:.4f}")
    print(f"    - Recall:    {metrics['recall']:.4f}")
    print(f"    - F1-Score:  {metrics['f1-score']:.4f}")
    print(f"    - Support:   {int(metrics['support'])} samples")

print(f"\n⏱ Training Time: {training_time:.2f} minutes")
print("="*70)

# ============================================================================
# STEP 6: Save Results
# ============================================================================
results = {
    'model_name': 'MobileNetV2',
    'training_time_minutes': training_time,
    'val_accuracy': val_acc,
    'val_loss': val_loss,
    'val_precision': val_precision,
    'val_recall': val_recall,
    'val_f1_score': report['weighted avg']['f1-score'],
    'confusion_matrix': cm.tolist(),
    'classification_report': report,
    'class_names': class_names
}

results_file = os.path.join(RESULTS_PATH, "mobilenetv2_training_results.json")
with open(results_file, 'w') as f:
    json.dump(results, f, indent=2)

print(f"\n✅ Results saved to: {results_file}")

print("\n" + "="*70)
print("🎉 MOBILENETV2 TRAINING COMPLETE!")
print("="*70)
print(f"Model saved: {model_path}")
print(f"Validation Accuracy: {val_acc*100:.2f}%")
print("\n📥 NEXT STEP: Download MobileNetV2.h5 from Google Drive")
print("   Replace the local MobileNetV2.h5 with this new one")
print("\nNow all 7 models will have the SAME format and compatibility!")
print("="*70)
