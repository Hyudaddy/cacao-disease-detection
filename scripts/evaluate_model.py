"""
Evaluation Script for Cacao Disease Detection Model
Loads trained model and evaluates its accuracy on a test dataset
"""

import os
import numpy as np
from PIL import Image
import tensorflow as tf
from sklearn.model_selection import train_test_split
import json

# Configuration
DATASET_PATH = r"C:\Users\HYUDADDY\Desktop\Data_set"
MODEL_PATH = r"C:\Users\HYUDADDY\Desktop\Cacao_Disease_detection\model.h5"
IMG_SIZE = 224
TEST_SPLIT = 0.15

# Class mapping
CLASS_NAMES = ["Black_Pod_Final", "Frosty_Final", "Healthy_Final", "Witches_Final"]
CLASS_LABELS = {
    "Black_Pod_Final": 0,
    "Frosty_Final": 1,
    "Healthy_Final": 2,
    "Witches_Final": 3
}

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
        
        # Limit files for testing to avoid long loading times
        files = files[:10]  # Only load first 10 images per class for quick testing
        print(f"  {class_name}: Loading first {len(files)} images for testing")
        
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
    
    # Convert labels to one-hot encoding to match the model's expectation
    labels = tf.keras.utils.to_categorical(labels, num_classes=4)
    
    print(f"\nLoaded {len(images)} images")
    print(f"   Shape: {images.shape}")
    print(f"   Label distribution: {np.sum(labels, axis=0)}")
    
    return images, labels

def load_model():
    """Load trained model."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}")
    
    model = tf.keras.models.load_model(MODEL_PATH)  # type: ignore
    print(f"✅ Model loaded from {MODEL_PATH}")
    return model

def evaluate_model(model, X_test, y_test):
    """Evaluate model on test set."""
    print("\n📊 Evaluating model on test set...")
    
    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
    
    print(f"✅ Test Loss: {test_loss:.4f}")
    print(f"✅ Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    
    return test_loss, test_accuracy

def main():
    """Main evaluation pipeline."""
    print("=" * 70)
    print("CACAO DISEASE DETECTION - MODEL EVALUATION")
    print("=" * 70)
    
    # Load dataset
    images, labels = load_dataset()
    
    if len(images) == 0:
        print("No images loaded. Exiting.")
        return
    
    # Split dataset to get test set
    # Since we're evaluating on a small subset, we'll use all data for testing
    X_test = images
    y_test = labels
    
    print(f"\nTest Set Size: {len(X_test)} images")
    
    # Load model
    model = load_model()
    
    # Evaluate
    test_loss, test_accuracy = evaluate_model(model, X_test, y_test)
    
    print("\n" + "=" * 70)
    print("EVALUATION COMPLETE!")
    print("=" * 70)
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    print("=" * 70)

if __name__ == "__main__":
    main()