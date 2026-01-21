"""
Simple accuracy test script for the cacao disease detection model
"""

import os
import numpy as np
from PIL import Image
import tensorflow as tf

import sys
from pathlib import Path

# Add project root to sys.path to allow importing config
project_root = Path(__file__).parent.parent.absolute()
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

import config

# Configuration
MODEL_PATH = config.DEFAULT_MODEL
DATASET_PATH = config.DATASET_PATH
IMG_SIZE = config.IMG_SIZE

# Class mapping (same as in train_model.py)
CLASS_NAMES = ["Black_Pod_Final", "Frosty_Final", "Healthy_Final", "Witches_Final"]
CLASS_LABELS = {
    "Black_Pod_Final": 0,
    "Frosty_Final": 1,
    "Healthy_Final": 2,
    "Witches_Final": 3
}

def load_model():
    """Load trained model."""
    print("📂 Loading model...")
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}")
    
    model = tf.keras.models.load_model(MODEL_PATH)  # type: ignore
    print(f"✅ Model loaded successfully!")
    return model

def load_sample_images():
    """Load a few sample images from each class for testing."""
    print("📂 Loading sample images...")
    
    images = []
    labels = []
    
    # Load 5 sample images from each class
    for class_name in CLASS_NAMES:
        class_path = os.path.join(DATASET_PATH, class_name)
        class_label = CLASS_LABELS[class_name]
        
        if not os.path.exists(class_path):
            print(f"  ⚠️  Warning: {class_path} not found")
            continue
        
        # Get list of image files
        files = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        # Take only first 5 images for quick testing
        sample_files = files[:5]
        print(f"  📁 {class_name}: Loading {len(sample_files)} sample images")
        
        for filename in sample_files:
            filepath = os.path.join(class_path, filename)
            try:
                # Load and preprocess image
                img = Image.open(filepath).convert('RGB')
                img = img.resize((IMG_SIZE, IMG_SIZE))
                img_array = np.array(img) / 255.0  # Normalize to [0, 1]
                
                images.append(img_array)
                labels.append(class_label)
            except Exception as e:
                print(f"    ✗ Error loading {filename}: {str(e)}")
    
    images = np.array(images)
    labels = np.array(labels)
    
    print(f"\n✅ Loaded {len(images)} sample images")
    return images, labels

def test_accuracy(model, images, labels):
    """Test model accuracy on sample images."""
    print("\n🔍 Testing model accuracy...")
    
    # Make predictions
    predictions = model.predict(images, verbose=0)
    predicted_classes = np.argmax(predictions, axis=1)
    
    # Calculate accuracy
    correct_predictions = np.sum(predicted_classes == labels)
    total_predictions = len(labels)
    accuracy = correct_predictions / total_predictions
    
    print(f"✅ Correct predictions: {correct_predictions}/{total_predictions}")
    print(f"✅ Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Per-class accuracy
    print("\n📊 Per-class results:")
    for i, class_name in enumerate(CLASS_NAMES):
        class_mask = (labels == i)
        if np.sum(class_mask) > 0:
            class_correct = np.sum((predicted_classes == labels) & class_mask)
            class_total = np.sum(class_mask)
            class_accuracy = class_correct / class_total
            print(f"  {class_name}: {class_correct}/{class_total} ({class_accuracy*100:.2f}%)")
    
    return accuracy

def main():
    """Main test function."""
    print("=" * 70)
    print("🔍 CACAO DISEASE DETECTION - ACCURACY TEST")
    print("=" * 70)
    
    try:
        # Load model
        model = load_model()
        
        # Load sample images
        images, labels = load_sample_images()
        
        if len(images) == 0:
            print("❌ No images loaded. Exiting.")
            return
        
        # Test accuracy
        accuracy = test_accuracy(model, images, labels)
        
        print("\n" + "=" * 70)
        print("✅ ACCURACY TEST COMPLETE!")
        print("=" * 70)
        print(f"📊 Overall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print("=" * 70)
        
    except Exception as e:
        print(f"❌ Error during testing: {str(e)}")
        return

if __name__ == "__main__":
    main()