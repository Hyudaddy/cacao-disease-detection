"""
Inference Script for Cacao Disease Detection Model
Loads trained model and makes predictions on new images
"""

import os
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow import keras
import json
import sys

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *

# Use configuration from config.py
MODEL_PATH = DEFAULT_MODEL
METADATA_PATH = MODEL_METADATA
IMG_SIZE = IMG_SIZE
CLASS_NAMES = DISPLAY_CLASS_NAMES

def load_model():
    """Load trained model."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_PATH}")
    
    model = keras.models.load_model(MODEL_PATH)
    print(f"✅ Model loaded from {MODEL_PATH}")
    return model

def predict_image(model, image_path):
    """Predict disease class for a single image."""
    
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found at {image_path}")
    
    # Load and preprocess image
    img = Image.open(image_path).convert('RGB')
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    # Make prediction
    predictions = model.predict(img_array, verbose=0)
    class_idx = np.argmax(predictions[0])
    confidence = predictions[0][class_idx]
    
    return {
        "image": image_path,
        "class": CLASS_NAMES[class_idx],
        "class_index": int(class_idx),
        "confidence": float(confidence),
        "all_probabilities": {CLASS_NAMES[i]: float(predictions[0][i]) for i in range(4)},
        "is_high_confidence": float(confidence) >= 0.8,  # Flag for high confidence predictions
        "prediction_details": {
            "top_prediction": CLASS_NAMES[class_idx],
            "confidence_score": float(confidence),
            "second_prediction": sorted([(CLASS_NAMES[i], predictions[0][i]) for i in range(4)], 
                                       key=lambda x: x[1], reverse=True)[1][0] if len(predictions[0]) > 1 else None,
            "confidence_margin": float(confidence) - sorted(predictions[0], reverse=True)[1] if len(predictions[0]) > 1 else 0
        }
    }

def predict_batch(model, image_dir):
    """Predict for all images in a directory."""
    
    if not os.path.isdir(image_dir):
        raise NotADirectoryError(f"Directory not found: {image_dir}")
    
    results = []
    image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    print(f"\n🔍 Processing {len(image_files)} images from {image_dir}...\n")
    
    for i, filename in enumerate(image_files, 1):
        filepath = os.path.join(image_dir, filename)
        try:
            result = predict_image(model, filepath)
            results.append(result)
            print(f"  [{i}/{len(image_files)}] {filename}: {result['class']} ({result['confidence']:.2%})")
        except Exception as e:
            print(f"  [{i}/{len(image_files)}] {filename}: ERROR - {str(e)}")
    
    return results

def main():
    """Main inference pipeline."""
    print("=" * 70)
    print("🔍 CACAO DISEASE DETECTION - INFERENCE")
    print("=" * 70)
    
    # Load model
    model = load_model()
    
    # Example: Predict on a single image
    print("\n📸 Single Image Prediction Example:")
    print("-" * 70)
    
    # You can modify this path to test with an actual image
    test_image = r"C:\Users\HYUDADDY\Desktop\Data_set\Healthy_Final\Healthy_00001.jpg"
    
    if os.path.exists(test_image):
        result = predict_image(model, test_image)
        print(f"Image: {result['image']}")
        print(f"Predicted Class: {result['class']}")
        print(f"Confidence: {result['confidence']:.2%}")
        print(f"\nAll Probabilities:")
        for class_name, prob in result['all_probabilities'].items():
            print(f"  {class_name}: {prob:.2%}")
    else:
        print(f"Test image not found at {test_image}")
    
    print("\n" + "=" * 70)

if __name__ == "__main__":
    main()
