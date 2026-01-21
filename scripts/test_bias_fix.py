"""
Test script to validate the bias fix for the Cacao Disease Detection model
This script tests the model on specific examples to verify that the class imbalance issue has been addressed.
"""

import os
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow import keras
from train_model import load_dataset, CLASS_NAMES
from predict import predict_image

# Configuration
MODEL_PATH = r"C:\Users\HYUDADDY\Desktop\Cacao_Disease_detection\model.h5"
TEST_IMAGES_PATH = r"C:\Users\HYUDADDY\Desktop\Data_set"

def load_model():
    """Load trained model."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Please train the model first.")
    
    model = keras.models.load_model(MODEL_PATH)
    print(f"✅ Model loaded from {MODEL_PATH}")
    return model

def test_specific_cases(model):
    """Test the model on specific cases that were previously misclassified."""
    print("=" * 70)
    print("🧪 BIAS FIX VALIDATION TEST")
    print("=" * 70)
    
    # Test cases that were previously misclassified
    test_cases = [
        {"class": "Healthy_Final", "description": "Healthy leaves previously misclassified as Witches Broom"},
        {"class": "Black_Pod_Final", "description": "Black Pod images previously misclassified as Witches Broom"}
    ]
    
    for test_case in test_cases:
        class_name = test_case["class"]
        description = test_case["description"]
        
        print(f"\n📋 Testing: {description}")
        print("-" * 50)
        
        class_path = os.path.join(TEST_IMAGES_PATH, class_name)
        if not os.path.exists(class_path):
            print(f"  ⚠️  Path not found: {class_path}")
            continue
            
        # Get a few sample images from this class
        image_files = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        sample_files = image_files[:3]  # Test first 3 images
        
        correct_predictions = 0
        total_predictions = len(sample_files)
        
        for filename in sample_files:
            image_path = os.path.join(class_path, filename)
            try:
                result = predict_image(model, image_path)
                predicted_class = result['class']
                confidence = result['confidence']
                
                # Check if prediction is correct
                expected_class = class_name.replace("_Final", "").replace("_", " ")
                is_correct = predicted_class.lower() == expected_class.lower()
                
                if is_correct:
                    correct_predictions += 1
                    status = "✅ CORRECT"
                else:
                    status = "❌ INCORRECT"
                
                print(f"  {filename}: {status}")
                print(f"    Expected: {expected_class}")
                print(f"    Predicted: {predicted_class} ({confidence*100:.1f}%)")
                
                # Show top 2 predictions
                sorted_probs = sorted(result['all_probabilities'].items(), key=lambda x: x[1], reverse=True)
                print(f"    Top 2: {sorted_probs[0][0]} ({sorted_probs[0][1]*100:.1f}%), {sorted_probs[1][0]} ({sorted_probs[1][1]*100:.1f}%)")
                print()
                
            except Exception as e:
                print(f"  {filename}: ERROR - {str(e)}")
                total_predictions -= 1
        
        if total_predictions > 0:
            accuracy = (correct_predictions / total_predictions) * 100
            print(f"  📊 Accuracy for {class_name}: {accuracy:.1f}% ({correct_predictions}/{total_predictions})")
    
    print("\n" + "=" * 70)

def analyze_class_distribution():
    """Analyze the class distribution in the dataset."""
    print("📊 DATASET CLASS DISTRIBUTION ANALYSIS")
    print("-" * 50)
    
    # Load dataset to get actual counts
    try:
        images, labels = load_dataset()
        unique, counts = np.unique(labels, return_counts=True)
        
        print("Class distribution in loaded dataset:")
        for class_idx, count in zip(unique, counts):
            class_name = CLASS_NAMES[class_idx]
            print(f"  {class_name}: {count} images")
            
        # Calculate weights that would be used
        from sklearn.utils.class_weight import compute_class_weight
        class_weights = compute_class_weight('balanced', classes=unique, y=labels)
        print("\nRecommended class weights (balanced):")
        for class_idx, weight in zip(unique, class_weights):
            class_name = CLASS_NAMES[class_idx]
            print(f"  {class_name}: {weight:.2f}")
            
    except Exception as e:
        print(f"Error analyzing dataset: {str(e)}")

def main():
    """Main test function."""
    print("🔍 Testing bias fix for Cacao Disease Detection Model")
    
    # Analyze dataset
    analyze_class_distribution()
    
    # Load model and test
    try:
        model = load_model()
        test_specific_cases(model)
    except Exception as e:
        print(f"Error during testing: {str(e)}")

if __name__ == "__main__":
    main()