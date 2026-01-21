"""
Simple test script to check if the model loads correctly
"""

import os
import tensorflow as tf
from tensorflow import keras  # type: ignore

# Configuration
MODEL_PATH = r"C:\Users\HYUDADDY\Desktop\Cacao_Disease_detection\model.h5"

def main():
    """Main test function."""
    print("=" * 70)
    print("🔍 TESTING MODEL LOADING")
    print("=" * 70)
    
    # Check if model file exists
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model file not found at {MODEL_PATH}")
        return
    
    print(f"✅ Model file found at {MODEL_PATH}")
    print(f"   File size: {os.path.getsize(MODEL_PATH) / (1024*1024):.2f} MB")
    
    try:
        # Load model
        print("\n📂 Loading model...")
        model = keras.models.load_model(MODEL_PATH)
        print(f"✅ Model loaded successfully!")
        print(f"   Model type: {type(model)}")
        print(f"   Model input shape: {model.input_shape}")
        print(f"   Model output shape: {model.output_shape}")
        
        # Print model summary
        print("\n📋 Model Summary:")
        model.summary()
        
    except Exception as e:
        print(f"❌ Error loading model: {str(e)}")
        return

    print("\n" + "=" * 70)
    print("✅ MODEL TEST COMPLETE!")
    print("=" * 70)

if __name__ == "__main__":
    main()