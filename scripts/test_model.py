"""
Simple test script to check if the model loads correctly
"""

import os
import tensorflow as tf
from tensorflow import keras  # type: ignore

import sys
from pathlib import Path

# Add project root to sys.path to allow importing config
project_root = Path(__file__).parent.parent.absolute()
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

import config

# Configuration
MODEL_PATH = config.DEFAULT_MODEL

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