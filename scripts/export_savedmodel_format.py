"""
SIMPLEST SOLUTION: Export Models as SavedModel Format in Colab

The H5 format has compatibility issues between Colab and Windows.
SavedModel format is more robust and cross-platform compatible.

Run this in your Colab notebook to re-export the models.
"""

from google.colab import drive
import os
import tensorflow as tf
from tensorflow import keras

# Mount Google Drive
drive.mount('/content/drive')

# Paths
MODELS_H5_PATH = '/content/drive/MyDrive/cacao_models'  # Your current H5 models
MODELS_SAVED_PATH = '/content/drive/MyDrive/cacao_models_savedmodel'  # New SavedModel format

os.makedirs(MODELS_SAVED_PATH, exist_ok=True)

MODEL_NAMES = ["InceptionV3", "VGG16", "DenseNet169", "Xception", "InceptionResNetV2", "ResNet50"]

print("="*70)
print("RE-EXPORTING MODELS AS SAVEDMODEL FORMAT")
print("="*70)
print("This format is more compatible across different environments.\n")

for model_name in MODEL_NAMES:
    print(f"📦 Processing: {model_name}")
    
    h5_path = os.path.join(MODELS_H5_PATH, f"{model_name}.h5")
    saved_path = os.path.join(MODELS_SAVED_PATH, model_name)
    
    if not os.path.exists(h5_path):
        print(f"   ⚠️  Not found: {h5_path}\n")
        continue
    
    try:
        # Load H5 model
        model = keras.models.load_model(h5_path, compile=False)
        
        # Save as SavedModel format
        model.save(saved_path, save_format='tf')
        
        print(f"   ✅ Saved to: {saved_path}\n")
        
        # Clean up
        del model
        keras.backend.clear_session()
        
    except Exception as e:
        print(f"   ❌ Error: {e}\n")

print("="*70)
print("✅ DONE!")
print("="*70)
print(f"\n📥 NEXT STEPS:")
print(f"1. Download the folder: {MODELS_SAVED_PATH}")
print(f"2. Place each model folder in:")
print(f"   c:\\Users\\hewer\\Desktop\\Cacao_Disease_detection\\models\\")
print(f"   (e.g., models/InceptionV3/, models/VGG16/, etc.)")
print(f"\n3. Update config.py to use SavedModel paths")
print(f"4. Restart Streamlit app")
