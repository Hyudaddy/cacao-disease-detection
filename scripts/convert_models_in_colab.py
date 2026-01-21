"""
Model Conversion Script for Google Colab
Re-save existing trained models in a Windows-compatible format

Run this in the SAME Colab notebook where your models are trained.
This will load each model and re-save it in a cleaner format.
"""

from google.colab import drive
import os
import tensorflow as tf
from tensorflow import keras

# Mount Google Drive
drive.mount('/content/drive')

# Paths - update these to match your setup
MODELS_PATH = '/content/drive/MyDrive/cacao_models'
OUTPUT_PATH = '/content/drive/MyDrive/cacao_models_converted'

# Create output directory
os.makedirs(OUTPUT_PATH, exist_ok=True)

MODEL_NAMES = [
    "InceptionV3",
    "VGG16", 
    "DenseNet169",
    "Xception",
    "InceptionResNetV2",
    "ResNet50"
]

print("="*70)
print("CONVERTING MODELS TO COMPATIBLE FORMAT")
print("="*70)

for model_name in MODEL_NAMES:
    print(f"\n🔄 Converting: {model_name}")
    
    model_path = os.path.join(MODELS_PATH, f"{model_name}.h5")
    output_path = os.path.join(OUTPUT_PATH, f"{model_name}.h5")
    
    if not os.path.exists(model_path):
        print(f"   ⚠️  Model not found: {model_path}")
        continue
    
    try:
        # Load the model
        print(f"   Loading model...")
        model = keras.models.load_model(model_path, compile=False)
        
        # Get the weights
        print(f"   Extracting weights...")
        weights = model.get_weights()
        
        # Rebuild the model architecture cleanly
        print(f"   Rebuilding architecture...")
        
        # Get input shape from the model
        input_shape = model.input_shape[1:]
        
        # Recreate the model with clean architecture
        new_model = keras.models.clone_model(model)
        new_model.set_weights(weights)
        
        # Save in SavedModel format (more compatible)
        saved_model_path = os.path.join(OUTPUT_PATH, model_name)
        print(f"   Saving as SavedModel format...")
        new_model.save(saved_model_path, save_format='tf')
        
        # Also save as H5 with explicit options
        print(f"   Saving as H5 format...")
        new_model.save(output_path, save_format='h5', include_optimizer=False)
        
        print(f"   ✅ Converted successfully!")
        print(f"      SavedModel: {saved_model_path}")
        print(f"      H5: {output_path}")
        
        # Clean up
        del model
        del new_model
        keras.backend.clear_session()
        
    except Exception as e:
        print(f"   ❌ Failed to convert: {e}")
        import traceback
        traceback.print_exc()

print("\n" + "="*70)
print("CONVERSION COMPLETE!")
print("="*70)
print(f"\n📥 Download the converted models from:")
print(f"   {OUTPUT_PATH}")
print(f"\nReplace the models in your local folder:")
print(f"   c:\\Users\\hewer\\Desktop\\Cacao_Disease_detection\\models\\")
print("\nThen restart the Streamlit app!")
