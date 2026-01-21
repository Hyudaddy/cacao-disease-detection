import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
import sys
import h5py
from pathlib import Path

# Add project root to path
sys.path.append(os.getcwd())
try:
    from config import MODEL_FILES, IMG_SIZE
except ImportError:
    MODEL_FILES = {} 
    IMG_SIZE = 224

def build_architecture(model_key):
    base_info = {
        'mobilenetv2': (keras.applications.MobileNetV2, 'mobilenetv2_1.00_224'),
        'densenet169': (keras.applications.DenseNet169, 'densenet169'),
        'inceptionv3': (keras.applications.InceptionV3, 'inception_v3'),
        'vgg16': (keras.applications.VGG16, 'vgg16'),
        'xception': (keras.applications.Xception, 'xception'),
        'inceptionresnetv2': (keras.applications.InceptionResNetV2, 'inception_resnet_v2'),
        'resnet50': (keras.applications.ResNet50, 'resnet50')
    }
    
    base_model_func, expected_name = base_info[model_key]
    
    # NEW LOGIC: Load ImageNet weights for base
    base_model = base_model_func(weights='imagenet', include_top=False, input_shape=(IMG_SIZE, IMG_SIZE, 3))
    base_model._name = expected_name
    
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base_model(inputs)
    if isinstance(x, (list, tuple)): x = x[0]
    
    x = keras.layers.GlobalAveragePooling2D(name='global_average_pooling2d')(x)
    x = keras.layers.Dense(256, activation='relu', name='dense')(x)
    x = keras.layers.Dropout(0.5, name='dropout')(x)
    x = keras.layers.Dense(128, activation='relu', name='dense_1')(x)
    x = keras.layers.Dropout(0.3, name='dropout_1')(x)
    outputs = keras.layers.Dense(4, activation='softmax', name='dense_2')(x)
    
    return keras.Model(inputs=inputs, outputs=outputs, name=model_key)

def load_classifier_head_manually(model, h5_path):
    
    def find_weights_recursively(group):
        """Recursively search for kernel and bias in subgroups."""
        keys = sorted(list(group.keys()))
        
        # Base case: Check if this group contains weights
        has_kernel = any('kernel' in k for k in keys)
        has_bias = any('bias' in k for k in keys)
        
        if has_kernel and has_bias:
            kernel_key = next(k for k in keys if 'kernel' in k)
            bias_key = next(k for k in keys if 'bias' in k)
            return group[kernel_key][()], group[bias_key][()]
        
        # Recursive step: Search in subgroups
        for key in keys:
            if isinstance(group[key], h5py.Group):
                result = find_weights_recursively(group[key])
                if result:
                    return result
        return None

    with h5py.File(h5_path, 'r') as f:
        mw = f['model_weights']
        for layer_name in ['dense', 'dense_1', 'dense_2']:
            if layer_name in mw:
                weights = find_weights_recursively(mw[layer_name])
                if weights:
                    kernel, bias = weights
                    model.get_layer(layer_name).set_weights([kernel, bias])
                    # print(f"  Loaded {layer_name}")

def diagnose_model(model_key):
    model_path = MODEL_FILES.get(model_key)
    if not model_path or not model_path.exists():
        print(f"FAILED: {model_key} file not found.")
        return

    keras.backend.clear_session()
    
    try:
        model = build_architecture(model_key)
        
        # Check before load
        w_before = np.sum(model.get_layer('dense_2').get_weights()[0])
        
        # Manual Load with Recursion
        load_classifier_head_manually(model, model_path)
        
        # Check after load
        w_after = np.sum(model.get_layer('dense_2').get_weights()[0])
        
        diff = np.abs(w_before - w_after)
        if diff < 1e-9:
            print(f"WARNING: {model_key} weights did NOT change! (Is H5 empty?)")
        else:
            print(f"SUCCESS: {model_key} loaded! Head updated. (Diff: {diff:.2f})")

    except Exception as e:
        print(f"ERROR loading {model_key}: {e}")

if __name__ == "__main__":
    for key in MODEL_FILES.keys():
        diagnose_model(key)
