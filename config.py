"""
Configuration file for Cacao Disease Detection Project
Centralized path management and settings
"""

import os
from pathlib import Path

# Get the project root directory (assumes this config is in the project root)
PROJECT_ROOT = Path(__file__).parent.absolute()

# Directory paths
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
DOCS_DIR = PROJECT_ROOT / "docs"
MODELS_DIR = PROJECT_ROOT / "models"
GROUP2_MODELS_DIR = MODELS_DIR / "group2"
DATA_DIR = PROJECT_ROOT / "data"

# External dataset path (user should update this)
DATASET_PATH = Path(r"C:\Users\hewer\Desktop\Data_set")

# Model files
MODEL_FILES = {
    "mobilenetv2": MODELS_DIR / "MobileNetV2.h5",
    "densenet169": MODELS_DIR / "DenseNet169.h5",
    "inceptionv3": MODELS_DIR / "InceptionV3.h5",
    "vgg16": MODELS_DIR / "VGG16.h5",
    "xception": MODELS_DIR / "Xception.h5",
    "inceptionresnetv2": MODELS_DIR / "InceptionResNetV2.h5",
    "resnet50": MODELS_DIR / "ResNet50.h5",
}

MODEL_DISPLAY_NAMES = {
    "mobilenetv2": "MobileNetV2",
    "densenet169": "DenseNet169",
    "inceptionv3": "InceptionV3",
    "vgg16": "VGG16",
    "xception": "Xception",
    "inceptionresnetv2": "InceptionResNetV2",
    "resnet50": "ResNet50",
}

# Default model to use
DEFAULT_MODEL = MODEL_FILES["mobilenetv2"]

# Data files
MODEL_METADATA = DATA_DIR / "model_metadata.json"
DATA_AUDIT_REPORT = DATA_DIR / "data_audit_report.json"
TRAINING_HISTORY = DATA_DIR / "training_history.json"
TRAINING_PLOT = DATA_DIR / "training_history.png"
TRAINING_LOG = DATA_DIR / "training_output.log"
MODEL_METRICS_JSON = DATA_DIR / "model_metrics.json"
MODEL_COMPARISON_PLOT = DATA_DIR / "model_comparison_metrics.png"

# Model configuration
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 50
VALIDATION_SPLIT = 0.2
TEST_SPLIT = 0.1

# Class mappings (standardized)
CLASS_NAMES = ["Black_Pod_Final", "Frosty_Final", "Healthy_Final", "Witches_Final"]
CLASS_LABELS = {
    "Black_Pod_Final": 0,
    "Frosty_Final": 1,
    "Healthy_Final": 2,
    "Witches_Final": 3
}

# Display names for UI
DISPLAY_CLASS_NAMES = {
    0: "Black Pod",
    1: "Frosty Pod", 
    2: "Healthy",
    3: "Witches Broom"
}

# Disease descriptions
DISEASE_DESCRIPTIONS = {
    "Black Pod": "A fungal disease caused by Phytophthora palmivora that turns pods black and causes significant crop losses.",
    "Frosty Pod": "A white, frost-like fungal growth on pods caused by Crinipellis scandens, affecting pod development.",
    "Healthy": "No visible signs of disease. The cacao pod appears normal and healthy.",
    "Witches Broom": "Abnormal proliferation of shoots giving a broom-like appearance, caused by Moniliophthora roreri."
}

# Confidence thresholds
CONFIDENCE_THRESHOLD = 0.7
HIGH_CONFIDENCE_THRESHOLD = 0.8

# Create directories if they don't exist
def ensure_directories():
    """Create all necessary directories if they don't exist."""
    for directory in [SCRIPTS_DIR, DOCS_DIR, MODELS_DIR, DATA_DIR]:
        directory.mkdir(exist_ok=True)

# Validate paths
def validate_paths():
    """Validate that critical paths exist."""
    issues = []
    
    if not DATASET_PATH.exists():
        issues.append(f"Dataset path not found: {DATASET_PATH}")
    
    for model_name, model_path in MODEL_FILES.items():
        if not model_path.exists():
            issues.append(f"Model file not found: {model_path}")
    
    return issues

if __name__ == "__main__":
    ensure_directories()
    issues = validate_paths()
    if issues:
        print("Path validation issues:")
        for issue in issues:
            print(f"  - {issue}")
    else:
        print("All paths validated successfully!")
