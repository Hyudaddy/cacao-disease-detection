# Scripts Guide - Cacao Disease Detection

Complete reference for all Python scripts in the project.

## 📋 Script Overview

| Script | Purpose | Input | Output | Time |
|--------|---------|-------|--------|------|
| `data_audit.py` | Validate dataset integrity | Dataset folder | JSON report | 2-5 min |
| `data_cleanup.py` | Remove duplicates/invalid files | Audit report | Cleaned dataset | 1-2 min |
| `train_model.py` | Train CNN model | Clean dataset | model.h5 + metrics | 15-30 min |
| `predict.py` | Make predictions | model.h5 + images | Classifications | 1-2 sec/image |

---

## 1️⃣ data_audit.py

**Purpose:** Validate dataset integrity and detect issues

**What it does:**
- Scans all image files in dataset
- Checks file extensions and formats
- Detects duplicate images using SHA256 hashing
- Measures image dimensions and file sizes
- Generates detailed audit report

**Usage:**
```bash
python data_audit.py
```

**Outputs:**
- Console summary with statistics
- `data_audit_report.json` - Detailed findings

**Example Output:**
```
📊 DATA AUDIT SUMMARY
================================================================================
📈 Overall Statistics:
  Total files scanned: 1694
  Valid images: 1693
  Invalid files: 1
  Corrupted images: 0
  Small images (<100px): 0
  Duplicate sets found: 17

📂 Per-Class Statistics:
  Black_Pod_Final:
    Total: 362
    Valid: 362
    Invalid: 0
    Corrupted: 0
    Small: 0
  ...
```

**Report Structure (JSON):**
```json
{
  "total_files": 1694,
  "valid_images": 1693,
  "invalid_files": [
    {
      "class": "Witches_Final",
      "filename": "Witches_00398.lnk",
      "reason": "Invalid extension: .lnk"
    }
  ],
  "corrupted_images": [],
  "small_images": [],
  "duplicates": [
    {
      "hash": "5d6ca71d...",
      "count": 2,
      "files": [...]
    }
  ],
  "class_stats": {...}
}
```

**When to use:**
- Before training to verify dataset quality
- After adding new images to dataset
- To identify problematic files

---

## 2️⃣ data_cleanup.py

**Purpose:** Remove invalid and duplicate files from dataset

**What it does:**
- Reads audit report from `data_audit.py`
- Removes files with invalid extensions
- Removes duplicate images (keeps first copy)
- Generates cleanup summary

**Usage:**
```bash
python data_cleanup.py
```

**Prerequisites:**
- Must run `data_audit.py` first to generate audit report

**Outputs:**
- Console summary showing removed files
- Cleaned dataset (files deleted from disk)

**Example Output:**
```
🧹 Starting dataset cleanup...

❌ Removing invalid files:
  ✓ Removed: Witches_Final/Witches_00398.lnk

🔄 Removing duplicate images (keeping first copy):
  ✓ Removed: Black_Pod_Final/black pod rot_00127.jpg
  ✓ Removed: Black_Pod_Final/black pod rot_00082.jpeg
  ...

✅ Cleanup complete! Removed 21 files.

📊 Dataset Summary After Cleanup:
  Black_Pod_Final: 356 images
  Frosty_Final: 422 images
  Healthy_Final: 400 images
  Witches_Final: 495 images
  Total valid images: 1672
```

**When to use:**
- After running `data_audit.py`
- Before training the model
- When dataset has been modified

**⚠️ Warning:** This script **deletes files**. Backup your dataset first if unsure.

---

## 3️⃣ train_model.py

**Purpose:** Train the CNN model for disease classification

**What it does:**
- Loads and preprocesses dataset
- Creates MobileNetV2-based CNN architecture
- Performs two-phase training:
  - Phase 1: Train top layers (frozen base)
  - Phase 2: Fine-tune with unfrozen base
- Applies data augmentation
- Saves trained model and metrics

**Usage:**
```bash
python train_model.py
```

**Prerequisites:**
- Clean dataset in `C:\Users\HYUDADDY\Desktop\Data_set`
- TensorFlow and dependencies installed

**Configuration (editable in script):**
```python
IMG_SIZE = 224              # Image resolution
BATCH_SIZE = 32             # Batch size (reduce if out of memory)
EPOCHS = 50                 # Total epochs
VALIDATION_SPLIT = 0.2      # Validation set percentage
TEST_SPLIT = 0.1            # Test set percentage
```

**Outputs:**
1. `model.h5` - Trained model weights (14 MB)
2. `training_history.json` - Training metrics per epoch
3. `training_history.png` - Accuracy/loss plots
4. `model_metadata.json` - Model configuration

**Example Output:**
```
🌱 CACAO DISEASE DETECTION MODEL TRAINING
================================================================================

📂 Loading dataset...
  📁 Black_Pod_Final: 356 images
  📁 Frosty_Final: 422 images
  📁 Healthy_Final: 400 images
  📁 Witches_Final: 495 images

✅ Loaded 1673 images
   Shape: (1673, 224, 224, 3)
   Label distribution: [356 422 400 495]

📊 Dataset Split:
   Train: 1171 images
   Val:   251 images
   Test:  251 images

🏗️  Building model...
✅ Model created
   Total parameters: 3,537,540

🚀 Starting training...

📍 Phase 1: Training top layers (base model frozen)...
Epoch 1/20
35/37 [===========================>.]  ETA: 2s - loss: 1.2345 - accuracy: 0.6234
...
Epoch 20/20
37/37 [==============================] - 45s - loss: 0.3456 - accuracy: 0.8901

📍 Phase 2: Fine-tuning (unfreezing base model)...
Epoch 1/30
...
Epoch 30/30
37/37 [==============================] - 52s - loss: 0.2345 - accuracy: 0.9123

📊 Evaluating model on test set...
✅ Test Loss: 0.3456
✅ Test Accuracy: 0.8765 (87.65%)

📈 Plotting training history...
✅ History plot saved: C:\...\training_history.png

✅ TRAINING COMPLETE!
================================================================================
📦 Model saved: C:\...\model.h5
📊 History saved: C:\...\training_history.json
📈 Plot saved: C:\...\training_history.png
```

**Training Time:**
- CPU: 15-30 minutes
- GPU (NVIDIA): 5-10 minutes

**When to use:**
- Initial model training
- Retraining with new data
- Experimenting with hyperparameters

**Tips for Better Results:**
- Increase EPOCHS if accuracy is still improving
- Reduce BATCH_SIZE if out of memory
- Adjust data augmentation parameters
- Use GPU for faster training

---

## 4️⃣ predict.py

**Purpose:** Make predictions on new images using trained model

**What it does:**
- Loads trained model from `model.h5`
- Preprocesses input image
- Makes prediction
- Returns class and confidence score

**Usage:**
```bash
python predict.py
```

**Prerequisites:**
- Trained model (`model.h5`) must exist
- TensorFlow and dependencies installed

**Functions:**

### `load_model()`
Loads trained model from disk.
```python
model = load_model()
```

### `predict_image(model, image_path)`
Predicts class for single image.
```python
result = predict_image(model, "path/to/image.jpg")
# Returns:
# {
#   "image": "path/to/image.jpg",
#   "class": "Healthy",
#   "class_index": 2,
#   "confidence": 0.9523,
#   "all_probabilities": {
#     "Black Pod": 0.0123,
#     "Frosty Pod": 0.0045,
#     "Healthy": 0.9523,
#     "Witches Broom": 0.0309
#   }
# }
```

### `predict_batch(model, image_dir)`
Predicts for all images in directory.
```python
results = predict_batch(model, "path/to/images/")
# Returns list of prediction results
```

**Example Output:**
```
🔍 CACAO DISEASE DETECTION - INFERENCE
================================================================================

✅ Model loaded from C:\...\model.h5

📸 Single Image Prediction Example:
────────────────────────────────────────────────────────────────────────────
Image: C:\Users\HYUDADDY\Desktop\Data_set\Healthy_Final\Healthy_00001.jpg
Predicted Class: Healthy
Confidence: 95.23%

All Probabilities:
  Black Pod: 1.23%
  Frosty Pod: 0.45%
  Healthy: 95.23%
  Witches Broom: 3.09%
```

**When to use:**
- Test model on new images
- Batch process multiple images
- Integrate into applications
- Evaluate on external dataset

**Customization:**
Edit the script to change test image path:
```python
test_image = r"C:\path\to\your\image.jpg"
```

---

## 🔄 Typical Workflow

### First Time Setup
```bash
# 1. Audit dataset
python data_audit.py

# 2. Clean dataset
python data_cleanup.py

# 3. Train model
python train_model.py

# 4. Test predictions
python predict.py
```

### After Training
```bash
# Make predictions on new images
python predict.py
```

### Retraining with New Data
```bash
# 1. Audit updated dataset
python data_audit.py

# 2. Clean dataset
python data_cleanup.py

# 3. Retrain model
python train_model.py
```

---

## 🛠️ Customization Examples

### Example 1: Train with Different Image Size
```python
# In train_model.py
IMG_SIZE = 256  # Instead of 224
```

### Example 2: Faster Training (Lower Accuracy)
```python
# In train_model.py
IMG_SIZE = 128
BATCH_SIZE = 64
EPOCHS = 20
```

### Example 3: Better Accuracy (Slower Training)
```python
# In train_model.py
IMG_SIZE = 384
BATCH_SIZE = 16
EPOCHS = 100
```

### Example 4: Batch Prediction
```python
# In predict.py
from predict import load_model, predict_batch

model = load_model()
results = predict_batch(model, "C:/path/to/images/")

for result in results:
    print(f"{result['image']}: {result['class']} ({result['confidence']:.2%})")
```

---

## 📊 Output Files Reference

| File | Format | Size | Purpose |
|------|--------|------|---------|
| model.h5 | HDF5 | ~14 MB | Trained model weights |
| training_history.json | JSON | ~50 KB | Training metrics |
| training_history.png | PNG | ~100 KB | Accuracy/loss plots |
| model_metadata.json | JSON | ~1 KB | Model configuration |
| data_audit_report.json | JSON | ~100 KB | Dataset analysis |

---

## ⚠️ Common Issues & Solutions

| Issue | Cause | Solution |
|-------|-------|----------|
| "No module named 'tensorflow'" | TensorFlow not installed | `pip install tensorflow==2.14.0` |
| "CUDA out of memory" | Batch size too large | Reduce BATCH_SIZE in train_model.py |
| "model.h5 not found" | Model not trained yet | Run `python train_model.py` first |
| "data_audit_report.json not found" | Audit not run | Run `python data_audit.py` first |
| Low accuracy (< 70%) | Underfitting | Increase EPOCHS, adjust augmentation |
| Training very slow | CPU usage | Use GPU or reduce IMG_SIZE |

---

**Last Updated:** November 12, 2025
