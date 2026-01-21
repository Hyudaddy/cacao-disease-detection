# Cacao Disease Detection - ML Model

A machine learning image recognition system to classify cacao pod diseases using deep learning.

## 📋 Project Overview

This project builds a CNN-based classifier to detect and classify cacao diseases:
- **Black Pod** - Fungal disease causing pod rot
- **Frosty Pod** - Fungal disease with white appearance
- **Witches Broom** - Fungal disease causing abnormal growth
- **Healthy** - Disease-free cacao pods

## 📊 Dataset

**Location:** `C:\Users\HYUDADDY\Desktop\Data_set`

**Dataset Statistics (after cleaning):**
- Black Pod: 356 images
- Frosty Pod: 422 images
- Healthy: 400 images
- Witches Broom: 495 images
- **Total: 1,673 images**

**Data Quality:**
- ✅ No corrupted images
- ✅ No images below minimum resolution
- ✅ 21 duplicates removed
- ✅ 1 invalid file (.lnk shortcut) removed

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

This installs all required packages including Streamlit for the web interface.

### 2. Data Audit (Optional)

Verify dataset integrity:
```bash
python data_audit.py
```

This generates `data_audit_report.json` with detailed statistics.

### 3. Data Cleanup (Already Done)

Remove duplicates and invalid files:
```bash
python data_cleanup.py
```

### 4. Train Model

Train the CNN model:
```bash
python train_model.py
```

**Training Process:**
- Phase 1: Train top layers with frozen MobileNetV2 base (20 epochs)
- Phase 2: Fine-tune with unfrozen base model (30 epochs)
- Data augmentation applied (rotation, zoom, brightness, etc.)
- Early stopping and learning rate reduction enabled
- **Class weighting to address dataset imbalance**

**Outputs:**
- `model.h5` - Trained model weights
- `training_history.json` - Training metrics
- `training_history.png` - Accuracy/loss plots
- `model_metadata.json` - Model configuration

### 5. Make Predictions

Use the trained model on new images:
```bash
python predict.py
```

### 6. Test Bias Fix

Validate that the class imbalance issue has been addressed:
```bash
python test_bias_fix.py
```

### 7. Run Web Interface (Streamlit)

Launch the web interface for easy predictions:
```bash
streamlit run app.py
```

This opens a browser window with a user-friendly interface for uploading images and viewing predictions.


## 🏗️ Model Architecture

**Base Model:** MobileNetV2 (pre-trained on ImageNet)

**Custom Layers:**
```
Input (224x224x3)
    ↓
MobileNetV2 (frozen/fine-tuned)
    ↓
GlobalAveragePooling2D
    ↓
Dense(256, relu) + Dropout(0.5)
    ↓
Dense(128, relu) + Dropout(0.3)
    ↓
Dense(4, softmax) → Output
```

**Total Parameters:** ~3.5M

## 📈 Training Configuration

| Parameter | Value |
|-----------|-------|
| Input Size | 224×224 pixels |
| Batch Size | 32 |
| Epochs | 50 (with early stopping) |
| Train/Val/Test Split | 70% / 15% / 15% |
| Optimizer | Adam (lr=0.001 → 0.00001) |
| Loss Function | Sparse Categorical Crossentropy |
| Data Augmentation | Yes (rotation, zoom, flip, brightness) |

## 📦 Files

```
Cacao_Disease_detection/
├── app.py                     # Streamlit web interface
├── data_audit.py              # Dataset validation script
├── data_cleanup.py            # Remove duplicates/invalid files
├── train_model.py             # Model training script
├── predict.py                 # Inference script
├── test_bias_fix.py           # Bias validation test script
├── requirements.txt           # Python dependencies
├── model.h5                   # Trained model (generated)
├── training_history.json      # Training metrics (generated)
├── training_history.png       # Training plots (generated)
├── model_metadata.json        # Model config (generated)
├── data_audit_report.json     # Dataset audit (generated)
└── README.md                  # This file
```

## 🔧 Usage Examples

### Train a new model
```python
from train_model import load_dataset, create_model, train_model

images, labels = load_dataset()
model, base_model = create_model()
history = train_model(model, base_model, X_train, y_train, X_val, y_val, class_weights=None)
```

### Make predictions
```python
from predict import load_model, predict_image

model = load_model()
result = predict_image(model, "path/to/image.jpg")
print(f"Class: {result['class']}, Confidence: {result['confidence']:.2%}")
```

## 📊 Expected Performance

Based on the dataset size and architecture:
- **Validation Accuracy:** 85-92%
- **Test Accuracy:** 80-88%

Performance varies based on:
- Image quality and lighting conditions
- Disease severity
- Pod angle and occlusion
- Data augmentation effectiveness

## 🛠️ Troubleshooting

**Issue:** Model not found when running predict.py
- **Solution:** Train the model first using `python train_model.py`

**Issue:** Out of memory during training
- **Solution:** Reduce `BATCH_SIZE` in `train_model.py` (e.g., 16 or 8)

**Issue:** Low accuracy
- **Solution:** 
  - Increase `EPOCHS` for longer training
  - Adjust data augmentation parameters
  - Ensure dataset is properly cleaned

## 📝 Notes

- Model uses transfer learning (MobileNetV2) for efficiency
- Suitable for deployment on edge devices (mobile, IoT)
- Model size: ~14 MB (model.h5)
- Inference time: ~50-100ms per image on CPU

## 🔄 Future Improvements

- [ ] Add class activation maps (CAM) for interpretability
- [ ] Implement ensemble methods
- [ ] Add real-time webcam inference
- [ ] Deploy as REST API
- [ ] Collect more training data
- [ ] Test on different cacao varieties

## 📄 License

This project is for educational and research purposes.

## 👤 Author

Created for Cacao Disease Detection Project

---

**Last Updated:** November 2025
