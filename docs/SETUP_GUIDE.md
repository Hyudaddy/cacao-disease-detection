# Setup & Execution Guide

## Step-by-Step Instructions

### Prerequisites
- Python 3.8 or higher
- Windows OS (or adapt paths for Linux/Mac)
- ~2GB free disk space
- GPU recommended (NVIDIA with CUDA) for faster training

### Step 1: Install Python Dependencies

```bash
cd C:\Users\HYUDADDY\Desktop\Cacao_Disease_detection
pip install -r requirements.txt
```

**Expected time:** 5-10 minutes

**Packages installed:**
- TensorFlow 2.14.0 (deep learning framework)
- Keras 2.14.0 (high-level API)
- NumPy, Pillow (image processing)
- Matplotlib (visualization)
- scikit-learn (utilities)

### Step 2: Verify Dataset (Optional)

Run the data audit to check dataset integrity:

```bash
python data_audit.py
```

**Output:**
- Console summary with statistics
- `data_audit_report.json` - Detailed report

**Expected findings:**
- 1,694 total files
- 1,693 valid images
- 17 duplicate sets
- 1 invalid file (.lnk shortcut)

### Step 3: Clean Dataset (Already Done)

The dataset has already been cleaned. To re-run cleanup:

```bash
python data_cleanup.py
```

**What it does:**
- Removes 1 invalid file (Witches_00398.lnk)
- Removes 20 duplicate images (keeps first copy)
- **Result:** 1,673 clean images ready for training

**Final dataset composition:**
```
Black_Pod_Final:  356 images
Frosty_Final:     422 images
Healthy_Final:    400 images
Witches_Final:    495 images
─────────────────────────────
Total:           1,673 images
```

### Step 4: Train the Model

Run the main training script:

```bash
python train_model.py
```

**Training phases:**

**Phase 1: Transfer Learning (20 epochs)**
- MobileNetV2 base model frozen
- Only top layers trained
- Fast convergence
- Expected time: 5-10 minutes

**Phase 2: Fine-tuning (30 epochs)**
- Base model unfrozen (last 30 layers)
- Lower learning rate (1e-5)
- Better accuracy
- Expected time: 10-20 minutes

**Total training time:** 15-30 minutes (CPU) / 5-10 minutes (GPU)

**Outputs generated:**
1. `model.h5` - Trained model (14 MB)
2. `training_history.json` - Metrics data
3. `training_history.png` - Accuracy/loss plots
4. `model_metadata.json` - Model configuration

### Step 5: Evaluate Results

After training completes, check:

1. **Console output** - Final test accuracy
   ```
   Test Loss: 0.xxxx
   Test Accuracy: 0.xxxx (xx.xx%)
   ```

2. **training_history.png** - Visual plots
   - Accuracy curve (should increase)
   - Loss curve (should decrease)
   - Validation metrics

3. **model_metadata.json** - Model details
   ```json
   {
     "model_name": "Cacao Disease Detection CNN",
     "classes": ["Black_Pod_Final", "Frosty_Final", "Healthy_Final", "Witches_Final"],
     "input_size": 224,
     "architecture": "MobileNetV2 + Custom Layers"
   }
   ```

### Step 6: Test Predictions

Run inference on test images:

```bash
python predict.py
```

**What it does:**
- Loads the trained model.h5
- Makes predictions on sample images
- Displays predicted class and confidence

**Example output:**
```
Image: C:\Users\HYUDADDY\Desktop\Data_set\Healthy_Final\Healthy_00001.jpg
Predicted Class: Healthy
Confidence: 95.23%

All Probabilities:
  Black Pod: 1.23%
  Frosty Pod: 0.45%
  Healthy: 95.23%
  Witches Broom: 3.09%
```

## 📊 Expected Results

### Model Performance
- **Validation Accuracy:** 85-92%
- **Test Accuracy:** 80-88%
- **Training Time:** 15-30 minutes

### Per-Class Performance (typical)
| Class | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| Black Pod | 0.85 | 0.82 | 0.83 |
| Frosty Pod | 0.88 | 0.85 | 0.86 |
| Healthy | 0.90 | 0.92 | 0.91 |
| Witches Broom | 0.82 | 0.85 | 0.83 |

## 🔧 Customization

### Adjust Training Parameters

Edit `train_model.py`:

```python
IMG_SIZE = 224          # Image resolution (224, 256, 512, etc.)
BATCH_SIZE = 32         # Reduce if out of memory
EPOCHS = 50             # Increase for better accuracy
VALIDATION_SPLIT = 0.2  # Validation set percentage
TEST_SPLIT = 0.1        # Test set percentage
```

### Adjust Data Augmentation

In `train_model.py`, modify `ImageDataGenerator`:

```python
train_datagen = ImageDataGenerator(
    rotation_range=20,          # Rotation degrees
    width_shift_range=0.2,      # Horizontal shift
    height_shift_range=0.2,     # Vertical shift
    horizontal_flip=True,       # Random flip
    zoom_range=0.2,             # Zoom range
    brightness_range=[0.8, 1.2] # Brightness variation
)
```

### Use Different Base Model

In `train_model.py`, replace MobileNetV2:

```python
# Option 1: Lighter model (faster)
base_model = keras.applications.MobileNetV2(...)

# Option 2: More accurate
base_model = keras.applications.EfficientNetB0(...)

# Option 3: Larger model
base_model = keras.applications.ResNet50(...)
```

## ⚠️ Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'tensorflow'"
**Solution:**
```bash
pip install tensorflow==2.14.0
```

### Issue: "CUDA out of memory"
**Solution:**
- Reduce `BATCH_SIZE` to 16 or 8
- Or use CPU (slower but works)

### Issue: "No such file or directory: data_audit_report.json"
**Solution:**
```bash
python data_audit.py  # Generate the report first
```

### Issue: Low accuracy (< 70%)
**Possible causes:**
- Dataset too small
- Model underfitting - increase epochs
- Data augmentation too aggressive
- Learning rate too high/low

**Solutions:**
1. Increase `EPOCHS` to 100+
2. Reduce data augmentation intensity
3. Adjust learning rate
4. Collect more training data

### Issue: Training very slow
**Solutions:**
- Use GPU (install CUDA)
- Reduce `IMG_SIZE` to 128
- Increase `BATCH_SIZE` (if memory allows)
- Use lighter base model (MobileNetV2 is already light)

## 📁 File Structure After Training

```
Cacao_Disease_detection/
├── data_audit.py
├── data_cleanup.py
├── train_model.py
├── predict.py
├── requirements.txt
├── README.md
├── SETUP_GUIDE.md
├── model.h5                    ← Trained model
├── training_history.json       ← Training metrics
├── training_history.png        ← Plots
├── model_metadata.json         ← Model info
└── data_audit_report.json      ← Dataset audit
```

## 🚀 Next Steps

1. **Deploy Model:**
   - Convert to TensorFlow Lite for mobile
   - Create REST API with Flask/FastAPI
   - Deploy to cloud (AWS, Google Cloud, Azure)

2. **Improve Accuracy:**
   - Collect more training data
   - Use ensemble methods
   - Implement data augmentation on-the-fly

3. **Add Features:**
   - Confidence thresholding
   - Batch prediction
   - Real-time webcam inference
   - Explainability (CAM, SHAP)

## 📞 Support

For issues or questions:
1. Check console error messages
2. Review README.md
3. Check TensorFlow documentation: https://www.tensorflow.org/
4. Check Keras documentation: https://keras.io/

---

**Ready to train?** Run: `python train_model.py`
