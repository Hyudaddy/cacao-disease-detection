# CACAO LEAF DISEASE IDENTIFICATION USING PRE-TRAINED DEEP CONVOLUTIONAL NEURAL NETWORKS

A professional-grade diagnostic tool utilizing an ensemble of 7 Deep Learning models to identify cacao pod diseases with high precision.

## 🚀 Quick Start for New Systems

If you are transferring this project to a new laptop, follow these steps to get it running:

### 1. Prerequisites
- **Python 3.11 or 3.12** is recommended.
- Ensure you have **Git** installed if you are pulling from a repository.

### 2. Setup Environment
Open your terminal in the project folder and run:
```bash
# Create a virtual environment
python -m venv .venv

# Activate it (Windows)
.venv\Scripts\activate

# Activate it (Mac/Linux)
# source .venv/bin/activate

# Install all dependencies
pip install -r requirements.txt
```

### 3. Move Your Models
The heart of the system is the `models/` directory. Ensure you have the following 7 `.h5` files inside the `models/` folder:
- `MobileNetV2.h5`
- `DenseNet169.h5`
- `InceptionV3.h5`
- `VGG16.h5`
- `Xception.h5`
- `InceptionResNetV2.h5`
- `ResNet50.h5`

### 4. Verify Configuration
Check `config.py` in the root directory. 
- Ensure `DATASET_PATH` points to your local dataset folder if you plan on re-running evaluations.
- All other paths are relative and should work automatically.

### 5. Launch the Dashboard
Run the Streamlit application with:
```bash
streamlit run scripts/app.py
```

---

## 🛠 Project Structure

- **`scripts/app.py`**: The main Streamlit dashboard.
- **`scripts/merge_metrics.py`**: Merges local and Colab metrics and generates the 7-model comparison chart.
- **`models/`**: Stores the pre-trained `.h5` model files.
- **`data/`**: Stores evaluation metrics and the comparison visualization (`model_comparison_metrics.png`).
- **`config.py`**: Centralized configuration for paths and class names.

## 🏆 Features
- **7-Model Ensemble**: Simultaneous prediction across MobileNetV2, ResNet, Inception, and more.
- **Integrated Champion Card**: Automatically highlights the model with the highest confidence.
- **Ensemble Consensus**: Shows how many models agree on the diagnosis.
- **Deep Dive Analysis**: High-resolution probability charts for technical inspection.
- **Performance Dashboard**: Full metrics (Accuracy, Precision, Recall, F1) available in the "About" tab.

---
*Developed for advanced agricultural diagnostics.*
