import os
import sys
from pathlib import Path
import json

import streamlit as st
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import h5py

# Try different import strategies for Keras to support multiple TF versions
try:
    import keras  # Standalone Keras (TF 2.15+)
    from keras import layers
except ImportError:  # pragma: no cover - environment specific
    try:
        from tensorflow import keras  # Bundled Keras (TF <= 2.14)
        from tensorflow.keras import layers
    except ImportError:  # pragma: no cover - legacy fallback
        import tensorflow as tf
        keras = tf.keras
        layers = tf.keras.layers

keras_layers = layers

# Ensure project root is on the import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from config import (
    MODEL_FILES,
    MODEL_DISPLAY_NAMES,
    DEFAULT_MODEL,
    MODEL_METADATA,
    IMG_SIZE,
    DISPLAY_CLASS_NAMES,
    DISEASE_DESCRIPTIONS,
    CONFIDENCE_THRESHOLD,
    HIGH_CONFIDENCE_THRESHOLD,
    MODEL_METRICS_JSON,
    MODEL_COMPARISON_PLOT,
)

# Define CustomScaleLayer to handle custom saved models from training notebook
class CustomScaleLayer(keras_layers.Layer):
    """Simple scaling layer to keep compatibility with saved checkpoints."""

    def __init__(self, scale=1.0, **kwargs):
        super().__init__(**kwargs)
        self.scale = scale

    def call(self, inputs):
        if isinstance(inputs, (list, tuple)) and inputs:
            inputs = inputs[0]
        return inputs * self.scale

    def get_config(self):
        config = super().get_config()
        config.update({"scale": self.scale})
        return config

# Local aliases for clarity within the app module
CLASS_NAMES = DISPLAY_CLASS_NAMES
METADATA_PATH = MODEL_METADATA
CLASS_INDICES = sorted(CLASS_NAMES.keys())

def build_architecture(model_key):
    """Rebuild the model architecture with EXACT names from the H5 files."""
    # Map model keys to their base model function and the EXACT name found in the H5
    base_info = {
        'mobilenetv2': (keras.applications.MobileNetV2, 'mobilenetv2_1.00_224'),
        'densenet169': (keras.applications.DenseNet169, 'densenet169'),
        'inceptionv3': (keras.applications.InceptionV3, 'inception_v3'),
        'vgg16': (keras.applications.VGG16, 'vgg16'),
        'xception': (keras.applications.Xception, 'xception'),
        'inceptionresnetv2': (keras.applications.InceptionResNetV2, 'inception_resnet_v2'),
        'resnet50': (keras.applications.ResNet50, 'resnet50')
    }
    
    if model_key not in base_info:
        raise ValueError(f"Unknown model key: {model_key}")
        
    base_model_func, expected_name = base_info[model_key]
    
    # Instantiate base model with EXACT name to match H5 weights
    base_model = base_model_func(
        weights='imagenet',  # Load compatible ImageNet weights for base
        include_top=False,
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    # Force the name to match what Keras is looking for in the weight file
    base_model._name = expected_name
    
    # USE THE FUNCTIONAL API (Not Sequential) to avoid "2 input tensors" bug
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base_model(inputs)
    
    # Robustly handle if base_model returns a list/tuple
    if isinstance(x, (list, tuple)):
        x = x[0]
        
    # EXPLICIT NAMES ARE CRITICAL for load_weights(by_name=True)
    # These must match exactly the names in the .h5 files
    x = keras_layers.GlobalAveragePooling2D(name='global_average_pooling2d')(x)
    x = keras_layers.Dense(256, activation='relu', name='dense')(x)
    x = keras_layers.Dropout(0.5, name='dropout')(x)
    x = keras_layers.Dense(128, activation='relu', name='dense_1')(x)
    x = keras_layers.Dropout(0.3, name='dropout_1')(x)
    outputs = keras_layers.Dense(4, activation='softmax', name='dense_2')(x)
    
    model = keras.Model(inputs=inputs, outputs=outputs, name=model_key)
    return model

@st.cache_resource
def load_models(model_count):
    """Load all configured models with caching. model_count triggers cache reload on config change."""
    loaded_models = {}
    load_issues = []

    def load_classifier_head_manually(model, h5_path):
        """Manually load weights for the classifier head from H5 file using recursive search."""
        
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
                    # Start search from the top-level layer group
                    weights = find_weights_recursively(mw[layer_name])
                    
                    if weights:
                        kernel, bias = weights
                        model.get_layer(layer_name).set_weights([kernel, bias])
                        # print(f"  Loaded {layer_name}")

    for model_key, model_path in MODEL_FILES.items():
        display_name = MODEL_DISPLAY_NAMES.get(model_key, model_key)

        if not model_path.exists():
            load_issues.append(f"{display_name}: file not found at {model_path}")
            continue

        try:
            # 1. Build architecture with ImageNet base weights
            model = build_architecture(model_key)
            
            # 2. Manually load ONLY the classifier head weights from our trained file
            # This avoids "Shape mismatch" in the base model layers due to Keras versions
            load_classifier_head_manually(model, model_path)
            
            loaded_models[model_key] = model
            
            # Diagnostic
            w_sum = np.sum([np.sum(w) for w in model.get_weights()[:3]])
            print(f"Loaded {model_key} successfully (Reference sum: {w_sum})")
            
        except Exception as robust_exc:
             # Fallback: Try standard load_model (rarely works for cross-version, but good backup)
            try:
                with keras.utils.custom_object_scope({'CustomScaleLayer': CustomScaleLayer}):
                    loaded_models[model_key] = keras.models.load_model(model_path, compile=False)
                print(f"Loaded {model_key} via fallback")
            except Exception as exc:
                load_issues.append(f"{display_name}: failed to load ({robust_exc})")

    return loaded_models, load_issues

@st.cache_data
def load_model_metrics():
    """Load precomputed evaluation metrics for all models."""
    if not MODEL_METRICS_JSON.exists():
        return None

    try:
        with MODEL_METRICS_JSON.open("r", encoding="utf-8") as metrics_file:
            return json.load(metrics_file)
    except Exception as exc:  # pragma: no cover - defensive logging
        st.warning(f"Unable to read model metrics: {exc}")
        return None

def preprocess_image(image):
    """Preprocess uploaded image for prediction."""
    # Convert to RGB if needed
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Resize to model input size
    image = image.resize((IMG_SIZE, IMG_SIZE))
    
    # Convert to array and normalize
    img_array = np.array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array

def predict_image(model, image=None, preprocessed_array=None):
    """Predict disease class for an image."""
    if preprocessed_array is None:
        if image is None:
            raise ValueError("Either an image or a preprocessed_array must be provided.")
        img_array = preprocess_image(image)
    else:
        img_array = preprocessed_array

    predictions = model.predict(img_array, verbose=0)
    
    class_idx = int(np.argmax(predictions[0]))
    confidence = float(predictions[0][class_idx])

    all_probabilities = {
        CLASS_NAMES[idx]: float(predictions[0][idx])
        for idx in CLASS_INDICES
    }
    sorted_probabilities = sorted(all_probabilities.items(), key=lambda x: x[1], reverse=True)

    return {
        "class": CLASS_NAMES[class_idx],
        "class_index": class_idx,
        "confidence": confidence,
        "all_probabilities": all_probabilities,
        "sorted_probabilities": sorted_probabilities,
        "is_high_confidence": confidence >= HIGH_CONFIDENCE_THRESHOLD,
        "prediction_details": {
            "top_prediction": CLASS_NAMES[class_idx],
            "confidence_score": confidence,
            "second_prediction": sorted_probabilities[1][0] if len(sorted_probabilities) > 1 else None,
            "confidence_margin": confidence - sorted_probabilities[1][1] if len(sorted_probabilities) > 1 else 0.0,
        }
    }

# Category-specific color mapping for UI
CLASS_GRADIENTS = {
    "Healthy": "linear-gradient(135deg, #11998e 0%, #38ef7d 100%)",
    "Black Pod": "linear-gradient(135deg, #cb2d3e 0%, #ef473a 100%)",
    "Frosty Pod": "linear-gradient(135deg, #4ca1af 0%, #c4e0e5 100%)",
    "Witches Broom": "linear-gradient(135deg, #f09819 0%, #edde5d 100%)"
}

def create_probability_chart(probabilities):
    """Create a horizontal bar chart of probabilities."""
    classes = list(probabilities.keys())
    probs = list(probabilities.values())
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(classes, probs, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'])
    ax.set_xlabel('Probability')
    ax.set_title('Prediction Probabilities')
    ax.set_xlim(0, 1)
    
    # Add value labels
    for i, (bar, prob) in enumerate(zip(bars, probs)):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2, 
                f'{prob:.2%}', ha='left', va='center')
    
    plt.tight_layout()
    return fig

def main():
    """Main Streamlit app."""
    # Configure page
    st.set_page_config(
        page_title="Cacao Disease Detector",
        page_icon="🌱",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Official System Title
    st.title("CACAO LEAF DISEASE IDENTIFICATION USING PRE-TRAINED DEEP CONVOLUTIONAL NEURAL NETWORKS")
    st.markdown("""
    <p style="font-size: 1.1rem; color: #666; margin-top: -1rem; letter-spacing: 1px; font-weight: 500;">
        ENHANCED DIAGNOSTIC ENSEMBLE FOR PRECISION AGRICULTURE
    </p>
    """, unsafe_allow_html=True)
    
    # Create tabs - simplified to two main tabs
    detection_tab, about_tab = st.tabs(["🔍 Detection & Results", "ℹ️ About"])
    
    with detection_tab:
        # Load models at the beginning of the detection tab
        with st.spinner(f"Loading {len(MODEL_FILES)} AI models..."):
            models, load_issues = load_models(len(MODEL_FILES))

        if load_issues:
            with st.expander("Model load issues", expanded=False):
                for issue in load_issues:
                    st.write(f"• {issue}")

        if not models:
            st.error("No models are available for inference. Please verify that all model files exist.")
            st.stop()

        # Sidebar for info and help
        with st.sidebar:
            st.markdown("### 📘 System Guide")
            with st.expander("How It Works", expanded=True):
                st.markdown(f"""
                1. **Upload** - Give us a clear cacao pod image
                2. **Analyze** - {len(MODEL_FILES)} AI models predict simultaneously
                3. **Compare** - Review ranked results
                4. **Decide** - Inspect technical details
                """)
            
            with st.expander("Supported Diseases", expanded=False):
                for disease in CLASS_NAMES.values():
                    st.markdown(f"• **{disease}**")

        st.subheader("Step 1: Upload & Analyze")

        uploaded_file = st.file_uploader(
            "Choose an image file...",
            type=["jpg", "jpeg", "png"],
            help="Supported formats: JPG, JPEG, PNG. For best results, use clear, well-lit images."
        )

        if uploaded_file is not None:
            try:
                image = Image.open(uploaded_file)
                st.image(image, caption="Uploaded Image", width=400)

                preprocessed = preprocess_image(image)
                model_results = []

                with st.spinner("Running ensemble of models..."):
                    for model_key, model in models.items():
                        result = predict_image(model, preprocessed_array=preprocessed)
                        model_results.append({
                            "model_key": model_key,
                            "model_name": MODEL_DISPLAY_NAMES.get(model_key, model_key),
                            **result,
                        })

                model_results.sort(key=lambda x: x["confidence"], reverse=True)

                st.session_state.uploaded_image = image
                st.session_state.image_uploaded = True
                st.session_state.prediction_results = model_results
                st.session_state.selected_model_key = (
                    model_results[0]["model_key"] if model_results else None
                )

                if not model_results:
                    st.warning("No models produced predictions. Please verify the model files.")

            except Exception as e:
                st.error(f"Error processing image: {str(e)}")
                st.info("Please try uploading a different image.")
        else:
            st.info("👆 Please upload an image of a cacao pod to begin analysis.")


        results_available = (
            st.session_state.get('image_uploaded')
            and st.session_state.get('prediction_results')
        )

        if results_available:
            st.markdown('<div class="results-section">', unsafe_allow_html=True)
            
            # --- INTEGRATED CHAMPION & CONSENSUS CARD ---
            top_result = st.session_state.prediction_results[0]
            
            # Consensus Calculation
            class_votes = {}
            for res in st.session_state.prediction_results:
                class_votes[res['class']] = class_votes.get(res['class'], 0) + 1
            majority_class = max(class_votes, key=class_votes.get)
            agreement_count = class_votes[majority_class]

            # Determine Card Gradient
            card_gradient = CLASS_GRADIENTS.get(top_result['class'], "linear-gradient(135deg, #1a2a6c 0%, #b21f1f 50%, #fdbb2d 100%)")

            st.markdown(f"""
            <div style="background: {card_gradient}; border-radius: 15px; padding: 2px; margin: 1.5rem 0; box-shadow: 0 10px 30px rgba(0,0,0,0.15);">
                <div style="background: white; border-radius: 13px; padding: 2rem; text-align: center;">
                    <div style="text-transform: uppercase; letter-spacing: 2px; color: #666; font-size: 0.9rem; font-weight: bold; margin-bottom: 0.5rem;">Primary Diagnosis</div>
                    <h1 style="color: #333; margin: 0; font-size: 3.5rem;">{top_result['class']}</h1>
                    <div style="display: flex; justify-content: center; gap: 2rem; margin-top: 1.5rem; border-top: 1px solid #eee; padding-top: 1.5rem;">
                        <div>
                            <div style="font-size: 0.8rem; color: #888; text-transform: uppercase;">Confidence</div>
                            <div style="font-size: 1.5rem; font-weight: bold; color: #2ecc71;">{top_result['confidence']*100:.1f}%</div>
                        </div>
                        <div style="border-left: 1px solid #eee; padding-left: 2rem;">
                            <div style="font-size: 0.8rem; color: #888; text-transform: uppercase;">Ensemble Consensus</div>
                            <div style="font-size: 1.5rem; font-weight: bold; color: #3498db;">{agreement_count}/{len(st.session_state.prediction_results)} Models</div>
                        </div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # --- MODEL GRID ---
            st.markdown(f"### 🧬 Ensemble Deep Dive ({len(st.session_state.prediction_results)} Models)")
            
            grid_cols = st.columns(4)
            for idx, res in enumerate(st.session_state.prediction_results):
                col_idx = idx % 4
                is_champion = (idx == 0)
                
                with grid_cols[col_idx]:
                    card_style = "border: 2px solid #FFA500; background: #FFF9E6;" if is_champion else "border: 1px solid #eee; background: white;"
                    st.markdown(f"""
                    <div style="{card_style} border-radius: 12px; padding: 1.2rem; box-shadow: 0 4px 10px rgba(0,0,0,0.05); text-align: center; margin-bottom: 1rem;">
                        <small style="color: #666; font-weight: bold;">{res['model_name'].upper()}</small>
                        <div style="font-size: 1.8rem; font-weight: bold; color: {'#FFA500' if is_champion else '#333'}; margin: 5px 0;">{res['confidence']*100:.1f}%</div>
                        <div style="font-size: 1rem; color: #444; font-weight: 500;">{res['class']}</div>
                    </div>
                    """, unsafe_allow_html=True)
                    st.progress(res['confidence'])

            st.write("---")
            st.subheader("Detailed Model Analysis")

            st.markdown("### 📊 Model Insight")

            image = st.session_state.uploaded_image
            results = st.session_state.prediction_results

            # Single unified card for model technicals
            st.markdown('<div style="background: white; border-radius: 12px; padding: 1.5rem; border: 1px solid #eee; margin-bottom: 2rem;">', unsafe_allow_html=True)
            
            top_col, insight_col = st.columns([1, 2])
            
            with top_col:
                st.image(image, use_column_width=True)
                avg_confidence = np.mean([res['confidence'] for res in results])
                st.caption(f"Ensemble Average: {avg_confidence*100:.1f}%")

            with insight_col:
                model_option_labels = [f"{res['model_name']} ({res['confidence']*100:.1f}%)" for res in results]
                model_key_map = {label: res["model_key"] for label, res in zip(model_option_labels, results)}
                
                selected_label = st.selectbox(
                    "Inspect individual model weighting:",
                    options=model_option_labels,
                    index=0
                )
                selected_model_key = model_key_map[selected_label]
                selected_result = next(res for res in results if res["model_key"] == selected_model_key)

                # Probabilities area
                st.pyplot(create_probability_chart(dict(selected_result['sorted_probabilities'])))
                
                with st.expander("Show raw probability data"):
                    prob_data = [{"Class": cls, "Prob": f"{p*100:.1f}%"} for cls, p in selected_result['sorted_probabilities']]
                    st.table(prob_data)

            if selected_result['class'] in DISEASE_DESCRIPTIONS:
                st.info(f"**Diagnostic Summary for {selected_result['class']}:** {DISEASE_DESCRIPTIONS[selected_result['class']]}")
            
            st.markdown('</div>', unsafe_allow_html=True)


    with about_tab:
        st.markdown('<div class="tab-card">', unsafe_allow_html=True)
        st.subheader("About This System")
        st.markdown("""
        The Cacao Disease Detection System uses advanced machine learning to identify common diseases 
        affecting cacao pods. This tool helps farmers and agricultural experts quickly diagnose plant 
        health issues to improve crop yields and reduce losses.
        """)
        st.markdown('</div>', unsafe_allow_html=True)
        
        # --- MODEL PERFORMANCE OVERVIEW (Moved from Detection Tab) ---
        metrics_data = load_model_metrics()
        if metrics_data:
            st.markdown('<div class="tab-card">', unsafe_allow_html=True)
            st.subheader("📊 Ensemble Performance Overview")
            sorted_metrics = sorted(metrics_data, key=lambda m: m.get("accuracy", 0.0), reverse=True)

            best_accuracy = sorted_metrics[0]
            best_f1 = max(sorted_metrics, key=lambda m: m.get("f1_macro", 0.0))
            best_precision = max(sorted_metrics, key=lambda m: m.get("precision_macro", 0.0))

            metric_cols = st.columns(3)
            metric_cols[0].metric(
                label="Best Accuracy",
                value=f"{best_accuracy['model_name']} – {best_accuracy['accuracy']*100:.2f}%"
            )
            metric_cols[1].metric(
                label="Best Macro F1",
                value=f"{best_f1['model_name']} – {best_f1['f1_macro']*100:.2f}%"
            )
            metric_cols[2].metric(
                label="Best Macro Precision",
                value=f"{best_precision['model_name']} – {best_precision['precision_macro']*100:.2f}%"
            )

            summary_table = [
                {
                    "Model": item["model_name"],
                    "Accuracy": f"{item.get('accuracy', 0.0)*100:.2f}%",
                    "Precision": f"{item.get('precision_macro', 0.0)*100:.2f}%",
                    "Recall": f"{item.get('recall_macro', 0.0)*100:.2f}%",
                    "F1": f"{item.get('f1_macro', 0.0)*100:.2f}%",
                }
                for item in sorted_metrics
            ]
            st.table(summary_table)

            if MODEL_COMPARISON_PLOT.exists():
                st.image(str(MODEL_COMPARISON_PLOT), caption="Comparative Ensemble Metrics", use_column_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.info("Performance metrics not yet available. Run the evaluation script to populate this section.")
        
        st.markdown('<div class="tab-card">', unsafe_allow_html=True)
        st.subheader("Technology")
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Model Architecture**")
            st.markdown("- Transfer Learning with MobileNetV2")
            st.markdown("- Custom Dense Layers")
            st.markdown("- 4 Disease Classes")
            st.markdown("- 224×224 Pixel Input")
        
        with col2:
            st.markdown("**Training Details**")
            st.markdown("- 4,800 Training Images")
            st.markdown("- Data Augmentation")
            st.markdown("- Two-Phase Training")
            st.markdown("- Early Stopping")
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="tab-card">', unsafe_allow_html=True)
        st.subheader("Disease Information")
        for disease, description in DISEASE_DESCRIPTIONS.items():
            with st.expander(disease):
                st.write(description)
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="tab-card">', unsafe_allow_html=True)
        st.subheader("How to Improve Accuracy")
        st.markdown("""
        - Use clear, well-lit images
        - Center the cacao pod in the frame
        - Avoid blurry or low-resolution images
        - Include the entire pod in the image
        - Ensure good contrast between pod and background
        """)
        st.markdown('</div>', unsafe_allow_html=True)

if __name__ == "__main__":
    main()