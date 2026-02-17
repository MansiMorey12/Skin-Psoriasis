import streamlit as st
import tensorflow as tf
import numpy as np
import os
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing import image
from PIL import Image
import base64

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(page_title="Psoriasis Detection Dashboard", layout="wide")

# -----------------------------
# Set Background Image with Overlay (working method)
# -----------------------------
def set_bg_image(image_path, overlay_color="rgba(0,0,0,0.4)"):
    with open(image_path, "rb") as f:
        data = f.read()
    encoded = base64.b64encode(data).decode()
    ext = image_path.split('.')[-1].lower()

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: linear-gradient({overlay_color}, {overlay_color}), 
                              url("data:image/{ext};base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            background-attachment: fixed;
            color: white;  /* default text color */
        }}
        .stMarkdown, .stText, .stHeader, .stSubheader {{
            color: white !important;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

bg_image_path = r"C:\Users\adith\psoriasis_project\phase3_dashboard\DashBoard Bg\Dashboard bg.avif"
set_bg_image(bg_image_path, overlay_color="rgba(0,0,0,0.4)")  # adjust overlay opacity

# -----------------------------
# Model Selection
# -----------------------------
st.sidebar.header("🧬 Select Model")
MODEL_DICT = {
    "CNN": r"C:\Users\adith\psoriasis_project\saved_models\psoriasis_cnn.keras",
    "MobileNet": r"C:\Users\adith\psoriasis_project\saved_models\psoriasis_mobilenet.h5",
    "ResNet50": r"C:\Users\adith\psoriasis_project\saved_models\psoriasis_resnet.h5",
    "DenseNet121": r"C:\Users\adith\psoriasis_project\saved_models\psoriasis_densenet.keras"
}
selected_model_name = st.sidebar.selectbox("Choose a model:", list(MODEL_DICT.keys()))
MODEL_PATH = MODEL_DICT[selected_model_name]

# Load the selected model
try:
    if MODEL_PATH.endswith(".h5") or MODEL_PATH.endswith(".keras"):
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    else:
        st.error("❌ Unsupported model format!")
    st.sidebar.success(f"✅ Loaded {selected_model_name} model!")
except Exception as e:
    st.sidebar.error(f"❌ Failed to load {selected_model_name} model: {e}")

class_names = ['Non-Psoriasis', 'Psoriasis']

# -----------------------------
# Tabs
# -----------------------------
st.title("🧬 Psoriasis Detection Dashboard")
tabs = st.tabs([
    "📋 Overview",
    "🔍 Predict Image",
    "📈 Metrics",
    "📂 Batch Prediction",
    "📊 Training History"
])

# --- Overview Tab ---
with tabs[0]:
    st.header("🔎 Project Overview")
    st.markdown("""
    This application performs image analysis and severity assessment of **psoriasis** using deep learning models.
    
    ### ✅ Key Features:
    - 📷 Upload and classify individual skin images
    - 📁 Run predictions on multiple images at once
    - 📊 Visualize confidence scores
    - 📈 View model performance metrics
    - 📉 Track training accuracy and loss
    - 🧬 Switch between multiple models (CNN, MobileNet, ResNet50, DenseNet121)
    """)

# --- Predict Image Tab ---
with tabs[1]:
    st.header("🔍 Single Image Prediction")
    uploaded_file = st.file_uploader("Upload a skin image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        st.markdown("### Preview of Uploaded Image")
        col1, col2, col3 = st.columns([1, 3, 1])
        with col2:
            st.image(uploaded_file, caption="Uploaded Image", use_column_width=True)

        img = Image.open(uploaded_file).resize((224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0

        prediction = model.predict(img_array)[0][0]
        predicted_class = class_names[int(prediction > 0.5)]
        confidence = prediction if predicted_class == "Psoriasis" else 1 - prediction

        st.success(f"**Prediction:** {predicted_class}")
        st.info(f"📊 Confidence Score: `{confidence:.4f}`")
        st.progress(int(confidence * 100))

        st.markdown("#### 🔬 Confidence Distribution")
        st.bar_chart(pd.DataFrame({
            "Confidence": [1 - prediction, prediction]
        }, index=["Non-Psoriasis", "Psoriasis"]))

# --- Metrics Tab ---
with tabs[2]:
    st.header("📈 Performance Metrics")
    metrics_file = os.path.join("metrics", f"{selected_model_name}_metrics.csv")
    if os.path.exists(metrics_file):
        df = pd.read_csv(metrics_file)
        st.dataframe(df)

        fig, ax = plt.subplots()
        ax.bar(df.columns[1:], df.iloc[0, 1:], color=['skyblue', 'lightgreen'])
        ax.set_title(f"{selected_model_name} Performance Scores")
        st.pyplot(fig)
    else:
        st.warning("⚠️ Metrics file not found.")

# --- Batch Prediction Tab ---
with tabs[3]:
    st.header("📂 Batch Image Prediction")
    batch_folder = st.text_input("📁 Enter folder path for batch prediction:")

    if st.button("▶️ Run Batch Prediction") and os.path.exists(batch_folder):
        files = [f for f in os.listdir(batch_folder) if f.lower().endswith(('jpg', 'jpeg', 'png'))]
        results = []
        for f in files:
            try:
                path = os.path.join(batch_folder, f)
                img = Image.open(path).resize((224, 224))
                arr = image.img_to_array(img)
                arr = np.expand_dims(arr, axis=0) / 255.0
                pred = model.predict(arr)[0][0]
                label = class_names[int(pred > 0.5)]
                confidence = pred if label == "Psoriasis" else 1 - pred
                results.append([f, label, round(confidence, 4)])
            except Exception as e:
                results.append([f, "Error", str(e)])
        df_result = pd.DataFrame(results, columns=["Image", "Prediction", "Confidence"])
        st.dataframe(df_result)
    elif batch_folder and not os.path.exists(batch_folder):
        st.error("📁 Folder not found.")

# --- Training History Tab ---
with tabs[4]:
    st.header("📊 Model Training History")
    history_file = os.path.join("training_history", f"{selected_model_name}_training_history.csv")
    if os.path.exists(history_file):
        history_df = pd.read_csv(history_file)
        st.subheader("🔹 Accuracy Over Epochs")
        st.line_chart(history_df[["accuracy", "val_accuracy"]])
        st.subheader("🔹 Loss Over Epochs")
        st.line_chart(history_df[["loss", "val_loss"]])
    else:
        st.warning("⚠️ Training history file not found.")
