import tensorflow as tf

# Paths to your saved models
model_paths = {
    "CNN": r"..\saved_models\psoriasis_cnn.keras",
    "MobileNet": r"..\saved_models\psoriasis_mobilenet.h5",
    "ResNet50": r"..\saved_models\psoriasis_resnet.h5",
    "DenseNet": r"..\saved_models\psoriasis_densenet.keras"  # corrected 4th model
}

for name, path in model_paths.items():
    try:
        model = tf.keras.models.load_model(path)
        print(f"✅ {name} loaded successfully.")
        model.summary()  # Optional: see the model architecture
    except Exception as e:
        print(f"❌ Failed to load {name}: {e}")
