from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os

# Load model
model_path = r"C:\Users\adith\psoriasis_project\psoriasis_cnn_model.h5"
model = load_model(model_path)
print("✅ Model loaded.")

# Folder to scan
test_folder = r"C:\Users\adith\psoriasis_project\test\psoriasis"

# Scan all image files
image_files = [f for f in os.listdir(test_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

print(f"🔍 Found {len(image_files)} images in test folder.\n")

# Loop and predict
for file_name in image_files:
    img_path = os.path.join(test_folder, file_name)
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    pred = model.predict(img_array)[0][0]
    label = "Psoriasis" if pred > 0.5 else "Non-Psoriasis"

    print(f"{file_name:<35} → {label:<15} (Confidence: {pred:.4f})")
