# plot_mobilenet_history.py

import matplotlib.pyplot as plt
import pickle

# -----------------------------
# 1. Path to saved history
# -----------------------------
history_path = r"C:\Users\adith\psoriasis_project\phase2_models\mobilenet_history.pkl"

# -----------------------------
# 2. Load training history
# -----------------------------
with open(history_path, "rb") as f:
    history = pickle.load(f)

# -----------------------------
# 3. Plot Accuracy & Loss
# -----------------------------
epochs = range(1, len(history['accuracy']) + 1)

plt.figure(figsize=(12, 5))

# Accuracy plot
plt.subplot(1, 2, 1)
plt.plot(epochs, history['accuracy'], label='Train Accuracy')
plt.plot(epochs, history['val_accuracy'], label='Validation Accuracy')
plt.axvline(x=12, color='red', linestyle='--', label='Fine-tuning start')  # mark stage-2 start
plt.title("MobileNet Fine-tuning: Accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.6)

# Loss plot
plt.subplot(1, 2, 2)
plt.plot(epochs, history['loss'], label='Train Loss')
plt.plot(epochs, history['val_loss'], label='Validation Loss')
plt.axvline(x=12, color='red', linestyle='--', label='Fine-tuning start')  # mark stage-2 start
plt.title("MobileNet Fine-tuning: Loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.6)

plt.tight_layout()
plt.show()
