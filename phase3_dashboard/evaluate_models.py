import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt

# -----------------------------
# 1️⃣ Define model paths
# -----------------------------
model_paths = {
    "CNN": r"..\saved_models\psoriasis_cnn.keras",
    "MobileNet": r"..\saved_models\psoriasis_mobilenet.h5",
    "ResNet50": r"..\saved_models\psoriasis_resnet.h5",
    "DenseNet": r"..\saved_models\psoriasis_densenet.keras"
}

# -----------------------------
# 2️⃣ Prepare test datasets
# -----------------------------
test_datagen = ImageDataGenerator(rescale=1./255)

# Binary test generator for CNN, MobileNet, ResNet50
binary_test_generator = test_datagen.flow_from_directory(
    r"C:\Users\adith\psoriasis_project\phase1\dataset\test",
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary',
    shuffle=False
)

# Categorical test generator for DenseNet
categorical_test_generator = test_datagen.flow_from_directory(
    r"C:\Users\adith\psoriasis_project\phase1\dataset\test",
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)

# -----------------------------
# 3️⃣ Evaluate models
# -----------------------------
accuracies = {}

for name, path in model_paths.items():
    try:
        model = tf.keras.models.load_model(path)
        if name == "DenseNet":
            loss, acc = model.evaluate(categorical_test_generator, verbose=0)
        else:
            loss, acc = model.evaluate(binary_test_generator, verbose=0)
        accuracies[name] = acc
        print(f"✅ {name} Accuracy: {acc:.4f}")
    except Exception as e:
        print(f"❌ Failed to evaluate {name}: {e}")

# -----------------------------
# 4️⃣ Plot comparison graph
# -----------------------------
plt.figure(figsize=(8,5))
plt.bar(accuracies.keys(), accuracies.values(), color=['skyblue', 'orange', 'green', 'red'])
plt.ylim(0, 1)
plt.ylabel("Accuracy")
plt.title("Comparison of Psoriasis Models Accuracy")
for i, v in enumerate(accuracies.values()):
    plt.text(i, v + 0.01, f"{v:.2f}", ha='center')
plt.show()
