from tensorflow.keras.preprocessing.image import ImageDataGenerator

# -----------------------------
# 1️⃣ Training data augmentation
# -----------------------------
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    vertical_flip=True,
    brightness_range=[0.8,1.2],
    fill_mode='nearest'
)

# -----------------------------
# 2️⃣ Validation data - only rescale
# -----------------------------
valid_datagen = ImageDataGenerator(rescale=1./255)

# -----------------------------
# 3️⃣ Connect to directories
# -----------------------------
train_generator = train_datagen.flow_from_directory(
    r"C:\Users\adith\psoriasis_project\phase1\dataset\train",
    target_size=(224,224),
    batch_size=32,
    class_mode='categorical'
)

valid_generator = valid_datagen.flow_from_directory(
    r"C:\Users\adith\psoriasis_project\phase1\dataset\valid",
    target_size=(224,224),
    batch_size=32,
    class_mode='categorical'
)

# -----------------------------
# 4️⃣ Optional: test the generators
# -----------------------------
if __name__ == "__main__":
    batch_images, batch_labels = next(train_generator)
    print("Batch images shape:", batch_images.shape)
    print("Batch labels shape:", batch_labels.shape)
    print("Sample class indices from batch:", batch_labels[0])
