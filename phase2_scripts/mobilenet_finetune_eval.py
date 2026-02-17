import os, pickle, math
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

# -----------------------------
# Paths
# -----------------------------
train_dir = r"C:\Users\adith\psoriasis_project\phase1\dataset\train"
val_dir   = r"C:\Users\adith\psoriasis_project\phase1\dataset\valid"
model_path   = r"C:\Users\adith\psoriasis_project\phase2_models\mobilenet_finetuned.h5"
history_path = r"C:\Users\adith\psoriasis_project\phase2_models\mobilenet_history.pkl"

# -----------------------------
# Image size / batch
# -----------------------------
IMG_SIZE   = (256, 256)   # a bit larger than 224 gives a small boost
BATCH_SIZE = 32

# -----------------------------
# Data generators with stronger augments
# -----------------------------
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=25,
    width_shift_range=0.05,
    height_shift_range=0.05,
    zoom_range=0.2,
    shear_range=0.05,
    brightness_range=(0.8, 1.2),
    channel_shift_range=15,
    horizontal_flip=True,
    fill_mode="nearest"
)
val_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    train_dir, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode="categorical")
val_gen = val_datagen.flow_from_directory(
    val_dir, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode="categorical", shuffle=False)

num_classes = train_gen.num_classes

# -----------------------------
# Compute class weights (handles imbalance)
# -----------------------------
# counts per class from generator
train_counts = {cls:0 for cls in train_gen.class_indices.keys()}
for cls_name, idx in train_gen.class_indices.items():
    cls_dir = os.path.join(train_dir, cls_name)
    train_counts[cls_name] = sum(len(files) for _, _, files in os.walk(cls_dir))

total = sum(train_counts.values())
class_weight = {}
for cls_name, idx in train_gen.class_indices.items():
    # inverse frequency
    class_weight[idx] = total / (num_classes * train_counts[cls_name])

print("Class indices:", train_gen.class_indices)
print("Train counts:", train_counts)
print("Class weight:", class_weight)

# -----------------------------
# Build model
# -----------------------------
base = MobileNetV2(weights="imagenet", include_top=False, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
base.trainable = False  # Stage 1: freeze

x = base.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.35)(x)
out = Dense(num_classes, activation="softmax")(x)
model = Model(base.input, out)

model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="categorical_crossentropy",
              metrics=["accuracy"])

ckpt = ModelCheckpoint(model_path, monitor="val_accuracy", mode="max", save_best_only=True, verbose=1)
early = EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=1)
rlrop = ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1)

# -----------------------------
# Stage 1: train head
# -----------------------------
EPOCHS1 = 12
hist1 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS1,
    class_weight=class_weight,
    callbacks=[ckpt, early, rlrop],
    verbose=1
)

# -----------------------------
# Stage 2: unfreeze top layers and fine-tune with low LR
# -----------------------------
# Unfreeze last ~60 layers (tweak if needed)
for layer in base.layers[-60:]:
    layer.trainable = True

model.compile(optimizer=tf.keras.optimizers.Adam(2e-5),  # very low LR for fine-tuning
              loss="categorical_crossentropy",
              metrics=["accuracy"])

EPOCHS2 = 15
hist2 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS2,
    class_weight=class_weight,
    callbacks=[ckpt, early, rlrop],
    verbose=1
)

# -----------------------------
# Save combined history
# -----------------------------
history_all = {}
for k, v in hist1.history.items():
    history_all[k] = v + hist2.history.get(k, [])
with open(history_path, "wb") as f:
    pickle.dump(history_all, f)
print(f"✅ Model saved at: {model_path}")
print(f"✅ Training history saved at: {history_path}")
