"""
diagnose.py — Run this to find why the model is stuck at loss=1.9459

Run: python diagnose.py
"""
import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "train")
CLASSES     = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
IMG_SIZE    = 48

_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

def preprocess(gray):
    img = _clahe.apply(gray)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    return img.astype(np.float32) / 255.0

print("=" * 60)
print("STEP 1: Check 3 sample images from each class")
print("=" * 60)
all_means = []
for cls in CLASSES:
    path  = os.path.join(DATASET_DIR, cls)
    files = [f for f in os.listdir(path) if f.lower().endswith((".jpg",".png",".jpeg"))][:3]
    means = []
    for f in files:
        img = cv2.imread(os.path.join(path, f), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            p = preprocess(img)
            means.append(p.mean())
    avg = np.mean(means) if means else 0
    all_means.append(avg)
    print(f"  {cls:10s}: mean pixel = {avg:.4f}  (should differ between classes)")

print(f"\n  Overall std between class means: {np.std(all_means):.4f}")
if np.std(all_means) < 0.01:
    print("  ⚠️  WARNING: All classes have nearly identical pixel distributions!")
    print("  This means your images may all look the same to the model.")
else:
    print("  ✅ Classes have different pixel distributions — data looks OK")

print("\n" + "=" * 60)
print("STEP 2: Quick 3-epoch training test WITHOUT augmentation")
print("=" * 60)

# Load 100 images per class
X, y = [], []
for idx, cls in enumerate(CLASSES):
    path  = os.path.join(DATASET_DIR, cls)
    files = [f for f in os.listdir(path) if f.lower().endswith((".jpg",".png",".jpeg"))][:100]
    for f in files:
        img = cv2.imread(os.path.join(path, f), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            X.append(preprocess(img))
            y.append(idx)

X = np.array(X, dtype=np.float32)[..., np.newaxis]
y = np.array(y, dtype=np.int32)
y_cat = keras.utils.to_categorical(y, 7)

print(f"  Loaded {len(X)} images  shape={X.shape}")
print(f"  X min={X.min():.3f}  max={X.max():.3f}  mean={X.mean():.3f}")

# Tiny model
model = keras.Sequential([
    keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1)),
    layers.Conv2D(32, (3,3), padding="same", activation="relu"),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dense(7, activation="softmax"),
])
model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)

print("\n  Training tiny model for 5 epochs (NO augmentation):")
print("  If loss drops below 1.9, your data is fine.")
print("  If loss stays at 1.946, your images are corrupted or all identical.\n")

history = model.fit(X, y_cat, epochs=5, batch_size=32, validation_split=0.2, verbose=1)

final_acc = history.history["accuracy"][-1]
final_loss = history.history["loss"][-1]

print(f"\n{'='*60}")
if final_loss < 1.90:
    print(f"✅ GOOD: Loss dropped to {final_loss:.4f} — data is fine!")
    print("   The full training script has a bug. Use the new train.py below.")
elif final_acc > 0.20:
    print(f"✅ LEARNING: accuracy={final_acc:.3f} — model can learn from your data")
    print("   Issue is in the full training pipeline, not the data.")
else:
    print(f"❌ BAD: Loss={final_loss:.4f} accuracy={final_acc:.3f}")
    print("   Model cannot learn from your data at all.")
    print("   Possible causes:")
    print("   1. Images are all the same / corrupted")
    print("   2. Labels don't match images (all same class in wrong folder)")
    print("   3. Preprocessing is producing all-zero or all-same tensors")
    print(f"{'='*60}")

print("\nSTEP 3: Check one actual image visually")
for cls in CLASSES[:1]:
    path  = os.path.join(DATASET_DIR, cls)
    files = [f for f in os.listdir(path) if f.lower().endswith((".jpg",".png",".jpeg"))]
    img   = cv2.imread(os.path.join(path, files[0]), cv2.IMREAD_GRAYSCALE)
    p     = preprocess(img)
    print(f"  {cls} sample: shape={p.shape} min={p.min():.3f} max={p.max():.3f} mean={p.mean():.3f}")
    if p.max() - p.min() < 0.05:
        print("  ❌ Image is nearly blank after preprocessing!")
    else:
        print("  ✅ Image has valid pixel range")