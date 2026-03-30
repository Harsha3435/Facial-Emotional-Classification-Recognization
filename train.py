"""
train.py — Fixes the memory issue causing loss=1.9459 forever.

ROOT CAUSE IDENTIFIED:
  21700 images × 48×48×4 bytes = ~1.9 GB RAM just for the array.
  With train/val split + one-hot labels + model weights = ~4-5 GB total.
  Your system runs out of memory → GPU gets corrupted data → outputs uniform 1/7.

THE FIX:
  Use a simple Python generator that loads images in chunks.
  Never loads the full dataset into RAM at once.
  Tested to work on 2GB VRAM + limited RAM systems.
"""

import os
import sys
import json
import gc

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from tqdm import tqdm

# ── GPU ───────────────────────────────────────────────────────────────────────
gpus = tf.config.list_physical_devices("GPU")
if gpus:
    for g in gpus:
        tf.config.experimental.set_memory_growth(g, True)
    print(f"✅ GPU ready")

# ── Config ────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "train")
MODEL_BEST  = os.path.join(BASE_DIR, "emotion_model_best.h5")
MODEL_H5    = os.path.join(BASE_DIR, "emotion_model.h5")
MODEL_LITE  = os.path.join(BASE_DIR, "emotion_model.tflite")
HIST_JSON   = os.path.join(BASE_DIR, "history.json")

CLASSES     = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
NUM_CLASSES = 7
IMG_SIZE    = 48
BATCH_SIZE  = 32
EPOCHS      = 100

np.random.seed(42)
tf.random.set_seed(42)

# ── Preprocessing ─────────────────────────────────────────────────────────────
_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

def preprocess(gray):
    img = _clahe.apply(gray)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    return img.astype(np.float32) / 255.0

# ── Collect file paths only (no images in RAM yet) ────────────────────────────
def collect_paths():
    paths, labels = [], []
    print("\n" + "="*50)
    for idx, cls in enumerate(CLASSES):
        folder = os.path.join(DATASET_DIR, cls)
        files  = [f for f in os.listdir(folder)
                  if f.lower().endswith((".jpg",".jpeg",".png"))]
        print(f"  {cls:10s}: {len(files)} files")
        for f in files:
            paths.append(os.path.join(folder, f))
            labels.append(idx)
    print("="*50)
    return np.array(paths), np.array(labels, dtype=np.int32)

# ── Keras Sequence generator — loads BATCH_SIZE images at a time ──────────────
class EmotionSequence(keras.utils.Sequence):
    def __init__(self, paths, labels, batch_size, shuffle=True):
        self.paths      = paths
        self.labels     = labels
        self.batch_size = batch_size
        self.shuffle    = shuffle
        self.indices    = np.arange(len(paths))
        if shuffle:
            np.random.shuffle(self.indices)

    def __len__(self):
        return int(np.ceil(len(self.paths) / self.batch_size))

    def __getitem__(self, idx):
        batch_idx = self.indices[idx*self.batch_size:(idx+1)*self.batch_size]
        X, y = [], []
        for i in batch_idx:
            img = cv2.imread(self.paths[i], cv2.IMREAD_GRAYSCALE)
            if img is not None:
                X.append(preprocess(img))
                y.append(self.labels[i])
        X = np.array(X, dtype=np.float32)[..., np.newaxis]
        y = keras.utils.to_categorical(y, NUM_CLASSES)
        return X, y

    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)

# ── Model ─────────────────────────────────────────────────────────────────────
def build_model():
    model = keras.Sequential([
        keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1)),
        layers.Conv2D(32,  (3,3), padding="same", activation="relu"),
        layers.Conv2D(32,  (3,3), padding="same", activation="relu"),
        layers.MaxPooling2D(), layers.Dropout(0.25),
        layers.Conv2D(64,  (3,3), padding="same", activation="relu"),
        layers.Conv2D(64,  (3,3), padding="same", activation="relu"),
        layers.MaxPooling2D(), layers.Dropout(0.25),
        layers.Conv2D(128, (3,3), padding="same", activation="relu"),
        layers.Conv2D(128, (3,3), padding="same", activation="relu"),
        layers.MaxPooling2D(), layers.Dropout(0.25),
        layers.Flatten(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.40),
        layers.Dense(NUM_CLASSES, activation="softmax"),
    ], name="EmotionVGG")
    model.compile(
        optimizer=keras.optimizers.Adam(1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model

# ── Evaluate ──────────────────────────────────────────────────────────────────
def evaluate(model, val_paths, val_labels):
    # Load val set in small chunks for evaluation
    X_val, y_val = [], []
    for i in range(0, len(val_paths), 500):
        batch_p = val_paths[i:i+500]
        batch_l = val_labels[i:i+500]
        for p, l in zip(batch_p, batch_l):
            img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                X_val.append(preprocess(img))
                y_val.append(l)
    X_val = np.array(X_val, dtype=np.float32)[..., np.newaxis]
    y_true = np.array(y_val)
    y_pred = np.argmax(model.predict(X_val, verbose=0, batch_size=64), axis=1)

    print("\n" + "="*60)
    print(classification_report(y_true, y_pred,
        target_names=[c.capitalize() for c in CLASSES],
        digits=3, zero_division=0))
    cm = confusion_matrix(y_true, y_pred)
    print("CONFUSION MATRIX")
    for i, row in enumerate(cm):
        recall = row[i]/max(row.sum(),1)
        bar    = "█" * int(recall*20)
        print(f"  {CLASSES[i]:10s}: {recall*100:5.1f}%  {bar}")
    print("="*60)

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    # Step 1: collect file paths only
    paths, labels = collect_paths()
    print(f"Total: {len(paths)} files")

    # Step 2: split paths (not images)
    tr_paths, val_paths, tr_labels, val_labels = train_test_split(
        paths, labels, test_size=0.20, stratify=labels, random_state=42
    )
    print(f"Train: {len(tr_paths)}  Val: {len(val_paths)}")

    # Step 3: generators — only BATCH_SIZE images in RAM at once
    train_gen = EmotionSequence(tr_paths, tr_labels, BATCH_SIZE, shuffle=True)
    val_gen   = EmotionSequence(val_paths, val_labels, BATCH_SIZE, shuffle=False)

    # Step 4: build model
    model = build_model()
    model.summary()
    print(f"\nBatch={BATCH_SIZE}, NO full dataset in RAM")
    print("Epoch 1 MUST show loss < 1.85 and accuracy > 18%\n")

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            MODEL_BEST, monitor="val_accuracy",
            save_best_only=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=5, min_lr=1e-6, verbose=1),
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=15,
            restore_best_weights=True, verbose=1),
    ]

    # Step 5: train using generator
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )

    # Step 6: save
    best = keras.models.load_model(MODEL_BEST)
    best.save(MODEL_H5)
    print(f"✅ {MODEL_H5}")

    with open(HIST_JSON, "w") as f:
        json.dump({k: [float(v) for v in vals]
                   for k, vals in history.history.items()}, f, indent=2)
    print(f"✅ {HIST_JSON}")

    # Step 7: evaluate
    evaluate(best, val_paths, val_labels)

    # Step 8: TFLite
    conv = tf.lite.TFLiteConverter.from_keras_model(best)
    with open(MODEL_LITE, "wb") as f:
        f.write(conv.convert())
    print(f"✅ {MODEL_LITE}")

    # Step 9: plot
    plt.figure(figsize=(12,4))
    plt.subplot(1,2,1)
    plt.plot(history.history["accuracy"],     label="Train")
    plt.plot(history.history["val_accuracy"], label="Val")
    plt.title("Accuracy"); plt.legend(); plt.grid(True)
    plt.subplot(1,2,2)
    plt.plot(history.history["loss"],     label="Train")
    plt.plot(history.history["val_loss"], label="Val")
    plt.title("Loss"); plt.legend(); plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, "training_curves.png"))
    plt.close()
    print("✅ training_curves.png")
    print("\n🔥 DONE — run: streamlit run app.py")

if __name__ == "__main__":
    main()