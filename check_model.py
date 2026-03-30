"""
check_model.py - Diagnostic script to test a .tflite emotion model on real dataset images.

Usage:
    python check_model.py

This helps determine whether Neutral bias is a MODEL problem or an INFERENCE problem.
If this script also predicts Neutral for every image → the model needs retraining.
If this looks correct but the webcam is wrong → it is a face crop / preprocessing mismatch.
"""

import os
import cv2
import numpy as np

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = os.path.join(BASE_DIR, "emotion_model.tflite")
TRAIN_DIR   = os.path.join(BASE_DIR, "train")
LABELS      = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
SAMPLES_PER_CLASS = 5   # how many images to test per class


def load_model():
    import tensorflow as tf
    interp = tf.lite.Interpreter(model_path=MODEL_PATH)
    interp.allocate_tensors()
    return interp, interp.get_input_details(), interp.get_output_details()


def preprocess(img_bgr):
    """Exact same pipeline as app.py inference."""
    gray    = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    clahe   = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray    = clahe.apply(gray)
    gray    = cv2.GaussianBlur(gray, (3, 3), 0)
    resized = cv2.resize(gray, (64, 64))
    norm    = resized.astype(np.float32) / 255.0
    return norm[np.newaxis, :, :, np.newaxis]   # shape (1,64,64,1)


def predict(interp, inp_det, out_det, tensor):
    interp.set_tensor(inp_det[0]["index"], tensor.astype(inp_det[0]["dtype"]))
    interp.invoke()
    probs = interp.get_tensor(out_det[0]["index"])[0]
    return probs


def main():
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model not found: {MODEL_PATH}")
        print("   Run python train.py first.")
        return

    print(f"Loading model: {MODEL_PATH}")
    interp, inp_det, out_det = load_model()
    print(f"   Input  shape : {inp_det[0]['shape']}  dtype={inp_det[0]['dtype']}")
    print(f"   Output shape : {out_det[0]['shape']}")
    print()

    # ── Print dataset distribution ────────────────────────────────────────────
    print("=" * 60)
    print("DATASET CLASS DISTRIBUTION")
    print("=" * 60)
    total = 0
    dist  = {}
    for cls in sorted(os.listdir(TRAIN_DIR)):
        p = os.path.join(TRAIN_DIR, cls)
        if not os.path.isdir(p):
            continue
        n = len([f for f in os.listdir(p) if f.lower().endswith((".jpg",".jpeg",".png"))])
        dist[cls] = n
        total += n
        print(f"  {cls:12s}: {n:5d} images")
    print(f"  {'TOTAL':12s}: {total:5d} images")
    print()

    # ── Per-class inference test ──────────────────────────────────────────────
    print("=" * 60)
    print("PER-CLASS INFERENCE TEST  (label order:", LABELS, ")")
    print("=" * 60)

    correct_total = 0
    tested_total  = 0

    for true_cls in sorted(os.listdir(TRAIN_DIR)):
        cls_dir = os.path.join(TRAIN_DIR, true_cls)
        if not os.path.isdir(cls_dir):
            continue

        files = [f for f in os.listdir(cls_dir)
                 if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        files = files[:SAMPLES_PER_CLASS]
        if not files:
            continue

        true_label = true_cls.capitalize()
        class_correct = 0

        print(f"\n── {true_cls.upper()} ──")
        for fname in files:
            path  = os.path.join(cls_dir, fname)
            img   = cv2.imread(path)
            if img is None:
                continue

            tensor    = preprocess(img)
            probs     = predict(interp, inp_det, out_det, tensor)
            pred_idx  = int(np.argmax(probs))
            pred_lbl  = LABELS[pred_idx]
            match     = "✓" if pred_lbl.lower() == true_cls.lower() else "✗"

            prob_str  = "  ".join(f"{l[:3]}:{p:.2f}" for l, p in zip(LABELS, probs))
            print(f"  {match} {fname[:30]:30s}  pred={pred_lbl:8s}  [{prob_str}]")

            if pred_lbl.lower() == true_cls.lower():
                class_correct += 1
            tested_total  += 1

        correct_total += class_correct
        pct = class_correct / len(files) * 100
        print(f"  → {true_cls} accuracy: {class_correct}/{len(files)} ({pct:.0f}%)")

    print()
    print("=" * 60)
    overall_pct = correct_total / tested_total * 100 if tested_total else 0
    print(f"OVERALL ACCURACY on sample: {correct_total}/{tested_total} ({overall_pct:.1f}%)")
    print("=" * 60)
    print()
    if overall_pct < 30:
        print("⚠️  DIAGNOSIS: Model accuracy is very low on training samples.")
        print("   This confirms the Neutral bias is a MODEL problem.")
        print("   ACTION: Run   python train.py   to retrain with the fixed pipeline.")
    elif overall_pct < 60:
        print("⚠️  DIAGNOSIS: Model is mediocre — partial Neutral bias detected.")
        print("   Retraining strongly recommended.")
    else:
        print("✅ DIAGNOSIS: Model looks reasonable on static images.")
        print("   If webcam still shows Neutral → check face crop quality in app.py.")


if __name__ == "__main__":
    main()
