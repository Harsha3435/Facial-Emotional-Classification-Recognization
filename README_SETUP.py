# Emotion Detection — GPU Training Project
# ==========================================
#
# Folder Structure:
#
# H:\train using GPU\
# ├── dataset\
# │   └── train\
# │       ├── angry\
# │       ├── disgust\
# │       ├── fear\
# │       ├── happy\
# │       ├── neutral\
# │       ├── sad\
# │       └── surprise\
# ├── train.py          ← main training script
# ├── verify_gpu.py     ← GPU check
# ├── emotion_model.h5      (generated after training)
# └── emotion_model.tflite  (generated after training)
#
# ──────────────────────────────────────────
# STEP 1 — Uninstall conflicting packages
# ──────────────────────────────────────────
# Run in your terminal (one command):
#
#   pip uninstall -y tensorflow tensorflow-cpu tensorflow-intel tensorflow-gpu keras torch torchvision torchaudio opencv-python opencv-python-headless
#
# ──────────────────────────────────────────
# STEP 2 — Install GPU-compatible TF stack
# ──────────────────────────────────────────
#   pip install tensorflow==2.13.0
#   pip install keras==2.13.1
#   pip install numpy matplotlib scikit-learn pillow tqdm
#
# ──────────────────────────────────────────
# STEP 3 — Install image processing
# ──────────────────────────────────────────
#   pip install opencv-python imgaug
#
# ──────────────────────────────────────────
# STEP 4 — Verify GPU
# ──────────────────────────────────────────
#   python verify_gpu.py
#
# ──────────────────────────────────────────
# STEP 5 — Train
# ──────────────────────────────────────────
#   python train.py
#
# ──────────────────────────────────────────
# Outputs
# ──────────────────────────────────────────
# emotion_model.h5       — Keras saved model
# emotion_model.tflite   — TFLite (input:1x48x48x1, output:1x7)
# training_curves.png    — Accuracy/Loss plot
