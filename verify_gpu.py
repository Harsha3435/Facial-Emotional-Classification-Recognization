"""
verify_gpu.py — Confirm TensorFlow GPU detection
Run: python verify_gpu.py
"""

import tensorflow as tf

print("=" * 50)
print(f"TensorFlow version : {tf.__version__}")
print(f"Keras version      : {tf.keras.__version__}")
print("=" * 50)

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"\n✅ GPU DETECTED — {len(gpus)} device(s) found:")
    for gpu in gpus:
        print(f"   {gpu}")
    # Enable memory growth to avoid OOM
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print("\nMemory growth enabled on all GPUs.")
else:
    print("\n❌ No GPU detected. Training will use CPU.")

print("=" * 50)
