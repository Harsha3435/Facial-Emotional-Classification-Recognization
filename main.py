"""
main.py — Unified entry point for the Emotion Detection project.

TRAIN MODE  →  Load dataset, train CNN, export .h5 + .tflite
    python main.py --train

RUN MODE    →  Load .tflite, start real-time webcam detection
    python main.py --run

Optional flags:
    --model   PATH   Override TFLite model path  (default: emotion_model.tflite)
    --camera  INT    Camera index                (default: 0)
    --image   PATH   Run on a single image file  (overrides --run webcam)
"""

import argparse
import os
import sys


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Emotion Detection — train a CNN or run real-time webcam inference.",
        formatter_class=argparse.RawTextHelpFormatter,
    )

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--train",
        action="store_true",
        help="Train CNN on dataset → emotion_model.h5 + emotion_model.tflite",
    )
    mode.add_argument(
        "--run",
        action="store_true",
        help="Run real-time webcam emotion detection using emotion_model.tflite",
    )

    parser.add_argument(
        "--model",
        default="emotion_model.tflite",
        metavar="PATH",
        help="Path to TFLite model file  (default: emotion_model.tflite)",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        metavar="INT",
        help="Camera device index  (default: 0)",
    )
    parser.add_argument(
        "--image",
        default=None,
        metavar="PATH",
        help="Run on a single image instead of webcam  (only used with --run)",
    )

    return parser.parse_args()


# ---------------------------------------------------------------------------
# TRAIN MODE
# ---------------------------------------------------------------------------

def do_train() -> None:
    print("=" * 60)
    print("  TRAIN MODE")
    print("  Dataset  : train/<emotion>/ folders")
    print("  Outputs  : emotion_model.h5   emotion_model.tflite")
    print("=" * 60)

    # Import here so TF is only loaded when needed
    import train as train_module
    train_module.main()


# ---------------------------------------------------------------------------
# RUN MODE
# ---------------------------------------------------------------------------

def do_run(model_path: str, camera_index: int, image_path: str | None) -> None:
    # Guard: model must exist
    if not os.path.exists(model_path):
        print(
            f"\n❌ TFLite model not found: {model_path}\n"
            "   Train the model first:\n"
            "       python main.py --train\n"
        )
        sys.exit(1)

    print("=" * 60)
    if image_path:
        print(f"  RUN MODE  (image: {image_path})")
    else:
        print(f"  RUN MODE  (webcam {camera_index})")
    print(f"  Model    : {model_path}")
    print("=" * 60)

    from webcam_emotion import PipelineConfig, run, run_on_image

    cfg = PipelineConfig(
        model_path         = model_path,
        camera_index       = camera_index,
        detection_interval = 1,
        face_min_neighbors = 7,
    )

    if image_path:
        run_on_image(image_path, cfg)
    else:
        run(cfg)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    args = parse_args()

    if args.train:
        do_train()

    elif args.run:
        do_run(
            model_path   = args.model,
            camera_index = args.camera,
            image_path   = args.image,
        )
