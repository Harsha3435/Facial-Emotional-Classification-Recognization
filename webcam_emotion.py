"""
webcam_emotion.py — Real-time webcam emotion detection pipeline.

Uses a TFLite emotion model produced by train.py.

Usage (standalone):
    python webcam_emotion.py

Usage (via main.py):
    python main.py --run [--model emotion_model.tflite] [--camera 0]
"""

from __future__ import annotations

import logging
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("emotion_pipeline")

# ---------------------------------------------------------------------------
# Load TFLite interpreter
# ---------------------------------------------------------------------------

try:
    import tflite_runtime.interpreter as tflite
    Interpreter = tflite.Interpreter
    logger.info("Using tflite_runtime")
except ImportError:
    try:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter
        logger.info("Using tensorflow.lite")
    except ImportError:
        sys.exit("❌ Run: pip install tensorflow")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class PipelineConfig:
    """All tuneable settings in one place."""

    # Camera
    camera_index: int = 0
    frame_width: int  = 640
    frame_height: int = 480

    # Model
    model_path: str = "emotion_model.tflite"

    # Processing
    detection_interval: int = 2   # Run inference every N frames (raise to 2-3 on slow HW)

    # Face detector tuning
    face_scale_factor: float = 1.15
    face_min_neighbors: int  = 5
    face_min_size: tuple     = (60, 60)

    # Display colours (BGR)
    colour_fps:        tuple = (50,  220, 50)
    colour_sidebar_bg: tuple = (15,  15,  15)
    colour_divider:    tuple = (60,  60,  60)

    # Emotion colours (BGR)
    emotion_colours: dict = field(default_factory=lambda: {
        "happy":    (0,   200, 100),
        "sad":      (180,  60,  40),
        "angry":    (30,   30, 220),
        "fear":     (180,   0, 180),
        "surprise": (0,   200, 220),
        "disgust":  (40,  140,  40),
        "contempt": (100,  80,  60),
        "neutral":  (100, 100, 100),
        "unknown":  (80,   80,  80),
        "error":    (0,     0, 200),
    })

    # Sidebar
    sidebar_width: int = 180

    # Output recording (set path to enable, e.g. "output.mp4")
    record_output: Optional[str] = None
    record_fps: float = 20.0


# ---------------------------------------------------------------------------
# Prediction Stabilizer  (one instance per face slot)
# ---------------------------------------------------------------------------

class EmotionStabilizer:
    """
    Combines four stabilization techniques to prevent flickering:

    1. Rolling window (N=15 frames)  — collects raw EMA scores,
       then uses MODE (most-frequent winner) as the candidate emotion.
    2. Confidence threshold (0.55)   — ignores predictions where
       the smoothed confidence is below the threshold.
    3. Debounce / hysteresis (K=5)   — candidate must win 5
       consecutive ticks before the displayed label actually changes.
    4. EMA on raw scores (α=0.20)    — low-pass filter per class;
       very responsive to genuine expression changes but ignores
       single-frame noise.
    """

    N_WINDOW   = 15     # rolling window length
    CONF_MIN   = 0.55   # minimum smoothed confidence to accept
    K_DEBOUNCE = 5      # consecutive ticks needed to switch label
    EMA_ALPHA  = 0.20   # EMA weight for new raw frame (lower = smoother)

    def __init__(self, n_classes: int, labels: list[str]) -> None:
        self.n_classes = n_classes
        self.labels    = labels
        # EMA score vector, initialised to uniform prior
        self._ema_scores  = np.full(n_classes, 1.0 / n_classes, dtype=np.float32)
        # Rolling window of winner indices (for mode voting)
        self._window: list[int] = []
        # Debounce state
        self._candidate   = None   # emotion currently accumulating count
        self._consec      = 0      # consecutive frames with same candidate
        self._locked_label= None   # currently displayed (stable) label
        self._locked_conf = 0.0    # stable confidence
        self._locked_scores = np.full(n_classes, 1.0 / n_classes, dtype=np.float32)

    def update(self, raw_scores: list[float]) -> tuple[str, float, list[float]]:
        """
        Call once per inference frame.
        Returns (stable_emotion, stable_confidence, smoothed_scores_for_display).
        """
        raw = np.array(raw_scores, dtype=np.float32)

        # ── Step 4: EMA on raw scores (α=0.20) ──────────────────────────────
        self._ema_scores = self.EMA_ALPHA * raw + (1 - self.EMA_ALPHA) * self._ema_scores
        ema = self._ema_scores

        # ── Step 1: Rolling window + mode voting ────────────────────────────
        winner_this_frame = int(np.argmax(ema))
        self._window.append(winner_this_frame)
        if len(self._window) > self.N_WINDOW:
            self._window.pop(0)  # drop oldest
        # Mode = most frequent winner in the window
        counts     = np.bincount(self._window, minlength=self.n_classes)
        mode_idx   = int(np.argmax(counts))
        mode_label = self.labels[mode_idx]

        # ── Step 2: Confidence threshold (0.55) ─────────────────────────────
        mode_conf = float(ema[mode_idx])
        if mode_conf < self.CONF_MIN:
            # Not confident enough — keep previous stable output unchanged
            return (self._locked_label or "Uncertain",
                    self._locked_conf,
                    self._locked_scores.tolist())

        # ── Step 3: Debounce / hysteresis (K=5 consecutive ticks) ───────────
        if mode_label == self._candidate:
            self._consec += 1
        else:
            # New candidate — reset counter
            self._candidate = mode_label
            self._consec    = 1

        if self._consec >= self.K_DEBOUNCE:
            # Candidate has been stable long enough — update locked output
            self._locked_label  = mode_label
            self._locked_conf   = mode_conf
            self._locked_scores = ema.copy()

        if self._locked_label is None:
            # Not yet locked — show Uncertain while warming up
            return "Uncertain", mode_conf, ema.tolist()

        return self._locked_label, self._locked_conf, self._locked_scores.tolist()


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------

@dataclass
class FaceDetection:
    bbox: tuple[int, int, int, int]   # x, y, w, h
    emotion: str       = "unknown"
    confidence: float  = 0.0
    scores: list[float] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Model wrapper
# ---------------------------------------------------------------------------

class EmotionPipeline:
    """Loads tflite model + OpenCV face detector, runs inference."""

    EMOTION_LABELS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]

    def __init__(self, config: PipelineConfig) -> None:
        self.cfg = config
        self._load_models()
        # One stabilizer per face slot (index 0 = largest/primary face)
        self._stabilizers: dict[int, EmotionStabilizer] = {}

    def _load_models(self) -> None:
        logger.info("Loading emotion model: %s", self.cfg.model_path)
        if not os.path.exists(self.cfg.model_path):
            sys.exit(
                f"❌ Model not found: {self.cfg.model_path}\n"
                "   Run training first:  python main.py --train"
            )

        self._interpreter = Interpreter(model_path=self.cfg.model_path)
        self._interpreter.allocate_tensors()
        self._input_details  = self._interpreter.get_input_details()
        self._output_details = self._interpreter.get_output_details()
        self._input_dtype    = self._input_details[0]['dtype']
        logger.info("Emotion model ready.  Input: %s   Output: %s",
                    self._input_details[0]['shape'].tolist(),
                    self._output_details[0]['shape'].tolist())

        logger.info("Loading face detector (Haar cascade)...")
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._face_cascade = cv2.CascadeClassifier(cascade_path)
        logger.info("Face detector ready.")

    def process_frame(self, frame: np.ndarray) -> list[FaceDetection]:
        fh, fw = frame.shape[:2]

        # ── Downscale for faster Haar cascade detection ───────────────────
        detect_scale = 0.5
        small = cv2.resize(frame, (int(fw * detect_scale), int(fh * detect_scale)))
        gray_small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        # NOTE: no equalizeHist — keeps pixel statistics closer to training

        raw_faces_small = self._face_cascade.detectMultiScale(
            gray_small,
            scaleFactor  = self.cfg.face_scale_factor,
            minNeighbors = self.cfg.face_min_neighbors,
            minSize      = self.cfg.face_min_size,
        )

        if len(raw_faces_small) == 0:
            return []

        # Scale boxes back to original resolution
        inv = 1.0 / detect_scale
        raw_faces = np.array([[int(x*inv), int(y*inv), int(w*inv), int(h*inv)]
                               for (x, y, w, h) in raw_faces_small])

        faces = self._nms(raw_faces)

        # ── Only process the largest face (best accuracy + speed) ─────────
        if len(faces) > 1:
            faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)[:1]

        # Pre-compute grayscale once at full resolution
        gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Apply CLAHE here before prediction (increases contrast on the face)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray_full = clahe.apply(gray_full)
        # Slight Gaussian blur to reduce noise
        gray_full = cv2.GaussianBlur(gray_full, (3, 3), 0)

        detections: list[FaceDetection] = []
        for (x, y, w, h) in faces:
            # ── Add crop padding ────────────────────────────────────────────
            pad_w = int(w * 0.20)
            pad_h = int(h * 0.20)
            
            x1 = max(0,  x - pad_w)
            y1 = max(0,  y - pad_h)
            x2 = min(fw, x + w + pad_w)
            y2 = min(fh, y + h + pad_h)

            face_roi = gray_full[y1:y2, x1:x2]
            if face_roi.size == 0:
                continue

            emotion, confidence, scores = self._predict_emotion(face_roi)

            # ── All 4 stabilization techniques applied via EmotionStabilizer ─
            slot = len(detections)
            if slot not in self._stabilizers:
                self._stabilizers[slot] = EmotionStabilizer(
                    n_classes=len(self.EMOTION_LABELS),
                    labels=self.EMOTION_LABELS,
                )
            stable_emotion, stable_conf, smooth_scores = \
                self._stabilizers[slot].update(scores)

            detections.append(FaceDetection(
                bbox=(x, y, w, h),
                emotion=stable_emotion,
                confidence=stable_conf,
                scores=smooth_scores,   # sidebar shows smoothed, not raw
            ))
        return detections


    def _stable_emotion(self, slot: int, candidate: str, confidence: float, required_frames: int = 3) -> str:
        if not hasattr(self, '_label_counter'):
            self._label_counter = {}
            self._label_locked  = {}
            self._lock_time     = {}
            
        now = time.time()
        
        # Fallback refresh if locked on same emotion for > 2 seconds
        if slot in self._lock_time and (now - self._lock_time[slot]) > 2.0:
            self._label_locked[slot] = candidate
            self._lock_time[slot] = now
            self._label_counter[slot] = {"label": candidate, "count": 1}
            return candidate

        entry = self._label_counter.get(slot, {"label": candidate, "count": 0})
        
        # Allow instant override if confidence is extremely high
        if confidence > 0.65 and candidate != entry["label"]:
            entry["label"] = candidate
            entry["count"] = required_frames

        if entry["label"] == candidate:
            entry["count"] += 1
        else:
            entry = {"label": candidate, "count": 1}
            
        self._label_counter[slot] = entry
        
        if entry["count"] >= required_frames:
            if self._label_locked.get(slot) != candidate:
                self._lock_time[slot] = now
            self._label_locked[slot] = candidate
            
        return self._label_locked.get(slot, candidate)

    @staticmethod
    def _nms(faces, overlap_thresh: float = 0.4):
        if len(faces) == 0:
            return []
        boxes = np.array([[x, y, x+w, y+h] for (x, y, w, h) in faces], dtype=float)
        areas = (boxes[:,2]-boxes[:,0]) * (boxes[:,3]-boxes[:,1])
        order = areas.argsort()[::-1]
        keep  = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(boxes[i,0], boxes[order[1:],0])
            yy1 = np.maximum(boxes[i,1], boxes[order[1:],1])
            xx2 = np.minimum(boxes[i,2], boxes[order[1:],2])
            yy2 = np.minimum(boxes[i,3], boxes[order[1:],3])
            inter = np.maximum(0, xx2-xx1) * np.maximum(0, yy2-yy1)
            iou   = inter / (areas[i] + areas[order[1:]] - inter)
            order = order[1:][iou < overlap_thresh]
        return [faces[k] for k in keep]

    def _predict_emotion(self, face_gray: np.ndarray):
        # ── Preprocessing MUST match training exactly ─────────────────────
        # train.py: grayscale → resize(64,64) → /255.0. Shape: [1,64,64,1] 
        resized = cv2.resize(face_gray, (48, 48))
        norm    = resized.astype(np.float32) / 255.0
        inp     = norm[np.newaxis, :, :, np.newaxis].astype(self._input_dtype)

        self._interpreter.set_tensor(self._input_details[0]['index'], inp)
        self._interpreter.invoke()
        scores     = self._interpreter.get_tensor(self._output_details[0]['index'])[0]
        
        # Determine emotion matching labels strictly
        top_idx    = int(np.argmax(scores))
        emotion    = self.EMOTION_LABELS[top_idx]
        confidence = float(scores[top_idx])

        # ── Debug: print raw scores every inference call ──────────────────
        if logger.isEnabledFor(logging.DEBUG):
            score_str = "  ".join(
                f"{lbl}:{sc:.2f}" for lbl, sc in zip(self.EMOTION_LABELS, scores)
            )
            logger.debug("Scores — %s", score_str)
        else:
            # Print to stdout at INFO level so user sees it without --debug flag
            lines = ["\nScores:"]
            for lbl, sc in zip(self.EMOTION_LABELS, scores):
                bar   = "█" * int(sc * 30)
                lines.append(f"  {lbl:<10} {sc:.3f}  {bar}")
            # Use \r to overwrite in-place so it doesn't flood the terminal
            print("\033[8A" + "\n".join(lines), end="", flush=True)

        return emotion, confidence, scores.tolist()


# ---------------------------------------------------------------------------
# Renderer
# ---------------------------------------------------------------------------

class FrameRenderer:
    """Pure rendering helpers — no model state."""

    EMOTION_LABELS = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
    CORNER_LEN     = 16
    CORNER_TH      = 3

    def __init__(self, config: PipelineConfig) -> None:
        self.cfg = config

    def draw(self, frame: np.ndarray, detections: list[FaceDetection], fps: float) -> np.ndarray:
        canvas = frame.copy()
        fh, fw = canvas.shape[:2]
        sw     = self.cfg.sidebar_width
        sx     = fw - sw

        overlay = canvas.copy()
        cv2.rectangle(overlay, (sx, 0), (fw, fh), self.cfg.colour_sidebar_bg, -1)
        cv2.addWeighted(overlay, 0.80, canvas, 0.20, 0, canvas)
        cv2.line(canvas, (sx, 0), (sx, fh), self.cfg.colour_divider, 1)

        cv2.putText(canvas, "EMOTION SCORES", (sx + 8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 200, 200), 1)
        cv2.line(canvas, (sx + 8, 30), (fw - 8, 30), self.cfg.colour_divider, 1)

        for i, det in enumerate(detections):
            self._draw_face(canvas, det, sx)
            if i == 0:
                self._draw_sidebar(canvas, det, sx, fw)

        if not detections:
            cv2.putText(canvas, "No face detected", (sx + 10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (100, 100, 100), 1)

        self._draw_hud(canvas, detections, fps, fh, fw, sx)
        return canvas

    def _draw_face(self, canvas: np.ndarray, det: FaceDetection, sidebar_x: int) -> None:
        x, y, w, h = det.bbox
        color      = self.cfg.emotion_colours.get(det.emotion, (200, 200, 200))
        cl         = self.CORNER_LEN
        ct         = self.CORNER_TH

        cv2.rectangle(canvas, (x, y), (x+w, y+h), color, 1)

        for (cx, cy, dx, dy) in [(x, y, 1, 1), (x+w, y, -1, 1),
                                  (x, y+h, 1, -1), (x+w, y+h, -1, -1)]:
            cv2.line(canvas, (cx, cy), (cx + dx*cl, cy), color, ct)
            cv2.line(canvas, (cx, cy), (cx, cy + dy*cl), color, ct)

        label      = f"{det.emotion}  {det.confidence*100:.0f}%"
        font       = cv2.FONT_HERSHEY_SIMPLEX
        scale      = 0.65
        thick      = 2
        (lw, lh), base = cv2.getTextSize(label, font, scale, thick)
        by         = max(y - 8, lh + base + 6)
        pad        = 5
        cv2.rectangle(canvas,
                      (x, by - lh - base - pad),
                      (x + lw + pad*2, by + pad - 2),
                      color, -1)
        cv2.putText(canvas, label, (x + pad, by - base),
                    font, scale, (0, 0, 0), thick)

    def _draw_sidebar(self, canvas: np.ndarray, det: FaceDetection,
                      sx: int, fw: int) -> None:
        if not det.scores:
            return

        y0      = 42
        row_h   = 28
        bar_max = fw - sx - 16
        font    = cv2.FONT_HERSHEY_SIMPLEX

        for i, (label, score) in enumerate(zip(self.EMOTION_LABELS, det.scores)):
            yy     = y0 + i * row_h
            color  = self.cfg.emotion_colours.get(label, (180, 180, 180))
            is_top = (label == det.emotion)

            cv2.rectangle(canvas, (sx+8, yy), (fw-8, yy+14), (45, 45, 45), -1)

            bw = max(0, int(score * bar_max))
            bar_color = color if is_top else tuple(int(c*0.45) for c in color)
            if bw > 0:
                cv2.rectangle(canvas, (sx+8, yy), (sx+8+bw, yy+14), bar_color, -1)

            if is_top:
                cv2.rectangle(canvas, (sx+8, yy), (fw-8, yy+14), color, 1)

            txt_col = (255,255,255) if is_top else (120,120,120)
            cv2.putText(canvas, label,              (sx+10, yy+11),
                        font, 0.40, txt_col, 1)
            cv2.putText(canvas, f"{score*100:.1f}%", (fw-52,  yy+11),
                        font, 0.40, txt_col, 1)

    def _draw_hud(self, canvas, detections, fps, fh, fw, sx):
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(canvas, f"FPS: {fps:.1f}", (10, 28),
                    font, 0.65, self.cfg.colour_fps, 2)
        cv2.putText(canvas, f"Faces: {len(detections)}", (10, 54),
                    font, 0.55, (180, 180, 60), 1)
        cv2.putText(canvas, "Q = Quit   S = Save", (10, fh - 12),
                    font, 0.45, (120, 120, 120), 1)


# ---------------------------------------------------------------------------
# Optional video writer
# ---------------------------------------------------------------------------

def _make_writer(config: PipelineConfig, frame_size: tuple) -> Optional[cv2.VideoWriter]:
    if not config.record_output:
        return None
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    path   = str(Path(config.record_output).resolve())
    writer = cv2.VideoWriter(path, fourcc, config.record_fps, frame_size)
    if not writer.isOpened():
        logger.error("Could not open VideoWriter at %s", path)
        return None
    logger.info("Recording to: %s", path)
    return writer


# ---------------------------------------------------------------------------
# Image mode
# ---------------------------------------------------------------------------

def run_on_image(image_path: str, config: PipelineConfig) -> None:
    logger.info("Image mode: %s", image_path)
    frame = cv2.imread(image_path)
    if frame is None:
        sys.exit(f"❌ Cannot open image: {image_path}")

    pipeline   = EmotionPipeline(config)
    renderer   = FrameRenderer(config)
    detections = pipeline.process_frame(frame)

    if not detections:
        logger.warning("No faces detected — running on full frame.")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        em, conf, scores = pipeline._predict_emotion(gray)
        print(f"\n🎯 Emotion: {em}  ({conf*100:.1f}%)")
        for label, sc in zip(EmotionPipeline.EMOTION_LABELS, scores):
            bar = "█" * int(sc * 35)
            print(f"   {label:<10} {sc*100:5.1f}%  {bar}")
    else:
        canvas = renderer.draw(frame, detections, fps=0.0)
        out_path = "emotion_result.jpg"
        cv2.imwrite(out_path, canvas)
        logger.info("Saved result to: %s", out_path)
        cv2.imshow("Emotion Detection — press any key to close", canvas)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# Main webcam loop
# ---------------------------------------------------------------------------

def run(config: Optional[PipelineConfig] = None) -> None:
    if config is None:
        config = PipelineConfig()

    pipeline = EmotionPipeline(config)
    renderer = FrameRenderer(config)

    cap = cv2.VideoCapture(config.camera_index)
    if not cap.isOpened():
        logger.critical("Cannot open camera index %d", config.camera_index)
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  config.frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.frame_height)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    logger.info("Camera: %dx%d", actual_w, actual_h)

    writer      = _make_writer(config, (actual_w, actual_h))
    frame_count = 0
    prev_time   = time.perf_counter()
    fps         = 0.0
    cached_detections: list[FaceDetection] = []

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.warning("Frame read failed — retrying...")
                time.sleep(0.05)
                continue

            frame_count += 1
            if frame_count % config.detection_interval == 0:
                cached_detections = pipeline.process_frame(frame)

            now       = time.perf_counter()
            fps       = 1.0 / max(now - prev_time, 1e-9)
            prev_time = now

            canvas = renderer.draw(frame, cached_detections, fps)

            if writer is not None:
                writer.write(canvas)

            cv2.imshow("Emotion Pipeline  [Q=quit  S=save]", canvas)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q')):
                logger.info("Quit.")
                break
            elif key in (ord('s'), ord('S')):
                fname = f"emotion_snapshot_{int(time.time())}.jpg"
                cv2.imwrite(fname, canvas)
                logger.info("Snapshot: %s", fname)

    except KeyboardInterrupt:
        logger.info("Interrupted.")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        logger.info("Resources released. Goodbye.")


# ---------------------------------------------------------------------------
# Entry point (standalone usage)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    cfg = PipelineConfig(
        camera_index       = 0,
        detection_interval = 1,
        face_min_neighbors = 7,
    )

    if len(sys.argv) > 1:
        run_on_image(sys.argv[1], cfg)
    else:
        run(cfg)
