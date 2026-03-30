"""
app.py — Real-Time Emotion Detection Dashboard
================================================

FIX: StreamlitDuplicateElementId
  Root cause: graph_ph.plotly_chart(fig) without key= causes Streamlit to
  auto-generate a key from the figure content hash. Each frame the probabilities
  change → different hash → different auto-key → Streamlit sees a "new" element
  in the same placeholder → DuplicateElementId.

  Fix: Use an incrementing counter stored in session_state as the key.
  Every frame gets a unique key: "live_chart_1", "live_chart_2", etc.
  This tells Streamlit to REPLACE the element, not create a new one.

Preprocessing: CLAHE(2.0,8×8) → GaussianBlur(3,3) → resize(48,48) → /255
EMA alpha: 0.35  |  Inference: every INFER_EVERY=2 frames
"""

import os, json, time
import cv2, numpy as np
import streamlit as st
import plotly.graph_objects as go
import tensorflow as tf
from tensorflow import keras
from PIL import Image

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
MODEL_H5     = os.path.join(BASE_DIR, "emotion_model_best.h5")
MODEL_TFLITE = os.path.join(BASE_DIR, "emotion_model.tflite")
HISTORY_JSON = os.path.join(BASE_DIR, "history.json")
STOP_FLAG    = os.path.join(BASE_DIR, ".stop_camera")

CLASSES = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
EMOJIS  = {
    "angry":"😠","disgust":"🤢","fear":"😨",
    "happy":"😄","neutral":"😐","sad":"😢","surprise":"😲",
}
COLORS = {
    "angry":"#e74c3c","disgust":"#9b59b6","fear":"#3498db",
    "happy":"#2ecc71","neutral":"#95a5a6","sad":"#2980b9","surprise":"#e67e22",
}

IMG_SIZE       = 48
EMA_ALPHA      = 0.35
INFER_EVERY    = 2
BUFFER_SIZE    = 15
CONF_THRESHOLD = 0.50
STABLE_FRAMES  = 5
GRAPH_CONF_MIN = 0.70
WARMUP_FRAMES  = 5
GRAPH_EVERY    = 3

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Real-Time Emotion Detection",
    page_icon="🎭",
    layout="centered",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html,body,[class*="css"]{ font-family:'Inter',sans-serif; }
.stApp{ background:#0d1117; }
.block-container{ max-width:1080px; padding:1.5rem 2rem 3rem; }
[data-testid="stSidebar"]{
    background:linear-gradient(180deg,#0d1117 0%,#161b22 100%);
    border-right:1px solid #21262d;
}
.sec{ font-size:.68rem;font-weight:700;letter-spacing:.16em;
      color:#484f58;text-transform:uppercase;margin:1rem 0 .4rem; }
.dom{ border-radius:14px;border:2px solid;padding:1rem;text-align:center;
      margin-bottom:8px;background:rgba(0,0,0,.25); }
.dom .dt{ font-size:.58rem;font-weight:700;letter-spacing:.2em;
          text-transform:uppercase;color:#484f58; }
.dom .de{ font-size:3.2rem;line-height:1.1;display:block; }
.dom .dn{ font-size:1.6rem;font-weight:800; }
.dom .dc{ font-size:.76rem;color:#8b949e;margin-top:3px; }
.bdg{ display:flex;align-items:center;gap:10px;padding:10px 14px;
      border-radius:10px;border:1px solid;margin-bottom:8px;background:rgba(0,0,0,.2); }
.bdg .be{ font-size:1.5rem; }
.bdg .bn{ font-size:.92rem;font-weight:700; }
.bdg .bc{ font-size:.72rem;color:#8b949e; }
.br{ display:flex;align-items:center;gap:6px;margin-bottom:5px; }
.bl{ font-size:.72rem;color:#8b949e;width:66px;flex-shrink:0; }
.bw{ background:#21262d;border-radius:5px;overflow:hidden;height:6px;flex:1; }
.bf{ height:6px;border-radius:5px;transition:width .12s ease; }
.mbox{ background:#161b22;border:1px solid #21262d;border-radius:10px;
       padding:10px;text-align:center; }
.mbox .ml{ font-size:.62rem;color:#484f58;text-transform:uppercase;letter-spacing:.07em; }
.mbox .mv{ font-size:1.2rem;font-weight:700;color:#e6edf3; }
.rcard{ background:linear-gradient(135deg,#161b22,#1c2128);border:1px solid;
        border-radius:16px;padding:2rem;text-align:center;
        box-shadow:0 0 30px rgba(124,131,253,.10); }
.pill-live{ display:inline-block;padding:3px 12px;
    background:rgba(46,160,67,.15);border:1px solid rgba(46,160,67,.4);
    border-radius:20px;color:#3fb950;font-size:.7rem;font-weight:700; }
.pill-idle{ display:inline-block;padding:3px 12px;
    background:rgba(110,118,129,.1);border:1px solid #30363d;
    border-radius:20px;color:#6e7681;font-size:.7rem; }
.div{ border-top:1px solid #21262d;margin:10px 0; }
.acc{ color:#7c83fd; }
div.stButton>button{ width:100%;border-radius:8px;font-weight:600;
                     font-size:.88rem;padding:.5rem 0; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────────────────────────────────────
_D = {
    "camera_on":    False,
    "frame_count":  0,
    "chart_key":    0,          # ← incremented every chart render (THE FIX)
    "ema_probs":    [1/7]*7,
    "pred_buffer":  [],
    "last_emotion": None,
    "last_conf":    None,
    "last_probs":   None,
    "display_probs":[1/7]*7,
    "stable_emotion":None,
    "stable_count": 0,
}
for k, v in _D.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ─────────────────────────────────────────────────────────────────────────────
# STOP FLAG
# ─────────────────────────────────────────────────────────────────────────────
def _set_stop():
    try: open(STOP_FLAG, "w").write("stop")
    except: pass

def _clear_stop():
    try:
        if os.path.exists(STOP_FLAG): os.remove(STOP_FLAG)
    except: pass

def _stop_requested():
    return os.path.exists(STOP_FLAG)

# ─────────────────────────────────────────────────────────────────────────────
# CAMERA
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource
def _open_camera() -> cv2.VideoCapture:
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    for _ in range(WARMUP_FRAMES): cap.read()
    return cap

def get_camera() -> cv2.VideoCapture:
    cap = _open_camera()
    if not cap.isOpened(): raise RuntimeError("webcam unavailable")
    return cap

def release_camera():
    try:    _open_camera().release()
    except: pass
    _open_camera.clear()

# ─────────────────────────────────────────────────────────────────────────────
# MODEL + DETECTOR
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="🔄 Loading model …")
def load_model():
    if os.path.exists(MODEL_H5):
        return keras.models.load_model(MODEL_H5), "keras"
    if os.path.exists(MODEL_TFLITE):
        interp = tf.lite.Interpreter(model_path=MODEL_TFLITE)
        interp.allocate_tensors()
        return interp, "tflite"
    return None, None

@st.cache_resource
def load_detector():
    return cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING — identical to train.py
# ─────────────────────────────────────────────────────────────────────────────
_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

def preprocess(crop: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    g = _clahe.apply(g)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    g = cv2.resize(g, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return (g.astype(np.float32) / 255.0)[np.newaxis, :, :, np.newaxis]

# ─────────────────────────────────────────────────────────────────────────────
# INFERENCE
# ─────────────────────────────────────────────────────────────────────────────
def infer(model, mtype: str, inp: np.ndarray) -> np.ndarray:
    if mtype == "keras":
        return model.predict(inp, verbose=0)[0]
    i0 = model.get_input_details()[0]["index"]
    o0 = model.get_output_details()[0]["index"]
    model.set_tensor(i0, inp); model.invoke()
    return model.get_tensor(o0)[0]

# ─────────────────────────────────────────────────────────────────────────────
# FACE DETECTION
# ─────────────────────────────────────────────────────────────────────────────
def largest_face(gray, det):
    ff = det.detectMultiScale(gray, 1.1, 5, minSize=(40, 40),
                              flags=cv2.CASCADE_SCALE_IMAGE)
    return None if len(ff) == 0 else tuple(max(ff, key=lambda r: r[2]*r[3]))

def hex_bgr(h: str):
    h = h.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)

# ─────────────────────────────────────────────────────────────────────────────
# CAPTURE + INFER
# ─────────────────────────────────────────────────────────────────────────────
def capture_frame(model, mtype, det) -> np.ndarray | None:
    try:    cap = get_camera()
    except: return None

    ok, frame = cap.read()
    if not ok: return None

    fc      = st.session_state.frame_count + 1
    display = frame.copy()
    gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    face    = largest_face(gray, det)
    ema     = np.array(st.session_state.ema_probs, dtype=np.float32)

    if face is not None and fc % INFER_EVERY == 0:
        x, y, w, h = face
        y1, y2 = max(0, y), min(frame.shape[0], y+h)
        x1, x2 = max(0, x), min(frame.shape[1], x+w)
        crop = frame[y1:y2, x1:x2]
        if crop.size > 0:
            raw = infer(model, mtype, preprocess(crop))
            ema = EMA_ALPHA * raw + (1 - EMA_ALPHA) * ema
            st.session_state.ema_probs = ema.tolist()

            buf = st.session_state.pred_buffer
            buf.append(ema.tolist())
            if len(buf) > BUFFER_SIZE: buf.pop(0)
            st.session_state.pred_buffer = buf

            avg  = np.mean(buf, axis=0)
            conf = float(avg.max())
            votes = np.bincount([int(np.argmax(v)) for v in buf], minlength=7)
            mi, ai = int(np.argmax(votes)), int(np.argmax(avg))
            top = CLASSES[mi if mi == ai else ai]

            if conf >= CONF_THRESHOLD:
                st.session_state.last_emotion = top
                st.session_state.last_conf    = conf
                st.session_state.last_probs   = avg.tolist()

            if top == st.session_state.stable_emotion:
                st.session_state.stable_count += 1
            else:
                st.session_state.stable_emotion = top
                st.session_state.stable_count   = 1

            if ((st.session_state.stable_count >= STABLE_FRAMES
                    or conf >= GRAPH_CONF_MIN) and conf >= CONF_THRESHOLD):
                st.session_state.display_probs = avg.tolist()

    # Bounding box
    if face is not None:
        x, y, w, h = face
        y1, y2 = max(0, y), min(frame.shape[0], y+h)
        x1, x2 = max(0, x), min(frame.shape[1], x+w)
        ci  = int(np.argmax(ema)); cls = CLASSES[ci]; cv = float(ema[ci])
        col = hex_bgr(COLORS[cls])
        lbl = f"{cls.upper()} {cv*100:.0f}%"
        cv2.rectangle(display, (x1, y1), (x2, y2), col, 2)
        (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, .65, 2)
        cv2.rectangle(display, (x1, y1-th-12), (x1+tw+8, y1), col, -1)
        cv2.putText(display, lbl, (x1+4, y1-4),
                    cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)

    # FPS display
    cv2.putText(display, f"FPS: {int(1/(time.time()-getattr(capture_frame,'_t',time.time()-0.04)+0.001))}",
                (10, 26), cv2.FONT_HERSHEY_SIMPLEX, .55, (124, 131, 253), 2)
    capture_frame._t = time.time()

    st.session_state.frame_count = fc
    return cv2.cvtColor(display, cv2.COLOR_BGR2RGB)

# ─────────────────────────────────────────────────────────────────────────────
# PLOTLY FIGURES
# ─────────────────────────────────────────────────────────────────────────────
def prob_fig(probs, vertical=False) -> go.Figure:
    bc = [COLORS[c] for c in CLASSES]
    if vertical:
        fig = go.Figure(go.Bar(
            x=[c.capitalize() for c in CLASSES], y=list(probs),
            marker=dict(color=bc, line=dict(width=0)),
            text=[f"{p*100:.1f}%" for p in probs], textposition="outside",
            textfont=dict(color="#c9d1d9", size=10),
        ))
        fig.update_layout(
            yaxis=dict(range=[0, 1.15], tickformat=".0%",
                       gridcolor="rgba(255,255,255,.04)", color="#484f58"),
            xaxis=dict(color="#c9d1d9", showgrid=False),
            margin=dict(l=5, r=5, t=20, b=5), height=255,
        )
    else:
        fig = go.Figure(go.Bar(
            x=list(probs), y=CLASSES, orientation="h",
            marker=dict(color=bc, line=dict(width=0)),
            text=[f"{p*100:.1f}%" for p in probs], textposition="outside",
            textfont=dict(color="#c9d1d9", size=10),
            hovertemplate="%{y}: %{x:.3f}<extra></extra>",
        ))
        fig.update_layout(
            xaxis=dict(range=[0, 1.18], tickformat=".0%",
                       gridcolor="rgba(255,255,255,.04)", color="#484f58"),
            yaxis=dict(color="#c9d1d9", automargin=True, showgrid=False),
            margin=dict(l=0, r=62, t=6, b=6), height=230,
        )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#c9d1d9", family="Inter"),
    )
    return fig

def hist_fig(history: dict) -> go.Figure:
    eps = list(range(1, len(history.get("accuracy", [])) + 1))
    fig = go.Figure()
    for tr, vl, c1, c2, lbl, ax in [
        ("accuracy","val_accuracy","#7c83fd","#a5b4fc","Acc","y"),
        ("loss","val_loss","#f87171","#fb923c","Loss","y2"),
    ]:
        if tr in history:
            fig.add_trace(go.Scatter(x=eps, y=history[tr], name=f"Train {lbl}",
                                     line=dict(color=c1, width=2), yaxis=ax))
        if vl in history:
            fig.add_trace(go.Scatter(x=eps, y=history[vl], name=f"Val {lbl}",
                                     line=dict(color=c2, width=2, dash="dash"), yaxis=ax))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#c9d1d9", family="Inter"),
        legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", x=0, y=1.12,
                    font=dict(size=11)),
        xaxis=dict(title="Epoch", gridcolor="rgba(255,255,255,.04)", color="#484f58"),
        yaxis=dict(title="Accuracy", range=[0, 1],
                   gridcolor="rgba(255,255,255,.04)", color="#484f58"),
        yaxis2=dict(title="Loss", overlaying="y", side="right",
                    showgrid=False, color="#484f58"),
        margin=dict(l=5, r=5, t=30, b=5), height=290,
    )
    return fig

# ─────────────────────────────────────────────────────────────────────────────
# HTML RENDERERS
# ─────────────────────────────────────────────────────────────────────────────
def h_dominant(em: str, cf: float) -> str:
    c = COLORS.get(em, "#7c83fd"); e = EMOJIS.get(em, "🎭")
    return (f'<div class="dom" style="border-color:{c};box-shadow:0 0 24px {c}33;">'
            f'<div class="dt">Detected Emotion</div>'
            f'<span class="de">{e}</span>'
            f'<div class="dn" style="color:{c};">{em.upper()}</div>'
            f'<div class="dc">{cf*100:.1f}% confidence</div></div>')

def h_badge(em: str, cf: float) -> str:
    c = COLORS.get(em, "#7c83fd"); e = EMOJIS.get(em, "🎭")
    return (f'<div class="bdg" style="border-color:{c}55;">'
            f'<span class="be">{e}</span><div>'
            f'<div class="bn" style="color:{c};">{em.upper()}</div>'
            f'<div class="bc">{cf*100:.1f}% · EMA α={EMA_ALPHA}</div>'
            f'</div></div>')

def h_bars(probs) -> str:
    out = ""
    for i, cls in enumerate(CLASSES):
        pct = int(probs[i] * 100)
        out += (f'<div class="br"><span class="bl">{EMOJIS[cls]} {cls}</span>'
                f'<div class="bw"><div class="bf" '
                f'style="width:{pct}%;background:{COLORS[cls]};"></div>'
                f'</div></div>')
    return out

def render_predictions(ph, em, cf, probs):
    if em is None:
        ph.markdown("<div style='color:#484f58;padding:1.5rem;text-align:center;'>"
                    "👁 Point your face at the camera…</div>",
                    unsafe_allow_html=True)
    else:
        ph.markdown(h_dominant(em, cf) + h_badge(em, cf) + h_bars(probs),
                    unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# UPLOAD HANDLER
# ─────────────────────────────────────────────────────────────────────────────
def handle_upload(uploaded, model, mtype, detector):
    pil  = Image.open(uploaded).convert("RGB")
    bgr  = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    face = largest_face(gray, detector)

    probs = None; found = False
    if face is not None:
        x, y, w, h = face
        crop = bgr[max(0,y):min(bgr.shape[0],y+h), max(0,x):min(bgr.shape[1],x+w)]
        if crop.size > 0:
            probs = infer(model, mtype, preprocess(crop)); found = True
            ti  = int(np.argmax(probs)); col = hex_bgr(COLORS[CLASSES[ti]])
            bgr = bgr.copy()
            lbl = f"{CLASSES[ti].upper()} {probs[ti]*100:.0f}%"
            cv2.rectangle(bgr, (x, y), (x+w, y+h), col, 2)
            (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, .65, 2)
            cv2.rectangle(bgr, (x, y-th-12), (x+tw+8, y), col, -1)
            cv2.putText(bgr, lbl, (x+4, y-4),
                        cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)

    c1, c2 = st.columns(2)
    with c1:
        st.image(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), use_container_width=True)
    with c2:
        if found and probs is not None:
            top = CLASSES[int(np.argmax(probs))]; cf = float(probs.max())
            st.markdown(h_dominant(top, cf) + h_badge(top, cf) + h_bars(probs),
                        unsafe_allow_html=True)
            st.plotly_chart(prob_fig(probs), use_container_width=True,
                            key="upload_chart")
        else:
            st.warning("⚠️ No face detected. Try a clearer, well-lit photo.")

# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def main():
    model, mtype = load_model()
    detector     = load_detector()

    if model is None:
        st.error(f"❌ **No model found.**\n\n"
                 f"Expected `{MODEL_H5}` or `{MODEL_TFLITE}`.\n\n"
                 "Run `python train.py` first.")
        st.stop()

    # ── SIDEBAR ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("""
        <div style='text-align:center;padding:.3rem 0 .7rem;'>
            <span style='font-size:2.2rem;'>🎭</span>
            <div style='color:#e6edf3;font-size:1.05rem;font-weight:700;'>Emotion AI</div>
            <div style='color:#484f58;font-size:.74rem;'>7-class CNN · Real-time</div>
        </div>""", unsafe_allow_html=True)

        st.markdown('<div class="div"></div><div class="sec">Camera</div>',
                    unsafe_allow_html=True)

        if st.button("▶ Start Camera",
                     disabled=st.session_state.camera_on,
                     use_container_width=True):
            _clear_stop()
            st.session_state.update({
                "camera_on":True, "frame_count":0, "chart_key":0,
                "ema_probs":[1/7]*7, "pred_buffer":[],
                "last_emotion":None, "last_conf":None, "last_probs":None,
                "display_probs":[1/7]*7, "stable_emotion":None, "stable_count":0,
            })
            st.rerun()

        # Stop button — always enabled, writes flag file
        st.button("⏹ Stop Camera",
                  disabled=False,
                  on_click=_set_stop,
                  use_container_width=True)

        st.markdown(
            '<span class="pill-live">● Live</span>'
            if st.session_state.camera_on else
            '<span class="pill-idle">○ Idle</span>',
            unsafe_allow_html=True)

        st.markdown('<div class="div"></div><div class="sec">Upload</div>',
                    unsafe_allow_html=True)
        uploaded = st.file_uploader("img", type=["jpg","jpeg","png","bmp","webp"],
                                    label_visibility="collapsed")

        st.markdown('<div class="div"></div><div class="sec">Model</div>',
                    unsafe_allow_html=True)
        st.markdown(f"""
        <div style='font-size:.74rem;color:#484f58;line-height:2.1;'>
            Format: <span class="acc">{mtype.upper()}</span><br>
            Classes: <span class="acc">7</span><br>
            Input: <span class="acc">48×48×1</span><br>
            EMA α: <span class="acc">{EMA_ALPHA}</span><br>
            Infer/N: <span class="acc">{INFER_EVERY} fr</span>
        </div>""", unsafe_allow_html=True)

        st.markdown('<div class="div"></div><div class="sec">Classes</div>',
                    unsafe_allow_html=True)
        for cls in CLASSES:
            st.markdown(f"<span style='color:{COLORS[cls]};font-size:.78rem;'>"
                        f"{EMOJIS[cls]} {cls.capitalize()}</span>",
                        unsafe_allow_html=True)

    # ── TITLE ─────────────────────────────────────────────────────────────────
    st.markdown("""
    <div style='margin-bottom:1rem;'>
        <h1 style='color:#e6edf3;font-size:1.8rem;font-weight:700;margin:0;'>
            🎭 Real-Time Emotion Detection
        </h1>
        <p style='color:#484f58;font-size:.85rem;margin:.2rem 0 0;'>
            VGG-style CNN &nbsp;·&nbsp; CLAHE+GaussianBlur &nbsp;·&nbsp;
            EMA α=0.35 &nbsp;·&nbsp; Haar Cascade
        </p>
    </div>""", unsafe_allow_html=True)

    # ── UPLOAD ────────────────────────────────────────────────────────────────
    if uploaded is not None:
        st.markdown("### 🖼️ Image Prediction")
        handle_upload(uploaded, model, mtype, detector)
        st.markdown("---")

    # ── LIVE SECTION ──────────────────────────────────────────────────────────
    @st.fragment
    def _live():
        cam_col, pred_col = st.columns([3, 2], gap="medium")

        with cam_col:
            st.markdown('<div class="sec">📷 Live Feed</div>', unsafe_allow_html=True)
            feed_ph = st.empty()

        with pred_col:
            st.markdown('<div class="sec">🧠 Predictions</div>', unsafe_allow_html=True)
            pred_ph = st.empty()

        st.markdown('<div class="sec">📊 Live Probability Graph</div>',
                    unsafe_allow_html=True)
        graph_ph = st.empty()

        # ── IDLE ──────────────────────────────────────────────────────────────
        if not st.session_state.camera_on:
            feed_ph.markdown("""
            <div style='background:#161b22;border:1px dashed #30363d;
                        border-radius:10px;padding:4.5rem 2rem;text-align:center;'>
                <div style='font-size:3rem;'>📷</div>
                <div style='color:#484f58;margin-top:.5rem;font-size:.84rem;'>
                    Click <b style='color:#7c83fd;'>▶ Start Camera</b> to begin
                </div>
            </div>""", unsafe_allow_html=True)

            em = st.session_state.last_emotion
            if em:
                cf   = st.session_state.last_conf
                prbs = np.array(st.session_state.display_probs)
                render_predictions(pred_ph, em, cf, prbs)
                graph_ph.plotly_chart(prob_fig(prbs), use_container_width=True,
                                      key="idle_graph")
            return

        # ── LIVE LOOP ─────────────────────────────────────────────────────────
        try:
            get_camera()
        except RuntimeError:
            feed_ph.error("❌ Cannot open webcam.")
            st.session_state.camera_on = False
            release_camera()
            return

        while st.session_state.camera_on:

            # Check stop flag (written by Stop button on_click)
            if _stop_requested():
                _clear_stop()
                st.session_state.camera_on = False
                release_camera()
                break

            rgb = capture_frame(model, mtype, detector)
            if rgb is None:
                feed_ph.error("❌ Cannot read from webcam.")
                st.session_state.camera_on = False
                release_camera()
                break

            # 1. Video frame
            feed_ph.image(rgb, channels="RGB", use_container_width=True)

            # 2. Prediction panel (HTML — no widget IDs)
            render_predictions(
                pred_ph,
                st.session_state.last_emotion,
                st.session_state.last_conf,
                np.array(st.session_state.display_probs),
            )

            # 3. Probability chart — THE FIX:
            #    Increment chart_key every render so each call gets a unique key.
            #    "live_chart_1", "live_chart_2", ... never repeat.
            #    Streamlit replaces the element in graph_ph each time.
            fc = st.session_state.frame_count
            if fc % GRAPH_EVERY == 0:
                st.session_state.chart_key += 1
                graph_ph.plotly_chart(
                    prob_fig(np.array(st.session_state.display_probs)),
                    use_container_width=True,
                    key=f"live_chart_{st.session_state.chart_key}",  # ← THE FIX
                )

            time.sleep(1/30)

    _live()

    # ── FINAL RESULT ──────────────────────────────────────────────────────────
    if (not st.session_state.camera_on
            and st.session_state.last_emotion is not None
            and uploaded is None):
        em    = st.session_state.last_emotion
        cf    = st.session_state.last_conf
        prbs  = np.array(st.session_state.last_probs)
        color = COLORS.get(em, "#7c83fd")
        emoji = EMOJIS.get(em, "🎭")

        st.markdown("---\n### 🏆 Session Result")
        r1, r2 = st.columns(2, gap="medium")
        with r1:
            st.markdown(f"""
            <div class="rcard" style="border-color:{color}55;">
                <div style="font-size:4rem;margin-bottom:.3rem;">{emoji}</div>
                <div style="color:{color};font-size:1.8rem;font-weight:800;">{em.upper()}</div>
                <div style="color:#8b949e;font-size:.85rem;margin-top:.4rem;">
                    Confidence <b style='color:#e6edf3;'>{cf*100:.1f}%</b></div>
                <div style="color:#30363d;font-size:.68rem;margin-top:.4rem;">
                    EMA α={EMA_ALPHA} · raw softmax</div>
            </div>""", unsafe_allow_html=True)
        with r2:
            st.plotly_chart(prob_fig(prbs, vertical=True),
                            use_container_width=True, key="result_chart")

        cols = st.columns(7)
        for i, (cls, p) in enumerate(zip(CLASSES, prbs)):
            with cols[i]:
                st.markdown(f"""
                <div style='text-align:center;padding:6px 1px;'>
                    <div style='font-size:1.2rem;'>{EMOJIS[cls]}</div>
                    <div style='font-size:.6rem;color:#484f58;'>{cls}</div>
                    <div style='font-size:.86rem;font-weight:700;color:{COLORS[cls]};'>
                        {p*100:.1f}%</div>
                </div>""", unsafe_allow_html=True)

    # ── TRAINING HISTORY ──────────────────────────────────────────────────────
    st.markdown("---\n### 📈 Training History")
    if os.path.exists(HISTORY_JSON):
        with open(HISTORY_JSON) as f:
            h = json.load(f)
        st.plotly_chart(hist_fig(h), use_container_width=True, key="history_chart")
        if "val_accuracy" in h and h["val_accuracy"]:
            m1, m2, m3, m4 = st.columns(4)
            for col, lbl, val in [
                (m1, "Best Val Acc",  f"{max(h['val_accuracy'])*100:.1f}%"),
                (m2, "Best Val Loss", f"{min(h.get('val_loss',[99])):.4f}"),
                (m3, "Total Epochs",  str(len(h["val_accuracy"]))),
                (m4, "Final Val Acc", f"{h['val_accuracy'][-1]*100:.1f}%"),
            ]:
                with col:
                    st.markdown(f'<div class="mbox"><div class="ml">{lbl}</div>'
                                f'<div class="mv">{val}</div></div>',
                                unsafe_allow_html=True)
    else:
        st.info("📂 `history.json` not found — run `python train.py` first.")

    st.markdown("""
    <div style='text-align:center;color:#21262d;font-size:.68rem;
                margin-top:2rem;border-top:1px solid #161b22;padding-top:1.2rem;'>
        Real-Time Emotion Detection · VGG-style CNN · 7 classes ·
        CLAHE+GaussianBlur · Haar Cascade · EMA α=0.35
    </div>""", unsafe_allow_html=True)


if __name__ == "__main__":
    main()