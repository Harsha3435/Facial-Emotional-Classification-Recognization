"""
update_app.py — Complete real-time emotion detection Streamlit dashboard.
All fixes applied: CAP_DSHOW, locked graph, throttled updates, strict argmax,
CLAHE preprocessing, 20% face padding, final result display.

Run:
    streamlit run update_app.py
"""

from __future__ import annotations
import json, os, time
import cv2
import numpy as np
import plotly.graph_objects as go
import streamlit as st

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Emotion Detection",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .stApp { background-color: #0d1117; }
  #MainMenu, footer, header { visibility: hidden; }
  .sec { font-size:.75rem; font-weight:700; letter-spacing:.12em;
         text-transform:uppercase; color:#7c83fd; margin-bottom:.4rem; }
  .result-card { background:#161b22; border:1px solid #30363d;
                 border-radius:14px; padding:2rem; text-align:center; margin:.8rem 0; }
  hr.thin { border-color:#30363d; margin:.6rem 0; }
  .live  { color:#3fb950; font-weight:700; }
  .idle  { color:#8b949e; }
</style>
""", unsafe_allow_html=True)

# ─── Constants ────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH   = os.path.join(BASE_DIR, "emotion_model.tflite")
HISTORY_PATH = os.path.join(BASE_DIR, "history.json")

LABELS  = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
COLORS  = {"Angry":"#ff4d4d","Disgust":"#4caf50","Fear":"#9c27b0",
           "Happy":"#ffd600","Neutral":"#78909c","Sad":"#42a5f5","Surprise":"#ff9800"}
EMOJIS  = {"Angry":"😠","Disgust":"🤢","Fear":"😨",
           "Happy":"😊","Neutral":"😐","Sad":"😢","Surprise":"😲"}

# Plotly config — no zoom/pan/drag, toolbar hidden; hover tooltip kept
CHART_CFG = {"staticPlot": False, "displayModeBar": False, "scrollZoom": False}

INFER_EVERY  = 2    # run model every N frames
CHART_EVERY  = 5    # update graph every N frames
DETECT_SCALE = 0.5  # Haar runs on half-resolution

# ─── Cached resource loaders (run once per server process) ────────────────────
@st.cache_resource
def load_model(path):
    if not os.path.exists(path):
        return None, None, None
    try:
        import tensorflow as tf
        interp = tf.lite.Interpreter(model_path=path)
        interp.allocate_tensors()
        print(f"[MODEL] Loaded  input={interp.get_input_details()[0]['shape']}")
        return interp, interp.get_input_details(), interp.get_output_details()
    except Exception as e:
        print(f"[MODEL] Error: {e}")
        return None, None, None

@st.cache_resource
def load_cascade():
    return cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

# ── Camera lives in a @cache_resource holder so it survives st.rerun() ────────
# cv2.VideoCapture is NOT serialisable and cannot be stored in session_state.
class _Cam:
    cap: cv2.VideoCapture | None = None

@st.cache_resource
def _cam_box() -> _Cam:
    return _Cam()

def cam_open() -> bool:
    b = _cam_box()
    if b.cap is not None and b.cap.isOpened():
        return True
    # CAP_DSHOW = Windows DirectShow — avoids the 10-second init lag
    b.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not b.cap.isOpened():
        print("[CAM] ERROR — cannot open camera")
        b.cap = None
        return False
    b.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    b.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    b.cap.set(cv2.CAP_PROP_FPS, 30)
    print("[CAM] Camera started")
    return True

def cam_read():
    b = _cam_box()
    if b.cap is None or not b.cap.isOpened():
        return False, None
    ret, frame = b.cap.read()
    if not ret:
        print("[CAM] Frame read failed")
    return ret, frame

def cam_release():
    b = _cam_box()
    if b.cap is not None:
        b.cap.release()
        b.cap = None
        print("[CAM] Camera stopped")

@st.cache_data
def load_history(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f), True
    n   = 20; t = np.linspace(0, 1, n); rng = np.random.default_rng(0)
    return {"accuracy":     (0.40+0.46*(1-np.exp(-4*t))   +rng.normal(0,.008,n)).clip(0,1).tolist(),
            "val_accuracy": (0.35+0.44*(1-np.exp(-3.5*t)) +rng.normal(0,.012,n)).clip(0,1).tolist(),
            "loss":         (1.95*np.exp(-3*t)+0.20        +rng.normal(0,.010,n)).clip(0).tolist(),
            "val_loss":     (2.10*np.exp(-2.5*t)+0.30      +rng.normal(0,.015,n)).clip(0).tolist()}, False

# ─── Inference ────────────────────────────────────────────────────────────────
def run_inference(frame, interp, inp_det, out_det, cascade):
    fh, fw = frame.shape[:2]
    small  = cv2.resize(frame, (int(fw*DETECT_SCALE), int(fh*DETECT_SCALE)))
    grey_s = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    faces  = cascade.detectMultiScale(grey_s, 1.15, 5, minSize=(30,30))
    if len(faces) == 0:
        return None
    inv   = 1.0/DETECT_SCALE
    faces = [[int(v*inv) for v in f] for f in faces]
    x, y, w, h = max(faces, key=lambda f: f[2]*f[3])
    if w < 40 or h < 40:
        return None
    # 20 % padding so eyes + chin are fully inside
    pw, ph = int(w*.20), int(h*.20)
    x1,y1  = max(0,x-pw), max(0,y-ph)
    x2,y2  = min(fw,x+w+pw), min(fh,y+h+ph)
    crop   = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    # Preprocessing — MUST match training exactly
    gray   = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    clahe  = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    gray   = clahe.apply(gray)
    gray   = cv2.GaussianBlur(gray, (3,3), 0)
    res    = cv2.resize(gray, (64,64))
    norm   = res.astype(np.float32)/255.0
    tensor = norm[np.newaxis,:,:,np.newaxis].astype(inp_det[0]["dtype"])
    # TFLite inference — strict argmax, NO threshold, NO fallback
    interp.set_tensor(inp_det[0]["index"], tensor)
    interp.invoke()
    probs  = interp.get_tensor(out_det[0]["index"])[0]
    scores = probs.tolist()
    top    = int(np.argmax(probs))
    lbl    = LABELS[top]
    conf   = float(probs[top])
    print(f"[INFER] {lbl}({conf*100:.1f}%)  raw={[f'{s:.3f}' for s in scores]}")
    return lbl, conf, scores, (x, y, w, h)

# ─── Plotly builders ──────────────────────────────────────────────────────────
def _layout(height, extra=None):
    d = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
             margin=dict(l=5,r=55,t=8,b=8), height=height,
             showlegend=False, dragmode=False)   # dragmode=False → no pan/drag
    if extra:
        d.update(extra)
    return d

def make_live_chart(scores, top):
    colors = [COLORS.get(l,"#7c83fd") for l in LABELS]
    fig = go.Figure(go.Bar(
        x=scores, y=LABELS, orientation="h",
        marker_color=colors,
        marker_line=dict(
            color=["white" if l==top else "rgba(0,0,0,0)" for l in LABELS],
            width=[2 if l==top else 0 for l in LABELS]),
        text=[f"{s*100:.1f}%" for s in scores],
        textposition="outside",
        textfont=dict(color="white", size=11),
    ))
    fig.update_layout(**_layout(285))
    # fixedrange=True → scroll/pinch zoom disabled on both axes
    fig.update_xaxes(range=[0,1], showgrid=False, zeroline=False,
                     showticklabels=False, fixedrange=True)
    fig.update_yaxes(showgrid=False, tickfont=dict(color="#c8cdd6",size=12),
                     fixedrange=True)
    # transition duration=0 → bar updates are instant, not animated/flickery
    fig.update_layout(transition={"duration": 0})
    return fig

def make_final_chart(scores, top):
    colors = [COLORS.get(l,"#7c83fd") if l==top else "rgba(80,80,80,.45)"
              for l in LABELS]
    fig = go.Figure(go.Bar(
        x=LABELS, y=scores,
        marker_color=colors,
        marker_line=dict(
            color=["white" if l==top else "rgba(0,0,0,0)" for l in LABELS],
            width=[2 if l==top else 0 for l in LABELS]),
        text=[f"{s*100:.1f}%" for s in scores],
        textposition="outside",
        textfont=dict(color="white", size=12),
    ))
    fig.update_layout(**_layout(340))
    fig.update_yaxes(range=[0, max(scores)*1.3 if scores else 1],
                     showgrid=False, zeroline=False, showticklabels=False,
                     fixedrange=True)
    fig.update_xaxes(showgrid=False, tickfont=dict(color="#c8cdd6",size=13),
                     fixedrange=True)
    return fig

def make_hist_chart(h):
    epochs = list(range(1, len(h.get("accuracy",[]))+1))
    fig = go.Figure()
    for key, color, dash, lbl in [
        ("accuracy","#7c83fd","solid","Train Acc"),
        ("val_accuracy","#00e5ff","dash","Val Acc"),
        ("loss","#ff6b6b","solid","Train Loss"),
        ("val_loss","#ffd166","dash","Val Loss"),
    ]:
        vals = h.get(key,[])
        if vals:
            fig.add_trace(go.Scatter(x=epochs,y=vals,name=lbl,
                mode="lines", line=dict(color=color,width=2,dash=dash)))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(18,20,32,.5)",
        margin=dict(l=10,r=10,t=10,b=10), height=210,
        legend=dict(font=dict(color="#c8cdd6",size=11), bgcolor="rgba(0,0,0,0)",
                    orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(title="Epoch",color="#6b7280",gridcolor="#1f2535",showgrid=True),
        yaxis=dict(color="#6b7280",gridcolor="#1f2535",showgrid=True),
    )
    return fig

# ─── Session-state defaults (set once; never reset) ───────────────────────────
for k, v in {"running":False,"frame_count":0,
             "last_emotion":None,"last_conf":None,
             "last_scores":None,"last_bbox":None,
             "last_chart_ts":0.0}.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ─── Load resources ───────────────────────────────────────────────────────────
interp, inp_det, out_det   = load_model(MODEL_PATH)
cascade                    = load_cascade()
history, has_real           = load_history(HISTORY_PATH)
model_ok                   = interp is not None

# ─── Header ───────────────────────────────────────────────────────────────────
st.markdown("<h1 style='text-align:center;color:#7c83fd;font-size:1.9rem;"
            "margin-bottom:.1rem'>🎭 Emotion Detection Dashboard</h1>",
            unsafe_allow_html=True)
st.markdown("<p style='text-align:center;color:#6b7280;font-size:.82rem;"
            "margin-top:0'>Real-time · TFLite + OpenCV · Windows CAP_DSHOW</p>",
            unsafe_allow_html=True)

if not model_ok:
    st.error(f"❌ Model not found: `{MODEL_PATH}` — run `python train.py` first.")

st.markdown("<hr class='thin'>", unsafe_allow_html=True)

# ─── Control buttons ──────────────────────────────────────────────────────────
bc1, bc2, bc3 = st.columns([1,1,3])
with bc1:
    start_btn = st.button("▶ Start Camera", use_container_width=True, type="primary",
                          disabled=not model_ok or st.session_state.running)
with bc2:
    stop_btn  = st.button("⏹ Stop Camera",  use_container_width=True,
                          disabled=not st.session_state.running)
with bc3:
    if st.session_state.running:
        st.markdown("<span class='live'>● LIVE</span>", unsafe_allow_html=True)
    elif st.session_state.last_emotion:
        st.markdown("<span class='idle'>◼ STOPPED — result shown below</span>",
                    unsafe_allow_html=True)
    else:
        st.markdown("<span class='idle'>◼ IDLE</span>", unsafe_allow_html=True)

if start_btn:
    if cam_open():
        st.session_state.running     = True
        st.session_state.frame_count = 0
    else:
        st.error("❌ Cannot open webcam — check it is connected and not used by another app.")
    st.rerun()

if stop_btn:
    cam_release()
    st.session_state.running = False
    # DO NOT clear last_emotion / last_scores — they feed the Final Result section
    st.rerun()

st.markdown("<hr class='thin'>", unsafe_allow_html=True)

# ─── Fixed two-column layout (created ONCE outside the running block) ─────────
# Streamlit st.rerun() updates placeholders IN-PLACE — no rebuild, no flicker.
lcol, rcol = st.columns(2, gap="medium")
with lcol:
    st.markdown("<div class='sec'>📹 Live Webcam Feed</div>", unsafe_allow_html=True)
    webcam_ph = st.empty()   # ← updated every frame
with rcol:
    st.markdown("<div class='sec'>📊 Emotion Probabilities — all 7</div>",
                unsafe_allow_html=True)
    chart_ph = st.empty()    # ← updated every CHART_EVERY frames

# ─── ① LIVE VIEW ──────────────────────────────────────────────────────────────
if st.session_state.running:

    if not cam_open():
        st.error("❌ Camera dropped — press Stop then Start again.")
        st.session_state.running = False
        st.rerun()

    ret, frame = cam_read()
    if not ret:
        st.warning("⚠️ Frame read failed — retrying…")
        time.sleep(0.05)
        st.rerun()

    frame   = cv2.resize(frame, (640, 480))
    display = frame.copy()
    st.session_state.frame_count += 1

    # Run inference every INFER_EVERY frames
    if st.session_state.frame_count % INFER_EVERY == 0:
        result = run_inference(frame, interp, inp_det, out_det, cascade)
        if result is not None:
            em, cf, sc, bbox = result
            st.session_state.last_emotion = em
            st.session_state.last_conf    = cf
            st.session_state.last_scores  = sc
            st.session_state.last_bbox    = bbox

    # Draw bounding box (persists via session_state between inferences)
    if st.session_state.last_bbox is not None:
        x, y, w, h = st.session_state.last_bbox
        em  = st.session_state.last_emotion
        cf  = st.session_state.last_conf
        hx  = COLORS.get(em,"#7c83fd")
        bgr = (int(hx[5:7],16), int(hx[3:5],16), int(hx[1:3],16))
        cv2.rectangle(display,(x,y),(x+w,y+h),bgr,2)
        cl = 16
        for cx,cy,dx,dy in [(x,y,1,1),(x+w,y,-1,1),(x,y+h,1,-1),(x+w,y+h,-1,-1)]:
            cv2.line(display,(cx,cy),(cx+dx*cl,cy),bgr,3)
            cv2.line(display,(cx,cy),(cx,cy+dy*cl),bgr,3)
        cv2.putText(display,f"{em}  {cf*100:.0f}%",(x,max(y-10,18)),
                    cv2.FONT_HERSHEY_SIMPLEX,.70,bgr,2)

    # Always update webcam (every frame for smooth video)
    webcam_ph.image(display, channels="BGR", use_container_width=True)

    # Time-based chart throttle — update at most once every 0.5 s
    # Using time.time() is more reliable than frame_count on variable-FPS systems.
    _now = time.time()
    if _now - st.session_state.last_chart_ts >= 0.5:
        st.session_state.last_chart_ts = _now
        if st.session_state.last_scores is not None:
            chart_ph.plotly_chart(
                make_live_chart(st.session_state.last_scores,
                                st.session_state.last_emotion),
                use_container_width=True, config=CHART_CFG,
            )
        else:
            chart_ph.info("Waiting for first face detection…")

    time.sleep(0.02)
    st.rerun()   # triggers next frame; buttons processed between reruns


# ─── ② FINAL RESULT ───────────────────────────────────────────────────────────
elif st.session_state.last_emotion is not None:
    em     = st.session_state.last_emotion
    cf     = st.session_state.last_conf
    scores = st.session_state.last_scores

    st.markdown("## 🎯 Final Emotion Result")
    st.markdown(
        f"<div class='result-card'>"
        f"<div style='font-size:4rem'>{EMOJIS.get(em,'')}</div>"
        f"<h2 style='color:{COLORS.get(em,'#7c83fd')};font-size:2.2rem;margin:.3rem 0'>"
        f"Emotion: {em.upper()}</h2>"
        f"<p style='color:#8b949e;font-size:1rem'>Confidence: "
        f"<b style='color:#fff'>{cf*100:.1f}%</b></p></div>",
        unsafe_allow_html=True,
    )
    st.markdown("<div class='sec'>Final Probability Breakdown</div>",
                unsafe_allow_html=True)
    st.plotly_chart(make_final_chart(scores, em),
                    use_container_width=True, config=CHART_CFG)

# ─── ③ IDLE ───────────────────────────────────────────────────────────────────
else:
    st.info("👆 Press **Start Camera** to begin real-time emotion detection.")

# ─── Training history ─────────────────────────────────────────────────────────
st.markdown("<hr class='thin'>", unsafe_allow_html=True)
hist_lbl = "📈 Training History" + ("" if has_real else " *(synthetic — run train.py for real data)*")
st.markdown(f"<div class='sec'>{hist_lbl}</div>", unsafe_allow_html=True)
st.plotly_chart(make_hist_chart(history), use_container_width=True, config=CHART_CFG)

m1,m2,m3,m4 = st.columns(4)
def _last(k): return history.get(k,[0])[-1]
m1.metric("Best Val Acc",    f"{max(history.get('val_accuracy',[0]))*100:.1f}%")
m2.metric("Final Train Acc", f"{_last('accuracy')*100:.1f}%")
m3.metric("Final Val Acc",   f"{_last('val_accuracy')*100:.1f}%")
m4.metric("Final Val Loss",  f"{_last('val_loss'):.4f}")

# ─── Footer ───────────────────────────────────────────────────────────────────
st.markdown("<hr class='thin'><p style='text-align:center;color:#3a3f5c;"
            "font-size:.7rem'>Emotion Detection · TFLite + OpenCV + Streamlit"
            " · CAP_DSHOW</p>", unsafe_allow_html=True)
