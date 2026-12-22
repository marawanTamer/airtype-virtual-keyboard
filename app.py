"""Streamlit entry point: live typing and single-photo test."""
import threading

import av
import cv2
import numpy as np
import streamlit as st
from streamlit_webrtc import WebRtcMode, webrtc_streamer

from model.keyboard import Typist
from model.predict import HandPredictor, process_frame

STYLE = """<style>
@import url('https://fonts.googleapis.com/css2?family=Marcellus&family=Manrope:wght@400;600;800&display=swap');
.stApp{background:radial-gradient(1100px 500px at 50% -10%,#1b2a4a 0%,#080d1a 65%);color:#eee8da}
header[data-testid="stHeader"]{background:transparent}
.block-container{max-width:1100px;padding-top:2.5rem}
.stApp p,.stApp label,.stApp button{font-family:'Manrope',sans-serif}
.stApp h2,.stApp h3{font-family:'Marcellus',serif;font-weight:400;color:#e9d29a}
.hero{text-align:center;padding:.5rem 0 1.8rem;border-bottom:1px solid #c9a75a55;margin-bottom:1.5rem}
.keys{display:flex;justify-content:center;gap:clamp(4px,1vw,10px)}
.keys span{width:clamp(34px,7vw,66px);aspect-ratio:1;display:grid;place-items:center;border-radius:12px;
 font:clamp(18px,3.4vw,32px) 'Marcellus',serif;color:#1a1406;
 background:linear-gradient(160deg,#fbeec2,#c9a75a 55%,#94742f);box-shadow:0 6px 0 #5a451a,0 14px 28px #000a}
.hero h1{font:400 clamp(24px,4vw,40px) 'Marcellus',serif;color:#f5eedc;margin:1.6rem 0 .4rem;padding:0}
.hero p{color:#aab3c7;margin:0}
section[data-testid="stSidebar"]{background:#0b1222;border-right:1px solid #c9a75a40}
.stTabs [data-baseweb="tab-list"]{justify-content:center;gap:2rem}
.stTabs [aria-selected="true"] p{color:#e9d29a;font-weight:800}
.stCode pre{background:#0d1528!important;border:1px solid #c9a75a88;border-radius:14px;min-height:88px;padding:1.4rem!important}
.stCode code{font-size:1.5rem;color:#fbeec2;white-space:pre-wrap}
.stDownloadButton button{border:1px solid #c9a75a;background:transparent;color:#e9d29a;border-radius:999px;padding:.5rem 1.6rem}
.stDownloadButton button:hover{background:#c9a75a;color:#14100a}
.foot{text-align:center;color:#7f89a0;margin-top:3rem;font-size:.85rem}
</style>"""
HERO = ('<div class="hero"><div class="keys">' + "".join(f"<span>{c}</span>" for c in "AIRTYPE") +
        '</div><h1>Write in the air</h1><p>Point with your index finger. Pinch or hover to press a key.</p></div>')

st.set_page_config(page_title="AirType", page_icon="⌨️", layout="wide")
st.markdown(STYLE + HERO, unsafe_allow_html=True)

with st.sidebar:
    st.header("Calibration")
    mode = st.radio("Activation", ["pinch", "hover"],
                    format_func={"pinch": "Pinch to click", "hover": "Hover to click"}.get)
    threshold = st.slider("Pinch confidence", 0.3, 0.95, 0.6, 0.05)
    dwell = st.slider("Hover time (seconds)", 0.4, 2.0, 1.0, 0.1)
    smoothing = st.slider("Cursor smoothing", 0.0, 0.85, 0.5, 0.05)


class Processor:
    def __init__(self):
        self.predictor, self.typist = HandPredictor(), Typist()
        self.lock, self.smoothing = threading.Lock(), 0.5

    def recv(self, frame):
        img = cv2.flip(frame.to_ndarray(format="bgr24"), 1)
        with self.lock:
            img, _, _ = process_frame(img, self.predictor, self.typist, self.smoothing)
        return av.VideoFrame.from_ndarray(img, format="bgr24")


live, photo = st.tabs(["Live typing", "Test a photo"])

with live:
    ctx = webrtc_streamer(
        key="keyboard", mode=WebRtcMode.SENDRECV, video_processor_factory=Processor,
        media_stream_constraints={"video": {"width": 960, "height": 720}, "audio": False},
        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
        async_processing=True)

    @st.fragment(run_every=0.5)
    def output():
        p = ctx.video_processor
        if p:
            with p.lock:
                p.typist.mode, p.typist.dwell = mode, dwell
                p.typist.threshold, p.smoothing = threshold, smoothing
                st.session_state.text = p.typist.text
        text = st.session_state.get("text", "")
        st.subheader("Your text")
        st.code(text or " ", language=None)
        st.download_button("Download text", text, "typed.txt", disabled=not text)

    output()

with photo:
    source = st.radio("Image source", ["Upload", "Camera"], horizontal=True)
    file = (st.file_uploader("Hand photo", ["jpg", "jpeg", "png"])
            if source == "Upload" else st.camera_input("Take a photo"))
    if file:
        img = cv2.imdecode(np.frombuffer(file.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            st.error("This file could not be read. Try another JPG or PNG.")
        else:
            img = cv2.flip(img, 1)
            img, key, found = process_frame(img, HandPredictor(static=True), Typist())
            st.image(img, channels="BGR")
            if found:
                st.metric("Pinch confidence", f"{found['pinch_prob']:.0%}")
                st.write(f"Key under your finger: **{key or 'none'}**")
            else:
                st.warning("No hand found. Show your whole hand in good light.")

st.markdown('<div class="foot">Designed and built by Marwan Tamer Eldeeb</div>', unsafe_allow_html=True)
