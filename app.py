import math
import subprocess
import sys
import tempfile
import threading
from fractions import Fraction
from hashlib import sha256
from inspect import signature
from pathlib import Path
from urllib.parse import urlsplit

import av
import cv2
import streamlit as st
from PIL import Image
from streamlit.runtime.scriptrunner import get_script_run_ctx
from ultralytics import YOLO


MODEL_PATH = Path(__file__).resolve().parent / "yolov8_background1k_best.pt"
MODEL_LOCK = threading.Lock()

if get_script_run_ctx(suppress_warning=True) is None:
    raise SystemExit(
        subprocess.call(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                str(Path(__file__).resolve()),
                *sys.argv[1:],
            ]
        )
    )

from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

st.set_page_config(
    page_title="Arms Detection | Vision",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #172b3a;
        --muted: #627587;
        --line: #e4ebf0;
        --surface: #ffffff;
        --canvas: #f4f7f9;
        --accent: #147d78;
        --accent-dark: #0e625e;
    }
    .stApp {
        background: var(--canvas);
        color: var(--ink);
    }
    .stApp p,
    .stApp label,
    .stApp [data-testid="stCaptionContainer"],
    .stApp [data-testid="stWidgetLabel"],
    .stApp [data-testid="stMarkdownContainer"],
    .stApp [data-testid="stMetricLabel"],
    .stApp [data-testid="stMetricValue"] {
        color: var(--ink) !important;
    }
    [data-testid="stHeader"] {
        background: transparent;
    }
    [data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.5rem;
    }
    .brand {
        color: var(--accent);
        font-size: 0.76rem;
        font-weight: 750;
        letter-spacing: 0.14em;
        text-transform: uppercase;
    }
    .page-title {
        color: var(--ink);
        font-size: clamp(2rem, 3.2vw, 2.8rem);
        font-weight: 750;
        letter-spacing: -0.045em;
        line-height: 1.1;
        margin: 0.55rem 0 0.5rem;
    }
    .page-subtitle {
        color: var(--muted);
        font-size: 1rem;
        margin: 0;
    }
    .section-heading {
        color: var(--ink);
        font-size: 1.12rem;
        font-weight: 700;
        margin: 0 0 0.2rem;
    }
    .section-caption {
        color: var(--muted);
        font-size: 0.88rem;
        margin: 0 0 1rem;
    }
    .panel {
        background: var(--surface);
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 1.25rem;
    }
    .empty-state {
        align-items: center;
        background: #f9fbfc;
        border: 1px dashed #cbd7df;
        border-radius: 12px;
        color: var(--muted);
        display: flex;
        flex-direction: column;
        justify-content: center;
        min-height: 300px;
        padding: 2rem;
        text-align: center;
    }
    .empty-state strong {
        color: var(--ink);
        display: block;
        font-size: 1.02rem;
        margin-bottom: 0.35rem;
    }
    div.stButton > button {
        background: var(--accent);
        border: 1px solid var(--accent);
        border-radius: 9px;
        color: #ffffff;
        font-weight: 650;
        min-height: 2.8rem;
        width: 100%;
    }
    div.stButton > button:hover {
        background: var(--accent-dark);
        border-color: var(--accent-dark);
        color: #ffffff;
    }
    div[data-testid="stMetric"] {
        background: #f8fafb;
        border: 1px solid var(--line);
        border-radius: 10px;
        padding: 0.8rem 1rem;
    }
    .footer-note {
        color: #748596;
        font-size: 0.8rem;
        padding-top: 1.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))


def show_image(image, caption):
    if "width" in signature(st.image).parameters:
        st.image(image, caption=caption, width="stretch")
    else:
        st.image(image, caption=caption, use_column_width=True)


def run_detection(image, confidence):
    with MODEL_LOCK:
        return load_model()(image, conf=confidence, verbose=False)[0]


def process_video(video_bytes, suffix, confidence, progress):
    with tempfile.TemporaryDirectory(prefix="arms_detection_") as directory:
        input_path = Path(directory) / ("input" + suffix)
        output_path = Path(directory) / "annotated.mp4"
        input_path.write_bytes(video_bytes)

        capture = cv2.VideoCapture(str(input_path))
        if not capture.isOpened():
            return None

        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 25.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width -= width % 2
        height -= height % 2
        if width <= 0 or height <= 0:
            capture.release()
            return None

        frames_analyzed = 0
        detections = 0
        output_container = None
        try:
            output_container = av.open(str(output_path), mode="w")
            output_stream = output_container.add_stream(
                "libx264",
                rate=Fraction(str(fps)).limit_denominator(1001),
            )
            output_stream.width = width
            output_stream.height = height
            output_stream.pix_fmt = "yuv420p"
            output_stream.options = {"preset": "ultrafast", "crf": "23"}

            while True:
                success, frame = capture.read()
                if not success:
                    break

                prediction = run_detection(frame, confidence)
                annotated_frame = prediction.plot()
                if annotated_frame.shape[1] != width or annotated_frame.shape[0] != height:
                    annotated_frame = cv2.resize(annotated_frame, (width, height))
                video_frame = av.VideoFrame.from_ndarray(
                    annotated_frame,
                    format="bgr24",
                )
                for packet in output_stream.encode(video_frame):
                    output_container.mux(packet)
                frames_analyzed += 1
                if prediction.boxes is not None:
                    detections += len(prediction.boxes)
                if total_frames > 0:
                    progress.progress(
                        min(frames_analyzed / total_frames, 1.0),
                        text=f"Analyzed frame {frames_analyzed:,} of {total_frames:,}",
                    )
            for packet in output_stream.encode():
                output_container.mux(packet)
        finally:
            capture.release()
            if output_container is not None:
                output_container.close()

        if frames_analyzed == 0:
            return None
        progress.progress(1.0, text="Video analysis complete")
        return {
            "video": output_path.read_bytes(),
            "frames": frames_analyzed,
            "detections": detections,
        }


class LiveDetectionProcessor(VideoProcessorBase):
    def __init__(self, confidence=0.55):
        self.confidence = confidence

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        prediction = run_detection(image, self.confidence)
        return av.VideoFrame.from_ndarray(prediction.plot(), format="bgr24")


with st.sidebar:
    st.markdown('<div class="brand">Vision workspace</div>', unsafe_allow_html=True)
    st.markdown("## Detection settings")
    st.caption("Configure the confidence threshold for this analysis.")
    confidence = st.slider(
        "Confidence threshold",
        min_value=0.10,
        max_value=0.95,
        value=0.55,
        step=0.05,
        help="Detections below this confidence score are filtered out.",
    )
    st.divider()
    st.markdown("**Active model**")
    st.caption(MODEL_PATH.name)
    st.markdown(
        '<div class="footer-note">Choose an image, video, or live camera feed to inspect.</div>',
        unsafe_allow_html=True,
    )

st.markdown('<div class="brand">Visual analysis</div>', unsafe_allow_html=True)
st.markdown('<h1 class="page-title">Arms Detection</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="page-subtitle">Analyze still images, video clips, or a live camera feed.</p>',
    unsafe_allow_html=True,
)
st.write("")

image_tab, video_tab, camera_tab = st.tabs(["Image", "Video", "Live camera"])

with image_tab:
    upload_column, result_column = st.columns([0.95, 1.25], gap="large")

    with upload_column:
        st.markdown('<div class="section-heading">1. Choose an image</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-caption">Supported formats: JPG and PNG</div>',
            unsafe_allow_html=True,
        )
        uploaded_file = st.file_uploader(
            "Upload an image",
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed",
            key="image_uploader",
        )

        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert("RGB")
            image_signature = sha256(uploaded_file.getvalue()).hexdigest()
            show_image(image, uploaded_file.name)
            analyze_clicked = st.button("Run detection", type="primary", key="image_detect")
        else:
            image = None
            image_signature = None
            analyze_clicked = False
            st.markdown(
                """
                <div class="empty-state">
                    <div>
                        <strong>Your image preview will appear here</strong>
                        Choose a JPG or PNG image to get started.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with result_column:
        st.markdown('<div class="section-heading">2. Detection results</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-caption">Annotated output and summary for the current image</div>',
            unsafe_allow_html=True,
        )

        if analyze_clicked and image is not None and image_signature is not None:
            with st.spinner("Analyzing image..."):
                prediction = run_detection(image, confidence)
                annotated_image = prediction.plot()[:, :, ::-1]
                st.session_state["detection_result"] = {
                    "signature": image_signature,
                    "count": len(prediction.boxes) if prediction.boxes is not None else 0,
                    "image": annotated_image,
                }

        detection_result = st.session_state.get("detection_result")
        if (
            detection_result is not None
            and image_signature is not None
            and detection_result["signature"] == image_signature
        ):
            metric_column, threshold_column = st.columns(2)
            with metric_column:
                st.metric("Objects detected", detection_result["count"])
            with threshold_column:
                st.metric("Confidence threshold", f"{confidence:.0%}")
            show_image(detection_result["image"], "Annotated detection output")
        else:
            st.markdown(
                """
                <div class="empty-state">
                    <div>
                        <strong>Results will appear here</strong>
                        Upload an image, then select “Run detection”.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

with video_tab:
    st.markdown('<div class="section-heading">Analyze a video clip</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-caption">Upload an MP4, MOV, AVI, or MKV clip. Each frame is analyzed.</div>',
        unsafe_allow_html=True,
    )
    uploaded_video = st.file_uploader(
        "Upload a video",
        type=["mp4", "mov", "avi", "mkv"],
        label_visibility="collapsed",
        key="video_uploader",
    )

    if uploaded_video is not None:
        video_bytes = uploaded_video.getvalue()
        video_signature = sha256(video_bytes).hexdigest()
        st.caption(f"Selected video: {uploaded_video.name}")
        if st.button("Run video detection", type="primary", key="video_detect"):
            progress = st.progress(0, text="Preparing video...")
            with st.spinner("Analyzing video frames..."):
                video_result = process_video(
                    video_bytes,
                    Path(uploaded_video.name).suffix.lower(),
                    confidence,
                    progress,
                )
            if video_result is None:
                st.error("The video could not be decoded or contains no readable frames.")
            else:
                video_result["signature"] = video_signature
                st.session_state["video_detection_result_h264"] = video_result

        video_result = st.session_state.get("video_detection_result_h264")
        if video_result is not None and video_result["signature"] == video_signature:
            frames_column, detections_column = st.columns(2)
            with frames_column:
                st.metric("Frames analyzed", video_result["frames"])
            with detections_column:
                st.metric("Detections across frames", video_result["detections"])
            st.video(video_result["video"], format="video/mp4")
            st.download_button(
                "Download annotated video",
                data=video_result["video"],
                file_name="annotated_video.mp4",
                mime="video/mp4",
                key="video_download",
            )
    else:
        st.markdown(
            """
            <div class="empty-state">
                <div>
                    <strong>Your annotated video will appear here</strong>
                    Upload a supported video clip to get started.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with camera_tab:
    st.markdown('<div class="section-heading">Live camera detection</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-caption">Allow camera access in your browser, then start the feed.</div>',
        unsafe_allow_html=True,
    )
    page_url = urlsplit(st.context.url)
    is_secure_origin = page_url.scheme == "https" or page_url.hostname in {
        "localhost",
        "127.0.0.1",
        "::1",
    }

    if is_secure_origin:
        camera_context = webrtc_streamer(
            key="live-camera-detection",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=lambda: LiveDetectionProcessor(confidence),
            media_stream_constraints={"video": True, "audio": False},
            rtc_configuration={"iceServers": []},
            async_processing=True,
        )
        if camera_context.video_processor is not None:
            camera_context.video_processor.confidence = confidence
    else:
        st.warning(
            "Live camera is blocked because this page is using HTTP on a local network address. "
            "Browsers require HTTPS for live camera access. You can capture a still photo below, "
            "or reopen the app over HTTPS to use the live feed."
        )
        captured_photo = st.camera_input("Capture a photo", key="camera_photo")
        if captured_photo is not None:
            camera_image = Image.open(captured_photo).convert("RGB")
            camera_signature = sha256(captured_photo.getvalue()).hexdigest()
            show_image(camera_image, "Camera capture")

            if st.button("Detect in captured photo", type="primary", key="camera_photo_detect"):
                with st.spinner("Analyzing camera capture..."):
                    prediction = run_detection(camera_image, confidence)
                    st.session_state["camera_photo_result"] = {
                        "signature": camera_signature,
                        "count": len(prediction.boxes) if prediction.boxes is not None else 0,
                        "image": prediction.plot()[:, :, ::-1],
                    }

            camera_result = st.session_state.get("camera_photo_result")
            if (
                camera_result is not None
                and camera_result["signature"] == camera_signature
            ):
                st.metric("Objects detected", camera_result["count"])
                show_image(camera_result["image"], "Detection result")
