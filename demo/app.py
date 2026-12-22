"""Mobile Document Scanner demo (task I1, Demo and integration).

Run from the project root:
    streamlit run demo/app.py

Load a photo, then see the detected corners, the perspective-corrected page, the
shadow-removed page and the binary output side by side. Switch between the OpenCV
baseline and the from-scratch implementations, and pick the corner detector.
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import CORNER_METHODS, scan  # noqa: E402

IMAGE_TYPES = ["png", "jpg", "jpeg"]
SAMPLE_DIRS = [ROOT / "data" / "sample", ROOT / "data" / "synthetic"]
CORNER_LABELS = {"opencv": "OpenCV contours", "scratch": "Scratch (Canny)", "hough": "Hough lines",
                 "brightness": "brightness segmentation"}
MODES = {"OpenCV": False, "Scratch": True}


def list_sample_images():
    found = []
    for folder in SAMPLE_DIRS:
        if folder.is_dir():
            # synthetic/ also holds ground-truth masks; only img_* are input photos
            pattern = "img_*" if folder.name == "synthetic" else "*"
            found += sorted(p for p in folder.glob(pattern) if p.suffix.lower().lstrip(".") in IMAGE_TYPES)
    return found


@st.cache_data(show_spinner=False, max_entries=32)
def run_scan(image_bytes, use_scratch, corner_method):
    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    start = time.perf_counter()
    result = scan(img, use_scratch=use_scratch, corner_method=corner_method)
    result["seconds"] = time.perf_counter() - start
    return img, result


def draw_corners(img_bgr, corners):
    out = img_bgr.copy()
    thick = max(2, round(max(out.shape[:2]) / 300))
    pts = np.round(corners).astype(np.int32)
    cv2.polylines(out, [pts.reshape(-1, 1, 2)], True, (0, 200, 0), thick)
    for (x, y), label in zip(pts, ("TL", "TR", "BR", "BL")):
        cv2.circle(out, (int(x), int(y)), thick * 4, (0, 0, 255), -1)
        cv2.putText(out, label, (int(x) + thick * 5, int(y) + thick * 5),
                    cv2.FONT_HERSHEY_SIMPLEX, thick * 0.6, (0, 0, 255), thick)
    return out


def show_result(img, result, mode_name):
    used = result["corner_method_used"]
    used_label = "whole frame" if used == "full_frame" else CORNER_LABELS[used]
    st.caption(f"**{mode_name}** · corners: {used_label} · total {result['seconds'] * 1000:.0f} ms")
    if result["corner_fallback"]:
        st.warning(f"Fell back to {used_label}: {result['corner_error']}")
    elif result["corner_error"]:   # OpenCV itself found no page
        st.warning(result["corner_error"])
    cols = st.columns(4)
    panels = [
        ("1. Detected corners", draw_corners(img, result["corners"]), "BGR"),
        ("2. Perspective corrected", result["warped"], "GRAY"),
        ("3. Shadow removed", result["flat"], "GRAY"),
        ("4. Binary output", result["binary"], "GRAY"),
    ]
    for col, (title, image, channels) in zip(cols, panels):
        with col:
            st.markdown(f"**{title}**")
            st.image(image, channels="BGR" if channels == "BGR" else "RGB", width="stretch")
    ok, png = cv2.imencode(".png", result["binary"])
    if ok:
        st.download_button(f"Download binary output ({mode_name})", png.tobytes(),
                           file_name=f"scan_{mode_name.lower()}.png", mime="image/png",
                           key=f"download_{mode_name}")


def main():
    st.set_page_config(page_title="Mobile Document Scanner", layout="wide")
    st.title("Mobile Document Scanner")
    st.write("Corner detection → perspective correction → shadow removal → binarization")

    with st.sidebar:
        st.header("Image")
        source = st.radio("Source", ["Upload a photo", "Use a sample image"], key="source")
        image_bytes = None
        if source == "Upload a photo":
            upload = st.file_uploader("Photo of a document", type=IMAGE_TYPES, key="upload")
            if upload is not None:
                image_bytes = upload.getvalue()
        else:
            samples = list_sample_images()
            if samples:
                choice = st.selectbox("Sample", samples, format_func=lambda p: f"{p.parent.name}/{p.name}",
                                      key="sample")
                image_bytes = choice.read_bytes()
            else:
                st.info("No sample images found. Generate some with:\n\n"
                        "`python -m src.synthetic --n 30 --out data/synthetic`")

        st.header("Settings")
        mode = st.radio("Implementation", ["OpenCV", "Scratch", "Compare both"], key="mode",
                        help="Scratch runs our NumPy warp, shadow removal and local-mean threshold.")
        corner_method = st.radio("Corner detector", list(CORNER_METHODS), key="corner_method",
                                 format_func=CORNER_LABELS.get,
                                 help="If the chosen detector is missing or fails, the demo falls back "
                                      "to OpenCV contours, then the whole frame, and says so.")

    if image_bytes is None:
        st.info("Choose an image in the sidebar to start.")
        return

    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        st.error("Could not read that file as an image.")
        return

    modes = list(MODES) if mode == "Compare both" else [mode]
    for mode_name in modes:
        try:
            img, result = run_scan(image_bytes, MODES[mode_name], corner_method)
        except Exception as exc:   # keep the demo alive and show what went wrong
            st.error(f"{mode_name} pipeline failed: {type(exc).__name__}: {exc}")
            continue
        show_result(img, result, mode_name)


main()
