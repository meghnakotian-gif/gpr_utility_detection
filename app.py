"""Streamlit dashboard for AI-based GPR underground utility detection and safety."""

from pathlib import Path
import tempfile
import cv2
import pandas as pd
import streamlit as st

from modules.database import get_all_detections, init_db, save_detections
from modules.depth import add_depth_estimates
from modules.detect import detect, draw_detections, load_model
from modules.mapping import build_utility_map, get_map_summary
from modules.preprocess import preprocess
from modules.safety import generate_safety_warnings

st.set_page_config(page_title="GPR Utility Detection", layout="wide")


@st.cache_resource
def get_yolo_model(model_path: str):
    """Load and cache the YOLO model across Streamlit reruns."""
    return load_model(model_path)


def main() -> None:
    """Render the GPR B-scan upload, detection, mapping, and safety dashboard."""
    st.title("GPR Underground Utility Detection & Safety Dashboard")
    st.caption(
        "Pipeline: B-scan upload -> OpenCV preprocessing -> YOLO detection -> "
        "approximate depth estimation -> SQLite storage -> utility map & illustrative warnings."
    )

    # Ensure the SQLite database exists before any queries
    init_db()

    with st.sidebar:
        st.header("Settings")
        model_path = st.text_input("YOLO model path", value="models/gpr_yolo.pt")
        conf_threshold = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
        max_depth_m = st.number_input(
            "Assumed max depth (m)", min_value=0.5, max_value=20.0, value=3.0, step=0.5
        )
        warning_depth_m = st.number_input(
            "Shallow warning threshold (m)", min_value=0.1, max_value=5.0, value=0.5, step=0.1
        )
        st.info(
            "Depths and safety warnings are approximate, pixel-based demo estimates "
            "and require field GPR calibration. Not certified excavation guidance."
        )

    uploaded_file = st.file_uploader(
        "Upload a GPR B-scan image",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
    )

    if uploaded_file is not None:
        suffix = Path(uploaded_file.name).suffix or ".png"
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_dir_path = Path(tmp_dir)
            raw_path = tmp_dir_path / f"uploaded{suffix}"
            raw_path.write_bytes(uploaded_file.getvalue())

            # Validate that the uploaded bytes decode as an image
            raw_img = cv2.imread(str(raw_path), cv2.IMREAD_UNCHANGED)
            if raw_img is None:
                st.error("Invalid image file. Please upload a valid GPR B-scan image.")
                return

            col1, col2 = st.columns(2)
            with col1:
                st.subheader("Uploaded B-scan")
                st.image(uploaded_file.getvalue(), use_container_width=True)

            # 1. Preprocess
            try:
                cleaned_img = preprocess(raw_path)
            except Exception as exc:
                st.error(f"Preprocessing failed: {exc}")
                return

            cleaned_path = tmp_dir_path / "preprocessed.png"
            cv2.imwrite(str(cleaned_path), cleaned_img)

            # 2. Load YOLO model and run detection
            try:
                model = get_yolo_model(model_path)
                detections = detect(model, cleaned_path, conf=conf_threshold)
            except FileNotFoundError as exc:
                st.error(
                    f"Model not found ({exc}). Place trained weights at `{model_path}` "
                    "or update the model path in the sidebar."
                )
                return
            except Exception as exc:
                st.error(f"Detection failed: {exc}")
                return

            # 3. Estimate depth and attach image name
            image_height = cleaned_img.shape[0]
            add_depth_estimates(detections, image_height=image_height, max_depth_m=max_depth_m)
            for det in detections:
                det["image_name"] = uploaded_file.name

            # 4. Draw annotated image
            annotated_bgr = draw_detections(cleaned_path, detections)
            annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
            with col2:
                st.subheader("Detected Utilities")
                st.image(annotated_rgb, use_container_width=True)

            # 5. Save detections to SQLite
            if detections:
                saved_count = save_detections(detections, uploaded_file.name)
                st.success(f"Detected and saved {saved_count} utility(ies) to SQLite.")
            else:
                st.info("No utilities detected above the current confidence threshold.")

            # 6. Safety warnings
            st.subheader("Safety Warnings")
            warnings = generate_safety_warnings(
                detections, shallow_depth_threshold_m=warning_depth_m
            )
            if warnings:
                for alert in warnings:
                    st.warning(alert["message"])
            else:
                st.success(
                    f"No shallow utilities detected (<= {warning_depth_m:.2f} m)."
                )

            # 7. Detection details & utility map summary
            if detections:
                st.subheader("Detection Details")
                df = pd.DataFrame(detections)[
                    [
                        "class_name",
                        "confidence",
                        "apex_x",
                        "apex_y",
                        "estimated_depth_m",
                    ]
                ]
                st.dataframe(df, use_container_width=True)

                utility_map = build_utility_map(detections)
                summary = get_map_summary(utility_map)
                st.subheader("Current Scan Summary")
                st.json(summary)

    with st.expander("Stored Detections History (SQLite)"):
        history = get_all_detections()
        if history:
            st.dataframe(pd.DataFrame(history), use_container_width=True)
        else:
            st.write("No detections stored in the database yet.")


if __name__ == "__main__":
    main()
