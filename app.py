"""Streamlit dashboard for AI-based GPR underground utility detection and safety."""

from pathlib import Path
import tempfile
import cv2
import pandas as pd
import streamlit as st

from modules.database import get_all_detections, init_db, save_detections
from modules.depth import add_depth_estimates
from modules.detect import CLASS_NAMES, detect, draw_detections, load_model
from modules.mapping import build_utility_map, get_map_summary
from modules.preprocess import preprocess
from modules.safety import generate_safety_warnings

st.set_page_config(
    page_title="GPR Utility Detection & Excavation Safety",
    layout="wide",
)


@st.cache_resource
def get_yolo_model(model_path: str):
    """Load and cache the YOLO model across Streamlit reruns."""
    return load_model(model_path)


def _render_metric_cards(summary: dict) -> None:
    """Render metric cards for total detections and each utility class."""
    counts = summary.get("counts_by_class", {})
    total = summary.get("total_detections", 0)

    st.subheader("Detection Summary")
    cols = st.columns(5)
    cols[0].metric("Total Detections", total)
    for idx, cls_name in enumerate(CLASS_NAMES, start=1):
        label = cls_name.replace("_", " ").title()
        cols[idx].metric(label, counts.get(cls_name, 0))


def main() -> None:
    """Render the GPR B-scan upload, detection, mapping, and safety dashboard."""
    st.title("GPR Underground Utility Detection & Excavation Safety")
    st.caption(
        "AI-assisted Ground Penetrating Radar (GPR) B-scan analysis pipeline: "
        "OpenCV preprocessing, YOLO utility detection, approximate depth estimation, "
        "SQLite logging, and illustrative excavation safety alerts."
    )

    # Ensure the SQLite database exists before any queries
    init_db()

    with st.sidebar:
        st.header("Pipeline Configuration")
        model_path = st.text_input("YOLO model path", value="models/gpr_yolo.pt")
        conf_threshold = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
        max_depth_m = st.number_input(
            "Assumed max depth (m)", min_value=0.5, max_value=20.0, value=3.0, step=0.5
        )
        warning_depth_m = st.number_input(
            "Shallow warning threshold (m)", min_value=0.1, max_value=5.0, value=0.5, step=0.1
        )
        st.divider()
        st.info(
            "Depths and safety warnings are approximate, pixel-based demo estimates "
            "requiring calibration with field GPR data. Not certified excavation guidance."
        )

    st.subheader("1. Upload GPR B-Scan")
    uploaded_file = st.file_uploader(
        "Select a GPR B-scan image (.png, .jpg, .jpeg, .bmp, .tif, .tiff)",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
    )

    if uploaded_file is None:
        st.info("Upload a simulated or sample GPR B-scan image to run the detection pipeline.")
    else:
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

            # Run preprocessing
            try:
                cleaned_img = preprocess(raw_path)
            except Exception as exc:
                st.error(f"Preprocessing failed: {exc}")
                return

            cleaned_path = tmp_dir_path / "preprocessed.png"
            cv2.imwrite(str(cleaned_path), cleaned_img)

            # Load YOLO model and run detection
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

            # Estimate depth and attach image name
            image_height = cleaned_img.shape[0]
            add_depth_estimates(detections, image_height=image_height, max_depth_m=max_depth_m)
            for det in detections:
                det["image_name"] = uploaded_file.name

            # Draw annotated detection image and save to SQLite
            annotated_bgr = draw_detections(cleaned_path, detections)
            annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

            if detections:
                saved_count = save_detections(detections, uploaded_file.name)
                st.success(
                    f"Processed `{uploaded_file.name}`: detected and saved {saved_count} utility(ies) to SQLite."
                )
            else:
                st.info(
                    f"Processed `{uploaded_file.name}`: no utilities detected above confidence {conf_threshold:.2f}."
                )

            utility_map = build_utility_map(detections)
            summary = get_map_summary(utility_map)
            _render_metric_cards(summary)

            st.divider()
            st.subheader("2. B-Scan Comparison")
            col_orig, col_annot = st.columns(2)
            with col_orig:
                with st.container(border=True):
                    st.markdown("**Original Uploaded Image**")
                    st.image(uploaded_file.getvalue(), use_container_width=True)
            with col_annot:
                with st.container(border=True):
                    st.markdown("**Annotated Detection Output**")
                    st.image(annotated_rgb, use_container_width=True)

            st.divider()
            st.subheader("3. Excavation Safety Warnings")
            warnings = generate_safety_warnings(
                detections, shallow_depth_threshold_m=warning_depth_m
            )
            if warnings:
                for alert in warnings:
                    st.warning(alert["message"])
            else:
                st.success(
                    f"No shallow utilities detected at or above the {warning_depth_m:.2f} m threshold."
                )

            st.divider()
            st.subheader("4. Detection Results")
            if detections:
                tab_table, tab_map = st.tabs(["Detection Table", "Utility Map Summary"])
                with tab_table:
                    df = pd.DataFrame(detections)[
                        [
                            "class_name",
                            "confidence",
                            "apex_x",
                            "apex_y",
                            "estimated_depth_m",
                        ]
                    ].rename(
                        columns={
                            "class_name": "Utility Class",
                            "confidence": "Confidence",
                            "apex_x": "Apex X (px)",
                            "apex_y": "Apex Y (px)",
                            "estimated_depth_m": "Est. Depth (m)",
                        }
                    )
                    st.dataframe(df, use_container_width=True, hide_index=True)
                with tab_map:
                    st.json(utility_map)
            else:
                st.write("No detections to display for this scan.")

    st.divider()
    with st.expander("Stored Detections History (SQLite)"):
        history = get_all_detections()
        if history:
            st.dataframe(pd.DataFrame(history), use_container_width=True, hide_index=True)
        else:
            st.write("No detections stored in the database yet.")


if __name__ == "__main__":
    main()
