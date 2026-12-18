"""Streamlit dashboard for AI-based GPR underground utility detection and safety."""

from datetime import datetime
import io
from pathlib import Path
import tempfile
import cv2
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from landing import render_landing
from modules.database import get_all_detections, init_db, save_detections
from modules.depth import (
    SOIL_PERMITTIVITY,
    add_calibrated_depths,
    add_depth_estimates,
)
from modules.detect import CLASS_NAMES, detect, draw_detections, load_model
from modules.mapping import (
    CLASS_PLOT_COLORS,
    build_utility_map,
    get_map_summary,
    plot_cross_section,
    plot_utility_map,
)
from modules.preprocess import preprocess
from modules.routes import link_routes
from modules.safety import add_risk_assessments, generate_safety_warnings
from modules.survey import evaluate_routes, process_survey

st.set_page_config(
    page_title="GPR Underground Infrastructure Monitor",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _apply_custom_theme() -> None:
    """Apply a clean navy, white, and subtle blue engineering UI theme."""
    st.markdown(
        """
        <style>
        /* Main canvas background */
        .stApp {
            background-color: #F4F7FB;
            color: #0F2342;
        }
        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background-color: #0B1F3A;
            border-right: 1px solid #1B365D;
        }
        section[data-testid="stSidebar"] * {
            color: #E8F0FA;
        }
        section[data-testid="stSidebar"] input,
        section[data-testid="stSidebar"] .stTextInput input {
            background-color: #132D54;
            color: #FFFFFF;
            border: 1px solid #2A4B7C;
        }
        /* Hero header banner */
        .hero-banner {
            background: linear-gradient(135deg, #0B1F3A 0%, #153B6E 100%);
            padding: 1.5rem 1.8rem;
            border-radius: 10px;
            color: #FFFFFF;
            margin-bottom: 1.25rem;
            border-left: 5px solid #3B82F6;
        }
        .hero-title {
            font-size: 1.65rem;
            font-weight: 700;
            margin: 0 0 0.35rem 0;
            letter-spacing: -0.01em;
            color: #FFFFFF;
        }
        .hero-subtitle {
            font-size: 0.95rem;
            margin: 0;
            color: #CFE0F5;
            line-height: 1.45;
        }
        /* Section headers */
        .section-header {
            font-size: 1.15rem;
            font-weight: 650;
            color: #0B1F3A;
            margin-top: 0.5rem;
            margin-bottom: 0.15rem;
        }
        .section-desc {
            font-size: 0.88rem;
            color: #4A607A;
            margin-bottom: 0.85rem;
        }
        /* Consistent metric cards */
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #D6E2F0;
            border-top: 3px solid #1D63DC;
            border-radius: 8px;
            padding: 0.85rem 1rem;
            box-shadow: 0 1px 2px rgba(11, 31, 58, 0.04);
        }
        div[data-testid="stMetricLabel"] {
            color: #4A607A;
            font-size: 0.82rem;
            font-weight: 600;
        }
        div[data-testid="stMetricValue"] {
            color: #0B1F3A;
            font-size: 1.55rem;
            font-weight: 700;
        }
        /* Status pills */
        .status-card {
            background-color: #FFFFFF;
            border: 1px solid #D6E2F0;
            border-radius: 8px;
            padding: 0.75rem 1rem;
            margin-bottom: 0.5rem;
        }
        .status-label {
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #5A718B;
            font-weight: 600;
            margin-bottom: 0.2rem;
        }
        .status-value {
            font-size: 0.98rem;
            font-weight: 650;
            color: #0B1F3A;
        }
        .status-ok { color: #157347; }
        .status-warn { color: #B45309; }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def get_yolo_model(model_path: str):
    """Load and cache the YOLO model across Streamlit reruns."""
    return load_model(model_path)


def _render_section_heading(title: str, description: str) -> None:
    """Render a consistent section heading and short description."""
    st.markdown(f'<div class="section-header">{title}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="section-desc">{description}</div>', unsafe_allow_html=True)


def _render_metric_cards(summary: dict) -> None:
    """Render minimal, consistent metric cards for total and per-class counts."""
    counts = summary.get("counts_by_class", {})
    total = summary.get("total_detections", 0)

    cols = st.columns(5)
    cols[0].metric("Total Detections", total)
    for idx, cls_name in enumerate(CLASS_NAMES, start=1):
        label = cls_name.replace("_", " ").title()
        cols[idx].metric(label, counts.get(cls_name, 0))


def _build_pdf_report(history: list[dict], warning_depth_m: float) -> bytes:
    """Build a multi-page PDF summary report from stored SQLite detections."""
    utility_map = build_utility_map(history)
    summary = get_map_summary(utility_map)
    counts = summary.get("counts_by_class", {})
    warnings = generate_safety_warnings(
        history, shallow_depth_threshold_m=warning_depth_m
    )

    lines: list[str] = [
        "GPR Underground Utility Detection & Excavation Safety",
        f"Report Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "SUMMARY",
        f"  Total Detections: {summary.get('total_detections', 0)}",
    ]
    for cls_name in CLASS_NAMES:
        label = cls_name.replace("_", " ").title()
        lines.append(f"  - {label}: {counts.get(cls_name, 0)}")

    lines.extend(["", f"SAFETY WARNINGS (Threshold <= {warning_depth_m:.2f} m)"])
    if warnings:
        for alert in warnings:
            lines.append(
                f"  - [{alert['image_name']}] {alert['class_name']} "
                f"({alert['estimated_depth_m']:.2f} m): {alert['message']}"
            )
    else:
        lines.append("  None.")

    lines.extend(["", "DETECTION DETAILS (Class | Confidence | Image | Est. Depth)"])
    for row in history:
        cls_name = row.get("class_name", "unknown")
        conf = row.get("confidence")
        conf_str = f"{float(conf):.2f}" if conf is not None else "N/A"
        img_name = row.get("image_name", "unknown")
        depth = row.get("estimated_depth_m")
        depth_str = f"{float(depth):.2f} m" if depth is not None else "N/A"
        lines.append(f"  - {cls_name} | {conf_str} | {img_name} | {depth_str}")

    buffer = io.BytesIO()
    lines_per_page = 46
    with PdfPages(buffer) as pdf:
        for start in range(0, len(lines), lines_per_page):
            fig = plt.figure(figsize=(8.5, 11))
            page_text = "\n".join(lines[start : start + lines_per_page])
            fig.text(
                0.06,
                0.95,
                page_text,
                va="top",
                ha="left",
                fontsize=9,
                family="monospace",
            )
            pdf.savefig(fig)
            plt.close(fig)

    return buffer.getvalue()


def _render_overview_status(
    model_path: str,
    max_depth_m: float,
    warning_depth_m: float,
    history_count: int,
    depth_method: str,
    soil_type: str,
) -> None:
    """Section 1: Render project overview banner and system status strip."""
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">Underground Infrastructure Monitoring &amp; GPR Analysis</div>
            <p class="hero-subtitle">
                AI-assisted Ground Penetrating Radar (GPR) B-scan inspection for utility detection,
                pixel-based depth estimation, scan mapping, and illustrative excavation safety alerts.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _render_section_heading(
        "1. Overview & System Status",
        "Live status of the detection model, SQLite storage, and active depth/safety parameters.",
    )
    model_ready = Path(model_path).exists()
    model_status_html = (
        '<span class="status-ok">Model Weights Ready</span>'
        if model_ready
        else '<span class="status-warn">Weights Not Found</span>'
    )

    s_cols = st.columns(4)
    with s_cols[0]:
        st.markdown(
            f'<div class="status-card"><div class="status-label">YOLO Model</div>'
            f'<div class="status-value">{model_status_html}</div></div>',
            unsafe_allow_html=True,
        )
    with s_cols[1]:
        st.markdown(
            f'<div class="status-card"><div class="status-label">SQLite Database</div>'
            f'<div class="status-value">{history_count} Stored Record(s)</div></div>',
            unsafe_allow_html=True,
        )
    soil_label = soil_type.replace("_", " ").title()
    depth_summary = (
        f"{depth_method} ({soil_label})"
        if depth_method == "Calibrated"
        else f"{depth_method} (0.0 – {max_depth_m:.1f} m)"
    )
    with s_cols[2]:
        st.markdown(
            f'<div class="status-card"><div class="status-label">Depth Method</div>'
            f'<div class="status-value">{depth_summary}</div></div>',
            unsafe_allow_html=True,
        )
    with s_cols[3]:
        st.markdown(
            f'<div class="status-card"><div class="status-label">Safety Threshold</div>'
            f'<div class="status-value">&le; {warning_depth_m:.2f} m</div></div>',
            unsafe_allow_html=True,
        )


def _render_history_section(history: list[dict], warning_depth_m: float) -> None:
    """Section 7: Render stored SQLite detection history and CSV/PDF exports."""
    _render_section_heading(
        "7. Detection History",
        "All detections persisted in the local SQLite database with CSV and PDF report export.",
    )
    if history:
        export_columns = [
            "id",
            "image_name",
            "class_name",
            "confidence",
            "x1",
            "y1",
            "x2",
            "y2",
            "apex_x",
            "apex_y",
            "estimated_depth_m",
            "created_at",
        ]
        history_df = pd.DataFrame(history)
        available_cols = [c for c in export_columns if c in history_df.columns]
        history_df = history_df[available_cols]

        with st.container(border=True):
            st.dataframe(history_df, use_container_width=True, hide_index=True)

            csv_bytes = history_df.to_csv(index=False).encode("utf-8")
            pdf_bytes = _build_pdf_report(history, warning_depth_m=warning_depth_m)

            btn_csv, btn_pdf = st.columns(2)
            with btn_csv:
                st.download_button(
                    label="Download Detections CSV",
                    data=csv_bytes,
                    file_name="utility_detections.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with btn_pdf:
                st.download_button(
                    label="Download PDF Report",
                    data=pdf_bytes,
                    file_name="gpr_utility_report.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
    else:
        st.info(
            "No detections stored in the database yet. Upload and analyze a GPR B-scan to populate history and enable exports."
        )


def _plot_topdown_routes(routes: list[dict]):
    """Plot top-down scan-based route lines (along_m vs across_m)."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.set_title("Top-Down Route Map (Scan Coordinates)")
    ax.set_xlabel("Along Survey (m)")
    ax.set_ylabel("Across Scan (m)")
    ax.grid(True, linestyle="--", alpha=0.35)

    if not routes:
        ax.text(
            0.5,
            0.5,
            "No routes linked.",
            ha="center",
            va="center",
            transform=ax.transAxes,
            color="#555555",
        )
        fig.tight_layout()
        return fig

    for route in routes:
        pts = route.get("points", [])
        if not pts:
            continue
        cls_name = route.get("class_name", "unknown")
        color = CLASS_PLOT_COLORS.get(cls_name, "#7f7f7f")
        xs = [p["along_m"] for p in pts]
        ys = [p["across_m"] for p in pts]
        mean_depth = sum(p["depth_m"] for p in pts) / len(pts)

        ax.plot(
            xs,
            ys,
            marker="o",
            linewidth=2.2,
            markersize=6,
            color=color,
            label=f"{route['route_id']} ({cls_name})",
        )
        ax.annotate(
            f"{route['route_id']} ({mean_depth:.2f} m)",
            (xs[-1], ys[-1]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8,
            color=color,
        )

    ax.legend(title="Linked Routes", loc="best", fontsize=8)
    fig.tight_layout()
    return fig


def _plot_3d_routes(routes: list[dict]):
    """Plot 3D scan-based routes (along_m, across_m, depth_m inverted)."""
    fig = plt.figure(figsize=(7.5, 4.8))
    ax = fig.add_subplot(111, projection="3d")
    ax.set_title("3D Subsurface Route View (Scan-Based)")
    ax.set_xlabel("Along (m)")
    ax.set_ylabel("Across (m)")
    ax.set_zlabel("Depth (m)")
    ax.invert_zaxis()

    for route in routes:
        pts = route.get("points", [])
        if not pts:
            continue
        cls_name = route.get("class_name", "unknown")
        color = CLASS_PLOT_COLORS.get(cls_name, "#7f7f7f")
        xs = [p["along_m"] for p in pts]
        ys = [p["across_m"] for p in pts]
        zs = [p["depth_m"] for p in pts]
        ax.plot(
            xs,
            ys,
            zs,
            marker="o",
            linewidth=2.2,
            markersize=5,
            color=color,
            label=f"{route['route_id']} ({cls_name})",
        )

    if routes:
        ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    return fig


def _render_survey_mapping_view(
    model_path: str, conf_threshold: float, max_depth_m: float
) -> None:
    """Render the Survey Mapping view for multi-scan route linking and evaluation."""
    st.divider()
    _render_section_heading(
        "Survey Mapping & Route Linking",
        "Process parallel GPR B-scans in data/survey, link utility routes across scans, and inspect simulated evaluation metrics.",
    )

    c_space, c_px, c_btn = st.columns([1, 1, 1.3])
    with c_space:
        survey_spacing_m = st.number_input(
            "Scan spacing (m)", min_value=0.1, max_value=20.0, value=1.0, step=0.5
        )
    with c_px:
        survey_px_per_m = st.number_input(
            "Pixels per metre (px/m)", min_value=1.0, max_value=500.0, value=64.0, step=4.0
        )
    with c_btn:
        st.markdown("<div style='height: 1.7rem;'></div>", unsafe_allow_html=True)
        run_clicked = st.button(
            "Run survey on data/survey", type="primary", use_container_width=True
        )

    if run_clicked:
        try:
            with st.status("Running survey pipeline on data/survey...", expanded=True) as status:
                st.write("Loading YOLO model and scanning survey_scan_*.png files...")
                scan_detections, routes = process_survey(
                    folder="data/survey",
                    model_path=model_path,
                    conf=conf_threshold,
                    max_depth_m=max_depth_m,
                    scan_spacing_m=survey_spacing_m,
                )
                if survey_px_per_m != 64.0:
                    st.write("Applying user-supplied px/m scale to route coordinates...")
                    routes = link_routes(
                        scan_detections,
                        scan_spacing_m=survey_spacing_m,
                        px_per_m=survey_px_per_m,
                    )

                metrics = None
                if Path("data/survey/truth.csv").exists():
                    st.write("Evaluating predicted routes against data/survey/truth.csv...")
                    metrics = evaluate_routes(
                        routes,
                        truth_csv="data/survey/truth.csv",
                        px_per_m=survey_px_per_m,
                    )
                status.update(label="Survey processing complete.", state="complete")

            st.session_state["survey_result"] = {
                "scan_count": len(scan_detections),
                "routes": routes,
                "metrics": metrics,
            }
        except FileNotFoundError as exc:
            st.error(
                f"Required survey folder or model file missing: {exc}. "
                "Ensure `data/survey/survey_scan_*.png` and the YOLO model weights exist."
            )
            return
        except Exception as exc:
            st.error(f"Survey processing failed: {exc}")
            return

    result = st.session_state.get("survey_result")
    if not result:
        st.info("Click **Run survey on data/survey** to process parallel scans and link routes.")
        return

    routes = result["routes"]
    metrics = result["metrics"]

    # 1. Metric cards
    m_cols = st.columns(4)
    m_cols[0].metric("Scans", result["scan_count"])
    m_cols[1].metric("Routes Found", len(routes))
    m_cols[2].metric(
        "Detection Recall",
        f"{metrics['detection_recall']:.2%}" if metrics else "N/A",
    )
    m_cols[3].metric(
        "Route Purity",
        f"{metrics['route_purity']:.2%}" if metrics else "N/A",
    )

    # 2 & 3. Top-down and 3D route plots
    col_2d, col_3d = st.columns(2)
    with col_2d:
        with st.container(border=True):
            fig_2d = _plot_topdown_routes(routes)
            st.pyplot(fig_2d, use_container_width=True)
            plt.close(fig_2d)
    with col_3d:
        with st.container(border=True):
            fig_3d = _plot_3d_routes(routes)
            st.pyplot(fig_3d, use_container_width=True)
            plt.close(fig_3d)

    # 4. Routes table
    if routes:
        route_rows = []
        for r in routes:
            pts = r.get("points", [])
            mean_depth = (
                round(sum(p["depth_m"] for p in pts) / len(pts), 3) if pts else 0.0
            )
            route_rows.append(
                {
                    "Route ID": r["route_id"],
                    "Utility Class": r["class_name"],
                    "Length (m)": r["length_m"],
                    "Mean Depth (m)": mean_depth,
                    "Mean Confidence": r["mean_confidence"],
                }
            )
        st.dataframe(pd.DataFrame(route_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No routes were linked across the survey scans.")

    st.caption(
        "Scan-based routes from simulated survey data. Spacing and scale are user-supplied assumptions, not GPS."
    )


def main() -> None:
    """Render the GPR B-scan upload, detection, mapping, and safety dashboard."""
    if not st.session_state.get("launched"):
        render_landing()
        st.stop()

    _apply_custom_theme()

    # Ensure the SQLite database exists before any queries
    init_db()

    with st.sidebar:
        st.markdown("### GPR Monitor")
        st.caption("Subsurface Utility Inspection")
        if st.button("Back to Home", use_container_width=True):
            st.session_state["launched"] = False
            st.rerun()
        st.divider()

        nav_view = st.radio(
            "Navigation",
            options=[
                "Full Dashboard",
                "Scan Analysis",
                "Survey Mapping",
                "Detection History",
            ],
            index=0,
        )

        st.divider()
        st.markdown("#### Pipeline Configuration")
        model_path = st.text_input("YOLO model path", value="models/gpr_yolo.pt")
        conf_threshold = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05)
        depth_method = st.radio(
            "Depth estimation method", options=["Calibrated", "Simple"], index=0
        )
        soil_type = st.selectbox(
            "Soil type",
            options=list(SOIL_PERMITTIVITY.keys()),
            format_func=lambda s: s.replace("_", " ").title(),
        )
        time_window_ns = st.number_input(
            "Time window (ns)", min_value=1.0, max_value=500.0, value=40.0, step=5.0
        )
        max_depth_m = st.number_input(
            "Assumed max depth (m)", min_value=0.5, max_value=20.0, value=3.0, step=0.5
        )
        warning_depth_m = st.number_input(
            "Shallow warning threshold (m)", min_value=0.1, max_value=5.0, value=0.5, step=0.1
        )

        st.divider()
        st.caption(
            "Note: Depth estimates and safety warnings are approximate, pixel-based "
            "demonstration outputs requiring field GPR calibration. Not certified excavation guidance."
        )

    initial_history = get_all_detections()
    _render_overview_status(
        model_path=model_path,
        max_depth_m=max_depth_m,
        warning_depth_m=warning_depth_m,
        history_count=len(initial_history),
        depth_method=depth_method,
        soil_type=soil_type,
    )

    if nav_view in ("Full Dashboard", "Scan Analysis"):
        st.divider()
        _render_section_heading(
            "2. GPR Image Upload & Scan Analysis",
            "Upload a simulated or sample GPR B-scan image to run preprocessing, YOLO detection, and depth estimation.",
        )
        uploaded_file = st.file_uploader(
            "Select a GPR B-scan image (.png, .jpg, .jpeg, .bmp, .tif, .tiff)",
            type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
        )

        if uploaded_file is None:
            st.info("Upload a GPR B-scan image above to start the detection pipeline.")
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
                if depth_method == "Calibrated":
                    add_calibrated_depths(
                        detections,
                        image_height=image_height,
                        time_window_ns=time_window_ns,
                        soil_type=soil_type,
                    )
                else:
                    add_depth_estimates(
                        detections, image_height=image_height, max_depth_m=max_depth_m
                    )
                for det in detections:
                    det["image_name"] = uploaded_file.name
                add_risk_assessments(
                    detections, shallow_threshold_m=warning_depth_m
                )

                # Draw annotated detection image and save to SQLite
                annotated_bgr = draw_detections(cleaned_path, detections)
                annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

                if detections:
                    saved_count = save_detections(detections, uploaded_file.name)
                    st.success(
                        f"Scan `{uploaded_file.name}` complete: {saved_count} utility(ies) detected and saved to SQLite."
                    )
                else:
                    st.info(
                        f"Scan `{uploaded_file.name}` complete: no utilities detected above confidence {conf_threshold:.2f}."
                    )

                utility_map = build_utility_map(detections)
                summary = get_map_summary(utility_map)
                _render_metric_cards(summary)

                # Section 3: Original and Annotated Image Comparison
                st.divider()
                _render_section_heading(
                    "3. Original & Annotated Image Comparison",
                    "Side-by-side view of the uploaded raw B-scan and the preprocessed YOLO detection output.",
                )
                col_orig, col_annot = st.columns(2)
                with col_orig:
                    with st.container(border=True):
                        st.markdown("**Original Uploaded B-Scan**")
                        st.image(uploaded_file.getvalue(), use_container_width=True)
                with col_annot:
                    with st.container(border=True):
                        st.markdown("**Preprocessed & Annotated Detections**")
                        st.image(annotated_rgb, use_container_width=True)

                # Section 4: Utility Detection Results
                st.divider()
                _render_section_heading(
                    "4. Utility Detection Results",
                    "Detected utility classes, confidence scores, hyperbola apex pixel coordinates, and estimated depths.",
                )
                if detections:
                    tab_table, tab_map = st.tabs(["Detection Table", "Structured Map Data"])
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
                    st.info("No utility detections to tabulate for this scan.")

                # Section 5: Underground Utility Scan Visualization
                st.divider()
                _render_section_heading(
                    "5. Underground Utility Scan Visualization",
                    "Scan-based pixel-coordinate plot of detected utilities (illustrative image space, not GPS or physical routes).",
                )
                with st.container(border=True):
                    if not detections:
                        st.info("No utilities detected in this scan.")
                    tab_scan, tab_cross = st.tabs(["Scan Plot", "Cross-Section"])
                    with tab_scan:
                        fig = plot_utility_map(detections)
                        st.pyplot(fig, use_container_width=True)
                        plt.close(fig)
                    with tab_cross:
                        fig_cs = plot_cross_section(
                            detections,
                            image_width=cleaned_img.shape[1],
                            max_depth_m=max_depth_m,
                        )
                        st.pyplot(fig_cs, use_container_width=True)
                        plt.close(fig_cs)

                # Section 6: Depth Estimation & Safety Warnings
                st.divider()
                _render_section_heading(
                    "6. Depth Estimation & Safety Warnings",
                    f"Approximate pixel-based depth scale (0.0–{max_depth_m:.1f} m) and illustrative shallow-utility alerts (≤ {warning_depth_m:.2f} m).",
                )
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

                if detections:
                    high_count = sum(1 for d in detections if d.get("risk_level") == "High")
                    med_count = sum(1 for d in detections if d.get("risk_level") == "Medium")
                    low_count = sum(1 for d in detections if d.get("risk_level") == "Low")

                    r_cols = st.columns(3)
                    r_cols[0].metric("High Risk", high_count)
                    r_cols[1].metric("Medium Risk", med_count)
                    r_cols[2].metric("Low Risk", low_count)

                    badge_styles = {
                        "High": ("#991B1B", "#FEE2E2", "#FCA5A5"),
                        "Medium": ("#92400E", "#FEF3C7", "#FCD34D"),
                        "Low": ("#166534", "#DCFCE7", "#86EFAC"),
                    }
                    badges_html = []
                    for d in detections:
                        lvl = d.get("risk_level", "Low")
                        score = d.get("risk_score", 0)
                        fg, bg, border = badge_styles.get(lvl, ("#1F2937", "#F3F4F6", "#D1D5DB"))
                        cls_label = d.get("class_name", "unknown").replace("_", " ").title()
                        badges_html.append(
                            f'<span style="display:inline-block;margin:0.2rem 0.4rem 0.2rem 0;'
                            f'padding:0.3rem 0.7rem;border-radius:999px;font-size:0.82rem;'
                            f'font-weight:600;color:{fg};background:{bg};border:1px solid {border};">'
                            f'{cls_label}: {lvl} ({score}/100)</span>'
                        )
                    st.markdown("".join(badges_html), unsafe_allow_html=True)

                    risk_df = pd.DataFrame(detections)[
                        [
                            "class_name",
                            "estimated_depth_m",
                            "confidence",
                            "risk_level",
                            "suggested_hand_dig_buffer_m",
                            "reason",
                        ]
                    ].rename(
                        columns={
                            "class_name": "Utility Class",
                            "estimated_depth_m": "Est. Depth (m)",
                            "confidence": "Confidence",
                            "risk_level": "Risk Level",
                            "suggested_hand_dig_buffer_m": "Suggested Hand-Dig Buffer (m)",
                            "reason": "Reason",
                        }
                    )
                    st.dataframe(risk_df, use_container_width=True, hide_index=True)
                else:
                    st.info("No detections available for risk assessment.")

                st.caption("Illustrative risk estimate, not certified excavation-safety guidance.")

    if nav_view == "Survey Mapping":
        _render_survey_mapping_view(
            model_path=model_path,
            conf_threshold=conf_threshold,
            max_depth_m=max_depth_m,
        )

    if nav_view in ("Full Dashboard", "Detection History"):
        st.divider()
        latest_history = get_all_detections()
        _render_history_section(latest_history, warning_depth_m=warning_depth_m)


if __name__ == "__main__":
    main()
