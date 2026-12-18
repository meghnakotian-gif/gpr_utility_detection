"""Streamlit dashboard for AI-based GPR underground utility detection and safety."""

import base64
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


def _get_display_font_css() -> str:
    """Load local Fast And Loose font if present, else fallback to Google Fonts Bebas Neue."""
    font_dir = Path("assets/fonts")
    if font_dir.is_dir():
        mime_map = {
            ".woff2": ("font/woff2", "woff2"),
            ".woff": ("font/woff", "woff"),
            ".ttf": ("font/ttf", "truetype"),
            ".otf": ("font/otf", "opentype"),
        }
        for ext, (mime, fmt) in mime_map.items():
            for candidate in sorted(font_dir.glob(f"*{ext}")):
                if "fast" in candidate.stem.lower() or "loose" in candidate.stem.lower():
                    encoded = base64.b64encode(candidate.read_bytes()).decode("ascii")
                    return (
                        f"@font-face {{ font-family: 'Fast And Loose'; "
                        f"src: url('data:{mime};base64,{encoded}') format('{fmt}'); "
                        f"font-display: swap; }}\n"
                        f".hero-title, .section-header {{ "
                        f"font-family: 'Fast And Loose', sans-serif !important; }}"
                    )

    return (
        "@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700;800&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;700&display=swap');\n"
        ".hero-title, .section-header { "
        "font-family: 'Barlow Condensed', 'Arial Narrow', sans-serif !important; "
        "font-weight: 800; text-transform: uppercase; letter-spacing: 0.04em; }"
    )


def _style_dark_figure(fig) -> None:
    """Apply dark control-room styling to a Matplotlib figure without altering data."""
    fig.patch.set_facecolor("#0E1116")
    for ax in fig.get_axes():
        ax.set_facecolor("#161B22")
        ax.title.set_color("#F3F4F6")
        ax.xaxis.label.set_color("#D1D5DB")
        ax.yaxis.label.set_color("#D1D5DB")
        ax.tick_params(colors="#9CA3AF")
        if hasattr(ax, "zaxis"):
            ax.zaxis.label.set_color("#D1D5DB")
            for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
                pane.set_facecolor((0.086, 0.106, 0.133, 1.0))
                pane.set_edgecolor("#2B3340")
        for spine in ax.spines.values():
            spine.set_color("#2B3340")
        for txt in ax.texts:
            if txt.get_color() in ("#0F172A", "#334155", "#555555", "black", "#000000"):
                txt.set_color("#E5E7EB")
        legend = ax.get_legend()
        if legend is not None:
            frame = legend.get_frame()
            frame.set_facecolor("#0E1116")
            frame.set_edgecolor("#2B3340")
            if legend.get_title() is not None:
                legend.get_title().set_color("#FF6A00")
            for text in legend.get_texts():
                text.set_color("#E5E7EB")


def _apply_custom_theme() -> None:
    """Apply dark industrial subsurface control-room UI theme."""
    display_font_css = _get_display_font_css()
    st.markdown(
        """
        <style>
        __DISPLAY_FONT_CSS__
        /* Base typography */
        html, body, .stApp {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background-color: #0E1116;
            color: #F3F4F6;
        }
        header[data-testid="stHeader"] {
            background-color: #0E1116;
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
        }

        /* Animations */
        @keyframes radarSweep {
            0% { transform: translateX(-20%); opacity: 0.15; }
            50% { opacity: 0.75; }
            100% { transform: translateX(120%); opacity: 0.15; }
        }
        @keyframes fadeUp {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }
        @keyframes ledBlink {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.28; }
        }

        /* Sidebar styling & orange active nav */
        section[data-testid="stSidebar"] {
            background-color: #11161E;
            border-right: 1px solid #262E3B;
        }
        section[data-testid="stSidebar"] * {
            color: #E5E7EB;
        }
        section[data-testid="stSidebar"] h3,
        section[data-testid="stSidebar"] h4,
        section[data-testid="stSidebar"] label p {
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #9CA3AF;
            font-weight: 700;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label {
            background-color: #161B22;
            border: 1px solid #262E3B;
            border-radius: 4px;
            padding: 0.42rem 0.65rem;
            margin-bottom: 0.3rem;
            transition: border-color 0.2s ease, background-color 0.2s ease;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
            background-color: rgba(255, 106, 0, 0.16);
            border-color: #FF6A00;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
            color: #FF6A00 !important;
            font-weight: 700;
        }
        section[data-testid="stSidebar"] input,
        section[data-testid="stSidebar"] .stTextInput input,
        section[data-testid="stSidebar"] .stNumberInput input,
        section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
            background-color: #161B22 !important;
            color: #F9FAFB !important;
            border: 1px solid #303A4A !important;
        }

        /* Technical containers, uploader, dataframes */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #161B22;
            border: 1px solid #2B3340 !important;
            border-radius: 4px !important;
            transition: box-shadow 0.2s ease, border-color 0.2s ease;
        }
        div[data-testid="stVerticalBlockBorderWrapper"]:hover {
            border-color: rgba(255, 106, 0, 0.45) !important;
            box-shadow: 0 0 18px rgba(255, 106, 0, 0.1);
        }
        div[data-testid="stFileUploader"] section {
            background-color: #161B22;
            border: 1px dashed #3B4658;
            border-radius: 4px;
            color: #E5E7EB;
        }
        div[data-testid="stDataFrame"],
        div[data-testid="stDataFrame"] * {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.84rem;
        }

        /* Buttons */
        div[data-testid="stButton"] > button[kind="primary"] {
            background-color: #FF6A00;
            border: 1px solid #FF8533;
            color: #0E1116;
            font-weight: 800;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            border-radius: 4px;
        }
        div[data-testid="stButton"] > button[kind="primary"]:hover {
            background-color: #E05D00;
            border-color: #FF6A00;
            color: #FFFFFF;
        }
        div[data-testid="stButton"] > button[kind="secondary"],
        div[data-testid="stDownloadButton"] > button {
            background-color: #161B22;
            border: 1px solid #323C4D;
            color: #F3F4F6;
            font-weight: 600;
            border-radius: 4px;
        }
        div[data-testid="stDownloadButton"] > button:hover {
            border-color: #FF6A00;
            color: #FF6A00;
        }

        /* Tabs */
        button[data-baseweb="tab"] {
            color: #9CA3AF !important;
            font-weight: 700;
            text-transform: uppercase;
            font-size: 0.8rem;
            letter-spacing: 0.06em;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: #FF6A00 !important;
            border-bottom-color: #FF6A00 !important;
        }
        hr {
            border-color: #262E3B !important;
        }

        /* Thin yellow-and-black hazard stripe divider (hero + safety only) */
        .hazard-strip {
            height: 5px;
            width: 100%;
            background: repeating-linear-gradient(
                -45deg,
                #FACC15 0px,
                #FACC15 9px,
                #111317 9px,
                #111317 18px
            );
            margin: 0.35rem 0 1.1rem 0;
            border-radius: 2px;
        }

        /* Hero banner with faint grid/scanlines & animated radar sweep */
        .hero-banner {
            position: relative;
            overflow: hidden;
            background-color: #131820;
            background-image:
                linear-gradient(rgba(255, 106, 0, 0.05) 1px, transparent 1px),
                linear-gradient(90deg, rgba(255, 106, 0, 0.05) 1px, transparent 1px),
                repeating-linear-gradient(0deg, rgba(255, 255, 255, 0.015) 0px, rgba(255, 255, 255, 0.015) 1px, transparent 1px, transparent 4px);
            background-size: 28px 28px, 28px 28px, 100% 4px;
            padding: 1.55rem 1.85rem;
            border: 1px solid #2B3340;
            border-left: 5px solid #FF6A00;
            border-radius: 4px;
            color: #F9FAFB;
        }
        .hero-sweep {
            position: absolute;
            top: 0;
            bottom: 0;
            width: 22%;
            background: linear-gradient(90deg, rgba(255, 106, 0, 0) 0%, rgba(255, 106, 0, 0.16) 50%, rgba(255, 106, 0, 0) 100%);
            border-right: 1px solid rgba(255, 106, 0, 0.35);
            pointer-events: none;
            animation: radarSweep 5.5s linear infinite;
        }
        .hero-content {
            position: relative;
            z-index: 1;
        }
        .hero-kicker {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            color: #FF6A00;
            margin-bottom: 0.3rem;
        }
        .hero-title {
            font-size: 2.1rem;
            line-height: 1.08;
            margin: 0 0 0.4rem 0;
            color: #FFFFFF;
        }
        .hero-subtitle {
            font-size: 0.92rem;
            margin: 0;
            color: #9CA3AF;
            line-height: 1.48;
            max-width: 820px;
        }

        /* Section headers */
        .section-header {
            font-size: 1.4rem;
            color: #F9FAFB;
            border-left: 3px solid #FF6A00;
            padding-left: 0.65rem;
            margin-top: 0.4rem;
            margin-bottom: 0.15rem;
        }
        .section-desc {
            font-size: 0.86rem;
            color: #9CA3AF;
            margin-bottom: 0.85rem;
        }

        /* Corner-bracket metric cards */
        div[data-testid="stMetric"] {
            background-color: #161B22;
            background-image:
                linear-gradient(#FF6A00, #FF6A00), linear-gradient(#FF6A00, #FF6A00),
                linear-gradient(#FF6A00, #FF6A00), linear-gradient(#FF6A00, #FF6A00),
                linear-gradient(#FF6A00, #FF6A00), linear-gradient(#FF6A00, #FF6A00),
                linear-gradient(#FF6A00, #FF6A00), linear-gradient(#FF6A00, #FF6A00);
            background-repeat: no-repeat;
            background-size: 10px 2px, 2px 10px, 10px 2px, 2px 10px, 10px 2px, 2px 10px, 10px 2px, 2px 10px;
            background-position: top left, top left, top right, top right, bottom left, bottom left, bottom right, bottom right;
            border: 1px solid #2B3340;
            border-radius: 4px;
            padding: 0.9rem 1rem;
            animation: fadeUp 0.45s ease both;
            transition: box-shadow 0.2s ease, border-color 0.2s ease;
        }
        div[data-testid="stMetric"]:hover {
            border-color: #FF6A00;
            box-shadow: 0 0 18px rgba(255, 106, 0, 0.18);
        }
        div[data-testid="stMetricLabel"] {
            color: #9CA3AF;
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }
        div[data-testid="stMetricValue"] {
            font-family: 'JetBrains Mono', monospace;
            color: #FFFFFF;
            font-size: 1.5rem;
            font-weight: 700;
        }

        /* Overview status cards with corner brackets & blinking LED */
        .status-card {
            background-color: #161B22;
            background-image:
                linear-gradient(#FF6A00, #FF6A00), linear-gradient(#FF6A00, #FF6A00),
                linear-gradient(#FF6A00, #FF6A00), linear-gradient(#FF6A00, #FF6A00);
            background-repeat: no-repeat;
            background-size: 8px 2px, 2px 8px, 8px 2px, 2px 8px;
            background-position: top left, top left, bottom right, bottom right;
            border: 1px solid #2B3340;
            border-radius: 4px;
            padding: 0.8rem 1rem;
            margin-bottom: 0.5rem;
            animation: fadeUp 0.45s ease both;
            transition: box-shadow 0.2s ease, border-color 0.2s ease;
        }
        .status-card:hover {
            border-color: #FF6A00;
            box-shadow: 0 0 16px rgba(255, 106, 0, 0.16);
        }
        .status-label {
            font-size: 0.71rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #9CA3AF;
            font-weight: 700;
            margin-bottom: 0.3rem;
        }
        .status-value {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.92rem;
            font-weight: 700;
            color: #F3F4F6;
            display: flex;
            align-items: center;
            gap: 0.45rem;
        }
        .led-dot {
            display: inline-block;
            width: 8px;
            height: 8px;
            border-radius: 50%;
            animation: ledBlink 1.6s ease-in-out infinite;
        }
        .led-green { background-color: #22C55E; box-shadow: 0 0 6px #22C55E; }
        .led-amber { background-color: #FACC15; box-shadow: 0 0 6px #FACC15; }
        .led-red { background-color: #EF4444; box-shadow: 0 0 6px #EF4444; }
        .status-ok { color: #22C55E; }
        .status-warn { color: #FACC15; }

        @media (max-width: 900px) {
            .hero-title { font-size: 1.6rem; }
            .section-header { font-size: 1.2rem; }
        }
        @media (prefers-reduced-motion: reduce) {
            .hero-sweep,
            .led-dot,
            div[data-testid="stMetric"],
            .status-card {
                animation: none !important;
                transition: none !important;
            }
        }
        </style>
        """.replace("__DISPLAY_FONT_CSS__", display_font_css),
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
            <div class="hero-sweep"></div>
            <div class="hero-content">
                <div class="hero-kicker">Subsurface Control Room // GPR Diagnostics</div>
                <div class="hero-title">Underground Infrastructure Monitoring &amp; GPR Analysis</div>
                <p class="hero-subtitle">
                    AI-assisted Ground Penetrating Radar (GPR) B-scan inspection for utility detection,
                    pixel-based and permittivity-calibrated depth estimation, scan mapping, and illustrative safety alerts.
                </p>
            </div>
        </div>
        <div class="hazard-strip"></div>
        """,
        unsafe_allow_html=True,
    )

    _render_section_heading(
        "1. Overview & System Status",
        "Live status of the detection model, SQLite storage, and active depth/safety parameters.",
    )
    model_ready = Path(model_path).exists()
    model_status_html = (
        '<span class="led-dot led-green"></span><span class="status-ok">ONLINE // READY</span>'
        if model_ready
        else '<span class="led-dot led-amber"></span><span class="status-warn">WEIGHTS MISSING</span>'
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
            f'<div class="status-value"><span class="led-dot led-green"></span>{history_count} Record(s)</div></div>',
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
            f'<div class="status-value"><span class="led-dot led-amber"></span>{depth_summary}</div></div>',
            unsafe_allow_html=True,
        )
    with s_cols[3]:
        st.markdown(
            f'<div class="status-card"><div class="status-label">Safety Threshold</div>'
            f'<div class="status-value"><span class="led-dot led-red"></span>&le; {warning_depth_m:.2f} m</div></div>',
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
            _style_dark_figure(fig_2d)
            st.pyplot(fig_2d, use_container_width=True)
            plt.close(fig_2d)
    with col_3d:
        with st.container(border=True):
            fig_3d = _plot_3d_routes(routes)
            _style_dark_figure(fig_3d)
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
                        _style_dark_figure(fig)
                        st.pyplot(fig, use_container_width=True)
                        plt.close(fig)
                    with tab_cross:
                        fig_cs = plot_cross_section(
                            detections,
                            image_width=cleaned_img.shape[1],
                            max_depth_m=max_depth_m,
                        )
                        _style_dark_figure(fig_cs)
                        st.pyplot(fig_cs, use_container_width=True)
                        plt.close(fig_cs)

                # Section 6: Depth Estimation & Safety Warnings
                st.divider()
                st.markdown('<div class="hazard-strip"></div>', unsafe_allow_html=True)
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
