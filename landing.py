"""Landing page for the GPR Underground Utility Detection & Safety application."""

import base64
from pathlib import Path
import streamlit as st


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
                        f".lp-title, .lp-section-title {{ "
                        f"font-family: 'Fast And Loose', sans-serif !important; }}"
                    )

    return (
        "@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700;800&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;700&display=swap');\n"
        ".lp-title, .lp-section-title { "
        "font-family: 'Barlow Condensed', 'Arial Narrow', sans-serif !important; "
        "font-weight: 800; text-transform: uppercase; letter-spacing: 0.04em; }"
    )


def _inject_landing_styles() -> None:
    """Inject dark industrial subsurface control-room landing CSS."""
    display_font_css = _get_display_font_css()
    st.markdown(
        """
        <style>
        __DISPLAY_FONT_CSS__
        /* Hide sidebar on the landing page for a clean full-width layout */
        section[data-testid="stSidebar"] {
            display: none;
        }
        html, body, .stApp {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background-color: #0E1116;
            color: #F3F4F6;
        }
        header[data-testid="stHeader"] {
            background-color: #0E1116;
        }
        .block-container {
            max-width: 1180px;
            padding-top: 2rem;
            padding-bottom: 2.5rem;
        }

        /* Animations */
        @keyframes radarSweep {
            0% { transform: translateX(-20%); opacity: 0.15; }
            50% { opacity: 0.75; }
            100% { transform: translateX(120%); opacity: 0.15; }
        }
        @keyframes fadeUp {
            from { opacity: 0; transform: translateY(12px); }
            to { opacity: 1; transform: translateY(0); }
        }
        @keyframes pulseStroke {
            0%, 100% { stroke-opacity: 0.35; }
            50% { stroke-opacity: 0.9; }
        }
        @keyframes ledBlink {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.28; }
        }

        /* Hero section with faint grid/scanlines & animated radar sweep */
        .lp-hazard-under {
            height: 5px;
            width: 100%;
            background: repeating-linear-gradient(
                -45deg,
                #FACC15 0px,
                #FACC15 9px,
                #111317 9px,
                #111317 18px
            );
            border-radius: 2px;
            margin-bottom: 1.4rem;
        }
        .lp-hero {
            position: relative;
            overflow: hidden;
            background-color: #131820;
            background-image:
                linear-gradient(rgba(255, 106, 0, 0.05) 1px, transparent 1px),
                linear-gradient(90deg, rgba(255, 106, 0, 0.05) 1px, transparent 1px),
                repeating-linear-gradient(0deg, rgba(255, 255, 255, 0.015) 0px, rgba(255, 255, 255, 0.015) 1px, transparent 1px, transparent 4px);
            background-size: 28px 28px, 28px 28px, 100% 4px;
            border-radius: 4px;
            padding: 3rem 2.6rem 2.6rem 2.6rem;
            color: #FFFFFF;
            border: 1px solid #2B3340;
            border-left: 5px solid #FF6A00;
            box-shadow: 0 14px 36px rgba(0, 0, 0, 0.45);
            margin-bottom: 0.45rem;
        }
        .lp-hero-bg {
            position: absolute;
            inset: 0;
            pointer-events: none;
            z-index: 0;
        }
        .lp-radar-beam {
            position: absolute;
            top: 0;
            bottom: 0;
            width: 20%;
            background: linear-gradient(
                90deg,
                rgba(255, 106, 0, 0) 0%,
                rgba(255, 106, 0, 0.18) 50%,
                rgba(255, 106, 0, 0) 100%
            );
            border-right: 1px solid rgba(255, 106, 0, 0.38);
            animation: radarSweep 5.5s linear infinite;
        }
        .lp-hyperbola-svg {
            position: absolute;
            right: -20px;
            bottom: -10px;
            width: 520px;
            height: 220px;
            opacity: 0.6;
        }
        .lp-hyperbola-path {
            animation: pulseStroke 4s ease-in-out infinite;
        }
        .lp-hero-content {
            position: relative;
            z-index: 1;
            max-width: 780px;
        }
        .lp-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: #FACC15;
            background: rgba(255, 106, 0, 0.14);
            border: 1px solid rgba(255, 106, 0, 0.45);
            padding: 0.3rem 0.75rem;
            border-radius: 4px;
            margin-bottom: 1rem;
        }
        .lp-led {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background-color: #22C55E;
            box-shadow: 0 0 6px #22C55E;
            animation: ledBlink 1.6s ease-in-out infinite;
        }
        .lp-title {
            font-size: 2.55rem;
            line-height: 1.06;
            margin: 0 0 0.8rem 0;
            color: #FFFFFF;
        }
        .lp-tagline {
            font-size: 1rem;
            line-height: 1.55;
            color: #B4BDCB;
            margin: 0;
        }

        /* Primary CTA button styling */
        div[data-testid="stButton"] > button[kind="primary"] {
            background-color: #FF6A00;
            border: 1px solid #FF8533;
            color: #0E1116;
            font-size: 0.96rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            padding: 0.75rem 1.8rem;
            border-radius: 4px;
            box-shadow: 0 6px 18px rgba(255, 106, 0, 0.25);
            transition: background-color 0.2s ease, transform 0.2s ease;
        }
        div[data-testid="stButton"] > button[kind="primary"]:hover {
            background-color: #E05D00;
            color: #FFFFFF;
            transform: translateY(-1px);
        }

        /* Section titles */
        .lp-section-title {
            font-size: 1.45rem;
            color: #F9FAFB;
            border-left: 3px solid #FF6A00;
            padding-left: 0.65rem;
            margin: 2rem 0 0.2rem 0;
        }
        .lp-section-sub {
            font-size: 0.88rem;
            color: #9CA3AF;
            margin-bottom: 1rem;
        }

        /* Corner-bracket step cards with stagger & orange hover glow */
        .lp-steps-grid {
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 0.85rem;
            margin-bottom: 0.75rem;
        }
        .lp-step-card {
            background-color: #161B22;
            background-image:
                linear-gradient(#FF6A00, #FF6A00), linear-gradient(#FF6A00, #FF6A00),
                linear-gradient(#FF6A00, #FF6A00), linear-gradient(#FF6A00, #FF6A00);
            background-repeat: no-repeat;
            background-size: 9px 2px, 2px 9px, 9px 2px, 2px 9px;
            background-position: top left, top left, bottom right, bottom right;
            border: 1px solid #2B3340;
            border-radius: 4px;
            padding: 1rem 0.95rem;
            animation: fadeUp 0.55s ease both;
            transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
        }
        .lp-step-card:hover {
            transform: translateY(-3px);
            border-color: #FF6A00;
            box-shadow: 0 0 18px rgba(255, 106, 0, 0.18);
        }
        .lp-step-card:nth-child(2) { animation-delay: 0.08s; }
        .lp-step-card:nth-child(3) { animation-delay: 0.16s; }
        .lp-step-card:nth-child(4) { animation-delay: 0.24s; }
        .lp-step-card:nth-child(5) { animation-delay: 0.32s; }
        .lp-step-num {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            font-weight: 700;
            color: #FF6A00;
            letter-spacing: 0.08em;
            margin-bottom: 0.35rem;
        }
        .lp-step-name {
            font-size: 0.95rem;
            font-weight: 700;
            color: #F9FAFB;
            margin-bottom: 0.25rem;
        }
        .lp-step-text {
            font-size: 0.82rem;
            color: #9CA3AF;
            line-height: 1.4;
        }

        /* Feature cards */
        .lp-features-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.95rem;
        }
        .lp-feature-card {
            background-color: #161B22;
            background-image:
                linear-gradient(#FF6A00, #FF6A00), linear-gradient(#FF6A00, #FF6A00);
            background-repeat: no-repeat;
            background-size: 10px 2px, 2px 10px;
            background-position: top right, top right;
            border: 1px solid #2B3340;
            border-left: 4px solid #FF6A00;
            border-radius: 4px;
            padding: 1.05rem 1.15rem;
            animation: fadeUp 0.6s ease both;
            transition: border-color 0.2s ease, box-shadow 0.2s ease;
        }
        .lp-feature-card:hover {
            border-color: #FF6A00;
            box-shadow: 0 0 16px rgba(255, 106, 0, 0.14);
        }
        .lp-feature-title {
            font-size: 0.96rem;
            font-weight: 700;
            color: #F9FAFB;
            margin-bottom: 0.3rem;
        }
        .lp-feature-desc {
            font-size: 0.84rem;
            color: #9CA3AF;
            line-height: 1.45;
        }

        /* Stats strip */
        .lp-stats-strip {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 1rem;
            background: #161B22;
            color: #FFFFFF;
            border-radius: 4px;
            padding: 1.35rem 1.6rem;
            margin-top: 1.8rem;
            border: 1px solid #2B3340;
            border-bottom: 3px solid #FF6A00;
        }
        .lp-stat-item {
            text-align: center;
            padding: 0.25rem 0.5rem;
        }
        .lp-stat-value {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.65rem;
            font-weight: 700;
            color: #FF6A00;
            margin-bottom: 0.2rem;
        }
        .lp-stat-label {
            font-size: 0.82rem;
            color: #D1D5DB;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }

        /* Footer */
        .lp-footer {
            margin-top: 2rem;
            padding: 1.25rem 1.4rem;
            background: #161B22;
            border: 1px solid #2B3340;
            border-radius: 4px;
            font-size: 0.85rem;
            color: #D1D5DB;
            line-height: 1.6;
        }
        .lp-footer strong {
            color: #FFFFFF;
        }
        .lp-footer-note {
            margin-top: 0.45rem;
            color: #9CA3AF;
            font-size: 0.8rem;
        }

        @media (max-width: 900px) {
            .lp-title { font-size: 1.85rem; }
            .lp-steps-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
            .lp-features-grid { grid-template-columns: 1fr; }
            .lp-stats-strip { grid-template-columns: 1fr; }
        }

        /* Respect user reduced-motion preferences */
        @media (prefers-reduced-motion: reduce) {
            .lp-radar-beam,
            .lp-hyperbola-path,
            .lp-led,
            .lp-step-card,
            .lp-feature-card {
                animation: none !important;
                transition: none !important;
            }
            .lp-step-card:hover,
            div[data-testid="stButton"] > button[kind="primary"]:hover {
                transform: none !important;
            }
        }
        </style>
        """.replace("__DISPLAY_FONT_CSS__", display_font_css),
        unsafe_allow_html=True,
    )


def render_landing() -> None:
    """Render the application landing page with launch control."""
    _inject_landing_styles()

    # 1. Full-width hero with animated radar-sweep and hyperbola SVG background
    st.markdown(
        """
        <div class="lp-hero">
            <div class="lp-hero-bg">
                <div class="lp-radar-beam"></div>
                <svg class="lp-hyperbola-svg" viewBox="0 0 520 220" fill="none" xmlns="http://www.w3.org/2000/svg">
                    <path class="lp-hyperbola-path" d="M20 210 Q 130 55 240 210" stroke="#FF6A00" stroke-width="2.5"/>
                    <path class="lp-hyperbola-path" d="M160 215 Q 290 35 420 215" stroke="#FACC15" stroke-width="2"/>
                    <path class="lp-hyperbola-path" d="M310 210 Q 410 85 510 210" stroke="#FF8533" stroke-width="2.5"/>
                </svg>
            </div>
            <div class="lp-hero-content">
                <div class="lp-badge"><span class="lp-led"></span>Ground Penetrating Radar &amp; Subsurface Control</div>
                <h1 class="lp-title">AI-Based Underground Utility Detection, Mapping and Excavation Safety</h1>
                <p class="lp-tagline">
                    Automated GPR B-scan preprocessing, YOLO hyperbola detection, physics-based depth estimation,
                    scan mapping, and illustrative excavation safety alerts.
                </p>
            </div>
        </div>
        <div class="lp-hazard-under"></div>
        """,
        unsafe_allow_html=True,
    )

    col_cta, _ = st.columns([1.2, 2.8])
    with col_cta:
        if st.button("Launch Dashboard", type="primary", use_container_width=True):
            st.session_state["launched"] = True
            st.rerun()

    # 2. How it works: 5 animated step cards
    st.markdown('<div class="lp-section-title">How It Works</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="lp-section-sub">End-to-end processing pipeline from raw radargram upload to safety reporting.</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="lp-steps-grid">
            <div class="lp-step-card">
                <div class="lp-step-num">STEP 01</div>
                <div class="lp-step-name">Upload Scan</div>
                <div class="lp-step-text">Load a simulated or sample GPR B-scan image into the dashboard.</div>
            </div>
            <div class="lp-step-card">
                <div class="lp-step-num">STEP 02</div>
                <div class="lp-step-name">Preprocess</div>
                <div class="lp-step-text">Denoise, remove horizontal banding, and enhance contrast with OpenCV.</div>
            </div>
            <div class="lp-step-card">
                <div class="lp-step-num">STEP 03</div>
                <div class="lp-step-name">Detect with YOLO</div>
                <div class="lp-step-text">Locate and classify buried utility hyperbolas across 4 target classes.</div>
            </div>
            <div class="lp-step-card">
                <div class="lp-step-num">STEP 04</div>
                <div class="lp-step-name">Estimate Depth</div>
                <div class="lp-step-text">Compute depth using calibrated soil permittivity or simple pixel scaling.</div>
            </div>
            <div class="lp-step-card">
                <div class="lp-step-num">STEP 05</div>
                <div class="lp-step-name">Map and Warn</div>
                <div class="lp-step-text">Log to SQLite, plot scan-space positions, and flag shallow utilities.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 3. Feature cards
    st.markdown('<div class="lp-section-title">Core Capabilities</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="lp-section-sub">Modular tools designed for clear engineering inspection and evaluation.</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="lp-features-grid">
            <div class="lp-feature-card">
                <div class="lp-feature-title">AI Detection of 4 Utility Classes</div>
                <div class="lp-feature-desc">
                    Identifies water pipes, drainage conduits, electrical cables, and communication cables
                    from characteristic GPR hyperbola signatures.
                </div>
            </div>
            <div class="lp-feature-card">
                <div class="lp-feature-title">Physics-Based Depth</div>
                <div class="lp-feature-desc">
                    Supports dielectric permittivity and two-way travel time calibration alongside
                    approximate pixel-based depth scaling.
                </div>
            </div>
            <div class="lp-feature-card">
                <div class="lp-feature-title">Scan-Based Mapping</div>
                <div class="lp-feature-desc">
                    Organizes detections by class and scan image and visualizes pixel-space positions
                    without inventing GPS coordinates.
                </div>
            </div>
            <div class="lp-feature-card">
                <div class="lp-feature-title">Excavation Safety Alerts</div>
                <div class="lp-feature-desc">
                    Generates configurable shallow-depth warning alerts to highlight potential
                    near-surface utility hazards.
                </div>
            </div>
            <div class="lp-feature-card">
                <div class="lp-feature-title">History and Reports</div>
                <div class="lp-feature-desc">
                    Persists every scan in a local SQLite database with downloadable CSV records
                    and formatted PDF summary reports.
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 4. Stats strip
    st.markdown(
        """
        <div class="lp-stats-strip">
            <div class="lp-stat-item">
                <div class="lp-stat-value">4</div>
                <div class="lp-stat-label">Utility Classes</div>
            </div>
            <div class="lp-stat-item">
                <div class="lp-stat-value">300</div>
                <div class="lp-stat-label">Simulated Training Scans</div>
            </div>
            <div class="lp-stat-item">
                <div class="lp-stat-value">0.998 mAP50</div>
                <div class="lp-stat-label">on simulated validation data</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 5. Footer
    st.markdown(
        """
        <div class="lp-footer">
            <div><strong>Project Team:</strong> Meghna Kotian, Varshitha, Navya, Varsha N &nbsp;|&nbsp; <strong>Guide:</strong> Prof. Nivin K S</div>
            <div class="lp-footer-note">
                Disclaimer: All detection metrics, depth estimates, and safety warnings are generated from simulated GPR data
                for academic demonstration and are illustrative only—not certified excavation-safety guidance.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
