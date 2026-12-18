"""Landing page for the GPR Underground Utility Detection & Safety application."""

import streamlit as st


def _inject_landing_styles() -> None:
    """Inject navy/white/blue landing page CSS with reduced-motion support."""
    st.markdown(
        """
        <style>
        /* Hide sidebar on the landing page for a clean full-width layout */
        section[data-testid="stSidebar"] {
            display: none;
        }
        .stApp {
            background-color: #F4F7FB;
            color: #0F2342;
        }
        .block-container {
            max-width: 1180px;
            padding-top: 2rem;
            padding-bottom: 2.5rem;
        }

        /* Animations */
        @keyframes radarSweep {
            0% { transform: translateX(-15%); opacity: 0.25; }
            50% { opacity: 0.65; }
            100% { transform: translateX(115%); opacity: 0.25; }
        }
        @keyframes fadeUp {
            from { opacity: 0; transform: translateY(12px); }
            to { opacity: 1; transform: translateY(0); }
        }
        @keyframes pulseStroke {
            0%, 100% { stroke-opacity: 0.35; }
            50% { stroke-opacity: 0.85; }
        }

        /* Hero section */
        .lp-hero {
            position: relative;
            overflow: hidden;
            background: linear-gradient(135deg, #08172E 0%, #0B1F3A 50%, #153B6E 100%);
            border-radius: 14px;
            padding: 3.2rem 2.6rem 2.8rem 2.6rem;
            color: #FFFFFF;
            border: 1px solid #1E447A;
            box-shadow: 0 12px 32px rgba(11, 31, 58, 0.16);
            margin-bottom: 1.5rem;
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
            width: 18%;
            background: linear-gradient(
                90deg,
                rgba(59, 130, 246, 0) 0%,
                rgba(59, 130, 246, 0.18) 50%,
                rgba(59, 130, 246, 0) 100%
            );
            animation: radarSweep 6s linear infinite;
        }
        .lp-hyperbola-svg {
            position: absolute;
            right: -20px;
            bottom: -10px;
            width: 520px;
            height: 220px;
            opacity: 0.55;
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
            display: inline-block;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #93C5FD;
            background: rgba(29, 99, 220, 0.22);
            border: 1px solid rgba(147, 197, 253, 0.32);
            padding: 0.3rem 0.75rem;
            border-radius: 999px;
            margin-bottom: 1rem;
        }
        .lp-title {
            font-size: 2.15rem;
            font-weight: 750;
            line-height: 1.2;
            margin: 0 0 0.8rem 0;
            color: #FFFFFF;
            letter-spacing: -0.02em;
        }
        .lp-tagline {
            font-size: 1.05rem;
            line-height: 1.55;
            color: #D5E4F7;
            margin: 0;
        }

        /* Primary CTA button styling */
        div[data-testid="stButton"] > button[kind="primary"] {
            background-color: #1D63DC;
            border: 1px solid #3B82F6;
            color: #FFFFFF;
            font-size: 1.05rem;
            font-weight: 650;
            padding: 0.75rem 1.8rem;
            border-radius: 8px;
            box-shadow: 0 4px 14px rgba(29, 99, 220, 0.28);
            transition: background-color 0.2s ease, transform 0.2s ease;
        }
        div[data-testid="stButton"] > button[kind="primary"]:hover {
            background-color: #1552BE;
            transform: translateY(-1px);
        }

        /* Section titles */
        .lp-section-title {
            font-size: 1.25rem;
            font-weight: 700;
            color: #0B1F3A;
            margin: 2rem 0 0.25rem 0;
        }
        .lp-section-sub {
            font-size: 0.9rem;
            color: #4A607A;
            margin-bottom: 1rem;
        }

        /* How it works 5-step cards */
        .lp-steps-grid {
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 0.85rem;
            margin-bottom: 0.75rem;
        }
        .lp-step-card {
            background: #FFFFFF;
            border: 1px solid #D6E2F0;
            border-top: 3px solid #1D63DC;
            border-radius: 10px;
            padding: 1rem 0.95rem;
            animation: fadeUp 0.55s ease both;
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }
        .lp-step-card:hover {
            transform: translateY(-3px);
            box-shadow: 0 8px 20px rgba(11, 31, 58, 0.08);
        }
        .lp-step-card:nth-child(2) { animation-delay: 0.08s; }
        .lp-step-card:nth-child(3) { animation-delay: 0.16s; }
        .lp-step-card:nth-child(4) { animation-delay: 0.24s; }
        .lp-step-card:nth-child(5) { animation-delay: 0.32s; }
        .lp-step-num {
            font-size: 0.75rem;
            font-weight: 700;
            color: #1D63DC;
            letter-spacing: 0.06em;
            margin-bottom: 0.35rem;
        }
        .lp-step-name {
            font-size: 0.96rem;
            font-weight: 700;
            color: #0B1F3A;
            margin-bottom: 0.25rem;
        }
        .lp-step-text {
            font-size: 0.82rem;
            color: #4A607A;
            line-height: 1.4;
        }

        /* Feature cards */
        .lp-features-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.95rem;
        }
        .lp-feature-card {
            background: #FFFFFF;
            border: 1px solid #D6E2F0;
            border-left: 4px solid #0B1F3A;
            border-radius: 10px;
            padding: 1.05rem 1.15rem;
            animation: fadeUp 0.6s ease both;
        }
        .lp-feature-title {
            font-size: 0.98rem;
            font-weight: 700;
            color: #0B1F3A;
            margin-bottom: 0.3rem;
        }
        .lp-feature-desc {
            font-size: 0.85rem;
            color: #4A607A;
            line-height: 1.45;
        }

        /* Stats strip */
        .lp-stats-strip {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 1rem;
            background: #0B1F3A;
            color: #FFFFFF;
            border-radius: 12px;
            padding: 1.35rem 1.6rem;
            margin-top: 1.8rem;
            border: 1px solid #1B365D;
        }
        .lp-stat-item {
            text-align: center;
            padding: 0.25rem 0.5rem;
        }
        .lp-stat-value {
            font-size: 1.65rem;
            font-weight: 750;
            color: #93C5FD;
            margin-bottom: 0.2rem;
        }
        .lp-stat-label {
            font-size: 0.86rem;
            color: #E2ECF9;
            font-weight: 500;
        }

        /* Footer */
        .lp-footer {
            margin-top: 2rem;
            padding: 1.25rem 1.4rem;
            background: #FFFFFF;
            border: 1px solid #D6E2F0;
            border-radius: 10px;
            font-size: 0.85rem;
            color: #334E68;
            line-height: 1.6;
        }
        .lp-footer strong {
            color: #0B1F3A;
        }
        .lp-footer-note {
            margin-top: 0.45rem;
            color: #5A718B;
            font-size: 0.8rem;
        }

        @media (max-width: 900px) {
            .lp-steps-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
            .lp-features-grid { grid-template-columns: 1fr; }
            .lp-stats-strip { grid-template-columns: 1fr; }
        }

        /* Respect user reduced-motion preferences */
        @media (prefers-reduced-motion: reduce) {
            .lp-radar-beam,
            .lp-hyperbola-path,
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
        """,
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
                    <path class="lp-hyperbola-path" d="M20 210 Q 130 55 240 210" stroke="#60A5FA" stroke-width="2.5"/>
                    <path class="lp-hyperbola-path" d="M160 215 Q 290 35 420 215" stroke="#93C5FD" stroke-width="2"/>
                    <path class="lp-hyperbola-path" d="M310 210 Q 410 85 510 210" stroke="#3B82F6" stroke-width="2.5"/>
                </svg>
            </div>
            <div class="lp-hero-content">
                <div class="lp-badge">Ground Penetrating Radar &amp; Subsurface Intelligence</div>
                <h1 class="lp-title">AI-Based Underground Utility Detection, Mapping and Excavation Safety</h1>
                <p class="lp-tagline">
                    Automated GPR B-scan preprocessing, YOLO hyperbola detection, physics-based depth estimation,
                    scan mapping, and illustrative excavation safety alerts.
                </p>
            </div>
        </div>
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
