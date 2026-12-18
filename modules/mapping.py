"""Utility mapping structure and summary helpers for detected GPR utilities.

Organizes detections by utility class and B-scan image name using image-space
pixel coordinates and approximate depth estimates (no GPS or physical survey
coordinates are inferred).
"""

from collections import defaultdict
from pathlib import Path
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

# Distinct colors for each utility class in scan-based plots
CLASS_PLOT_COLORS = {
    "water_pipe": "#1f77b4",
    "drainage": "#2ca02c",
    "electrical_cable": "#d62728",
    "communication_cable": "#9467bd",
}


def build_utility_map(detections: list[dict]) -> dict[str, dict[str, list[dict]]]:
    """Organize detections by utility class and image name.

    Returns a nested dict: ``{class_name: {image_name: [entry, ...]}}``,
    sorted consistently by image name and horizontal image position (``apex_x``).
    """
    grouped: dict[str, dict[str, list[dict]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for det in detections:
        class_name = det.get("class_name", "unknown")
        image_name = det.get("image_name", "unknown")

        entry = {
            "image_name": image_name,
            "class_name": class_name,
            "confidence": det.get("confidence"),
            "position_px": {
                "apex_x": det.get("apex_x"),
                "apex_y": det.get("apex_y"),
            },
            "bbox_px": {
                "x1": det.get("x1"),
                "y1": det.get("y1"),
                "x2": det.get("x2"),
                "y2": det.get("y2"),
            },
            "estimated_depth_m": det.get("estimated_depth_m"),
        }
        grouped[class_name][image_name].append(entry)

    # Sort classes, image names, and entries by horizontal pixel position (apex_x)
    utility_map: dict[str, dict[str, list[dict]]] = {}
    for class_name in sorted(grouped):
        utility_map[class_name] = {}
        for image_name in sorted(grouped[class_name]):
            entries = sorted(
                grouped[class_name][image_name],
                key=lambda item: (
                    item["image_name"],
                    item["position_px"]["apex_x"]
                    if item["position_px"]["apex_x"] is not None
                    else float("inf"),
                ),
            )
            utility_map[class_name][image_name] = entries

    return utility_map


def get_map_summary(utility_map: dict[str, dict[str, list[dict]]]) -> dict:
    """Return total detection count and per-class counts from a utility map."""
    counts_by_class: dict[str, int] = {}
    total_detections = 0

    for class_name, images in utility_map.items():
        class_count = sum(len(entries) for entries in images.values())
        counts_by_class[class_name] = class_count
        total_detections += class_count

    return {
        "total_detections": total_detections,
        "counts_by_class": counts_by_class,
    }


def plot_utility_map(detections: list[dict]) -> Figure:
    """Create a scan-based Matplotlib figure of detected utility pixel positions.

    Uses image-space pixel coordinates (apex_x, apex_y) rather than GPS or
    physical survey routes.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.set_title(
        "Scan-Based Utility Visualization (Pixel Coordinates — Not a Real Underground Route)"
    )
    ax.set_xlabel("Horizontal Scan Position (px)")
    ax.set_ylabel("Vertical Scan Position (px)")
    ax.invert_yaxis()
    ax.grid(True, linestyle="--", alpha=0.3)

    if not detections:
        ax.text(
            0.5,
            0.5,
            "No utilities detected in this scan.",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=11,
            color="#555555",
        )
        fig.tight_layout()
        return fig

    plotted_classes: set[str] = set()
    for det in detections:
        ax_x = det.get("apex_x")
        ax_y = det.get("apex_y")
        if ax_x is None or ax_y is None:
            continue

        class_name = det.get("class_name", "unknown")
        color = CLASS_PLOT_COLORS.get(class_name, "#7f7f7f")
        legend_label = (
            class_name.replace("_", " ").title()
            if class_name not in plotted_classes
            else None
        )
        plotted_classes.add(class_name)

        ax.scatter(ax_x, ax_y, color=color, s=90, label=legend_label, zorder=3)

        depth_m = det.get("estimated_depth_m")
        depth_text = f"\n{depth_m:.2f} m" if depth_m is not None else ""
        ax.annotate(
            f"{class_name}{depth_text}",
            (ax_x, ax_y),
            textcoords="offset points",
            xytext=(8, -6),
            fontsize=8,
            color=color,
        )

    if plotted_classes:
        ax.legend(title="Utility Class", loc="best")

    fig.tight_layout()
    return fig


def plot_cross_section(
    detections: list[dict],
    image_width: int = 640,
    max_depth_m: float = 3.0,
) -> Figure:
    """Create a scan-based subsurface cross-section Matplotlib figure.

    Maps horizontal scan pixel position (apex_x) against approximate
    estimated depth (m) with no GPS or physical route claims.
    """
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.set_title("Cross-Section View (scan-based, approximate)")
    ax.set_xlabel("Horizontal Scan Position (px)")
    ax.set_ylabel("Estimated Depth (m)")

    safe_width = max(1, int(image_width))
    safe_depth = max(0.5, float(max_depth_m))
    ax.set_xlim(0, safe_width)
    # Inverted y-axis with slight headroom so the 0 m ground-surface line is clear
    ax.set_ylim(safe_depth, -0.15)

    # Lightly shade horizontal soil layers
    band_edges = [0.0, safe_depth / 3.0, 2.0 * safe_depth / 3.0, safe_depth]
    band_colors = ["#F8F5EE", "#F1ECE1", "#EAE3D5"]
    for idx in range(3):
        ax.axhspan(
            band_edges[idx],
            band_edges[idx + 1],
            color=band_colors[idx],
            alpha=0.7,
            zorder=0,
        )

    # Ground-surface reference line at 0 m
    ax.axhline(0.0, color="#334155", linewidth=2.0, zorder=2)
    ax.text(
        8,
        -0.03,
        "Ground Surface (0 m)",
        fontsize=8,
        color="#334155",
        va="bottom",
    )
    ax.grid(True, linestyle="--", alpha=0.35, zorder=1)

    if not detections:
        ax.text(
            0.5,
            0.5,
            "No utilities detected in this scan.",
            ha="center",
            va="center",
            transform=ax.transAxes,
            fontsize=11,
            color="#555555",
            zorder=4,
        )
    else:
        for det in detections:
            ax_x = det.get("apex_x")
            depth_m = det.get("estimated_depth_m")
            if ax_x is None or depth_m is None:
                continue

            class_name = det.get("class_name", "unknown")
            color = CLASS_PLOT_COLORS.get(class_name, "#7f7f7f")
            x1 = det.get("x1")
            x2 = det.get("x2")
            box_width = abs(float(x2) - float(x1)) if x1 is not None and x2 is not None else 40.0
            marker_size = max(70.0, min(650.0, box_width * 2.2))

            ax.scatter(
                float(ax_x),
                float(depth_m),
                s=marker_size,
                color=color,
                edgecolors="#0F172A",
                linewidths=0.9,
                alpha=0.9,
                zorder=3,
            )
            ax.annotate(
                f"{class_name}\n{float(depth_m):.2f} m",
                (float(ax_x), float(depth_m)),
                textcoords="offset points",
                xytext=(10, -4),
                fontsize=8,
                color="#0F172A",
                zorder=4,
            )

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            label=cls_name.replace("_", " ").title(),
            markerfacecolor=color,
            markeredgecolor="#0F172A",
            markersize=8,
        )
        for cls_name, color in CLASS_PLOT_COLORS.items()
    ]
    ax.legend(handles=legend_handles, title="Utility Class", loc="lower right")

    fig.tight_layout()
    return fig


if __name__ == "__main__":
    sample_detections = [
        {
            "image_name": "bscan_02.png",
            "class_name": "water_pipe",
            "confidence": 0.89,
            "x1": 280.0,
            "y1": 200.0,
            "x2": 390.0,
            "y2": 290.0,
            "apex_x": 335.0,
            "apex_y": 245.0,
            "estimated_depth_m": 1.148,
        },
        {
            "image_name": "bscan_01.png",
            "class_name": "electrical_cable",
            "confidence": 0.92,
            "x1": 400.0,
            "y1": 100.0,
            "x2": 460.0,
            "y2": 150.0,
            "apex_x": 430.0,
            "apex_y": 125.0,
            "estimated_depth_m": 0.586,
        },
        {
            "image_name": "bscan_01.png",
            "class_name": "electrical_cable",
            "confidence": 0.85,
            "x1": 90.0,
            "y1": 120.0,
            "x2": 150.0,
            "y2": 170.0,
            "apex_x": 120.0,
            "apex_y": 145.0,
            "estimated_depth_m": 0.68,
        },
        {
            "image_name": "bscan_01.png",
            "class_name": "drainage",
            "confidence": 0.94,
            "x1": 200.0,
            "y1": 350.0,
            "x2": 410.0,
            "y2": 470.0,
            "apex_x": 305.0,
            "apex_y": 410.0,
            "estimated_depth_m": 1.922,
        },
    ]

    util_map = build_utility_map(sample_detections)
    summary = get_map_summary(util_map)

    print("Summary:", summary)
    for cls_name, by_image in util_map.items():
        print(f"\nClass: {cls_name}")
        for img_name, items in by_image.items():
            for item in items:
                print(f"  {img_name} -> x={item['position_px']['apex_x']}, depth={item['estimated_depth_m']} m")

    fig_full = plot_utility_map(sample_detections)
    fig_empty = plot_utility_map([])
    plt.close(fig_full)
    plt.close(fig_empty)
    print("\nGenerated scan-based utility map figures for sample and empty detections.")

    out_path = Path("data/sample_images/cross_section_test.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig_cs = plot_cross_section(sample_detections, image_width=640, max_depth_m=3.0)
    fig_cs.savefig(out_path, dpi=150)
    plt.close(fig_cs)

    fig_cs_empty = plot_cross_section([], image_width=640, max_depth_m=3.0)
    plt.close(fig_cs_empty)
    print(f"Saved cross-section test plot to {out_path}")
