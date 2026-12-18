"""Depth estimation from detected GPR hyperbolas.

NOTE: This module provides an approximate pixel-based depth estimate.
Real GPR depth calculation depends on soil dielectric permittivity (wave velocity)
and time-zero / travel-time calibration with field GPR data.
"""

import math

# Typical relative dielectric permittivity (epsilon_r) values;
# calibrated depths assume a uniform soil and a user-supplied time window.
SOIL_PERMITTIVITY: dict[str, float] = {
    "dry_sand": 4,
    "dry_soil": 9,
    "wet_soil": 20,
    "clay": 15,
    "concrete": 7,
}


def estimate_depth(
    apex_y: float,
    image_height: int,
    max_depth_m: float = 3.0,
) -> float:
    """Estimate approximate depth in metres from vertical pixel position.

    Depth increases linearly from 0.0 m at the top (y = 0) to ``max_depth_m``
    at the bottom (y = image_height). This is an approximate pixel-based
    estimate that requires calibration with real GPR survey parameters.
    """
    if image_height <= 0:
        raise ValueError(f"image_height must be positive, got {image_height}")
    if max_depth_m < 0:
        raise ValueError(f"max_depth_m must be non-negative, got {max_depth_m}")

    # Clamp pixel coordinate so depth stays within [0.0, max_depth_m]
    clamped_y = max(0.0, min(float(apex_y), float(image_height)))
    depth_m = (clamped_y / float(image_height)) * float(max_depth_m)
    return round(depth_m, 3)


def add_depth_estimates(
    detections: list[dict],
    image_height: int,
    max_depth_m: float = 3.0,
) -> list[dict]:
    """Add ``estimated_depth_m`` to each detection dictionary using its ``apex_y``."""
    for det in detections:
        det["estimated_depth_m"] = estimate_depth(
            apex_y=det["apex_y"],
            image_height=image_height,
            max_depth_m=max_depth_m,
        )
    return detections


def estimate_depth_calibrated(
    apex_y: float,
    image_height: int,
    time_window_ns: float,
    rel_permittivity: float,
) -> float:
    """Estimate depth (m) from two-way travel time and soil relative permittivity.

    Assumes a uniform soil medium and a user-supplied time window (ns).
    """
    if image_height <= 0:
        raise ValueError(f"image_height must be positive, got {image_height}")
    if time_window_ns < 0:
        raise ValueError(f"time_window_ns must be non-negative, got {time_window_ns}")
    if rel_permittivity <= 0:
        raise ValueError(f"rel_permittivity must be positive, got {rel_permittivity}")

    # Clamp pixel coordinate so travel time stays within [0.0, time_window_ns]
    clamped_y = max(0.0, min(float(apex_y), float(image_height)))
    t_ns = (clamped_y / float(image_height)) * float(time_window_ns)
    velocity_m_per_ns = 0.3 / math.sqrt(float(rel_permittivity))
    depth_m = velocity_m_per_ns * t_ns / 2.0
    return round(depth_m, 3)


def add_calibrated_depths(
    detections: list[dict],
    image_height: int,
    time_window_ns: float,
    soil_type: str,
) -> list[dict]:
    """Add calibrated ``estimated_depth_m`` and ``depth_method`` to each detection.

    Assumes a uniform soil and a user-supplied time window.
    """
    if soil_type not in SOIL_PERMITTIVITY:
        valid = ", ".join(SOIL_PERMITTIVITY)
        raise ValueError(f"Unknown soil_type '{soil_type}'. Expected one of: {valid}")

    rel_permittivity = SOIL_PERMITTIVITY[soil_type]
    for det in detections:
        det["estimated_depth_m"] = estimate_depth_calibrated(
            apex_y=det["apex_y"],
            image_height=image_height,
            time_window_ns=time_window_ns,
            rel_permittivity=rel_permittivity,
        )
        det["depth_method"] = "calibrated"
    return detections


if __name__ == "__main__":
    sample_height = 640
    sample_detections = [
        {"class_name": "electrical_cable", "apex_x": 150.0, "apex_y": 128.0},
        {"class_name": "water_pipe", "apex_x": 320.0, "apex_y": 320.0},
        {"class_name": "drainage", "apex_x": 480.0, "apex_y": 512.0},
    ]

    updated = add_depth_estimates(sample_detections, image_height=sample_height)
    print("Sample depth estimates (max_depth_m=3.0, image_height=640):")
    for item in updated:
        print(
            f"  {item['class_name']} at y={item['apex_y']} px -> "
            f"{item['estimated_depth_m']} m"
        )

    calibrated_detections = [dict(d) for d in sample_detections]
    add_calibrated_depths(
        calibrated_detections,
        image_height=sample_height,
        time_window_ns=60.0,
        soil_type="dry_soil",
    )
    print("\nSample calibrated depths (soil=dry_soil, time_window_ns=60.0):")
    for item in calibrated_detections:
        print(
            f"  {item['class_name']} at y={item['apex_y']} px -> "
            f"{item['estimated_depth_m']} m ({item['depth_method']})"
        )
