"""Depth estimation from detected GPR hyperbolas.

NOTE: This module provides an approximate pixel-based depth estimate.
Real GPR depth calculation depends on soil dielectric permittivity (wave velocity)
and time-zero / travel-time calibration with field GPR data.
"""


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
