"""Illustrative excavation safety warnings for detected GPR utilities.

NOTE: These warnings are illustrative demo alerts based on approximate
pixel-derived depths and are NOT certified excavation-safety guidance.
Always follow local utility-locating and excavation safety standards.
"""


def generate_safety_warnings(
    detections: list[dict],
    shallow_depth_threshold_m: float = 0.5,
) -> list[dict]:
    """Generate demo warnings for utilities at or shallower than the threshold depth.

    Returns an empty list when no detections fall within ``shallow_depth_threshold_m``.
    """
    if shallow_depth_threshold_m < 0:
        raise ValueError(
            f"shallow_depth_threshold_m must be non-negative, got {shallow_depth_threshold_m}"
        )

    warnings: list[dict] = []
    for det in detections:
        depth_m = det.get("estimated_depth_m")
        if depth_m is None:
            continue

        if float(depth_m) <= float(shallow_depth_threshold_m):
            class_name = det.get("class_name", "unknown")
            image_name = det.get("image_name", "unknown")
            message = (
                f"Demo shallow-utility alert: {class_name} in {image_name} "
                f"at estimated depth {float(depth_m):.2f} m "
                f"(<= {shallow_depth_threshold_m:.2f} m threshold). "
                "Illustrative only; not certified excavation guidance."
            )
            warnings.append(
                {
                    "class_name": class_name,
                    "image_name": image_name,
                    "estimated_depth_m": float(depth_m),
                    "message": message,
                }
            )

    return warnings


if __name__ == "__main__":
    sample_detections = [
        {
            "image_name": "bscan_01.png",
            "class_name": "electrical_cable",
            "estimated_depth_m": 0.35,
        },
        {
            "image_name": "bscan_01.png",
            "class_name": "water_pipe",
            "estimated_depth_m": 1.25,
        },
        {
            "image_name": "bscan_02.png",
            "class_name": "communication_cable",
            "estimated_depth_m": 0.48,
        },
    ]

    alerts = generate_safety_warnings(sample_detections, shallow_depth_threshold_m=0.5)
    print(f"Generated {len(alerts)} warning(s):")
    for alert in alerts:
        print(f"  [{alert['image_name']}] {alert['class_name']} ({alert['estimated_depth_m']} m): {alert['message']}")

    no_alerts = generate_safety_warnings(sample_detections, shallow_depth_threshold_m=0.2)
    print(f"Warnings at 0.2 m threshold: {no_alerts}")
