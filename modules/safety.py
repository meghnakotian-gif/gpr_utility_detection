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


# Illustrative risk weights per utility class (not certified safety guidance)
CLASS_RISK_WEIGHTS: dict[str, int] = {
    "electrical_cable": 40,
    "communication_cable": 30,
    "water_pipe": 25,
    "drainage": 15,
}

# Illustrative hand-dig buffer distances in metres (not certified guidance)
HAND_DIG_BUFFERS_M: dict[str, float] = {
    "High": 1.0,
    "Medium": 0.6,
    "Low": 0.3,
}


def assess_risk(
    detection: dict,
    shallow_threshold_m: float = 0.5,
) -> dict:
    """Compute an illustrative risk assessment for a single utility detection.

    Combines utility class weight, depth shallowness, and model confidence into
    a 0-100 score. Illustrative only; not certified excavation-safety guidance.
    """
    if shallow_threshold_m < 0:
        raise ValueError(
            f"shallow_threshold_m must be non-negative, got {shallow_threshold_m}"
        )

    class_name = detection.get("class_name", "unknown")
    class_pts = CLASS_RISK_WEIGHTS.get(class_name, 20)

    depth_m = detection.get("estimated_depth_m")
    if depth_m is None:
        shallow_pts = 20
        depth_desc = "unknown depth"
    else:
        d = float(depth_m)
        if d <= shallow_threshold_m:
            shallow_pts = 45
            depth_desc = f"shallow depth {d:.2f} m (<= {shallow_threshold_m:.2f} m)"
        else:
            decay = max(0.0, 1.0 - (d - shallow_threshold_m) / 2.5)
            shallow_pts = max(5, round(45 * decay))
            depth_desc = f"depth {d:.2f} m (> {shallow_threshold_m:.2f} m)"

    conf_raw = detection.get("confidence")
    conf = 0.5 if conf_raw is None else max(0.0, min(1.0, float(conf_raw)))
    conf_pts = round(15 * conf)

    risk_score = min(100, max(0, int(class_pts + shallow_pts + conf_pts)))

    if risk_score >= 70:
        risk_level = "High"
    elif risk_score >= 40:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    return {
        "risk_level": risk_level,
        "risk_score": risk_score,
        "suggested_hand_dig_buffer_m": HAND_DIG_BUFFERS_M[risk_level],
        "reason": (
            f"{class_name} at {depth_desc}, confidence {conf:.2f} "
            "(illustrative only; not certified guidance)"
        ),
    }


def add_risk_assessments(
    detections: list[dict],
    shallow_threshold_m: float = 0.5,
) -> list[dict]:
    """Attach illustrative risk assessment fields to each detection dictionary."""
    for det in detections:
        det.update(assess_risk(det, shallow_threshold_m=shallow_threshold_m))
    return detections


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

    risk_samples = [
        {"class_name": "electrical_cable", "estimated_depth_m": 0.35, "confidence": 0.92},
        {"class_name": "water_pipe", "estimated_depth_m": 1.25, "confidence": 0.85},
        {"class_name": "drainage", "estimated_depth_m": 2.40, "confidence": 0.70},
    ]
    add_risk_assessments(risk_samples)
    print("\nSample risk assessments:")
    for item in risk_samples:
        print(
            f"  {item['class_name']}: {item['risk_level']} ({item['risk_score']}/100), "
            f"buffer={item['suggested_hand_dig_buffer_m']} m - {item['reason']}"
        )
