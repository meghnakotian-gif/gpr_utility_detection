"""Utility mapping structure and summary helpers for detected GPR utilities.

Organizes detections by utility class and B-scan image name using image-space
pixel coordinates and approximate depth estimates (no GPS or physical survey
coordinates are inferred).
"""

from collections import defaultdict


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
