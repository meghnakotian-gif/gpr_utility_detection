"""Multi-scan GPR survey processing and simulated route evaluation.

NOTE: Survey route evaluation is performed on simulated GPR data only
and is not a substitute for field utility verification.
"""

import csv
from collections import Counter
from pathlib import Path
import cv2

from modules.depth import add_depth_estimates
from modules.detect import detect, load_model
from modules.routes import link_routes


def process_survey(
    folder: str | Path = "data/survey",
    model_path: str | Path = "models/gpr_yolo.pt",
    conf: float = 0.25,
    max_depth_m: float = 3.0,
    scan_spacing_m: float = 1.0,
) -> tuple[list[list[dict]], list[dict]]:
    """Run detection, depth estimation, and route linking across survey scans."""
    survey_dir = Path(folder)
    scan_files = sorted(survey_dir.glob("survey_scan_*.png"))
    if not scan_files:
        raise FileNotFoundError(f"No survey_scan_*.png files found in {survey_dir}")

    model = load_model(model_path)
    scan_detections: list[list[dict]] = []

    for scan_path in scan_files:
        img = cv2.imread(str(scan_path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Could not read scan image: {scan_path}")

        detections = detect(model, scan_path, conf=conf)
        add_depth_estimates(
            detections, image_height=img.shape[0], max_depth_m=max_depth_m
        )
        for det in detections:
            det["image_name"] = scan_path.name
        scan_detections.append(detections)

    routes = link_routes(scan_detections, scan_spacing_m=scan_spacing_m)
    return scan_detections, routes


def evaluate_routes(
    routes: list[dict],
    truth_csv: str | Path = "data/survey/truth.csv",
    max_px: float = 25.0,
    px_per_m: float = 64.0,
) -> dict:
    """Evaluate predicted routes against simulated survey ground truth.

    Evaluated on simulated data only. Computes detection recall, mean route
    purity (fraction of each route's points belonging to its majority truth
    route_id), and predicted vs true route counts.
    """
    truth_path = Path(truth_csv)
    if not truth_path.exists():
        raise FileNotFoundError(f"Truth CSV not found: {truth_path}")

    with truth_path.open("r", newline="", encoding="utf-8") as f:
        truth_rows = [
            {
                "scan_index": int(row["scan_index"]),
                "route_id": row["route_id"],
                "class_name": row["class"],
                "apex_x": float(row["apex_x"]),
                "apex_y": float(row["apex_y"]),
            }
            for row in csv.DictReader(f)
        ]

    # Flatten predicted points with reconstructed pixel apex_x
    pred_points: list[tuple[int, str, float]] = []
    for r_idx, route in enumerate(routes):
        cls_name = route.get("class_name", "unknown")
        for pt in route.get("points", []):
            pred_x = float(pt["across_m"]) * float(px_per_m)
            pred_points.append((pt["scan_index"], cls_name, pred_x, r_idx))

    # 1. Detection recall: one-to-one greedy matching of truth points to predictions
    used_preds: set[int] = set()
    matched_truth = 0
    for t in truth_rows:
        best_idx = None
        best_dx = float("inf")
        for p_idx, (s_idx, p_cls, p_x, _r_idx) in enumerate(pred_points):
            if p_idx in used_preds:
                continue
            if s_idx == t["scan_index"] and p_cls == t["class_name"]:
                dx = abs(p_x - t["apex_x"])
                if dx <= max_px and dx < best_dx:
                    best_dx = dx
                    best_idx = p_idx
        if best_idx is not None:
            used_preds.add(best_idx)
            matched_truth += 1

    detection_recall = (
        round(matched_truth / len(truth_rows), 4) if truth_rows else 0.0
    )

    # 2. Route purity: majority truth route_id fraction per predicted route
    purities: list[float] = []
    for route in routes:
        pts = route.get("points", [])
        if not pts:
            continue
        cls_name = route.get("class_name", "unknown")
        matched_ids: list[str] = []
        for pt in pts:
            pred_x = float(pt["across_m"]) * float(px_per_m)
            best_rid = None
            best_dx = float("inf")
            for t in truth_rows:
                if t["scan_index"] == pt["scan_index"] and t["class_name"] == cls_name:
                    dx = abs(pred_x - t["apex_x"])
                    if dx <= max_px and dx < best_dx:
                        best_dx = dx
                        best_rid = t["route_id"]
            if best_rid is not None:
                matched_ids.append(best_rid)

        if matched_ids:
            majority_count = Counter(matched_ids).most_common(1)[0][1]
            purities.append(majority_count / len(pts))
        else:
            purities.append(0.0)

    route_purity = round(sum(purities) / len(purities), 4) if purities else 0.0
    true_route_ids = {t["route_id"] for t in truth_rows}

    return {
        "detection_recall": detection_recall,
        "route_purity": route_purity,
        "predicted_routes": len(routes),
        "true_routes": len(true_route_ids),
        "matched_truth_points": matched_truth,
        "total_truth_points": len(truth_rows),
    }


if __name__ == "__main__":
    scans, linked_routes = process_survey()
    metrics = evaluate_routes(linked_routes)
    print(f"Processed {len(scans)} survey scans (simulated data only).")
    print("Evaluation Report:", metrics)
