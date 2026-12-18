"""Scan-based utility route linking across parallel GPR B-scans.

NOTE: ``px_per_m`` and ``scan_spacing_m`` are user-supplied assumptions.
Linked routes represent scan-based geometric continuity across B-scans,
NOT GPS coordinates or physically verified underground utility routes.
"""

from collections import Counter
import math


def _make_point(
    scan_index: int,
    det: dict,
    scan_spacing_m: float,
    px_per_m: float,
) -> dict:
    """Convert a detection dict into a scan-space route point."""
    apex_x = float(det["apex_x"])
    depth_m = float(det.get("estimated_depth_m", 0.0))
    conf = det.get("confidence")
    return {
        "scan_index": scan_index,
        "along_m": round(scan_index * float(scan_spacing_m), 3),
        "across_m": round(apex_x / float(px_per_m), 3),
        "depth_m": round(depth_m, 3),
        "confidence": float(conf) if conf is not None else 0.0,
        "_apex_x": apex_x,
    }


def _compute_length_m(points: list[dict]) -> float:
    """Compute polyline length (m) across consecutive route points."""
    if len(points) < 2:
        return 0.0
    total = 0.0
    for p1, p2 in zip(points, points[1:]):
        total += math.sqrt(
            (p2["along_m"] - p1["along_m"]) ** 2
            + (p2["across_m"] - p1["across_m"]) ** 2
            + (p2["depth_m"] - p1["depth_m"]) ** 2
        )
    return round(total, 3)


def link_routes(
    scan_detections: list[list[dict]],
    scan_spacing_m: float = 1.0,
    px_per_m: float = 64.0,
    max_shift_px: float = 40.0,
    max_depth_change_m: float = 0.5,
) -> list[dict]:
    """Link same-class detections across consecutive B-scans into scan-based routes.

    Assumes ``px_per_m`` and ``scan_spacing_m`` are user-supplied survey
    assumptions. Routes are scan-based estimates, not GPS or verified routes.
    A route cannot skip scans.
    """
    if scan_spacing_m <= 0:
        raise ValueError(f"scan_spacing_m must be positive, got {scan_spacing_m}")
    if px_per_m <= 0:
        raise ValueError(f"px_per_m must be positive, got {px_per_m}")

    all_routes: list[dict] = []
    active_routes: list[dict] = []

    for scan_idx, detections in enumerate(scan_detections):
        # Build all valid (distance, active_route_pos, det_pos) pairs
        candidates: list[tuple[float, int, int]] = []
        for r_pos, route in enumerate(active_routes):
            last_pt = route["points"][-1]
            for d_pos, det in enumerate(detections):
                if det.get("class_name", "unknown") != route["class_name"]:
                    continue
                if det.get("apex_x") is None or det.get("estimated_depth_m") is None:
                    continue

                dx = abs(float(det["apex_x"]) - last_pt["_apex_x"])
                dd = abs(float(det["estimated_depth_m"]) - last_pt["depth_m"])
                if dx <= max_shift_px and dd <= max_depth_change_m:
                    norm_dx = dx / max(float(max_shift_px), 1e-6)
                    norm_dd = dd / max(float(max_depth_change_m), 1e-6)
                    dist = math.hypot(norm_dx, norm_dd)
                    candidates.append((dist, r_pos, d_pos))

        # Greedy one-to-one matching by smallest normalized distance
        candidates.sort(key=lambda item: item[0])
        matched_routes: set[int] = set()
        matched_dets: set[int] = set()
        next_active: list[dict] = []

        for _dist, r_pos, d_pos in candidates:
            if r_pos in matched_routes or d_pos in matched_dets:
                continue
            matched_routes.add(r_pos)
            matched_dets.add(d_pos)
            route = active_routes[r_pos]
            route["points"].append(
                _make_point(scan_idx, detections[d_pos], scan_spacing_m, px_per_m)
            )
            next_active.append(route)

        # Unlinked detections start new routes
        for d_pos, det in enumerate(detections):
            if d_pos in matched_dets or det.get("apex_x") is None:
                continue
            new_route = {
                "route_id": f"route_{len(all_routes) + 1}",
                "class_name": det.get("class_name", "unknown"),
                "points": [_make_point(scan_idx, det, scan_spacing_m, px_per_m)],
            }
            all_routes.append(new_route)
            next_active.append(new_route)

        # Only routes matched in this scan remain active for the next scan
        active_routes = next_active

    # Finalize route metrics and strip internal helper keys
    for route in all_routes:
        for pt in route["points"]:
            pt.pop("_apex_x", None)
        confs = [pt["confidence"] for pt in route["points"]]
        route["mean_confidence"] = round(sum(confs) / len(confs), 4) if confs else 0.0
        route["length_m"] = _compute_length_m(route["points"])

    return all_routes


def route_summary(routes: list[dict]) -> dict:
    """Return summary counts and total scan-based length for linked routes."""
    counts_by_class = dict(Counter(r.get("class_name", "unknown") for r in routes))
    multi_scan = sum(1 for r in routes if len(r.get("points", [])) > 1)
    total_length = round(sum(r.get("length_m", 0.0) for r in routes), 3)
    return {
        "total_routes": len(routes),
        "multi_scan_routes": multi_scan,
        "counts_by_class": counts_by_class,
        "total_length_m": total_length,
    }


if __name__ == "__main__":
    synthetic_scans = [
        [
            {"class_name": "water_pipe", "apex_x": 180.0, "estimated_depth_m": 1.10, "confidence": 0.90},
            {"class_name": "electrical_cable", "apex_x": 420.0, "estimated_depth_m": 0.45, "confidence": 0.88},
        ],
        [
            {"class_name": "water_pipe", "apex_x": 186.0, "estimated_depth_m": 1.14, "confidence": 0.92},
            {"class_name": "electrical_cable", "apex_x": 414.0, "estimated_depth_m": 0.47, "confidence": 0.86},
        ],
        [
            {"class_name": "water_pipe", "apex_x": 192.0, "estimated_depth_m": 1.16, "confidence": 0.91},
        ],
    ]

    linked = link_routes(synthetic_scans, scan_spacing_m=1.0, px_per_m=64.0)
    print("Route Summary:", route_summary(linked))
    for r in linked:
        print(
            f"  {r['route_id']} ({r['class_name']}): "
            f"{len(r['points'])} scans, length={r['length_m']} m, "
            f"mean_conf={r['mean_confidence']}"
        )
