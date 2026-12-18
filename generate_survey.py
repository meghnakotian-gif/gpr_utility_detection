"""Generate a simulated multi-scan GPR survey with persistent buried utility routes."""

import argparse
import csv
from pathlib import Path
import cv2
import numpy as np

from generate_dataset import CLASS_SPECS, IMG_SIZE, draw_hyperbola, make_background

SEED = 42


def _define_routes(rng: np.random.Generator) -> list[dict]:
    """Define 2-3 buried utility routes that persist across parallel B-scans."""
    num_routes = int(rng.integers(2, 4))
    routes: list[dict] = []
    used_x: list[int] = []

    for route_idx in range(num_routes):
        class_id = int(rng.integers(0, 4))
        for _ in range(25):
            start_x = int(rng.integers(100, IMG_SIZE - 100))
            if all(abs(start_x - px) > 90 for px in used_x):
                break
        used_x.append(start_x)
        start_y = int(rng.integers(90, IMG_SIZE - 180))

        routes.append(
            {
                "route_id": f"route_{route_idx + 1}",
                "class_id": class_id,
                "class_name": CLASS_SPECS[class_id]["name"],
                "start_x": start_x,
                "start_y": start_y,
                "drift_x": float(rng.uniform(-8.0, 8.0)),
                "drift_y": float(rng.uniform(-6.0, 6.0)),
            }
        )
    return routes


def generate_survey(num_scans: int, spacing_m: float, out_dir: Path) -> None:
    """Generate parallel GPR B-scans and ground-truth CSV for a simulated survey."""
    rng = np.random.default_rng(SEED)
    out_dir.mkdir(parents=True, exist_ok=True)
    routes = _define_routes(rng)

    truth_rows: list[list] = []

    for scan_idx in range(num_scans):
        img = make_background(rng)

        for route in routes:
            jitter_x = float(rng.uniform(-2.0, 2.0))
            jitter_y = float(rng.uniform(-1.5, 1.5))

            ax = int(
                np.clip(
                    round(route["start_x"] + scan_idx * route["drift_x"] + jitter_x),
                    60,
                    IMG_SIZE - 60,
                )
            )
            ay = int(
                np.clip(
                    round(route["start_y"] + scan_idx * route["drift_y"] + jitter_y),
                    60,
                    IMG_SIZE - 140,
                )
            )

            draw_hyperbola(img, rng, route["class_id"], ax, ay)
            truth_rows.append(
                [scan_idx, route["route_id"], route["class_name"], ax, ay]
            )

        scan_path = out_dir / f"survey_scan_{scan_idx:02d}.png"
        cv2.imwrite(str(scan_path), np.clip(img, 0, 255).astype(np.uint8))

    truth_path = out_dir / "truth.csv"
    with truth_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["scan_index", "route_id", "class", "apex_x", "apex_y"])
        writer.writerows(truth_rows)

    print(
        f"Generated {num_scans} scans (spacing {spacing_m} m) and {len(routes)} routes in {out_dir}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a simulated multi-scan GPR survey."
    )
    parser.add_argument(
        "--scans", type=int, default=6, help="Number of parallel B-scans to generate."
    )
    parser.add_argument(
        "--spacing-m", type=float, default=1.0, help="Spacing between parallel scans (m)."
    )
    args = parser.parse_args()

    generate_survey(
        num_scans=args.scans,
        spacing_m=args.spacing_m,
        out_dir=Path("data/survey"),
    )


if __name__ == "__main__":
    main()
