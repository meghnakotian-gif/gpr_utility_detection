"""Generate simulated 640x640 GPR B-scan images with YOLO labels and metadata."""

import argparse
import csv
from pathlib import Path
import cv2
import numpy as np

IMG_SIZE = 640
SEED = 42

# Utility class definitions with distinct visual hyperbola signatures:
# (name, spread_range, half_width_range, depth_span_range, amplitude_range, thickness_range)
CLASS_SPECS = {
    0: {
        "name": "water_pipe",
        "spread": (1.15, 1.45),
        "half_width": (55, 80),
        "amplitude": (70.0, 95.0),
        "thickness": (4.5, 6.0),
    },
    1: {
        "name": "drainage",
        "spread": (1.60, 2.10),
        "half_width": (90, 130),
        "amplitude": (85.0, 115.0),
        "thickness": (7.0, 9.5),
    },
    2: {
        "name": "electrical_cable",
        "spread": (0.75, 1.00),
        "half_width": (30, 48),
        "amplitude": (105.0, 135.0),
        "thickness": (2.8, 3.8),
    },
    3: {
        "name": "communication_cable",
        "spread": (0.70, 0.95),
        "half_width": (25, 42),
        "amplitude": (32.0, 50.0),
        "thickness": (2.2, 3.2),
    },
}


def make_background(rng: np.random.Generator) -> np.ndarray:
    """Create a 640x640 grey background with horizontal GPR banding and noise."""
    y = np.arange(IMG_SIZE, dtype=np.float32)[:, None]
    base = rng.uniform(110.0, 135.0)
    # Direct-wave near surface + periodic soil-layer horizontal banding
    freq1 = rng.uniform(0.06, 0.14)
    freq2 = rng.uniform(0.18, 0.30)
    phase = rng.uniform(0.0, 2.0 * np.pi)
    banding = (
        rng.uniform(14.0, 24.0) * np.sin(y * freq1 + phase)
        + rng.uniform(6.0, 12.0) * np.cos(y * freq2)
        + rng.uniform(18.0, 30.0) * np.exp(-y / rng.uniform(18.0, 32.0))
    )
    img = np.full((IMG_SIZE, IMG_SIZE), base, dtype=np.float32) + banding
    noise = rng.normal(0.0, rng.uniform(7.0, 12.0), size=(IMG_SIZE, IMG_SIZE))
    return img + noise.astype(np.float32)


def draw_hyperbola(
    img: np.ndarray,
    rng: np.random.Generator,
    class_id: int,
    apex_x: int,
    apex_y: int,
    hard: bool = False,
) -> tuple[int, int, int, int]:
    """Draw a bright hyperbola with dark side bands and return its pixel bbox."""
    spec = CLASS_SPECS[class_id]
    spread = rng.uniform(*spec["spread"])
    half_w = int(rng.integers(*spec["half_width"]))
    amplitude = rng.uniform(*spec["amplitude"])
    sigma = rng.uniform(*spec["thickness"])

    if hard:
        # Vary hyperbola width and brightness, and partly fade some utilities
        spread *= float(rng.uniform(0.8, 1.25))
        half_w = max(18, int(round(half_w * rng.uniform(0.75, 1.3))))
        amplitude *= float(rng.uniform(0.55, 1.35))

    x_min = max(0, apex_x - half_w)
    x_max = min(IMG_SIZE - 1, apex_x + half_w)

    x_grid = np.arange(x_min, x_max + 1, dtype=np.float32)[None, :]
    y_grid = np.arange(IMG_SIZE, dtype=np.float32)[:, None]

    # Hyperbolic travel-time curve: y(x) = apex_y + sqrt(offset^2 + ((x - apex_x)/spread)^2) - offset
    offset = 25.0
    y_curve = apex_y + np.sqrt(offset**2 + ((x_grid - apex_x) / spread) ** 2) - offset

    # Taper amplitude slightly toward the wings
    wing_dist = np.abs(x_grid - apex_x) / max(half_w, 1)
    taper = np.clip(1.0 - 0.45 * (wing_dist**2), 0.25, 1.0)
    if hard and rng.random() < 0.45:
        # Partly fade one side or outer wing of the hyperbola
        side_sign = 1.0 if rng.random() < 0.5 else -1.0
        fade_mask = np.clip(1.0 - 0.65 * np.maximum(0.0, side_sign * (x_grid - apex_x) / max(half_w, 1)), 0.2, 1.0)
        taper = taper * fade_mask

    # Ricker-like wavelet: bright central ridge flanked by a dark band on each side
    dy = y_grid - y_curve
    norm_d = dy / sigma
    wavelet = (1.0 - 0.85 * (norm_d**2)) * np.exp(-(norm_d**2) / 1.6)
    img[:, x_min : x_max + 1] += amplitude * taper * wavelet

    # Tight bounding box around the visible hyperbola
    pad_y = int(np.ceil(2.2 * sigma))
    y_min = max(0, int(np.floor(np.min(y_curve))) - pad_y)
    y_max = min(IMG_SIZE - 1, int(np.ceil(np.max(y_curve))) + pad_y)
    return x_min, y_min, x_max, y_max


def to_yolo_line(class_id: int, bbox: tuple[int, int, int, int]) -> str:
    """Convert pixel (x_min, y_min, x_max, y_max) to normalized YOLO label string."""
    x_min, y_min, x_max, y_max = bbox
    xc = ((x_min + x_max) / 2.0) / IMG_SIZE
    yc = ((y_min + y_max) / 2.0) / IMG_SIZE
    w = (x_max - x_min) / IMG_SIZE
    h = (y_max - y_min) / IMG_SIZE
    return f"{class_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"


def _apply_hard_variations(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply realistic GPR clutter, depth attenuation, blur, and wide-range noise."""
    out = img.astype(np.float32)
    y = np.arange(IMG_SIZE, dtype=np.float32)[:, None]

    # 1. Depth-fading gain (deeper = weaker signal contrast around mean)
    bottom_gain = float(rng.uniform(0.4, 0.7))
    depth_gain = 1.0 - (1.0 - bottom_gain) * (y / float(IMG_SIZE))
    mean_val = float(np.mean(out))
    out = mean_val + (out - mean_val) * depth_gain

    # 2. Bright direct ground-wave band near the top
    gw_center = float(rng.uniform(12.0, 32.0))
    gw_sigma = float(rng.uniform(5.0, 11.0))
    gw_amp = float(rng.uniform(35.0, 75.0))
    out += gw_amp * np.exp(-((y - gw_center) ** 2) / (2.0 * gw_sigma**2))

    # 3. Faint horizontal soil layers
    for _ in range(int(rng.integers(2, 5))):
        ly = float(rng.uniform(60.0, IMG_SIZE - 40.0))
        l_amp = float(rng.uniform(-14.0, 14.0))
        l_sig = float(rng.uniform(3.0, 8.0))
        out += l_amp * np.exp(-((y - ly) ** 2) / (2.0 * l_sig**2))

    # 4. Small speckle clutter reflections
    for _ in range(int(rng.integers(15, 40))):
        cx = int(rng.integers(10, IMG_SIZE - 10))
        cy = int(rng.integers(20, IMG_SIZE - 20))
        rx = int(rng.integers(3, 10))
        ry = int(rng.integers(2, 5))
        amp = float(rng.uniform(-35.0, 45.0))
        x0, x1 = max(0, cx - rx), min(IMG_SIZE, cx + rx + 1)
        y0, y1 = max(0, cy - ry), min(IMG_SIZE, cy + ry + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        blob = np.exp(-(((xx - cx) / max(rx, 1)) ** 2 + ((yy - cy) / max(ry, 1)) ** 2))
        out[y0:y1, x0:x1] += amp * blob

    # 5. Random brightness and contrast
    contrast = float(rng.uniform(0.75, 1.3))
    brightness = float(rng.uniform(-22.0, 22.0))
    out = (out - 128.0) * contrast + 128.0 + brightness

    # 6. Random Gaussian blur
    k = int(rng.choice([0, 3, 5]))
    if k > 0:
        out = cv2.GaussianBlur(out, (k, k), 0)

    # 7. Wide-range Gaussian noise
    extra_sigma = float(rng.uniform(8.0, 30.0))
    out += rng.normal(0.0, extra_sigma, size=out.shape).astype(np.float32)
    return out


def generate_sample(
    rng: np.random.Generator,
    hard: bool = False,
) -> tuple[np.ndarray, list[tuple[int, int, int, tuple[int, int, int, int]]]]:
    """Generate one 640x640 B-scan image and list of (class_id, apex_x, apex_y, bbox)."""
    img = make_background(rng)
    num_utilities = int(rng.integers(1, 5))
    utilities = []
    placed_apexes: list[tuple[int, int]] = []

    for _ in range(num_utilities):
        class_id = int(rng.integers(0, 4))
        # Pick an apex that stays clear of borders and other utilities
        for _attempt in range(25):
            ax = int(rng.integers(80, IMG_SIZE - 80))
            ay = int(rng.integers(75, IMG_SIZE - 160))
            if all(abs(ax - px) > 70 or abs(ay - py) > 65 for px, py in placed_apexes):
                break
        placed_apexes.append((ax, ay))
        bbox = draw_hyperbola(img, rng, class_id, ax, ay, hard=hard)
        utilities.append((class_id, ax, ay, bbox))

    if hard:
        img = _apply_hard_variations(img, rng)

    img_u8 = np.clip(img, 0, 255).astype(np.uint8)
    return img_u8, utilities


def write_data_yaml(out_root: Path) -> None:
    """Create YOLO dataset configuration file data.yaml."""
    lines = [
        f"path: {out_root.as_posix()}",
        "train: images/train",
        "val: images/val",
        "names:",
    ]
    for cid, spec in CLASS_SPECS.items():
        lines.append(f"  {cid}: {spec['name']}")
    (out_root / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_preview(
    samples: list[tuple[np.ndarray, list[tuple[int, int, int, tuple[int, int, int, int]]]]],
    out_path: Path,
) -> None:
    """Save a 2x2 grid preview of 4 sample images with bounding boxes drawn."""
    colors = {
        0: (255, 180, 0),    # water_pipe
        1: (0, 220, 0),      # drainage
        2: (0, 80, 255),     # electrical_cable
        3: (220, 100, 255),  # communication_cable
    }
    tiles = []
    for img_u8, utilities in samples[:4]:
        vis = cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR)
        for cid, _ax, _ay, (x1, y1, x2, y2) in utilities:
            color = colors[cid]
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            label = CLASS_SPECS[cid]["name"]
            cv2.putText(
                vis,
                label,
                (x1, max(16, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )
        tiles.append(vis)

    while len(tiles) < 4:
        tiles.append(np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8))

    top = np.hstack([tiles[0], tiles[1]])
    bottom = np.hstack([tiles[2], tiles[3]])
    grid = np.vstack([top, bottom])
    cv2.imwrite(str(out_path), grid)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate simulated GPR B-scan dataset.")
    parser.add_argument("--num", type=int, default=300, help="Total images to generate.")
    parser.add_argument(
        "--hard",
        action="store_true",
        help="Add realistic clutter, depth attenuation, blur, and wide-range noise.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="data/simulated",
        help="Output dataset root directory.",
    )
    args = parser.parse_args()

    rng = np.random.default_rng(SEED)
    out_root = Path(args.out)
    for split in ("train", "val"):
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    train_count = int(round(args.num * 0.8))
    indices = np.arange(args.num)
    rng.shuffle(indices)
    train_set = set(indices[:train_count].tolist())

    metadata_rows = []
    preview_samples = []

    for idx in range(args.num):
        split = "train" if idx in train_set else "val"
        img_name = f"bscan_{idx:04d}.png"
        label_name = f"bscan_{idx:04d}.txt"

        img_u8, utilities = generate_sample(rng, hard=args.hard)
        cv2.imwrite(str(out_root / "images" / split / img_name), img_u8)

        yolo_lines = []
        for cid, ax, ay, bbox in utilities:
            yolo_lines.append(to_yolo_line(cid, bbox))
            metadata_rows.append([img_name, CLASS_SPECS[cid]["name"], ax, ay])

        (out_root / "labels" / split / label_name).write_text(
            "\n".join(yolo_lines) + "\n", encoding="utf-8"
        )

        if len(preview_samples) < 4:
            preview_samples.append((img_u8, utilities))

    with (out_root / "metadata.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_name", "class", "apex_x_px", "apex_y_px"])
        writer.writerows(metadata_rows)

    write_data_yaml(out_root)
    save_preview(preview_samples, out_root / "preview.png")
    print(f"Generated {args.num} images in {out_root}")


if __name__ == "__main__":
    main()
