"""OpenCV preprocessing utilities for GPR B-scan images."""

from pathlib import Path
import sys
import tempfile
import cv2
import numpy as np


def load_image(path: str | Path) -> np.ndarray:
    """Read an image from disk as grayscale using OpenCV."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not load image from: {path}")
    return img


def remove_noise(
    img: np.ndarray,
    ksize: tuple[int, int] = (5, 5),
    sigma: float = 0.0,
) -> np.ndarray:
    """Apply Gaussian blur to suppress high-frequency speckle noise."""
    return cv2.GaussianBlur(img, ksize, sigma)


def remove_background(img: np.ndarray) -> np.ndarray:
    """Subtract row-wise mean to remove horizontal banding in GPR B-scans."""
    img_float = img.astype(np.float32)
    # Each row corresponds to a constant two-way travel time (depth);
    # subtracting the row mean suppresses direct-wave and soil-layer bands.
    row_mean = np.mean(img_float, axis=1, keepdims=True)
    return img_float - row_mean


def enhance_contrast(
    img: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)."""
    # CLAHE requires 8-bit or 16-bit unsigned integers.
    img_uint8 = img if img.dtype == np.uint8 else normalize(img)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(img_uint8)


def normalize(img: np.ndarray) -> np.ndarray:
    """Scale pixel values linearly to the 0-255 uint8 range."""
    return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def preprocess(path: str | Path) -> np.ndarray:
    """Run the full GPR B-scan preprocessing pipeline and return the cleaned image."""
    img = load_image(path)
    img = remove_noise(img)
    img = remove_background(img)
    img = enhance_contrast(img)
    img = normalize(img)
    return img


def _make_synthetic_bscan(width: int = 400, height: int = 300) -> np.ndarray:
    """Generate a noisy grey B-scan with horizontal banding and hyperbola curves."""
    rng = np.random.default_rng(42)
    # Base grey background + horizontal banding (simulated direct-wave clutter)
    y_coords = np.arange(height, dtype=np.float32)[:, None]
    banding = 25.0 * np.sin(y_coords * 0.15) + 15.0 * np.exp(-y_coords / 20.0)
    bscan = np.full((height, width), 120.0, dtype=np.float32) + banding

    # Add 3 synthetic hyperbolas: y = sqrt(y0^2 + ((x - x0) / v)^2)
    x_coords = np.arange(width, dtype=np.float32)[None, :]
    hyperbolas = [
        (90.0, 70.0, 1.4, 55.0),
        (210.0, 130.0, 1.6, 65.0),
        (310.0, 100.0, 1.3, 50.0),
    ]
    for x0, y0, spread, amplitude in hyperbolas:
        y_hyp = np.sqrt(y0**2 + ((x_coords - x0) / spread) ** 2)
        # Bright-dark Ricker-like wavelet across the hyperbola curve
        dist = y_coords - y_hyp
        bscan += amplitude * (1.0 - 0.5 * (dist / 3.0) ** 2) * np.exp(-(dist**2) / 18.0)

    # Add Gaussian speckle noise
    noise = rng.normal(0.0, 10.0, size=(height, width)).astype(np.float32)
    return np.clip(bscan + noise, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    output_path = Path("data/sample_images/preprocess_test.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    temp_file: Path | None = None
    if len(sys.argv) > 1:
        input_path = Path(sys.argv[1])
    else:
        synthetic = _make_synthetic_bscan()
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            temp_file = Path(tmp.name)
        cv2.imwrite(str(temp_file), synthetic)
        input_path = temp_file

    try:
        before = load_image(input_path)
        after = preprocess(input_path)
        # Stack original and preprocessed images side by side with a 4px white divider
        divider = np.full((before.shape[0], 4), 255, dtype=np.uint8)
        comparison = np.hstack([before, divider, after])
        cv2.imwrite(str(output_path), comparison)
        print(f"Saved side-by-side comparison to {output_path}")
    finally:
        if temp_file is not None and temp_file.exists():
            temp_file.unlink()
