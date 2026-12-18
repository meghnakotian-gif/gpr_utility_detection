"""Evaluate YOLO GPR detection robustness under synthetic Gaussian noise.

NOTE: Evaluated on simulated GPR data only; results do not represent
field survey performance.
"""

from pathlib import Path
import tempfile
import cv2
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np

from modules.detect import detect, load_model

SEED = 42


def _compute_iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    """Compute Intersection-over-Union between two (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter_w = max(0.0, ix2 - ix1)
    inter_h = max(0.0, iy2 - iy1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0.0 else 0.0


def _load_yolo_boxes(label_path: Path, width: int, height: int) -> list[tuple[int, tuple[float, float, float, float]]]:
    """Load normalized YOLO label lines as (class_id, (x1, y1, x2, y2)) in pixels."""
    if not label_path.exists():
        return []

    boxes: list[tuple[int, tuple[float, float, float, float]]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls_id = int(parts[0])
        xc, yc, w, h = [float(v) for v in parts[1:]]
        x1 = (xc - w / 2.0) * width
        y1 = (yc - h / 2.0) * height
        x2 = (xc + w / 2.0) * width
        y2 = (yc + h / 2.0) * height
        boxes.append((cls_id, (x1, y1, x2, y2)))
    return boxes


def evaluate_robustness(
    model_path: str | Path = "models/gpr_yolo.pt",
    img_dir: str | Path = "data/simulated/images/val",
    label_dir: str | Path = "data/simulated/labels/val",
    noise_levels: tuple[int | float, ...] = (0, 10, 20, 30, 40),
    conf: float = 0.25,
    iou_thr: float = 0.5,
) -> list[dict]:
    """Evaluate precision, recall, and F1 across Gaussian noise levels (simulated data only)."""
    img_root = Path(img_dir)
    label_root = Path(label_dir)
    val_images = sorted(img_root.glob("*.png"))
    if not val_images:
        raise FileNotFoundError(f"No validation images found in {img_root}")

    model = load_model(model_path)
    results: list[dict] = []

    for sigma in noise_levels:
        rng = np.random.default_rng(SEED + int(sigma))
        tp = 0
        fp = 0
        fn = 0

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / "noisy_val.png"

            for img_path in val_images:
                img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
                if img is None:
                    continue

                h, w = img.shape[:2]
                gt_boxes = _load_yolo_boxes(label_root / f"{img_path.stem}.txt", w, h)

                if sigma > 0:
                    noise = rng.normal(0.0, float(sigma), size=img.shape)
                    noisy = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
                else:
                    noisy = img

                cv2.imwrite(str(tmp_path), noisy)
                preds = detect(model, tmp_path, conf=conf)
                preds_sorted = sorted(preds, key=lambda d: d["confidence"], reverse=True)

                matched_gt: set[int] = set()
                for pred in preds_sorted:
                    p_box = (pred["x1"], pred["y1"], pred["x2"], pred["y2"])
                    p_cls = pred["class_id"]

                    best_idx = None
                    best_iou = 0.0
                    for idx, (gt_cls, gt_box) in enumerate(gt_boxes):
                        if idx in matched_gt or gt_cls != p_cls:
                            continue
                        iou = _compute_iou(p_box, gt_box)
                        if iou >= iou_thr and iou > best_iou:
                            best_iou = iou
                            best_idx = idx

                    if best_idx is not None:
                        matched_gt.add(best_idx)
                        tp += 1
                    else:
                        fp += 1

                fn += len(gt_boxes) - len(matched_gt)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2.0 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        results.append(
            {
                "noise_sigma": sigma,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
            }
        )

    return results


def plot_robustness(results: list[dict]) -> Figure:
    """Plot precision and recall vs. Gaussian noise sigma (simulated data only)."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.set_title("Detection Robustness vs. Gaussian Noise (Simulated Data Only)")
    ax.set_xlabel("Gaussian Noise Sigma (pixel intensity)")
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.35)

    if results:
        sigmas = [r["noise_sigma"] for r in results]
        precisions = [r["precision"] for r in results]
        recalls = [r["recall"] for r in results]

        ax.plot(sigmas, precisions, marker="o", linewidth=2.2, color="#1D63DC", label="Precision")
        ax.plot(sigmas, recalls, marker="s", linewidth=2.2, color="#16A34A", label="Recall")
        ax.legend(loc="lower left")

    fig.tight_layout()
    return fig


if __name__ == "__main__":
    eval_results = evaluate_robustness()
    print("Robustness Evaluation (Simulated Data Only):")
    print(f"{'Sigma':>8} | {'Precision':>9} | {'Recall':>8} | {'F1':>8}")
    print("-" * 42)
    for row in eval_results:
        print(
            f"{row['noise_sigma']:>8} | {row['precision']:>9.4f} | "
            f"{row['recall']:>8.4f} | {row['f1']:>8.4f}"
        )

    out_path = Path("data/sample_images/robustness.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plot_robustness(eval_results)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved robustness plot to {out_path}")
