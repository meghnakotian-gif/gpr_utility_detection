"""Qualitative inference runner on external/real GPR B-scan images.

NOTE: There is NO ground truth available for these images, so the output
is qualitative only and MUST NOT be reported as detection accuracy.
"""

from pathlib import Path
import cv2

from modules.detect import detect, draw_detections, load_model

IMAGE_EXTS = {".png", ".jpg", ".jpeg"}


def run_real_images(
    folder: str | Path = "data/real",
    out_dir: str | Path = "data/real_results",
    model_path: str | Path = "models/gpr_yolo.pt",
    conf: float = 0.25,
) -> list[dict]:
    """Run qualitative YOLO inference on png/jpg images without ground truth.

    Saves annotated images to ``out_dir`` and returns per-image summary dicts.
    Output is qualitative only and must not be reported as accuracy.
    """
    in_dir = Path(folder)
    if not in_dir.exists() or not in_dir.is_dir():
        print(f"Input folder does not exist: {in_dir}")
        return []

    image_files = sorted(
        p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not image_files:
        print(f"No .png or .jpg images found in: {in_dir}")
        return []

    model = load_model(model_path)
    save_dir = Path(out_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    for img_path in image_files:
        detections = detect(model, img_path, conf=conf)
        annotated = draw_detections(img_path, detections)
        cv2.imwrite(str(save_dir / img_path.name), annotated)

        classes_found = sorted({d["class_name"] for d in detections})
        mean_conf = (
            round(sum(d["confidence"] for d in detections) / len(detections), 4)
            if detections
            else 0.0
        )
        results.append(
            {
                "name": img_path.name,
                "num_detections": len(detections),
                "classes_found": classes_found,
                "mean_confidence": mean_conf,
            }
        )

    return results


if __name__ == "__main__":
    rows = run_real_images()
    if not rows:
        print("No real-image results to display.")
    else:
        print("Qualitative Inference Results (NO ground truth; not an accuracy metric):")
        print(f"{'Image':<28} | {'Detections':>10} | {'Mean Conf':>9} | Classes")
        print("-" * 76)
        for row in rows:
            cls_str = ", ".join(row["classes_found"]) if row["classes_found"] else "None"
            print(
                f"{row['name']:<28} | {row['num_detections']:>10} | "
                f"{row['mean_confidence']:>9.4f} | {cls_str}"
            )
        total_dets = sum(r["num_detections"] for r in rows)
        print(f"\nSummary: {len(rows)} image(s) processed, {total_dets} total detection(s) (qualitative only).")
