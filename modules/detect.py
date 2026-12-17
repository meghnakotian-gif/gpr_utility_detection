"""YOLO detection and classification for underground utilities in GPR B-scans."""

from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

CLASS_NAMES = [
    "water_pipe",
    "drainage",
    "electrical_cable",
    "communication_cable",
]

# BGR colors for OpenCV visualization, one per utility class
CLASS_COLORS = {
    0: (255, 180, 0),    # water_pipe (cyan-blue)
    1: (0, 220, 0),      # drainage (green)
    2: (0, 80, 255),     # electrical_cable (orange-red)
    3: (220, 100, 255),  # communication_cable (magenta)
}


def load_model(path: str | Path = "models/gpr_yolo.pt") -> YOLO:
    """Load and return the trained Ultralytics YOLO model."""
    model_path = Path(path)
    if not model_path.exists():
        raise FileNotFoundError(f"YOLO model weights not found: {model_path}")
    return YOLO(str(model_path))


def detect(
    model: YOLO,
    image_path: str | Path,
    conf: float = 0.25,
) -> list[dict]:
    """Run YOLO inference on a B-scan image and return a list of detection dicts."""
    results = model.predict(source=str(image_path), conf=conf, verbose=False)
    detections: list[dict] = []

    if not results:
        return detections

    boxes = results[0].boxes
    if boxes is None:
        return detections

    for box in boxes:
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
        class_id = int(box.cls[0].item())
        confidence = float(box.conf[0].item())
        class_name = (
            CLASS_NAMES[class_id]
            if 0 <= class_id < len(CLASS_NAMES)
            else f"class_{class_id}"
        )

        detections.append(
            {
                "class_id": class_id,
                "class_name": class_name,
                "confidence": round(confidence, 4),
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "apex_x": (x1 + x2) / 2.0,
                "apex_y": (y1 + y2) / 2.0,
            }
        )

    return detections


def draw_detections(image_path: str | Path, detections: list[dict]) -> np.ndarray:
    """Draw bounding boxes and class labels on the image using OpenCV."""
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not load image from: {image_path}")

    for det in detections:
        cid = det["class_id"]
        color = CLASS_COLORS.get(cid, (255, 255, 255))
        x1, y1, x2, y2 = (
            int(round(det["x1"])),
            int(round(det["y1"])),
            int(round(det["x2"])),
            int(round(det["y2"])),
        )
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        label = f"{det['class_name']} {det['confidence']:.2f}"
        cv2.putText(
            img,
            label,
            (x1, max(16, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )

    return img


if __name__ == "__main__":
    val_dir = Path("data/simulated/images/val")
    val_images = sorted(val_dir.glob("*.png"))
    if not val_images:
        raise FileNotFoundError(f"No validation images found in {val_dir}")

    sample_image = val_images[0]
    yolo_model = load_model()
    preds = detect(yolo_model, sample_image)
    print(f"Detections for {sample_image}:")
    for item in preds:
        print(item)

    annotated = draw_detections(sample_image, preds)
    out_path = Path("data/sample_images/detect_test.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), annotated)
    print(f"Saved annotated image to {out_path}")
