"""Compare YOLO model versions on simulated noise robustness and qualitative real images.

NOTE:
- Robustness metrics are evaluated on simulated GPR data only.
- Real-image numbers are qualitative only (NO ground truth; not accuracy).
"""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from modules.real_test import run_real_images
from modules.robustness import evaluate_robustness

DEFAULT_MODELS = {
    "v1": "models/gpr_yolo.pt",
    "v2": "models/gpr_yolo_v2.pt",
}


def compare_models(
    model_paths: dict[str, str] | None = None,
    noise_levels: tuple[int | float, ...] = (0, 10, 20, 30, 40),
) -> dict[str, dict]:
    """Compare models on simulated noise robustness and qualitative real-image inference."""
    paths = model_paths if model_paths is not None else DEFAULT_MODELS
    results: dict[str, dict] = {}

    for name, path_str in paths.items():
        model_file = Path(path_str)
        if not model_file.exists():
            print(f"Skipping model '{name}': weights not found at {model_file}")
            continue

        # Simulated-data robustness evaluation
        rob_rows = evaluate_robustness(model_path=model_file, noise_levels=noise_levels)

        # Qualitative real-image inference (no ground truth)
        real_rows = run_real_images(
            folder="data/real",
            out_dir=f"data/real_results_{name}",
            model_path=model_file,
        )
        total_real_dets = sum(r["num_detections"] for r in real_rows)
        real_mean_conf = (
            round(
                sum(r["mean_confidence"] * r["num_detections"] for r in real_rows)
                / total_real_dets,
                4,
            )
            if total_real_dets > 0
            else 0.0
        )

        results[name] = {
            "model_path": str(model_file),
            "robustness": rob_rows,
            "real_images_tested": len(real_rows),
            "real_detections": total_real_dets,
            "real_mean_conf": real_mean_conf,
        }

    return results


def plot_comparison(results: dict[str, dict]) -> Figure:
    """Plot recall vs. Gaussian noise sigma with one line per model (simulated data only)."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.set_title("Model Comparison: Recall vs. Gaussian Noise (Simulated Data Only)")
    ax.set_xlabel("Gaussian Noise Sigma (pixel intensity)")
    ax.set_ylabel("Recall")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.35)

    colors = ["#1D63DC", "#16A34A", "#D97706", "#DC2626"]
    for idx, (name, info) in enumerate(results.items()):
        rob = info.get("robustness", [])
        if not rob:
            continue
        sigmas = [r["noise_sigma"] for r in rob]
        recalls = [r["recall"] for r in rob]
        ax.plot(
            sigmas,
            recalls,
            marker="o",
            linewidth=2.2,
            color=colors[idx % len(colors)],
            label=name,
        )

    if results:
        ax.legend(title="Model", loc="lower left")

    fig.tight_layout()
    return fig


if __name__ == "__main__":
    comparison = compare_models()
    if not comparison:
        print("No models were available to compare.")
    else:
        print("\nModel Comparison (Simulated Robustness Only):")
        print(f"{'Model':<8} | {'Sigma':>6} | {'Precision':>9} | {'Recall':>8} | {'F1':>8}")
        print("-" * 50)
        for model_name, info in comparison.items():
            for row in info["robustness"]:
                print(
                    f"{model_name:<8} | {row['noise_sigma']:>6} | "
                    f"{row['precision']:>9.4f} | {row['recall']:>8.4f} | {row['f1']:>8.4f}"
                )

        print("\nQualitative Real-Image Summary (NO ground truth; not accuracy):")
        for model_name, info in comparison.items():
            print(
                f"  {model_name}: {info['real_images_tested']} image(s), "
                f"{info['real_detections']} detection(s), "
                f"mean_conf={info['real_mean_conf']:.4f}"
            )

        out_path = Path("data/sample_images/model_comparison.png")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig = plot_comparison(comparison)
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"\nSaved comparison plot to {out_path}")
