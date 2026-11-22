"""IGSR Phase 4 Step 4.9: inspect structural consistency on real-scene images.

Preserves the Phase 3 luminance interface and the Phase 4 Step 4.7 algorithms.
This is a visualization/diagnostic script; it does not train a detector or
establish whether a reliability value corresponds to a true object boundary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

from illumination_estimator import estimate_illumination
from structural_reliability import (
    compute_structural_reliability,
    estimate_structural_reliability,
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def load_rgb(path: Path) -> np.ndarray:
    """Read an RGB uint8 image, retaining the image's native dimensions."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Cannot read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def load_yolo_boxes(path: Path, width: int, height: int) -> list[dict]:
    """Read YOLO normalized class xc yc w h. Bounding boxes are NOT contours."""
    if not path.exists():
        return []
    result = []
    for line_no, line in enumerate(path.read_text(encoding="utf8").splitlines(), 1):
        if not line.strip():
            continue
        pieces = line.split()
        if len(pieces) != 5:
            raise ValueError(f"{path}:{line_no}: expected five YOLO fields")
        try:
            class_id = int(pieces[0])
            xc, yc, w, h = map(float, pieces[1:])
        except ValueError as exc:
            raise ValueError(f"{path}:{line_no}: invalid YOLO fields") from exc
        if class_id < 0 or not all(np.isfinite((xc, yc, w, h))):
            raise ValueError(f"{path}:{line_no}: invalid class or non-finite value")
        if not (0 <= xc <= 1 and 0 <= yc <= 1 and 0 < w <= 1 and 0 < h <= 1):
            raise ValueError(f"{path}:{line_no}: normalized values outside range")
        x1 = int(np.clip(np.floor((xc - w / 2) * width), 0, width))
        x2 = int(np.clip(np.ceil((xc + w / 2) * width), 0, width))
        y1 = int(np.clip(np.floor((yc - h / 2) * height), 0, height))
        y2 = int(np.clip(np.ceil((yc + h / 2) * height), 0, height))
        if x2 > x1 and y2 > y1:
            result.append({"class_id": class_id, "box": [x1, y1, x2, y2]})
    return result


def edge_mask(fine_magnitude: np.ndarray) -> tuple[np.ndarray, float]:
    """Pick a descriptive set of prominent gradient pixels; NOT true edges.

    A fixed floor avoids calling minuscule gradients 'edges' in nearly-flat
    regions. The percentile is image-dependent and intended for diagnostics.
    """
    positives = fine_magnitude[fine_magnitude > 1e-6]
    q75 = float(np.percentile(positives, 75)) if positives.size else 0.0
    threshold = max(0.02, q75)
    return fine_magnitude >= threshold, threshold


def diagnostics(
    darkness: np.ndarray,
    fine_magnitude: np.ndarray,
    r_exp: np.ndarray,
    r_vec: np.ndarray,
    boxes: list[dict],
) -> dict:
    """Descriptive quantities only, never accuracy, recall or noise rejection."""
    strong, edge_threshold = edge_mask(fine_magnitude)
    report = {
        "mean_darkness": round(float(darkness.mean()), 5),
        "fine_gradient_p99": round(float(np.percentile(fine_magnitude, 99)), 5),
        "strong_gradient_threshold": round(edge_threshold, 5),
        "strong_gradient_fraction": round(float(strong.mean()), 5),
        "exponential_mean_on_strong_gradients": (
            round(float(r_exp[strong].mean()), 5) if strong.any() else None
        ),
        "vector_mean_on_strong_gradients": (
            round(float(r_vec[strong].mean()), 5) if strong.any() else None
        ),
        "boxes": [],
    }
    for record in boxes:
        x1, y1, x2, y2 = record["box"]
        local = strong[y1:y2, x1:x2]
        row = {
            "class_id": record["class_id"],
            "box": [x1, y1, x2, y2],
            "strong_gradient_pixels_in_box": int(local.sum()),
            "mean_vector_on_strong_gradients_in_box": (
                round(float(r_vec[y1:y2, x1:x2][local].mean()), 5)
                if local.any() else None
            ),
        }
        report["boxes"].append(row)
    return report


def draw_boxes(ax, boxes: list[dict]) -> None:
    for rec in boxes:
        x1, y1, x2, y2 = rec["box"]
        ax.add_patch(patches.Rectangle(
            (x1, y1), x2 - x1, y2 - y1,
            linewidth=1.2, edgecolor="lime", facecolor="none",
        ))
        ax.text(x1, max(1, y1 - 2), str(rec["class_id"]), color="black",
                fontsize=8, backgroundcolor="lime")


def make_comparison_figure(
    rgb: np.ndarray,
    phase3: dict,
    result: dict,
    r_exp: np.ndarray,
    r_vec: np.ndarray,
    boxes: list[dict],
    output: Path,
    heading: str,
) -> None:
    """Produce consistent fine/coarse scales and fixed [0,1] R scales."""
    fine_mag = result["fine"]["magnitude"]
    coarse_mag = result["calibrated"]["calibrated_magnitude"]
    combined = np.r_[fine_mag.ravel(), coarse_mag.ravel()]
    gradient_max = max(0.025, float(np.percentile(combined, 99)))
    strong, threshold = edge_mask(fine_mag)

    fig, axes = plt.subplots(3, 3, figsize=(15, 11), dpi=130)
    panels = [
        ("RGB image / optional boxes", rgb, None, None),
        ("Phase 3 luminance", phase3["luminance"], "gray", (0, 1)),
        ("Phase 3 darkness (D)", phase3["darkness"], "inferno", (0, 1)),
        ("Fine Sobel magnitude", fine_mag, "magma", (0, gradient_max)),
        ("Calibrated coarse magnitude", coarse_mag, "magma", (0, gradient_max)),
        ("Absolute magnitude mismatch", np.abs(fine_mag - coarse_mag), "magma", (0, gradient_max)),
        ("Original exponential R", r_exp, "viridis", (0, 1)),
        ("Direction-aware vector R", r_vec, "viridis", (0, 1)),
        (f"Vector R on prominent gradients (≥ {threshold:.3f})", rgb, None, None),
    ]
    for idx, (title, data, cmap, bounds) in enumerate(panels):
        ax = axes.flat[idx]
        if bounds is None:
            ax.imshow(data)
        else:
            ax.imshow(data, cmap=cmap, vmin=bounds[0], vmax=bounds[1])
        if idx == 0:
            draw_boxes(ax, boxes)
        if idx == 8:
            overlay = ax.imshow(r_vec, cmap="viridis", vmin=0, vmax=1, alpha=0.67 * strong)
            draw_boxes(ax, boxes)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    fig.suptitle(f"IGSR Phase 4.9 — {heading}", fontsize=15, y=0.995)
    fig.text(0.5, 0.018,
             "Gradient panels share a display scale. R panels use [0,1]. "
             "High gradient = intensity transition, NOT confirmed object edge.",
             ha="center", fontsize=9)
    fig.subplots_adjust(top=0.946, bottom=0.05, hspace=0.13, wspace=0.04)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def analyze_image(
    image_path: Path,
    output_dir: Path,
    sigma: float = 1.0,
    downsample_factor: int = 2,
    labels_dir: Path | None = None,
    save_arrays: bool = False,
) -> dict:
    rgb = load_rgb(image_path)
    phase3 = estimate_illumination(rgb)
    result = estimate_structural_reliability(
        phase3["luminance"], sigma=sigma, downsample_factor=downsample_factor,
        method="vector",
    )
    r_vec = result["reliability"]
    r_exp = compute_structural_reliability(
        result["fine"], result["calibrated"], method="exponential"
    )
    boxes = load_yolo_boxes(labels_dir / (image_path.stem + ".txt"), rgb.shape[1], rgb.shape[0]) if labels_dir else []
    output_dir.mkdir(parents=True, exist_ok=True)
    output_png = output_dir / f"{image_path.stem}_phase49.png"
    make_comparison_figure(
        rgb, phase3, result, r_exp, r_vec, boxes, output_png, image_path.name
    )
    if save_arrays:
        np.savez_compressed(
            output_dir / f"{image_path.stem}_maps.npz",
            luminance=phase3["luminance"], darkness=phase3["darkness"],
            fine_gradient=result["fine"]["magnitude"],
            calibrated_coarse_gradient=result["calibrated"]["calibrated_magnitude"],
            r_exponential=r_exp, r_vector=r_vec,
        )
    summary = {
        "source_image": str(image_path),
        "image_shape": list(rgb.shape),
        "sigma": sigma,
        "downsample_factor": downsample_factor,
        "figure": str(output_png),
        "diagnostics": diagnostics(
            phase3["darkness"], result["fine"]["magnitude"], r_exp, r_vec, boxes
        ),
    }
    (output_dir / f"{image_path.stem}_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf8"
    )
    return summary


def find_inputs(images: list[Path] | None, image_dir: Path | None) -> list[Path]:
    paths = list(images or [])
    if image_dir is not None:
        if not image_dir.is_dir():
            raise NotADirectoryError(str(image_dir))
        paths.extend(sorted(p for p in image_dir.iterdir()
                            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS))
    paths = list(dict.fromkeys(paths))
    if not paths:
        raise ValueError("Provide --image PATH or --image-dir DIR")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(str(path))
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", action="append", type=Path, help="Input RGB image; repeat to add images")
    parser.add_argument("--image-dir", type=Path, help="Directory of original RGB images")
    parser.add_argument("--labels-dir", type=Path, help="Optional matching YOLO normalized TXT annotation folder")
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--sigma", type=float, default=1.0)
    parser.add_argument("--factor", type=int, default=2)
    parser.add_argument("--save-arrays", action="store_true", help="Save raw maps as compressed NumPy arrays")
    args = parser.parse_args()
    image_paths = find_inputs(args.image, args.image_dir)
    summaries = []
    for image_path in image_paths:
        summary = analyze_image(
            image_path, args.output_dir, args.sigma, args.factor,
            labels_dir=args.labels_dir, save_arrays=args.save_arrays,
        )
        summaries.append(summary)
        print(f"Saved {summary['figure']}")
    (args.output_dir / "scene_index.json").write_text(json.dumps(summaries, indent=2), encoding="utf8")
    print(f"Analyzed {len(summaries)} image(s). These diagnostics are not detection metrics.")


if __name__ == "__main__":
    main()
