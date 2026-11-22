"""
Phase 3: Lightweight illumination estimation module.

Finalized operations:
1. Convert an RGB image to grayscale luminance using OpenCV.
2. Normalize luminance to [0, 1] by dividing by 255.
3. Estimate local illumination using 15x15 average pooling (cv2.blur).
4. Generate the darkness map using darkness = 1 - illumination.

This module contains only the finalized illumination-estimation workflow.
It does not perform Gaussian smoothing, parameter experiments, or image enhancement.

Dependencies:
    pip install numpy opencv-python-headless matplotlib

Command-line usage:
    python illumination_estimator.py --input_dir ./images \
        --output_dir ./illumination_outputs

Import usage:
    from illumination_estimator import estimate_illumination

    results = estimate_illumination(rgb_image)
    luminance = results["luminance"]
    illumination = results["illumination"]
    darkness = results["darkness"]
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import cv2
import numpy as np


POOLING_KERNEL_SIZE = 15
SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"
}


def estimate_illumination(
    rgb_image: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Estimate normalized luminance, local illumination, and darkness.

    Args:
        rgb_image: RGB image as a uint8 NumPy array with shape
                   (height, width, 3) and values in [0, 255].

    Returns:
        Dictionary containing:
            luminance:    float32 array in [0, 1]
            illumination: float32 array in [0, 1]
            darkness:     float32 array in [0, 1]
    """
    image = np.asarray(rgb_image)

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            "Expected an RGB image with shape (height, width, 3). "
            f"Received shape: {image.shape}"
        )

    if image.dtype != np.uint8:
        raise TypeError(
            "Expected an RGB uint8 image with values in [0, 255]. "
            "Convert the image to uint8 before calling this function."
        )

    # Step 1: Convert RGB to grayscale luminance.
    luminance_8bit = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    # Step 2: Normalize luminance to [0, 1].
    luminance = luminance_8bit.astype(np.float32) / 255.0

    # Step 3: Estimate local illumination using 15x15 average pooling.
    illumination = cv2.blur(
        luminance,
        (POOLING_KERNEL_SIZE, POOLING_KERNEL_SIZE)
    )

    # Step 4: Generate the darkness map.
    darkness = 1.0 - illumination

    return {
        "luminance": luminance,
        "illumination": illumination.astype(np.float32),
        "darkness": darkness.astype(np.float32),
    }


def _save_grayscale_map(
    array: np.ndarray,
    output_path: Path,
) -> None:
    """Save a normalized [0, 1] map as an 8-bit grayscale PNG."""
    image_8bit = np.round(
        np.clip(array, 0.0, 1.0) * 255.0
    ).astype(np.uint8)

    if not cv2.imwrite(str(output_path), image_8bit):
        raise OSError(f"Could not save image: {output_path}")


def _save_darkness_heatmap(
    darkness: np.ndarray,
    output_path: Path,
) -> None:
    """Save a color visualization of the darkness map."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    heatmap = ax.imshow(
        darkness,
        cmap="inferno",
        vmin=0.0,
        vmax=1.0
    )
    ax.set_title("Darkness Map")
    ax.axis("off")
    fig.colorbar(
        heatmap,
        ax=ax,
        fraction=0.046,
        pad=0.04,
        label="Darkness"
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def process_image_file(
    image_path: Path,
    output_dir: Path,
) -> Dict[str, Path]:
    """
    Process one image and save its luminance, illumination, and darkness maps.

    The returned arrays from estimate_illumination remain floating-point
    values in [0, 1]. Saved PNG maps are 8-bit visual/output representations.
    """
    image_path = Path(image_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # OpenCV loads color images in BGR order; convert explicitly to RGB.
    bgr_image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

    if bgr_image is None:
        raise ValueError(f"Could not read image: {image_path}")

    rgb_image = cv2.cvtColor(
        bgr_image,
        cv2.COLOR_BGR2RGB
    )

    results = estimate_illumination(rgb_image)
    stem = image_path.stem

    output_paths = {
        "luminance": output_dir / f"{stem}_luminance.png",
        "illumination": output_dir / f"{stem}_illumination.png",
        "darkness": output_dir / f"{stem}_darkness.png",
        "darkness_heatmap": output_dir / f"{stem}_darkness_heatmap.png",
    }

    _save_grayscale_map(results["luminance"], output_paths["luminance"])
    _save_grayscale_map(results["illumination"], output_paths["illumination"])
    _save_grayscale_map(results["darkness"], output_paths["darkness"])
    _save_darkness_heatmap(
        results["darkness"],
        output_paths["darkness_heatmap"]
    )

    return output_paths


def process_directory(
    input_dir: Path,
    output_dir: Path,
    recursive: bool = False,
) -> None:
    """Process all supported images in a directory."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    if not input_dir.is_dir():
        raise NotADirectoryError(
            f"Input directory does not exist: {input_dir}"
        )

    image_iterator = (
        input_dir.rglob("*") if recursive else input_dir.iterdir()
    )

    image_paths = sorted(
        path for path in image_iterator
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not image_paths:
        print(f"No supported images found in: {input_dir}")
        return

    processed = 0

    for image_path in image_paths:
        relative_parent = image_path.parent.relative_to(input_dir)
        image_output_dir = output_dir / relative_parent

        try:
            saved_paths = process_image_file(
                image_path,
                image_output_dir
            )
            processed += 1
            print(f"Processed: {image_path}")
            for name, path in saved_paths.items():
                print(f"  {name}: {path}")
        except (ValueError, OSError) as error:
            print(f"Skipped {image_path}: {error}")

    print(
        f"\nCompleted illumination estimation for "
        f"{processed} of {len(image_paths)} image(s)."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Estimate local illumination and darkness maps "
            "using the finalized Phase 3 workflow."
        )
    )
    parser.add_argument(
        "--input_dir",
        required=True,
        help="Directory containing input images."
    )
    parser.add_argument(
        "--output_dir",
        default="./illumination_outputs",
        help="Directory in which output maps will be saved."
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Also process images in nested subdirectories."
    )

    args = parser.parse_args()

    process_directory(
        input_dir=Path(args.input_dir),
        output_dir=Path(args.output_dir),
        recursive=args.recursive,
    )


if __name__ == "__main__":
    main()
