"""IGSR Phase 4 Step 4.8: reproducible, synthetic small-object experiments.

This is diagnostic evaluation, not a modification to the reliability algorithm.
Mask-derived object boundaries are known exactly. Scores are cross-scale
agreement, not object probabilities. No real image annotations are inferred.
"""
from __future__ import annotations

import cv2
import numpy as np

from structural_reliability import estimate_structural_reliability


def synthetic_object(
    kind: str,
    size: int,
    *,
    image_size: int = 160,
    background: float = 0.06,
    contrast: float = 0.12,
    offset: tuple[int, int] = (0, 0),
) -> tuple[np.ndarray, np.ndarray]:
    """Return luminance and pixel-accurate object mask.

    kind='square': `size` is the square's width AND height.
    kind='line': `size` is thickness of a horizontal 48-pixel-long line.
    offset=(row_offset, col_offset) deliberately varies sampling phase.
    """
    if kind not in ("square", "line"):
        raise ValueError("kind must be 'square' or 'line'")
    if isinstance(size, (bool, np.bool_)) or not isinstance(size, (int, np.integer)) or size < 1:
        raise ValueError("size must be a positive integer")
    if isinstance(image_size, (bool, np.bool_)) or not isinstance(image_size, (int, np.integer)) or image_size < 80:
        raise ValueError("image_size must be an integer >= 80")
    if not (isinstance(offset, tuple) and len(offset) == 2 and all(isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)) for v in offset)):
        raise ValueError("offset must contain two integer offsets")
    if any(not isinstance(x, (float, int, np.integer, np.floating)) or not np.isfinite(x) for x in (background, contrast)):
        raise ValueError("background and contrast must be finite numeric values")
    if not 0 <= background <= 1 or contrast <= 0 or background + contrast > 1:
        raise ValueError("require 0<=background, 0<contrast, background+contrast<=1")

    length_y = size
    length_x = size if kind == "square" else 48
    center_y = image_size // 2 + int(offset[0])
    center_x = image_size // 2 + int(offset[1])
    top = center_y - length_y // 2
    left = center_x - length_x // 2
    bottom, right = top + length_y, left + length_x
    if not (2 <= top and bottom <= image_size - 2 and 2 <= left and right <= image_size - 2):
        raise ValueError("object must fit inside image, with >=2 px padding")

    luminance = np.full((image_size, image_size), background, dtype=np.float32)
    mask = np.zeros((image_size, image_size), dtype=np.uint8)
    luminance[top:bottom, left:right] = np.float32(background + contrast)
    mask[top:bottom, left:right] = 1
    return luminance, mask


def true_boundary(mask: np.ndarray) -> np.ndarray:
    """Return a 2-pixel morphological boundary around a known binary mask."""
    if not isinstance(mask, np.ndarray) or mask.ndim != 2 or mask.dtype != np.uint8:
        raise TypeError("mask must be a 2-D uint8 array")
    if not np.isin(mask, (0, 1)).all():
        raise ValueError("mask must be binary (0 or 1)")
    if not np.any(mask) or np.all(mask):
        raise ValueError("mask must contain object and background")
    border = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    return border.astype(bool)


def measure_boundary_support(
    luminance: np.ndarray,
    mask: np.ndarray,
    *,
    factor: int = 2,
    sigma: float = 1.0,
    method: str = "vector",
    threshold: float = 0.35,
) -> dict[str, float]:
    """Measure R on true object boundary pixels, using Step 4.7 unchanged.

    Metrics are diagnostic, NOT AP/recall for a detector. A fixed R threshold
    enables *within-method* comparisons across sizes/factors only; the score
    scales differ between 'vector' and 'exponential'.
    """
    if not (isinstance(threshold, (float, int, np.floating, np.integer))
            and not isinstance(threshold, (bool, np.bool_))
            and np.isfinite(threshold) and 0 <= threshold <= 1):
        raise ValueError("threshold must be finite and in [0,1]")
    if not isinstance(luminance, np.ndarray) or luminance.ndim != 2:
        raise TypeError("luminance must be a 2-D array")
    if not isinstance(mask, np.ndarray) or mask.shape != luminance.shape:
        raise ValueError("mask shape must match luminance")
    edges = true_boundary(mask)
    result = estimate_structural_reliability(
        luminance, sigma=sigma, downsample_factor=factor, method=method
    )
    fine = result["fine"]["magnitude"][edges]
    coarse = result["calibrated"]["calibrated_magnitude"][edges]
    scores = result["reliability"][edges]
    return {
        "mean_reliability": float(np.mean(scores)),
        "supported_boundary_fraction": float(np.mean(scores >= threshold)),
        "fine_gradient_mean": float(np.mean(fine)),
        "coarse_gradient_mean": float(np.mean(coarse)),
        "coarse_to_fine_ratio": float(np.mean(coarse) / max(float(np.mean(fine)), 1e-12)),
        "boundary_pixels": float(np.sum(edges)),
    }


def sweep_object_sizes(
    *,
    kind: str = "square",
    sizes: tuple[int, ...] = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32),
    factors: tuple[int, ...] = (2, 4),
    sigma: float = 1.0,
    method: str = "vector",
    threshold: float | None = None,
    contrast: float = 0.12,
    offsets: tuple[tuple[int, int], ...] = ((0, 0), (0, 1), (1, 0), (1, 1), (2, 2), (3, 3)),
) -> list[dict[str, float | int | str]]:
    """Average over spatial offsets to reduce bias from pixel-grid alignment."""
    if threshold is None:
        threshold = 0.35 if method == "vector" else 0.75
    if not sizes or not factors or not offsets:
        raise ValueError("sizes, factors and offsets must be nonempty")

    output: list[dict[str, float | int | str]] = []
    for size in sizes:
        for factor in factors:
            measurements = []
            for offset in offsets:
                lum, mask = synthetic_object(kind, size, contrast=contrast, offset=offset)
                measurements.append(measure_boundary_support(
                    lum, mask, factor=factor, sigma=sigma,
                    method=method, threshold=threshold
                ))
            keys = measurements[0].keys()
            row: dict[str, float | int | str] = {
                "kind": kind,
                "size_px": size,
                "factor": factor,
                "sigma": sigma,
                "contrast": contrast,
                "method": method,
                "threshold": threshold,
                "offset_count": len(offsets),
            }
            for key in keys:
                row[key] = float(np.mean([m[key] for m in measurements]))
            # Position sensitivity matters: a 2-px shape can survive or vanish
            # depending on its alignment with the downsampling grid.
            row["reliability_std_across_offsets"] = float(np.std(
                [m["mean_reliability"] for m in measurements], ddof=0
            ))
            output.append(row)
    # Factor-relative retention normalizes some systematic score-scale shifts.
    # It is still a diagnostic ratio, NOT proof that a structure was detected.
    reference_size = max(sizes)
    for factor in factors:
        ref = next(r for r in output if r["size_px"] == reference_size and r["factor"] == factor)
        reference_score = float(ref["mean_reliability"])
        for row in output:
            if row["factor"] == factor:
                row["relative_to_largest"] = (
                    float(row["mean_reliability"]) / reference_score
                    if reference_score > 1e-12 else 0.0
                )
    return output
