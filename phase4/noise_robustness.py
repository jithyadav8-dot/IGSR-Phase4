"""IGSR Phase 4 Step 4.10: controlled noise + synthetic boundary evaluation.

Preserves the Phase 3 and Phase 4.1-4.9 modules unchanged.
Noisy signals are simulated on linearized *normalized luminance*, not RAW
camera electrons. Results are controlled algorithm diagnostics, not detector AP.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from small_object_preservation import synthetic_object, true_boundary
from structural_reliability import (
    compute_structural_reliability, estimate_structural_reliability
)

NoiseKind = Literal["clean", "gaussian", "poisson", "mixed"]
GRADIENT_THRESHOLD = 0.02  # fixed in normalized luminance-gradient units
BORDER_EXCLUSION_RADIUS = 3  # exclude uncertain near-edge background pixels


@dataclass(frozen=True)
class NoiseSetting:
    name: str
    kind: NoiseKind
    gaussian_sigma: float = 0.0
    peak_photons: float | None = None


DEFAULT_SETTINGS: tuple[NoiseSetting, ...] = (
    NoiseSetting("clean", "clean"),
    NoiseSetting("gaussian_0.01", "gaussian", gaussian_sigma=0.01),
    NoiseSetting("gaussian_0.03", "gaussian", gaussian_sigma=0.03),
    NoiseSetting("gaussian_0.05", "gaussian", gaussian_sigma=0.05),
    NoiseSetting("poisson_300", "poisson", peak_photons=300),
    NoiseSetting("poisson_100", "poisson", peak_photons=100),
    NoiseSetting("poisson_30", "poisson", peak_photons=30),
    NoiseSetting("mixed_moderate", "mixed", gaussian_sigma=0.02, peak_photons=100),
    NoiseSetting("mixed_strong", "mixed", gaussian_sigma=0.03, peak_photons=30),
)


def _validate_clean_image(clean: np.ndarray) -> None:
    if not isinstance(clean, np.ndarray) or clean.ndim != 2:
        raise TypeError("clean must be a 2-D NumPy luminance array")
    if clean.dtype != np.float32:
        raise TypeError("clean must be float32")
    if not np.isfinite(clean).all() or np.any((clean < 0) | (clean > 1)):
        raise ValueError("clean must be finite in [0,1]")


def simulate_noise(
    clean: np.ndarray, setting: NoiseSetting, *, seed: int
) -> np.ndarray:
    """Apply controlled corruption to luminance in [0,1].

    Gaussian: Y = I + N(0,sigma²).
    Poisson:  Y = Poisson(peak_photons * I) / peak_photons.
    Mixed:    Y = Poisson(peak_photons * I) / peak_photons + N(0,sigma²).

    Values are clipped to [0,1], as required by the existing estimator.
    `peak_photons` is a simulated gain factor, not a measured sensor count.
    The same seed and setting regenerate exactly the same corruption.
    """
    _validate_clean_image(clean)
    if not isinstance(setting, NoiseSetting) or setting.kind not in (
        "clean", "gaussian", "poisson", "mixed"
    ):
        raise ValueError("Unrecognized noise setting")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not np.isfinite(setting.gaussian_sigma) or setting.gaussian_sigma < 0:
        raise ValueError("gaussian_sigma must be finite and nonnegative")
    if setting.kind in ("poisson", "mixed"):
        if (setting.peak_photons is None or
            not np.isfinite(setting.peak_photons) or setting.peak_photons <= 0):
            raise ValueError("peak_photons must be finite and strictly positive")
    if setting.kind in ("gaussian", "mixed") and setting.gaussian_sigma <= 0:
        raise ValueError("gaussian noise requires gaussian_sigma > 0")
    if setting.kind in ("clean", "gaussian") and setting.peak_photons is not None:
        raise ValueError("peak_photons is not used for clean or gaussian settings")
    if setting.kind in ("clean", "poisson") and setting.gaussian_sigma != 0:
        raise ValueError("gaussian_sigma is not used for clean or poisson settings")
    if setting.kind == "clean":
        return clean.copy()

    rng = np.random.default_rng(int(seed))
    signal = clean.astype(np.float64)
    if setting.kind in ("poisson", "mixed"):
        signal = rng.poisson(signal * float(setting.peak_photons)).astype(np.float64)
        signal /= float(setting.peak_photons)
    if setting.kind in ("gaussian", "mixed"):
        signal += rng.normal(0.0, setting.gaussian_sigma, clean.shape)
    return np.clip(signal, 0.0, 1.0).astype(np.float32)


def evaluation_masks(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Known object-edge band and distant background, excluding ambiguous pixels."""
    edge = true_boundary(mask)
    k = 2 * BORDER_EXCLUSION_RADIUS + 1
    expanded = cv2.dilate(edge.astype(np.uint8), np.ones((k, k), np.uint8)) > 0
    background = (~expanded) & (mask == 0)
    if not np.any(background):
        raise ValueError("Not enough distant background for evaluation")
    return edge, background


def ranking_average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Average precision with grouped ties, no sklearn dependency.

    AP = sum over score groups (recall_increment * precision_at_group).
    Returns NaN when either class is absent (AP is non-informative then).
    """
    y_true = np.asarray(y_true, dtype=bool).ravel()
    scores = np.asarray(scores, dtype=np.float64).ravel()
    if y_true.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError("labels and scores must be finite, matching 1-D arrays")
    n_pos = int(y_true.sum())
    if n_pos == 0 or n_pos == len(y_true):
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    sorted_y = y_true[order].astype(np.int64)
    group_end = np.r_[np.flatnonzero(np.diff(sorted_scores) != 0), len(scores) - 1]
    cum_tp = np.cumsum(sorted_y)[group_end]
    precision = cum_tp / (group_end + 1)
    increments = np.diff(np.r_[0, cum_tp]) / n_pos
    return float(np.sum(precision * increments))


def fixed_threshold_metrics(
    fine_magnitude: np.ndarray,
    reliability: np.ndarray,
    edge: np.ndarray,
    background: np.ndarray,
    *,
    reliability_threshold: float,
    gradient_threshold: float = GRADIENT_THRESHOLD,
) -> dict[str, float]:
    """Measure true-edge support and noise-induced false support.

    These are *diagnostic edge metrics*, NOT YOLO precision/recall/mAP.
    The threshold must be selected independently of test corruptions.
    """
    if any(a.shape != fine_magnitude.shape for a in (reliability, edge, background)):
        raise ValueError("All arrays must have matching dimensions")
    if not 0 <= reliability_threshold <= 1 or not np.isfinite(reliability_threshold):
        raise ValueError("reliability_threshold must lie in [0,1]")
    if gradient_threshold <= 0 or not np.isfinite(gradient_threshold):
        raise ValueError("gradient_threshold must be positive finite")
    candidates = fine_magnitude >= gradient_threshold
    accepted = candidates & (reliability >= reliability_threshold)
    edge_count = int(edge.sum())
    bg_count = int(background.sum())
    bg_candidates = int(np.count_nonzero(candidates & background))
    return {
        "raw_edge_candidate_recall": float(np.count_nonzero(candidates & edge) / edge_count),
        "retained_true_edge_fraction": float(np.count_nonzero(accepted & edge) / edge_count),
        "noise_candidate_density": float(bg_candidates / bg_count),
        "false_support_density": float(np.count_nonzero(accepted & background) / bg_count),
        "false_acceptance_among_noise_candidates": (
            float(np.count_nonzero(accepted & background) / bg_candidates)
            if bg_candidates else float("nan")
        ),
    }


def make_calibration_thresholds(
    *, sigma: float = 1.0, factor: int = 2,
    target_edge_retention: float = 0.80,
) -> dict[str, float]:
    """Freeze method-specific cutoffs on CLEAN, large (16, 24 px) squares only.

    This is a synthetic calibration set; it is not learned from test noise or
    ExDark and should not be represented as a real-world operating threshold.
    """
    if not 0 < target_edge_retention < 1:
        raise ValueError("target_edge_retention must be in (0,1)")
    scores: dict[str, list[np.ndarray]] = {"exponential": [], "vector": []}
    for size in (16, 24):
        for offset in ((0, 0), (1, 2), (3, -1)):
            clean, mask = synthetic_object(
                "square", size, background=0.06, contrast=0.12, offset=offset
            )
            result = estimate_structural_reliability(clean, sigma=sigma,
                                                      downsample_factor=factor)
            fine = result["fine"]
            edge, _ = evaluation_masks(mask)
            valid = edge & (fine["magnitude"] >= GRADIENT_THRESHOLD)
            for method in scores:
                score = compute_structural_reliability(fine, result["calibrated"], method)
                scores[method].append(score[valid])
    return {
        method: float(np.quantile(np.concatenate(values), 1 - target_edge_retention))
        for method, values in scores.items()
    }


def evaluate_pair(
    clean: np.ndarray,
    mask: np.ndarray,
    setting: NoiseSetting,
    *, seed: int, sigma: float, factor: int,
    thresholds: dict[str, float],
) -> list[dict[str, float | str | int]]:
    """One corrupted input shared across both methods; only one Sobel pass."""
    noisy = simulate_noise(clean, setting, seed=seed)
    result = estimate_structural_reliability(noisy, sigma=sigma,
                                             downsample_factor=factor)
    fine = result["fine"]
    edge, background = evaluation_masks(mask)
    candidate = fine["magnitude"] >= GRADIENT_THRESHOLD
    eligible = candidate & (edge | background)
    labels = edge[eligible]
    output = []
    for method in ("exponential", "vector"):
        reliability = compute_structural_reliability(
            fine, result["calibrated"], method=method
        )
        metrics = fixed_threshold_metrics(
            fine["magnitude"], reliability, edge, background,
            reliability_threshold=thresholds[method]
        )
        metrics["candidate_average_precision"] = ranking_average_precision(
            labels, reliability[eligible]
        )
        metrics["mean_true_edge_score"] = float(reliability[edge].mean())
        metrics["mean_background_score"] = float(reliability[background].mean())
        metrics["mean_absolute_luminance_error"] = float(np.abs(noisy - clean).mean())
        output.append({"method": method, **metrics})
    return output
