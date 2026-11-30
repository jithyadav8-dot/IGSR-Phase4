"""IGSR Phase 4, Steps 4.1-4.7: multi-scale gradient reliability.

Keeps Phase 3 luminance unchanged. Includes original magnitude agreement
and a direction-aware vector alternative for a controlled comparison.
"""

from __future__ import annotations

import cv2
import numpy as np



def _validate_luminance(luminance: np.ndarray) -> None:
    """Check Phase 3 luminance contract without doing any convolution."""
    if not isinstance(luminance, np.ndarray):
        raise TypeError("luminance must be a NumPy array")
    if luminance.ndim != 2:
        raise ValueError(f"Expected a 2-D luminance map, got {luminance.shape}")
    if min(luminance.shape) < 3:
        raise ValueError("Luminance height and width must each be at least 3")
    if luminance.dtype != np.float32:
        raise TypeError("Luminance must have dtype float32 (Phase 3 output)")
    if not np.isfinite(luminance).all():
        raise ValueError("Luminance contains NaN or infinity")
    if np.any(luminance < 0.0) or np.any(luminance > 1.0):
        raise ValueError("Luminance values must be in [0, 1]")



def extract_fine_gradients(luminance: np.ndarray) -> dict[str, np.ndarray]:
    """Compute fine-scale Sobel gradients from Phase 3 normalized luminance.

    Args:
        luminance: 2-D float32 array with values in [0, 1], as returned by
            estimate_illumination(rgb_image)["luminance"].

    Returns:
        Dict containing gx, gy and magnitude; all are float32 and have the
        same height and width as the input.

    Note:
        The 1/4 scale normalizes a 0-to-1 ideal vertical/horizontal step
        response to approximately 1 for the standard 3x3 Sobel kernel.
        This is NOT per-image min-max normalization. Magnitude can exceed 1
        at some boundaries; do not clip it for subsequent computation.
    """
    _validate_luminance(luminance)

    gx = cv2.Sobel(
        luminance,
        ddepth=cv2.CV_32F,
        dx=1,
        dy=0,
        ksize=3,
        scale=0.25,
        borderType=cv2.BORDER_REFLECT_101,
    )
    gy = cv2.Sobel(
        luminance,
        ddepth=cv2.CV_32F,
        dx=0,
        dy=1,
        ksize=3,
        scale=0.25,
        borderType=cv2.BORDER_REFLECT_101,
    )
    magnitude = cv2.magnitude(gx, gy)

    return {"gx": gx, "gy": gy, "magnitude": magnitude}


def extract_coarse_gradients(
    luminance: np.ndarray,
    sigma: float = 1.0,
    downsample_factor: int = 2,
) -> dict[str, np.ndarray]:
    """Phase 4, Steps 4.3-4.5: compute and spatially align coarse Sobel gradients.

    Process:
        1. Gaussian blur the ORIGINAL normalized luminance (anti-aliasing).
        2. Downsample the blurred image using area interpolation.
        3. Compute 3x3 Sobel gradients at the lower resolution.
        4. Bilinearly resize the signed gradients to the original image size.

    Args:
        luminance: normalized [0,1] float32, shape (H,W), from Phase 3.
        sigma: Gaussian standard deviation in *original-image pixels*.
        downsample_factor: nominal spatial reduction factor (integer >= 2).

    Returns:
        smoothed:       (H,W) Gaussian-smoothed luminance
        downsampled:    (h,w) lower-resolution luminance
        gx, gy:         (h,w) signed Sobel derivatives at the coarse scale
        magnitude:      (h,w) coarse gradient magnitude
        aligned_gx:     (H,W) resized signed coarse x-gradient
        aligned_gy:     (H,W) resized signed coarse y-gradient
        aligned_magnitude: (H,W) magnitude calculated from aligned signed vectors

    IMPORTANT:
        Aligned maps have the same SPATIAL SIZE as fine gradients, but the
        response amplitudes are not yet scale-calibrated. No reliability score
        is computed in this step. Step 4.6 will handle amplitude calibration.
    """
    # Use the same validation contract as Step 1, with no redundant Sobel pass.
    _validate_luminance(luminance)

    if not isinstance(sigma, (float, int)) or not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be a finite number greater than zero")
    if isinstance(downsample_factor, bool) or not isinstance(
        downsample_factor, (int, np.integer)
    ) or downsample_factor < 2:
        raise ValueError("downsample_factor must be an integer >= 2")

    height, width = luminance.shape
    coarse_height = (height + downsample_factor - 1) // downsample_factor
    coarse_width = (width + downsample_factor - 1) // downsample_factor
    if min(coarse_height, coarse_width) < 3:
        raise ValueError("downsampled image must be at least 3x3")

    smoothed = cv2.GaussianBlur(
        luminance,
        ksize=(0, 0),  # OpenCV derives the kernel size from sigma.
        sigmaX=float(sigma),
        sigmaY=float(sigma),
        borderType=cv2.BORDER_REFLECT_101,
    )
    downsampled = cv2.resize(
        smoothed,
        dsize=(coarse_width, coarse_height),
        interpolation=cv2.INTER_AREA,
    )
    # Both operations are convex averages of valid luminance, but floating-point
    # accumulation can overshoot 1 by a few ulps on saturated real images.
    # Enforce the known range on these derived images, not on caller input.
    smoothed = np.clip(smoothed, 0.0, 1.0)
    downsampled = np.clip(downsampled, 0.0, 1.0)

    # Compute coarse gradients using the SAME Sobel convention as Step 1.
    coarse = extract_fine_gradients(downsampled)

    aligned_gx = cv2.resize(
        coarse["gx"], (width, height), interpolation=cv2.INTER_LINEAR
    )
    aligned_gy = cv2.resize(
        coarse["gy"], (width, height), interpolation=cv2.INTER_LINEAR
    )

    # Interpolate signed components first, then calculate their magnitude.
    aligned_magnitude = cv2.magnitude(aligned_gx, aligned_gy)

    return {
        "smoothed": smoothed,
        "downsampled": downsampled,
        "gx": coarse["gx"],
        "gy": coarse["gy"],
        "magnitude": coarse["magnitude"],
        "aligned_gx": aligned_gx,
        "aligned_gy": aligned_gy,
        "aligned_magnitude": aligned_magnitude,
    }


def calibrate_coarse_gradients(
    coarse: dict[str, np.ndarray],
) -> dict[str, np.ndarray | float]:
    """Phase 4, Step 4.6: convert coarse gradients to original-pixel units.

    The coarse gradients were computed per *coarse* pixel. OpenCV resize maps
    pixel centers according to a source/destination scale of W/w horizontally
    and H/h vertically. Use those ACTUAL ratios, even for odd image sizes.

    Input is the dictionary returned by extract_coarse_gradients(). This
    operation does not alter its contents.

    Returns original-size signed derivatives and their magnitude, plus the
    effective x/y sampling strides for diagnostics. All arrays stay float32.

    This corrects coordinate spacing only: Gaussian/area smoothing still
    changes amplitude, width and position of high-frequency structures.
    """
    required = ("smoothed", "downsampled", "aligned_gx", "aligned_gy")
    if not isinstance(coarse, dict) or any(k not in coarse for k in required):
        raise ValueError(
            "coarse must be the result of extract_coarse_gradients()"
        )

    smoothed = coarse["smoothed"]
    downsampled = coarse["downsampled"]
    aligned_gx = coarse["aligned_gx"]
    aligned_gy = coarse["aligned_gy"]

    if any(not isinstance(arr, np.ndarray) for arr in
           (smoothed, downsampled, aligned_gx, aligned_gy)):
        raise TypeError("coarse representations must be NumPy arrays")
    if any(arr.ndim != 2 or arr.dtype != np.float32 for arr in
           (smoothed, downsampled, aligned_gx, aligned_gy)):
        raise ValueError("coarse representations must be 2-D float32 arrays")
    if aligned_gx.shape != smoothed.shape or aligned_gy.shape != smoothed.shape:
        raise ValueError("aligned gradients must match original spatial dimensions")
    if min(downsampled.shape) < 3:
        raise ValueError("coarse image is too small")
    if any(not np.isfinite(arr).all() for arr in
           (smoothed, downsampled, aligned_gx, aligned_gy)):
        raise ValueError("coarse representations contain non-finite values")

    height, width = smoothed.shape
    coarse_height, coarse_width = downsampled.shape
    stride_x = width / coarse_width
    stride_y = height / coarse_height
    if stride_x <= 1.0 or stride_y <= 1.0:
        raise ValueError("coarse image should have smaller dimensions")

    calibrated_gx = (aligned_gx / np.float32(stride_x)).astype(np.float32)
    calibrated_gy = (aligned_gy / np.float32(stride_y)).astype(np.float32)
    calibrated_magnitude = cv2.magnitude(calibrated_gx, calibrated_gy)

    return {
        "calibrated_gx": calibrated_gx,
        "calibrated_gy": calibrated_gy,
        "calibrated_magnitude": calibrated_magnitude,
        "stride_x": float(stride_x),
        "stride_y": float(stride_y),
    }


def compute_structural_reliability(
    fine: dict[str, np.ndarray],
    calibrated: dict[str, np.ndarray | float],
    method: str = "vector",
    epsilon: float = 1e-6,
) -> np.ndarray:
    """Step 4.7: estimate cross-scale structural agreement at each pixel.

    Parameters
    ----------
    fine:
        Output from extract_fine_gradients(), including gx, gy, magnitude.
    calibrated:
        Output from calibrate_coarse_gradients(), including calibrated_gx,
        calibrated_gy and calibrated_magnitude.
    method:
        'exponential': the original proposal's magnitude-agreement equation.
        'vector': orientation AND magnitude agreement (candidate alternative).
        'local_cosine': energy-normalized vector agreement pooled over 3x3
        neighborhoods. Tolerates coarse amplitude attenuation and edge shifts;
        may assign support to spatially correlated noise. Validate the trade-off.
    epsilon:
        Strictly positive numerical stabilization constant. In 'exponential'
        it is added to a sum of gradient magnitudes (magnitude units); in
        'vector' it is added to a sum of squared gradient magnitudes (squared
        magnitude units). Because units differ, epsilon is a tunable parameter
        for each method and should NOT be interpreted as an identical prior.

    Returns
    -------
    R: H x W float32 in [0, 1]. This is a structural-agreement score, NOT a
       calibrated probability that an edge is genuinely an object boundary.

    Important distinction:
        The original exponential equation returns R=1 for a flat region
        (both gradient magnitudes zero). The vector formula returns R=0 in
        a flat region because there is no supporting structural evidence.
        Neither score alone establishes whether an image region is useful
        for detection; this will require separate Phase 5 validation.
    """
    if method not in ("exponential", "vector", "local_cosine"):
        raise ValueError("method must be exponential, vector or local_cosine")
    if (isinstance(epsilon, (bool, np.bool_)) or
        not isinstance(epsilon, (int, float, np.integer, np.floating)) or
        not np.isfinite(epsilon) or epsilon <= 0):
        raise ValueError("epsilon must be a finite positive number")

    fine_keys = ("gx", "gy", "magnitude")
    calibrated_keys = ("calibrated_gx", "calibrated_gy", "calibrated_magnitude")
    if not isinstance(fine, dict) or any(k not in fine for k in fine_keys):
        raise ValueError("fine must be an extract_fine_gradients() result")
    if not isinstance(calibrated, dict) or any(k not in calibrated for k in calibrated_keys):
        raise ValueError("calibrated must be a calibrate_coarse_gradients() result")

    arrays = [fine[key] for key in fine_keys] + [calibrated[key] for key in calibrated_keys]
    if any(not isinstance(a, np.ndarray) or a.ndim != 2 or a.dtype != np.float32 for a in arrays):
        raise TypeError("All gradient arrays must be 2-D float32 NumPy arrays")
    shape = arrays[0].shape
    if any(a.shape != shape for a in arrays):
        raise ValueError("Fine and calibrated gradient arrays must have matching shapes")
    if any(not np.isfinite(a).all() for a in arrays):
        raise ValueError("Gradient arrays must contain only finite values")

    fx, fy, ef, cx, cy, ec = arrays
    if np.any(ef < 0) or np.any(ec < 0):
        raise ValueError("Gradient magnitudes must be nonnegative")

    eps = np.float32(epsilon)
    if eps == 0 or not np.isfinite(eps):
        raise ValueError("epsilon must be representable as a finite positive float32")

    if method == "exponential":
        # Original IGSR research proposal, with calibrated coarse magnitude.
        disagreement = np.abs(ef - ec) / (ef + ec + eps)
        reliability = np.exp(-disagreement)
    elif method == "local_cosine":
        # Compare vector fields over a 3x3 neighborhood. Energy normalization
        # tolerates coarse-scale attenuation; pooling reduces sensitivity to
        # subpixel edge shifts. This remains a heuristic, not an edge probability.
        # Flat/unsupported regions score zero, and opposite directions do not
        # provide positive evidence. No maximum over neighbors (noise cherry-pick).
        def local(a):
            return cv2.boxFilter(a, -1, (3, 3), normalize=True,
                                 borderType=cv2.BORDER_REFLECT_101)
        dot = local(fx * cx + fy * cy)
        energy_f = np.maximum(local(fx * fx + fy * fy), 0)
        energy_c = np.maximum(local(cx * cx + cy * cy), 0)
        reliability = np.clip(dot / (np.sqrt(energy_f * energy_c) + eps), 0, 1)
    else:
        # Normalized vector agreement: two vector fields must have similar
        # strengths AND directions. The epsilon term also limits accidental
        # high scores from near-zero numerical gradients.
        numerator = np.float32(2.0) * (fx * cx + fy * cy)
        denominator = fx * fx + fy * fy + cx * cx + cy * cy + eps
        reliability = numerator / denominator
        # Opposite directions are treated as no supporting agreement.
        reliability = np.clip(reliability, 0.0, 1.0)

    return np.asarray(reliability, dtype=np.float32)


def estimate_structural_reliability(
    luminance: np.ndarray,
    sigma: float = 1.0,
    downsample_factor: int = 2,
    method: str = "vector",
    epsilon: float = 1e-6,
) -> dict:
    """Run Steps 4.1-4.7 and return intermediates for debugging/visualization.

    Start with the normalized Phase 3 luminance, not the 15x15-blurred
    illumination or darkness map. Does not change Phase 3's code.
    """
    fine = extract_fine_gradients(luminance)
    coarse = extract_coarse_gradients(
        luminance, sigma=sigma, downsample_factor=downsample_factor
    )
    calibrated = calibrate_coarse_gradients(coarse)
    reliability = compute_structural_reliability(
        fine, calibrated, method=method, epsilon=epsilon
    )
    return {
        "fine": fine,
        "coarse": coarse,
        "calibrated": calibrated,
        "reliability": reliability,
        "method": method,
    }
