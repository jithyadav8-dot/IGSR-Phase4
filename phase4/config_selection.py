"""IGSR Phase 4.11: compare existing structural reliability configurations.

No learning, no modification to previous Phase 3/4 algorithms, no detector evaluation.
Keep synthetic calibration and sweep separate: 16/24-pixel calibration squares
versus small square/line and weak contrast validation shapes.
"""
from __future__ import annotations

import csv
import json
import platform
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from noise_robustness import (
    DEFAULT_SETTINGS, GRADIENT_THRESHOLD, evaluate_pair,
    make_calibration_thresholds,
)
from small_object_preservation import synthetic_object
from structural_reliability import (
    compute_structural_reliability, estimate_structural_reliability
)

# None of these synthetic validation shapes are used to fit thresholds.
VALIDATION_SCENES = (
    ("square_2px", "square", 2, .06, .12),
    ("square_4px", "square", 4, .06, .12),
    ("square_8px", "square", 8, .06, .12),
    ("square_12px", "square", 12, .06, .12),
    ("line_2px", "line", 2, .06, .12),
    ("line_4px", "line", 4, .06, .12),
    ("weak_square_8px", "square", 8, .06, .05),
)
VALIDATION_OFFSETS = ((2, 3), (-4, 1), (3, -5))
METRICS = (
    "retained_true_edge_fraction", "raw_edge_candidate_recall",
    "false_support_density", "noise_candidate_density",
    "candidate_average_precision",
)


def validate_grid(sigmas: tuple[float, ...], factors: tuple[int, ...], repeats: int, seed: int):
    if not sigmas or any(not np.isfinite(x) or x <= 0 for x in sigmas):
        raise ValueError("sigmas must be non-empty positive finite numbers")
    if not factors or any(not isinstance(x, int) or isinstance(x, bool) or x < 2 for x in factors):
        raise ValueError("factors must be integers >= 2")
    if repeats < 1 or seed < 0:
        raise ValueError("repeats >= 1 and seed >= 0 required")


def run_sweep(*, sigmas=(.7, 1., 1.5), factors=(2, 4), repeats=3, seed=2026,
              settings=DEFAULT_SETTINGS, scenes=VALIDATION_SCENES):
    """One corruption reused across *all* configurations and both methods.

    A fixed seed includes scene index, repeat index and condition index; it does
    NOT include sigma/factor/method. Calibration uses independent clean shapes.
    """
    validate_grid(tuple(sigmas), tuple(factors), repeats, seed)
    if not settings or not scenes:
        raise ValueError("settings and scenes cannot be empty")
    thresholds = {
        (float(sigma), int(factor)): make_calibration_thresholds(
            sigma=float(sigma), factor=int(factor)
        )
        for sigma in sigmas for factor in factors
    }
    rows = []
    for scene_index, (name, kind, size, bg, contrast) in enumerate(scenes):
        for repeat in range(repeats):
            clean, mask = synthetic_object(
                kind, size, background=bg, contrast=contrast,
                offset=VALIDATION_OFFSETS[repeat % len(VALIDATION_OFFSETS)]
            )
            for condition_index, setting in enumerate(settings):
                paired_seed = seed + scene_index * 100000 + repeat * 1000 + condition_index * 10
                for sigma in sigmas:
                    for factor in factors:
                        observations = evaluate_pair(
                            clean, mask, setting, seed=paired_seed,
                            sigma=sigma, factor=factor,
                            thresholds=thresholds[(float(sigma), int(factor))]
                        )
                        for obs in observations:
                            rows.append({
                                "scene": name, "size_px": size, "contrast": contrast,
                                "condition": setting.name, "noise_kind": setting.kind,
                                "seed": paired_seed, "sigma": float(sigma), "factor": int(factor),
                                "method": obs["method"],
                                "reliability_threshold": thresholds[(float(sigma), int(factor))][obs["method"]],
                                **{k: obs[k] for k in METRICS},
                            })
    return rows, thresholds


def _finite_mean(rows, metric):
    values = np.array([float(r[metric]) for r in rows], dtype=np.float64)
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if values.size else float("nan")


def summarize(rows):
    """Macro-aggregate per configuration; equally weight synthetic scenarios.

    Report all-noisy performance and high-risk 2/4 px structures separately.
    AP is computed only for images having both positive and negative candidates.
    """
    groups = defaultdict(list)
    for row in rows:
        groups[(row["sigma"], row["factor"], row["method"])].append(row)
    out = []
    for (sigma, factor, method), current in sorted(groups.items()):
        noisy = [r for r in current if r["noise_kind"] != "clean"]
        small = [r for r in noisy if r["size_px"] <= 4]
        severe = [r for r in noisy if r["condition"] in ("mixed_moderate", "mixed_strong")]
        # The same scene/noise/seed distribution applies to each configuration.
        out.append({
            "sigma": sigma, "factor": factor, "method": method,
            "n_noisy_observations": len(noisy),
            "mean_edge_retention": _finite_mean(noisy, "retained_true_edge_fraction"),
            "mean_small_edge_retention": _finite_mean(small, "retained_true_edge_fraction"),
            "mean_false_support": _finite_mean(noisy, "false_support_density"),
            "mean_candidate_ap": _finite_mean(noisy, "candidate_average_precision"),
            "mixed_edge_retention": _finite_mean(severe, "retained_true_edge_fraction"),
            "mixed_false_support": _finite_mean(severe, "false_support_density"),
        })
    return out


def pareto_front(summary):
    """Nondominated options on three explicit, conflicting objectives.

    Higher AP and small-edge retention are better; lower false support better.
    This produces a shortlist, not a validated universal winner.
    """
    axes = (("mean_candidate_ap", True),
            ("mean_small_edge_retention", True),
            ("mean_false_support", False))
    result = []
    for row in summary:
        dominated = False
        for other in summary:
            if other is row:
                continue
            no_worse = all((other[k] >= row[k] if higher else other[k] <= row[k]) for k,higher in axes)
            strictly_better = any((other[k] > row[k] if higher else other[k] < row[k]) for k,higher in axes)
            if no_worse and strictly_better:
                dominated = True
                break
        result.append({**row, "pareto_optimal": not dominated})
    return result


def benchmark_pipeline(*, sigmas=(.7, 1., 1.5), factors=(2, 4),
                       image_size=640, warmups=3, repeats=12, seed=2026):
    """CPU end-to-end Phase 4 extraction+both reliability formulas, no plotting.

    Timings include fine+coarse Sobel, smoothing, interpolation, calibration
    and BOTH formula calculations. No disk I/O or Phase 3 RGB decoding.
    """
    validate_grid(tuple(sigmas), tuple(factors), repeats, seed)
    if image_size < 32 or warmups < 0:
        raise ValueError("image_size >=32 and warmups >=0 required")
    rng = np.random.default_rng(seed)
    image = np.full((image_size, image_size), .06, dtype=np.float32)
    image[image_size//4: image_size//2, image_size//3: 2*image_size//3] = .16
    image += rng.normal(0, .015, image.shape).astype(np.float32)
    image = np.clip(image, 0, 1).astype(np.float32)
    results = []
    for sigma in sigmas:
        for factor in factors:
            def one_pass():
                result = estimate_structural_reliability(
                    image, sigma=sigma, downsample_factor=factor, method="vector"
                )
                exponential = compute_structural_reliability(
                    result["fine"], result["calibrated"], method="exponential"
                )
                if exponential.shape != image.shape:
                    raise AssertionError("unexpected output shape")
                return result, exponential
            # Retained intermediates are not total or peak memory use. OpenCV
            # temporaries and allocator overhead are not included.
            sample, exp_sample = one_pass()
            retained = [image, exp_sample]
            retained.extend(sample["fine"].values())
            retained.extend(x for x in sample["coarse"].values() if isinstance(x, np.ndarray))
            retained.extend(x for x in sample["calibrated"].values() if isinstance(x, np.ndarray))
            retained.append(sample["reliability"])
            retained_mib = float(sum(a.nbytes for a in retained) / (1024 ** 2))
            for _ in range(warmups):
                one_pass()
            durations = []
            for _ in range(repeats):
                start = time.perf_counter()
                one_pass()
                durations.append((time.perf_counter() - start) * 1000)
            results.append({
                "sigma": float(sigma), "factor": int(factor),
                "image_size": image_size,
                "median_ms_both_methods": float(np.median(durations)),
                "p90_ms_both_methods": float(np.percentile(durations, 90)),
                "mean_ms_both_methods": float(np.mean(durations)),
                "n_timed": repeats,
                "retained_array_mib_lower_bound": retained_mib,
                "learnable_parameters": 0,
            })
    return results


def write_csv(path: Path, rows):
    if not rows:
        raise ValueError("cannot write empty table")
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def save_outputs(outdir: Path, rows, thresholds, summary, benchmarks,
                 *, seed, repeats, sigmas, factors):
    outdir.mkdir(parents=True, exist_ok=True)
    front = pareto_front(summary)
    write_csv(outdir/"config_sweep_per_image.csv", rows)
    write_csv(outdir/"config_summary.csv", front)
    write_csv(outdir/"cpu_benchmark.csv", benchmarks)
    # Mark all shortlisted configs, not a single automatically selected winner.
    metadata = {
        "phase": "4.11", "status": "Synthetic provisional selection, ExDark validation pending",
        "seed": seed, "repeats": repeats, "sigmas": list(sigmas), "factors": list(factors),
        "validation_scenes": list(VALIDATION_SCENES),
        "calibration": "Clean squares 16/24 px at offsets in noise_robustness.py; validation shapes held out",
        "thresholds": {f"sigma={sigma},factor={factor}": thresholds[(float(sigma), int(factor))]
                       for sigma in sigmas for factor in factors},
        "noise_settings": [vars(s) for s in DEFAULT_SETTINGS],
        "gradient_threshold": GRADIENT_THRESHOLD,
        "selection_rule": "Pareto shortlist: candidate AP up, small-edge retention up, false-support density down",
        "benchmark": {
            "platform": platform.platform(), "python": platform.python_version(),
            "numpy": np.__version__, "opencv": cv2.__version__,
            "opencv_threads": cv2.getNumThreads(), "input": "synthetic luminance float32",
            "scope": "Phase 4 feature extraction and both reliability methods, not YOLO/Phase 3/decode/transfer",
            "memory_note": "Retained-array bytes are a lower bound, not peak RAM or native OpenCV allocations",
        },
        "limitations": [
            "Synthetic shapes and processed-luminance noise do not establish detector performance",
            "Boundaries evaluated using independent binary masks, not ExDark pixel annotations",
            "AP depends on candidate prevalence; identical candidate population across methods per configuration",
            "Thresholds calibrated on clean large squares; other operating points remain to be tested",
            "CPU timing includes both score formulas and is hardware-specific",
        ],
    }
    (outdir/"config_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf8")
    return front
