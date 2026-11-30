"""Reproducible controlled-noise experiment for IGSR Phase 4 Step 4.10."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from illumination_estimator import estimate_illumination
from noise_robustness import (
    DEFAULT_SETTINGS, GRADIENT_THRESHOLD, evaluate_pair,
    make_calibration_thresholds, simulate_noise,
)
from small_object_preservation import synthetic_object
from structural_reliability import (
    estimate_structural_reliability, compute_structural_reliability
)


SCENES = (
    ('square_2px', 'square', 2, 0.06, 0.12),
    ('square_4px', 'square', 4, 0.06, 0.12),
    ('square_8px', 'square', 8, 0.06, 0.12),
    ('square_16px', 'square', 16, 0.06, 0.12),
    ('line_2px', 'line', 2, 0.06, 0.12),
    ('line_4px', 'line', 4, 0.06, 0.12),
    ('weak_square_8px', 'square', 8, 0.06, 0.05),
)
OFFSETS = ((0, 0), (-3, 2), (2, -4))


def run_experiment(outdir: Path, *, factors: tuple[int, ...], sigma: float,
                   repeats: int, seed: int) -> tuple[list[dict], list[dict], dict]:
    outdir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    thresholds_by_factor = {
        str(factor): make_calibration_thresholds(sigma=sigma, factor=factor)
        for factor in factors
    }
    for scene_index, (scene_name, kind, size, bg, contrast) in enumerate(SCENES):
        for repeat in range(repeats):
            clean, mask = synthetic_object(kind, size, background=bg, contrast=contrast,
                                           offset=OFFSETS[repeat % len(OFFSETS)])
            for condition_index, setting in enumerate(DEFAULT_SETTINGS):
                paired_seed = seed + scene_index * 100000 + repeat * 1000 + condition_index * 10
                for factor in factors:
                    observations = evaluate_pair(
                        clean, mask, setting, seed=paired_seed,
                        sigma=sigma, factor=factor,
                        thresholds=thresholds_by_factor[str(factor)]
                    )
                    for measurement in observations:
                        rows.append({
                            'scene': scene_name, 'size_px': size,
                            'kind': kind, 'contrast': contrast,
                            'condition': setting.name, 'noise_kind': setting.kind,
                            'gaussian_sigma': setting.gaussian_sigma,
                            'peak_photons': setting.peak_photons,
                            'seed': paired_seed, 'factor': factor, 'sigma': sigma,
                            'reliability_threshold': thresholds_by_factor[str(factor)][measurement['method']],
                            **measurement
                        })

    with (outdir / 'noise_robustness_per_image.csv').open('w', newline='', encoding='utf8') as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    groupings: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        groupings[(row['condition'], row['factor'], row['method'])].append(row)
    summary = []
    metric_keys = (
        'raw_edge_candidate_recall', 'retained_true_edge_fraction',
        'noise_candidate_density', 'false_support_density',
        'false_acceptance_among_noise_candidates',
        'candidate_average_precision', 'mean_true_edge_score',
        'mean_background_score', 'mean_absolute_luminance_error',
    )
    for (condition, factor, method), measurements in groupings.items():
        row = {'condition': condition, 'factor': factor, 'method': method,
               'n_synthetic_evaluations': len(measurements)}
        for key in metric_keys:
            values = np.array([m[key] for m in measurements], dtype=np.float64)
            finite = values[np.isfinite(values)]
            row[key] = float(finite.mean()) if finite.size else None
        summary.append(row)
    with (outdir / 'noise_robustness_summary.csv').open('w', newline='', encoding='utf8') as fp:
        writer = csv.DictWriter(fp, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)

    metadata = {
        'task': 'Phase 4 Step 4.10 controlled-noise structural diagnostics',
        'dataset': 'synthetic low-light objects; NOT ExDark detector evaluation',
        'seed': seed, 'repeats': repeats, 'sigma': sigma, 'factors': list(factors),
        'gradient_candidate_threshold': GRADIENT_THRESHOLD,
        'methods': ['exponential', 'vector'],
        'threshold_calibration': 'clean synthetic 16- and 24-pixel squares only; target 80% eligible-edge retention',
        'calibrated_reliability_thresholds': thresholds_by_factor,
        'scene_definitions': list(SCENES),
        'noise_settings': [vars(s) for s in DEFAULT_SETTINGS],
        'note': 'Processed normalized luminance noise simulation, not calibrated raw-camera physics. Synthetic edge metrics, not detector mAP.',
    }
    (outdir / 'experiment_metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf8')
    return rows, summary, metadata


def plot_summary(summary: list[dict], outdir: Path, factor: int = 2) -> None:
    condition_order = [setting.name for setting in DEFAULT_SETTINGS]
    for metric, filename, ylabel in (
        ('retained_true_edge_fraction', 'edge_preservation.png', 'Known-boundary pixels retained'),
        ('false_support_density', 'false_edge_support.png', 'Background falsely supported / background pixels'),
        ('candidate_average_precision', 'candidate_ranking_ap.png', 'AP: real-edge vs noise candidate ranking'),
    ):
        fig, ax = plt.subplots(figsize=(11, 4.7))
        for method in ('exponential', 'vector'):
            vals = [next(r[metric] for r in summary if r['condition'] == cond and
                         r['factor'] == factor and r['method'] == method)
                    for cond in condition_order]
            ax.plot(range(len(vals)), [np.nan if v is None else v for v in vals], marker='o', label=method)
        ax.set_xticks(range(len(condition_order)), condition_order, rotation=35, ha='right')
        ax.set_ylim(0, 1.02)
        ax.set_ylabel(ylabel)
        ax.set_title(f'IGSR synthetic diagnostics — scale {factor}×, both methods')
        ax.legend()
        ax.grid(alpha=.2)
        fig.tight_layout()
        fig.savefig(outdir / filename, dpi=160)
        plt.close(fig)


def plot_sample_comparison(outdir: Path, *, seed: int, factor: int, sigma: float) -> None:
    clean, mask = synthetic_object('square', 8, background=.06, contrast=.12)
    chosen = next(s for s in DEFAULT_SETTINGS if s.name == 'mixed_moderate')
    noisy = simulate_noise(clean, chosen, seed=seed)
    result = estimate_structural_reliability(noisy, sigma=sigma, downsample_factor=factor)
    exp = compute_structural_reliability(result['fine'], result['calibrated'], 'exponential')
    vec = compute_structural_reliability(result['fine'], result['calibrated'], 'vector')
    # Diagnostic panels: same fixed display ranges for score maps and luminance.
    images = [clean, noisy, result['fine']['magnitude'], result['calibrated']['calibrated_magnitude'], exp, vec]
    titles = ['Clean synthetic luminance', 'Mixed-noise luminance', 'Fine Sobel magnitude',
              'Calibrated coarse magnitude', 'Exponential R', 'Vector R']
    fig, axes = plt.subplots(2, 3, figsize=(11, 7))
    for ax, arr, title in zip(axes.flat, images, titles):
        ax.imshow(arr, cmap='gray' if title.endswith('luminance') else 'viridis',
                  vmin=0, vmax=.30 if title.endswith('luminance') else (0.20 if 'magnitude' in title else 1))
        ax.set_title(title, fontsize=10)
        ax.axis('off')
    fig.suptitle('Diagnostic preview only — 8 px square, simulated mixed noise', fontsize=12)
    fig.tight_layout()
    fig.savefig(outdir / 'mixed_noise_example.png', dpi=150)
    plt.close(fig)


def run_real_preview(image_path: Path, outdir: Path, *, seed: int, factor: int, sigma: float) -> None:
    """Qualitative only: no GT boundaries exist for notebook preview crops."""
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f'Unable to read {image_path}')
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    luminance = estimate_illumination(rgb)['luminance']
    setting = next(s for s in DEFAULT_SETTINGS if s.name == 'mixed_moderate')
    noisy = simulate_noise(luminance, setting, seed=seed)
    results = [estimate_structural_reliability(lum, sigma=sigma, downsample_factor=factor)
               for lum in (luminance, noisy)]
    fig, axes = plt.subplots(2, 3, figsize=(11, 7))
    for i, (lum, r) in enumerate(zip((luminance, noisy), results)):
        exp = compute_structural_reliability(r['fine'], r['calibrated'], 'exponential')
        vec = compute_structural_reliability(r['fine'], r['calibrated'], 'vector')
        for ax, arr, label in zip(axes[i], (lum, exp, vec),
                                  ('Luminance', 'Exponential R', 'Vector R')):
            ax.imshow(arr, cmap='gray' if label == 'Luminance' else 'viridis',
                      vmin=0, vmax=1)
            ax.set_title(('Unmodified input' if i == 0 else 'Simulated mixed noise') + ' — ' + label,
                         fontsize=9)
            ax.axis('off')
    fig.suptitle('Real-scene input: qualitative only, no object-boundary ground truth')
    fig.tight_layout()
    fig.savefig(outdir / 'notebook_preview_noise_comparison.png', dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path('results'))
    parser.add_argument('--factors', nargs='+', type=int, default=[2, 4])
    parser.add_argument('--sigma', type=float, default=1.0)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--preview-image', type=Path,
                        help='Optional real-scene image for *qualitative only* side-by-side demo')
    args = parser.parse_args()
    if args.repeats < 1 or args.seed < 0:
        parser.error('repeats must be >=1 and seed must be >=0')
    if not np.isfinite(args.sigma) or args.sigma <= 0:
        parser.error('sigma must be strictly positive and finite')
    if not args.factors or any(f < 2 for f in args.factors):
        parser.error('All factors must be >=2')
    _, summary, metadata = run_experiment(args.output_dir,
                                          factors=tuple(sorted(set(args.factors))),
                                          sigma=args.sigma, repeats=args.repeats,
                                          seed=args.seed)
    plot_summary(summary, args.output_dir, factor=2 if 2 in args.factors else args.factors[0])
    plot_sample_comparison(args.output_dir, seed=args.seed, factor=args.factors[0], sigma=args.sigma)
    if args.preview_image:
        run_real_preview(args.preview_image, args.output_dir, seed=args.seed,
                         factor=args.factors[0], sigma=args.sigma)
    print('Wrote results to', args.output_dir)
    print('Method calibration thresholds:', metadata['calibrated_reliability_thresholds'])
    for r in summary:
        if r['factor'] == 2 and r['condition'] in ('clean','gaussian_0.03','poisson_100','mixed_moderate'):
            print(r['condition'], r['method'],
                  'edge_retention=', round(r['retained_true_edge_fraction'],3),
                  'false_support_density=', round(r['false_support_density'],3),
                  'candidate_AP=', (round(r['candidate_average_precision'],3) if r['candidate_average_precision'] is not None else 'n/a'))


if __name__ == '__main__':
    main()
