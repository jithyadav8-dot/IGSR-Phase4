"""Compare the new local agreement against the existing vector baseline.

Large clean shapes calibrate 80% eligible-edge retention. Development scenes
are the original sweep; confirmation uses new sizes, contrast and seeds.
Confirmation is synthetic, not evidence of real-object detection accuracy.
"""
import json
from pathlib import Path
import numpy as np
from config_selection import VALIDATION_SCENES, write_csv
from noise_robustness import (DEFAULT_SETTINGS, evaluation_masks, simulate_noise,
                              fixed_threshold_metrics, ranking_average_precision)
from small_object_preservation import synthetic_object
from structural_reliability import estimate_structural_reliability, compute_structural_reliability

METHODS = ('vector', 'local_cosine')
CONFIRMATION_SCENES = (
    ('square_3px', 'square', 3, .08, .10),
    ('square_6px', 'square', 6, .08, .10),
    ('square_10px', 'square', 10, .08, .10),
    ('line_3px', 'line', 3, .08, .10),
    ('line_6px', 'line', 6, .08, .10),
    ('weak_square_6px', 'square', 6, .08, .04),
)


def calibrate():
    scores = {m: [] for m in METHODS}
    for size in (16, 24):
        for offset in ((0, 0), (1, 2), (3, -1)):
            image, mask = synthetic_object('square', size, offset=offset)
            result = estimate_structural_reliability(image, sigma=.7)
            edge, _ = evaluation_masks(mask)
            eligible = edge & (result['fine']['magnitude'] >= .02)
            for method in METHODS:
                r = compute_structural_reliability(result['fine'], result['calibrated'], method)
                scores[method].extend(r[eligible])
    return {m: float(np.quantile(v, .2)) for m, v in scores.items()}


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    # Set before confirmation evaluation; explicitly a retention-priority rule,
    # not an assertion of Pareto dominance on ranking AP or a document threshold.
    policy = {'minimum_small_retention_gain': .10, 'maximum_false_support_ratio': 1.10,
              'note': 'Engineering acceptance rule; AP trade-off reported separately'}
    (output/'acceptance_policy.json').write_text(json.dumps(policy, indent=2))
    thresholds = calibrate()
    rows = []
    for split, scenes, seed in [('development', VALIDATION_SCENES, 2026),
                                ('confirmation', CONFIRMATION_SCENES, 765432)]:
        for si, (name, kind, size, bg, contrast) in enumerate(scenes):
            for repeat, offset in enumerate(((2, 3), (-4, 1), (3, -5))):
                image, mask = synthetic_object(kind, size, background=bg, contrast=contrast, offset=offset)
                edge, background = evaluation_masks(mask)
                for ci, setting in enumerate(DEFAULT_SETTINGS):
                    noise_seed = seed + si*100000 + repeat*1000 + ci*10
                    noisy = simulate_noise(image, setting, seed=noise_seed)
                    result = estimate_structural_reliability(noisy, sigma=.7)
                    fine = result['fine']['magnitude']
                    candidates = (fine >= .02) & (edge | background)
                    for method in METHODS:
                        r = compute_structural_reliability(result['fine'], result['calibrated'], method)
                        metrics = fixed_threshold_metrics(fine, r, edge, background,
                                                          reliability_threshold=thresholds[method])
                        rows.append(dict(split=split, scene=name, size_px=size, condition=setting.name,
                                         method=method, seed=noise_seed,
                                         candidate_ap=ranking_average_precision(edge[candidates], r[candidates]),
                                         **metrics))
    write_csv(output/'observations.csv', rows)
    summary = []
    for split in ('development', 'confirmation'):
        for method in METHODS:
            subset = [r for r in rows if r['split']==split and r['method']==method and r['condition']!='clean']
            small = [r for r in subset if r['size_px']<=4]
            summary.append(dict(split=split, method=method,
                small_retention=float(np.mean([r['retained_true_edge_fraction'] for r in small])),
                edge_retention=float(np.mean([r['retained_true_edge_fraction'] for r in subset])),
                false_support=float(np.mean([r['false_support_density'] for r in subset])),
                candidate_ap=float(np.nanmean([r['candidate_ap'] for r in subset]))))
    write_csv(output/'summary.csv', summary)
    decisions = {}
    for split in ('development', 'confirmation'):
        b, n = [r for r in summary if r['split']==split]
        decisions[split] = (n['small_retention']-b['small_retention'] >= policy['minimum_small_retention_gain']
                            and n['false_support'] <= policy['maximum_false_support_ratio']*b['false_support'])
    metadata = dict(thresholds=thresholds, policy=policy, acceptance=decisions,
                    sigma=.7, factor=2, local_window=3, observations=len(rows),
                    limitation='Synthetic confirmation only; no real contour or detection claims')
    (output/'metadata.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps({'summary':summary, **metadata}, indent=2))


if __name__ == '__main__':
    run(Path(__file__).parent/'results_local_agreement')
