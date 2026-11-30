# IGSR Phase 4: updated implementation and validation

The current implementation adds `local_cosine` agreement and a numerical fix
for rounding overshoot after smoothing saturated luminance. The original
`vector` and `exponential` methods remain available for reproducible ablations.

Use the configuration-backed entry point for new experiments:

```python
from illumination_estimator import estimate_illumination
from phase4_pipeline import estimate_phase4

Y = estimate_illumination(rgb_uint8)["luminance"]
result = estimate_phase4(Y)
R = result["reliability"]  # same spatial dimensions, float32, [0, 1]
```

`phase4_config.json` selects Sobel 3x3, sigma=0.7, factor=2, local cosine
agreement over 3x3 neighborhoods, epsilon=1e-6. Low-level legacy defaults
are unchanged. This is a retention-priority experimental selection: small-edge
retention improves, but candidate AP and confirmation overall edge retention
decline. It is not a universally superior detector configuration. No threshold
used in diagnostic evaluation is applied to the returned R map.

The local score is `clip(mean3(gf dot gc) /
(sqrt(mean3(|gf|^2) * mean3(|gc|^2)) + epsilon), 0, 1)`.
This tolerates coarse amplitude attenuation without multiplying noisy fine
gradients by an arbitrary gain. It still can support correlated noise and
cannot recover structures lost through underexposure.

## Reproduce the new checks

Run from this directory, using the extracted image archive and the separate
official annotation ZIP. The supplied `imageclasslist.txt` freezes the official
split. If Phase 1 used another split, reconcile that split before detector
comparisons; this run does not assert equivalence to an unavailable split.

```powershell
python -m unittest discover -v
python evaluate_local_agreement.py
python benchmark_phase4.py
python run_phase4_validation.py --images '..\..\ExDark-data\ExDark' --annotations '..\..\ExDark_annotations.zip' --metadata '..\..\Exclusively-Dark-Image-Dataset-master\Groundtruth\imageclasslist.txt'
```

- `results_local_agreement/`: synthetic development and separate confirmation
  measurements, explicit selection policy, thresholds, known-boundary figure
  and runtime measurements. Thresholds are fitted on separate clean large shapes.
- `results_full_validation/`: full validation image and object-region tables,
  image/annotation hashes, stratified noise measurements and figures with boxes.
  Real-image input scale is capped at 640 pixels on the long side, without
  upscaling/padding. Objects under 32x32 pixel area at this scale are tagged small.
- Official test images are excluded before decoding. The noise subset is chosen
  by a fixed hash rule, ten images per lighting category, not by their scores.
- Bounding boxes indicate object regions, **not true contours**. Gradient-based
  real-image summaries are descriptive, not boundary precision/recall or mAP.
- Synthetic noise is applied to normalized processed luminance, not sensor RAW.

`requirements-validated.txt` records the package versions used for this run.
The report `PHASE4_PROGRESS.txt` records completion evidence and remaining
scientific limitations. Preserve residual/minimum feature retention in the next
phase and compare all three R formulations in downstream detection experiments.

## Archived original Phase 4.11 selection

This bundle extends **Phase 4.10** and preserves all prior core algorithms. The new code is `config_selection.py`, `demo_phase4_step411.py`, `test_config_selection.py`. The previous code and tests are kept, so you can compare results side by side.

## Objective

Select a promising **initial Phase 5 candidate** for structural reliability R, using controlled validation, then benchmark computational cost. We **cannot** claim the globally best parameters or a downstream detector improvement without original ExDark validation images/annotations and YOLO experiments. The `provisional_phase4_config.json` deliberately marks this limitation.

## Run

Python 3.10+:

```bash
pip install numpy opencv-python-headless matplotlib pillow
python -m unittest -v test_structural_reliability test_small_object_preservation test_visualization test_noise_robustness test_config_selection
python demo_phase4_step411.py --output-dir results_step411 --sigmas 0.7 1.0 1.5 --factors 2 4 --repeats 3 --seed 2026 --image-size 640 --benchmark-repeats 12
```

Outputs: `results_step411/config_sweep_per_image.csv` (all observations), `config_summary.csv`, `config_tradeoffs.png`, `cpu_benchmark.csv`, `config_metadata.json` and a human-readable provisional configuration file. The `results/` folder contains archived Step 4.10 experiments.

## What is being varied and why?

- **Sobel gradients:** unchanged (3×3 kernel, scale 0.25). Varying this would confound the first comparison with a new extractor.
- **Gaussian blur σ:** {0.7, 1.0, 1.5}. Larger σ removes more fine detail/noise; it can erase tiny real edges.
- **Downsampling factor:** {2, 4}. Larger factor exposes broad structures but weakens tiny-object support.
- **Reliability equation:** original *exponential magnitude agreement* vs proposed *signed gradient-vector agreement*.
- **Noise:** 8 noisy settings plus clean (Gaussian/Poisson/mixed proxies on normalized luminance, not real RAW camera noise).

The 16/24px clean square examples calibrate method-specific R thresholds. Validation uses **different 2/4/8/12px squares, 2/4px thin lines and a weak 8px square**. Same image/seed/noise is used for each configuration. Three positions/seeds × 7 validation shapes × 9 conditions × 3 smoothing strengths × 2 factors × 2 methods = **2268 paired-method observation rows** (1134 unique image/config pipelines). No random noise test image is used to fit cutoffs.

### Metrics

- Mean retained true edge (↑) is the known ground-truth morphological boundary fraction passing fixed Sobel candidate threshold and independently calibrated method-specific R threshold.
- Mean small edge retention (↑) uses only known structures of width/thickness <=4px.
- Mean false support (↓) is the fraction of distant background pixels satisfying both thresholds.
- Candidate-ranking AP (↑) measures whether known boundary-gradient candidates outrank background gradient candidates, *not* YOLO object detection AP. Undefined cases with only one class are excluded; AP depends on prevalence.

The CSV includes both normal and mixed-noise-only metrics. The selected shortlist uses a **Pareto test** (no other configuration is better or equal on AP, small-object retention and false support simultaneously). It intentionally does not force a single numerical objective, because these trade-offs depend on the downstream detector.

## Findings on the controlled synthetic sweep

| Method | σ | factor | Small-edge retention | False support | Candidate AP |
|---|---|---|---:|---:|---:|
| exponential | 0.7 | 2 | 0.181 | 0.0136 | 0.297 |
| vector | 0.7 | 2 | 0.156 | 0.0044 | 0.323 |
| exponential | 1.0 | 2 | 0.157 | 0.0099 | 0.323 |
| vector | 1.0 | 2 | 0.133 | 0.0031 | 0.347 |
| exponential | 1.5 | 2 | 0.112 | 0.0054 | 0.353 |
| vector | 1.5 | 2 | 0.103 | 0.0017 | 0.378 |

Across 4× configurations, small-edge retention was just 0.020–0.026. The main small-object problem does not disappear under tuning.

**Exploratory primary candidate: factor=2, σ=0.7, vector agreement.** It offers a useful compromise between preservation and noise rejection and is straightforward to integrate. **Keep factor=2, σ=0.7, exponential** as an edge-preservation-oriented ablation/control. These are not claims of downstream YOLO superiority.

### Critical failure case

Under the selected vector/σ=0.7/2× configuration, average retained boundary for the 2px square was only ~2.1% across noisy settings, and for a 2px line ~3.0%. This makes *residual gating and a feature-retention floor* essential in the next phase. It also motivates an optional neighborhood-tolerant agreement experiment if ExDark validation confirms missing small objects.

## Computational measurement

`cpu_benchmark.csv` reports wall-clock median and p90 measured on a **640×640 float32 synthetic luminance** input, after warmup; it covers fine/coarse extraction, scale correction and **both** reliability formulas, but NOT RGB decoding, Phase 3, YOLO, GPU transfers or full model inference. The function returns all intermediate arrays for visualization, so an optimized inference-only implementation may be leaner. `retained_array_mib_lower_bound` sums returned array bytes as a lower bound, **not** native peak RAM. All R operations are fixed, with **zero trainable parameters**; adding the Phase 5 convolutional gate will change that.

## Completion criteria and scientific limitations

- ✅ All Phase 4.1–4.11 code paths and synthetic validation exist, tests pass.
- ✅ Same data/noise across both methods, a held-out-shape validation split and reproducible sweep exist.
- ✅ CPU processing cost measured.
- ⚠️ Native ExDark validation imagery and accurate object contour labels are not included. Bounding boxes alone are not pixel-level boundary truth.
- ⚠️ Current synthetic benchmark does not establish the reliability method improves object detection; only Phase 5/6/7 ablations on the **validation** split can determine this.
- ⚠️ Keep untouched test split frozen. Do not declare a universal winner or convert any synthetic structural metrics to YOLO mAP.

## Next Phase 5 milestone

Begin with a fixed, shape-preserving feature gate that uses D, R and YOLO P3 features; use a residual connection or strict feature-retention floor so low R cannot erase small-object features. Compare D-only, R-only, exponential, vector and ungated baseline on a shared validation split. Do not introduce learnable reliability estimation until these controlled tests justify it.
