# Phase 4 — Structural Reliability Estimation Mechanism (R)

## 1. Steps and Experiments Performed

- Reused the normalized float32 luminance map generated in Phase 3 as the input for structural analysis; kept the original Phase 3 illumination estimator unchanged.
- Implemented fine-scale structural extraction using 3 × 3 Sobel filters:
  - Calculated signed horizontal and vertical gradients, \(G_{xf}\) and \(G_{yf}\).
  - Computed fine-scale gradient magnitude:
    \[
    E_f(x,y)=\sqrt{G_{xf}(x,y)^2+G_{yf}(x,y)^2}
    \]
  - Used a Sobel scale factor of 0.25 and reflective border handling; validated float32 inputs, dimensions, finite values and the [0, 1] luminance range.
- Constructed a coarse-scale representation by applying Gaussian smoothing and then downsampling the luminance image:
  \[
  I_c=\downarrow_s\bigl(G_\sigma * I\bigr)
  \]
- Extracted coarse-scale Sobel gradients and upsampled their signed horizontal and vertical components back to the original image dimensions using bilinear interpolation.
- Implemented coordinate-based gradient calibration to account for changes in pixel spacing:
  \[
  \widetilde{G}_{xc}=G_{xc}^{\uparrow}\frac{w}{W},\qquad
  \widetilde{G}_{yc}=G_{yc}^{\uparrow}\frac{h}{H}
  \]
  where \(W,H\) are original dimensions and \(w,h\) are coarse dimensions. Recomputed the calibrated coarse magnitude from these components.
- Verified calibration with synthetic linear ramps, uniform images, positive and negative edges, odd image dimensions and 2×/4× downsampling.
- Implemented two structural consistency formulations:
  - **Exponential magnitude agreement** (original proposal):
    \[
    R_{\mathrm{exp}}=\exp\!\left(-\frac{|E_f-E_c|}{E_f+E_c+\epsilon}\right)
    \]
  - **Gradient-vector agreement** (proposed alternative):
    \[
    R_{\mathrm{vec}}=\operatorname{clip}_{[0,1]}\!\left(\frac{2\,\mathbf g_f\cdot\widetilde{\mathbf g}_c}{\|\mathbf g_f\|^2+\|\widetilde{\mathbf g}_c\|^2+\epsilon}\right)
    \]
- Compared the two methods on synthetic shapes, uniform regions, differing gradient directions and noisy backgrounds. Reused identical extracted gradients for fair comparisons.
- Conducted small-object preservation experiments using synthetic squares and thin lines with known binary masks:
  - Tested square sizes from 1 to 32 pixels, including particularly small 2-, 4-, 8- and 16-pixel objects.
  - Compared 2× and 4× downsampling, different object positions, Gaussian smoothing strengths and weak-contrast structures.
  - Defined known boundary bands using a morphological gradient on the ground-truth synthetic masks.
  - Measured boundary reliability and boundary support above a diagnostic threshold.
- Built visualization tools displaying RGB images, luminance, darkness, fine/coarse gradients, exponential reliability, vector reliability and overlays.
  - Examined five low-light scene categories recovered as rendered previews from the Phase 3 notebook: bright, dark, extremely dark, unevenly illuminated and dark objects against a bright environment.
  - Kept visualization scales consistent between fine/coarse magnitudes and between reliability maps.
  - These were notebook figure crops, not original ExDark images with pixel-level object-boundary annotations.
- Conducted controlled robustness experiments using Gaussian, Poisson and mixed noise on normalized synthetic luminance:
  \[
  Y_G=\operatorname{clip}(I+n,0,1),\quad n\sim\mathcal N(0,\sigma_n^2)
  \]
  \[
  Y_P=\operatorname{clip}\!\left(\frac{\operatorname{Poisson}(pI)}{p},0,1\right)
  \]
  \[
  Y_M=\operatorname{clip}\!\left(\frac{\operatorname{Poisson}(pI)}{p}+n,0,1\right)
  \]
  - Tested Gaussian standard deviations 0.01, 0.03 and 0.05; Poisson count scales 300, 100 and 30; and moderate/strong mixed noise.
  - Used fixed seeds and identical corrupted inputs for both reliability formulations.
  - Calibrated method-specific reliability thresholds on separate clean synthetic examples before evaluating noisy samples.
  - Measured retained true-edge fraction, false-support density and candidate-ranking average precision (AP). These are structural edge diagnostics, **not** YOLO detection metrics.
- Performed the final Phase 4 parameter sweep:
  - Gaussian sigma: 0.7, 1.0 and 1.5.
  - Downsampling factors: 2× and 4×.
  - Reliability formulations: exponential and vector agreement.
  - Evaluated 12 configurations with 2,268 synthetic observation records, including clean and corrupted conditions, three positions/seeds and seven validation shapes.
  - Compared the accuracy–noise trade-off using Pareto-front analysis rather than choosing one metric alone.
  - Benchmarked CPU runtime and retained intermediate-array storage on a 640 × 640 float32 luminance input.
- Developed reusable Python modules, demonstration scripts, CSV reports, visualizations and reproducibility metadata. The final reported test suite contained **71 passing automated tests**.

## 2. Results Discovered

- Fine-scale Sobel gradients highlighted visible object boundaries but also responded to texture and random intensity fluctuations; gradient strength alone was not a reliable indicator of a true object boundary.
- Gaussian smoothing and downsampling reduced fine-scale fluctuations while retaining broader structures, but increasingly suppressed very small objects.
- Coordinate-based calibration greatly improved agreement on an ideal synthetic linear ramp:
  - Mean absolute gradient error before calibration: approximately 0.0062745.
  - Mean absolute gradient error after calibration: approximately \(2.07\times10^{-8}\).
  - This validates pixel-spacing correction for a smooth ramp, **not** exact agreement at sharp, blurred or shifted boundaries.
- The original exponential agreement method gave high scores when both gradients were nearly zero and could not distinguish equal-magnitude gradients pointing in different directions. Its score range for nonnegative magnitudes was approximately [0.368, 1].
- Vector agreement compared gradient direction as well as strength and gave zero support to absent or orthogonal gradient responses, but could also penalize genuine small, shifted or weak edges.
- Initial small-square experiments at sigma = 1.0 showed the following mean boundary reliability values:
  - 2 × 2 px: 0.259 with 2× downsampling, versus 0.031 with 4×.
  - 4 × 4 px: 0.538 with 2×, versus 0.128 with 4×.
  - 8 × 8 px: 0.642 with 2×, versus 0.320 with 4×.
  - 16 × 16 px: 0.671 with 2×, versus 0.383 with 4×.
  - These were controlled synthetic measurements, not detection accuracy on ExDark.
- Visual inspection of the notebook-preview scenes showed structural agreement around some visible buildings, objects and light transitions, but also around background texture. High reliability therefore did not necessarily identify an object boundary.
- Under moderate mixed noise at sigma = 1.0 and 2× downsampling, the controlled synthetic test found:
  - Exponential agreement: 27.3% true-edge retention, 0.49% false-support density and candidate-ranking AP 0.205.
  - Vector agreement: 21.7% true-edge retention, 0.18% false-support density and candidate-ranking AP 0.255.
  - Vector agreement rejected more background responses and ranked edge candidates better, but retained fewer true boundaries at the calibrated thresholds.
- Very small objects remained a major failure case; for a 2 × 2-pixel square under moderate mixed noise, only about 4.2% of boundary pixels were retained with exponential agreement and 2.1% with vector agreement.
- The final 12-configuration sweep showed the following results for **2× downsampling**, averaged over the synthetic noisy validation cases:
  - **Exponential, σ = 0.7:** small-edge retention 18.1%; false support 1.36%; candidate AP 0.297.
  - **Vector, σ = 0.7:** small-edge retention 15.6%; false support 0.44%; candidate AP 0.323.
  - **Exponential, σ = 1.0:** small-edge retention 15.7%; false support 0.99%; candidate AP 0.323.
  - **Vector, σ = 1.0:** small-edge retention 13.3%; false support 0.31%; candidate AP 0.347.
  - **Exponential, σ = 1.5:** small-edge retention 11.2%; false support 0.54%; candidate AP 0.353.
  - **Vector, σ = 1.5:** small-edge retention 10.3%; false support 0.17%; candidate AP 0.378.
- With 4× downsampling, small-edge retention across the tested configurations remained approximately 2.0–2.6%, indicating substantial loss of fine structures.
- Greater Gaussian smoothing generally reduced false support and improved some candidate-ranking measurements, but also lowered small-edge retention.
- No tested configuration dominated all others in boundary preservation, noise rejection and candidate ranking. A Pareto analysis was therefore more informative than optimizing a single score.
- The provisional vector configuration (σ = 0.7, 2× downsampling) had a recorded median CPU time of approximately 10.93 ms on the tested 640 × 640 input **for extraction plus evaluation of both reliability formulas**; returned intermediate arrays occupied approximately 21.875 MiB. These are environment-specific measurements and not full detector latency or peak memory.
- Phase 4 reliability estimation used fixed image-processing operations with **zero trainable parameters**. The planned Phase 5 gating module may add learnable parameters.

## 3. Conclusions and Finalized Workflow

- The working Phase 4 structural reliability pipeline was implemented, tested and documented through Steps 4.1–4.11. The parameter choice is **provisional for Phase 5**, not definitively validated on ExDark or within YOLO.
- **Selected initial candidate:**
  - Input: Phase 3 normalized luminance, float32, [0, 1].
  - Fine-scale gradient operator: 3 × 3 Sobel with scale factor 0.25.
  - Coarse-scale smoothing: Gaussian, σ = 0.7.
  - Downsampling factor: 2×.
  - Alignment: Bilinear upsampling of signed coarse gradient components.
  - Calibration: Horizontal and vertical correction based on actual coarse/original dimension ratios.
  - Reliability formulation: Gradient-vector agreement with \(\epsilon=10^{-6}\).
  - Output: Single-channel float32 structural agreement map, \(R\in[0,1]\), with the original input height and width.
- **Important comparison configuration:** Retain 2× downsampling and σ = 0.7, but use the original exponential magnitude-agreement equation. This provides a useful edge-preservation-oriented control for later ablations.
- The finalized **implementation workflow** is:
  1. Load the original RGB image and obtain normalized luminance from the unchanged Phase 3 estimator.
  2. Calculate fine-scale horizontal/vertical Sobel gradients and gradient magnitude.
  3. Apply Gaussian smoothing to luminance with σ = 0.7.
  4. Downsample the smoothed image by approximately 2×.
  5. Extract coarse-scale Sobel gradients.
  6. Upsample the signed coarse gradients to the original image dimensions.
  7. Correct coarse gradient amplitudes for the changed pixel spacing and recalculate their magnitude.
  8. Compare fine and calibrated coarse gradient vectors using the vector-agreement equation.
  9. Clip the resulting structural agreement map to [0, 1] and return it for visualization and subsequent IGSR use.
  10. Preserve the original exponential equation as a selectable alternative for controlled comparisons.
- The diagnostic Sobel candidate threshold (0.02) and reliability cutoffs calibrated for synthetic edge-evaluation metrics are **not** part of the selected continuous reliability formula and should not be copied into Phase 5 automatically.
- A high \(R\) score indicates cross-scale gradient agreement, **not** a probability of object presence; a low \(R\) score does not necessarily mean a genuine feature should be erased.
- The most important unresolved limitation is poor preservation of tiny genuine boundaries. Phase 5 should therefore use a residual feature connection and/or a minimum feature-retention floor rather than hard-suppressing low-reliability regions.
- Potential future alternatives include same-resolution Gaussian scale-space, locally tolerant gradient matching, Scharr derivatives and orientation-coherence/structure-tensor analysis. These are **proposed experiments**, not implemented improvements in the finalized Phase 4 pipeline.
- Original ExDark validation imagery with appropriate labels, downstream YOLO training/ablation results and end-to-end GPU latency measurements are still required to establish whether IGSR improves actual low-light object detection. The untouched ExDark test split should remain reserved for final evaluation.
- The completed Phase 4 mechanism is ready to serve as a **candidate structural agreement component** for Phase 5, where the darkness map \(D\), reliability map \(R\) and YOLO feature map \(F\) will be combined in an adaptive feature-refinement module.
