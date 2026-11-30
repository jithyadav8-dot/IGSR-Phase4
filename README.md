# IGSR Phase 4

Structural reliability estimation for low-light object detection. Based on the
Phase 4 branch of https://github.com/hsharma-25/IGSR, with local-agreement
experiments, numerical fixes and ExDark validation added.

See [Phase 4 instructions](phase4/README.md), the
[evaluation report](phase4/PHASE4_PROGRESS.txt), and the
[selected experimental configuration](phase4/phase4_config.json).

Validation covers 1,800 official validation images. The test split is excluded.
The new method improves synthetic small-boundary retention at the evaluated
thresholds but reduces ranking AP and overall confirmation boundary retention.
No detector improvement is claimed. ExDark boxes are not exact contours.

Dataset archives and generated NumPy map bundles are not included. Reproduction
commands are in the Phase 4 instructions. Obtain ExDark images and annotations
separately from the official dataset distribution.
