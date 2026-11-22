"""Create a compact overview of the five notebook-scene demonstrations."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from visualize_phase4_step49 import load_rgb, edge_mask
from illumination_estimator import estimate_illumination
from structural_reliability import estimate_structural_reliability

SCENES = [
    ("Bright scene", "bright_scene"),
    ("Dark scene", "dark_scene"),
    ("Extremely dark", "extremely_dark_scene"),
    ("Uneven lighting", "uneven_illumination"),
    ("Dark object / bright scene", "dark_object_bright_environment"),
]


def make_overview(previews: Path, output: Path) -> None:
    fig, axs = plt.subplots(5, 3, figsize=(12, 14), dpi=130)
    for row, (name, stem) in enumerate(SCENES):
        rgb = load_rgb(previews / f"{stem}_notebook_preview.png")
        p3 = estimate_illumination(rgb)
        p4 = estimate_structural_reliability(p3["luminance"])
        e_f = p4["fine"]["magnitude"]
        r = p4["reliability"]
        threshold_mask, _ = edge_mask(e_f)
        axs[row, 0].imshow(rgb)
        axs[row, 1].imshow(e_f, cmap="magma", vmin=0,
                           vmax=max(0.025, float(np.percentile(e_f, 99))))
        axs[row, 2].imshow(rgb)
        axs[row, 2].imshow(r, cmap="viridis", vmin=0, vmax=1,
                           alpha=0.67 * threshold_mask)
        axs[row, 0].set_ylabel(name, rotation=90, size=11, labelpad=13)
        for col in range(3):
            axs[row, col].axis("off")
    for ax, title in zip(axs[0], ["Notebook scene preview", "Fine Sobel response", "Vector R on prominent gradients"]):
        ax.set_title(title, fontsize=11)
    fig.suptitle("Phase 4.9 — qualitative inspection across five scenes", size=16, y=0.995)
    fig.text(0.5, .015, "Previews recovered from rendered Phase 3 notebook figures; NOT the original ExDark files.",
             ha="center", fontsize=10)
    fig.subplots_adjust(wspace=.04, hspace=.14, left=.10, right=.98, top=.965, bottom=.04)
    output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_overview(Path("examples/notebook_validation_previews"), Path("results/scene_overview.png"))
    print("Saved results/scene_overview.png")
