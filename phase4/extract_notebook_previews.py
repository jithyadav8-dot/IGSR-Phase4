"""Recover original-scene *previews* from rendered Phase 3 notebook figures.

NOT the raw source images. The cropped plots contain display rendering and any
notebook figure compression; use original image files for actual measurements.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import zipfile
from pathlib import Path

from PIL import Image

SCENE_NAMES = (
    "bright_scene",
    "dark_scene",
    "extremely_dark_scene",
    "uneven_illumination",
    "dark_object_bright_environment",
)


def extract_previews(notebook_zip: Path, output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(notebook_zip) as archive:
        notebook_name = next(
            (name for name in archive.namelist() if name.endswith("igsr_illuminance_est.ipynb")),
            None,
        )
        if notebook_name is None:
            raise FileNotFoundError("Phase 3 notebook not found in ZIP")
        notebook = json.loads(archive.read(notebook_name))

    # Cell 40 generates a four-panel comparison for each of five scenes.
    outputs = [o for o in notebook["cells"][40]["outputs"] if "image/png" in o.get("data", {})]
    saved = []
    if len(outputs) != len(SCENE_NAMES):
        raise ValueError("Notebook figure count differs from expected five scenes")
    for idx, (scene_name, output) in enumerate(zip(SCENE_NAMES, outputs)):
        png_data = output.get("data", {}).get("image/png")
        if png_data is None:
            raise ValueError(f"No saved PNG for {scene_name}")
        image = Image.open(io.BytesIO(base64.b64decode("".join(png_data)))).convert("RGB")
        if image.width != 1789:
            raise ValueError("Unexpected figure layout; cannot safely crop")
        top, bottom = (105, 428) if idx % 2 == 0 else (122, 410)
        # Remove the title, surrounding figure text, and other panels.
        first_panel = image.crop((10, top, 442, bottom))
        output_path = output_dir / f"{scene_name}_notebook_preview.png"
        first_panel.save(output_path)
        saved.append(output_path)
    return saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--notebook-zip", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("examples/notebook_validation_previews"))
    args = parser.parse_args()
    for path in extract_previews(args.notebook_zip, args.output_dir):
        print(path)
