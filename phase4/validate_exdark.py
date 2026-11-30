"""Reproducible Phase 4 diagnostics on official ExDark validation images.

Reference gradients are proxies, never ground-truth object contours. Does not
select parameters from test images or claim detection/boundary accuracy.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from config_selection import write_csv
from illumination_estimator import estimate_illumination
from noise_robustness import DEFAULT_SETTINGS, simulate_noise
from structural_reliability import estimate_structural_reliability
from visualize_phase4_step49 import analyze_image, load_rgb


def load_selected_config(path):
    candidate = json.loads(Path(path).read_text(encoding="utf8"))["primary_candidate"]
    if candidate["gradient_operator"] != "Sobel_3x3":
        raise ValueError("Only Sobel_3x3 is implemented")
    return {k: candidate[k] for k in ("sigma", "downsample_factor", "method", "epsilon")}


def validation_inventory(metadata, image_root):
    """Select by the official split before decoding any images."""
    records = []
    for line in Path(metadata).read_text().splitlines()[1:]:
        if not line.strip():
            continue
        name, category, lighting, environment, split = line.split()
        records.append(dict(file=name, category=int(category), lighting=int(lighting),
                            environment=int(environment), split=int(split)))
    index = {}
    for p in Path(image_root).rglob("*"):
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"):
            key = p.name.lower()
            if key in index:
                raise ValueError(f"Ambiguous duplicate image filename: {p.name}")
            index[key] = p
    selected = [{**r, "path": index[r["file"].lower()]} for r in records
                if r["split"] == 2 and r["file"].lower() in index]
    return selected, {
        "official_validation_count": sum(r["split"] == 2 for r in records),
        "available_validation_count": len(selected),
        "available_test_images_excluded": sum(r["split"] == 3 and r["file"].lower() in index for r in records),
    }


def measure_change(reference, observed, mask):
    if not mask.any():
        return None
    return float(np.mean(np.abs(reference[mask] - observed[mask])))


def run(metadata, image_root, config, output, repeats=3, seed=2026):
    if repeats < 1 or seed < 0:
        raise ValueError("repeats >= 1 and seed >= 0 required")
    selected, inventory = validation_inventory(metadata, image_root)
    if not selected:
        raise ValueError("No original official validation images found")
    output.mkdir(parents=True, exist_ok=True)
    params = load_selected_config(config)
    source_manifest = Path(image_root) / "manifest.csv"
    provenance = {}
    if source_manifest.exists():
        with source_manifest.open(newline="", encoding="utf8") as fp:
            provenance = {r["file"]: r for r in csv.DictReader(fp)}
    records, manifest = [], []
    for index, item in enumerate(selected):
        path = item["path"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        prior = provenance.get(item["file"], {})
        if prior.get("sha256") and prior["sha256"] != digest:
            raise ValueError(f"Image hash mismatch: {path}")
        rgb = load_rgb(path)
        lum = estimate_illumination(rgb)["luminance"]
        base = estimate_structural_reliability(lum, **params)
        gradient = base["fine"]["magnitude"]
        # These two masks describe image gradients, not semantic boundaries.
        strong = gradient >= max(.02, float(np.percentile(gradient, 90)))
        flat = gradient <= .005
        manifest.append({**{k:v for k,v in item.items() if k != "path"},
                         "path": str(path.resolve()), "sha256": digest,
                         "group": prior.get("group", "unspecified"),
                         "width": rgb.shape[1], "height": rgb.shape[0]})
        analyze_image(path, output / "maps", sigma=params["sigma"],
                      downsample_factor=params["downsample_factor"], save_arrays=True)
        for setting_index, setting in enumerate(DEFAULT_SETTINGS):
            for repeat in range(1 if setting.kind == "clean" else repeats):
                run_seed = seed + index * 10000 + setting_index * 100 + repeat
                noisy = simulate_noise(lum, setting, seed=run_seed)
                result = estimate_structural_reliability(noisy, **params)
                score = result["reliability"]
                if not np.isfinite(score).all() or np.any((score < 0) | (score > 1)):
                    raise AssertionError("Invalid reliability values")
                records.append({"file": item["file"], "lighting": item["lighting"],
                    "category": item["category"], "group": prior.get("group", "unspecified"),
                    "condition": setting.name, "seed": run_seed,
                    "luminance_mae": float(np.abs(noisy-lum).mean()),
                    "mean_R": float(score.mean()),
                    "reference_strong_gradient_mean_R": float(score[strong].mean()) if strong.any() else None,
                    "reference_flat_mean_R": float(score[flat].mean()) if flat.any() else None,
                    "reference_strong_gradient_R_change": measure_change(base["reliability"], score, strong),
                    "all_pixel_R_change": float(np.abs(base["reliability"]-score).mean())})
        print(f"Validated {index+1}/{len(selected)}: {path.name}", flush=True)
    write_csv(output / "image_manifest.csv", manifest)
    write_csv(output / "noise_per_image.csv", records)
    metrics = [k for k in records[0] if k not in ("file", "lighting", "category", "group", "condition", "seed")]
    summary = []
    for group in sorted(set(r["group"] for r in records)):
        for condition in [s.name for s in DEFAULT_SETTINGS]:
            subset = [r for r in records if r["group"] == group and r["condition"] == condition]
            summary.append({"group": group, "condition": condition, "observations": len(subset),
                            **{k: float(np.mean([r[k] for r in subset if r[k] is not None]))
                               if any(r[k] is not None for r in subset) else None for k in metrics}})
    write_csv(output / "noise_summary.csv", summary)
    report = {**inventory, "config": params, "seed": seed, "repeats": repeats,
              "observations": len(records), "lighting_types": sorted(set(r["lighting"] for r in selected)),
              "opencv": cv2.__version__, "numpy": np.__version__,
              "status": "real_validation_subset_diagnostics_only",
              "limitations": ["No verified object contours: gradient masks are descriptive proxies",
                              "Unmodified real images may already contain sensor noise",
                              "Synthetic corruptions of normalized luminance are not calibrated RAW sensor noise",
                              "No parameter selection on these images; existing configuration evaluated unchanged",
                              "No detection accuracy or Phase 4 completion claimed"]}
    (output / "validation_metadata.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("provisional_phase4_config.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    print(json.dumps(run(args.metadata, args.image_root, args.config, args.output,
                         args.repeats, args.seed), indent=2))
