"""Configuration-backed entry point for Phase 5 consumers.

Input: the normalized Phase 3 luminance, not the blurred illumination map.
Legacy low-level API defaults remain unchanged for reproducible old experiments.
"""
import json
from pathlib import Path
from structural_reliability import estimate_structural_reliability

DEFAULT_CONFIG = Path(__file__).with_name('phase4_config.json')


def load_config(path=DEFAULT_CONFIG):
    config = json.loads(Path(path).read_text(encoding='utf8'))
    if config['gradient_operator'] != 'Sobel_3x3' or config['local_window'] != 3:
        raise ValueError('Only Sobel_3x3 and local_window=3 are implemented')
    return {k: config[k] for k in ('sigma', 'downsample_factor', 'method', 'epsilon')}


def estimate_phase4(luminance, config_path=DEFAULT_CONFIG):
    """Return R and fine/coarse intermediates using the saved selected settings."""
    params = load_config(config_path)
    result = estimate_structural_reliability(luminance, **params)
    result['configuration'] = params
    return result
