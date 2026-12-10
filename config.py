import json
from pathlib import Path
from typing import Any

DEFAULT_CONFIG: dict[str, Any] = {
    "camera_index": 0,
    "width": 1280,
    "height": 720,
    "detector_weights": "models/card_detector.pt",
    "detector_conf": 0.65,
    "labeler_weights": "models/cards_52.pt",
    "labeler_conf": 0.45,
    "recognizer_weights": "models/card_recognizer.pt",
    "timer_ms": 33,
}


def load_config(path: str = "config.json") -> dict[str, Any]:
    """Load app configuration from JSON with safe defaults."""
    cfg = dict(DEFAULT_CONFIG)
    cfg_path = Path(path)
    if cfg_path.exists():
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            cfg.update(data)
    return cfg
