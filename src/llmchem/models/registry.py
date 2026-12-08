"""Model-name -> config lookup, reads configs/models/*.yaml.

Keeps runners from hardcoding HF ids / dtypes: an experiment config only
names a model (`model.name: qwen3-8b`), and this resolves it to the actual
loading parameters.
"""

from __future__ import annotations

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
MODELS_CONFIG_DIR = REPO_ROOT / "configs" / "models"


def load_model_config(name: str) -> dict:
    path = MODELS_CONFIG_DIR / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(
            f"No model config at {path} -- add one under configs/models/ "
            f"(see configs/models/qwen3-8b.yaml for the expected shape)."
        )
    return yaml.safe_load(path.read_text())
