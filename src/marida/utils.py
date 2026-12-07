"""Small shared utilities: configuration, seeds, logging, safe division."""

from __future__ import annotations

import json
import logging
import copy
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np

try:
    import yaml
except ImportError:  # pragma: no cover - PyYAML is in requirements
    yaml = None


def load_config(path: str | Path) -> Dict[str, Any]:
    """Load a YAML (or JSON) configuration file."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix in {".yaml", ".yml"}:
        if yaml is None:
            raise ImportError("PyYAML is required to read YAML configs")
        return yaml.safe_load(text)
    return json.loads(text)


def apply_overrides(config: Dict[str, Any], overrides: Iterable[str]) -> Dict[str, Any]:
    """Return a copy of ``config`` with ``key.sub=value`` overrides applied.

    Values are parsed as YAML, so ``model.features=[bands,indices]``,
    ``train.epochs=5`` and ``data.binary_debris=true`` all get proper types.
    """
    out = copy.deepcopy(config)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key.sub=value, got {item!r}")
        key, raw = item.split("=", 1)
        value = yaml.safe_load(raw) if yaml is not None else raw
        node = out
        parts = key.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ValueError(f"Cannot set {key!r}: {part!r} is not a mapping")
        node[parts[-1]] = value
    return out


FEATURE_ORDER: List[str] = ["bands", "indices", "pca", "sam"]


def feature_union(*feature_sets: Sequence[str]) -> List[str]:
    """Union of feature families in canonical channel order."""
    wanted = {f for fs in feature_sets for f in (fs or [])}
    unknown = wanted - set(FEATURE_ORDER)
    if unknown:
        raise ValueError(f"Unknown feature families: {sorted(unknown)}")
    return [f for f in FEATURE_ORDER if f in wanted]


def feature_tag(features: Sequence[str]) -> str:
    return "+".join(features)


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(False)
    except ImportError:
        pass


def safe_divide(num, den, eps: float = 1e-6):
    """Element-wise division that returns 0 where the denominator vanishes."""
    num = np.asarray(num, dtype=np.float32)
    den = np.asarray(den, dtype=np.float32)
    return np.divide(num, den, out=np.zeros_like(num), where=np.abs(den) > eps)


def get_logger(name: str = "marida", level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def write_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialise {type(value)!r}")
