"""Config loading: base.yaml <- experiment yaml <- CLI overrides; env/method configs by name."""
from __future__ import annotations

import copy
import os
import re
from pathlib import Path
from typing import Any

import yaml

CONFIG_ROOT = Path(__file__).resolve().parents[2] / "configs"
_ENV_VAR = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _expand(obj: Any) -> Any:
    if isinstance(obj, str):
        return _ENV_VAR.sub(lambda m: os.environ.get(m.group(1), m.group(0)), obj)
    if isinstance(obj, dict):
        return {k: _expand(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand(v) for v in obj]
    return obj


def _load(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def set_dotted(cfg: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    cur = cfg
    for k in keys[:-1]:
        cur = cur.setdefault(k, {})
    cur[keys[-1]] = value


def load_experiment(path: str | Path, overrides: list[str] | None = None,
                    config_root: Path = CONFIG_ROOT) -> dict:
    cfg = deep_merge(_load(config_root / "base.yaml"), _load(Path(path)))
    for ov in overrides or []:
        key, _, raw = ov.partition("=")
        set_dotted(cfg, key.strip(), yaml.safe_load(raw))
    cfg = _expand(cfg)
    cfg["env_configs"] = {e: _expand(_load(config_root / "envs" / f"{e}.yaml")) for e in cfg["envs"]}
    cfg["method_configs"] = {m: _load(config_root / "methods" / f"{m}.yaml") for m in cfg["methods"]}
    return cfg
