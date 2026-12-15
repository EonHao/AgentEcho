"""YAML configs with ${VAR} and ${VAR:-default} expansion from the environment."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
_VAR = re.compile(r"\$\{(\w+)(?::-([^}]*))?\}")


def _expand(v):
    if isinstance(v, str):
        return _VAR.sub(lambda m: os.environ.get(m.group(1)) or (m.group(2) or ""), v)
    if isinstance(v, dict):
        return {k: _expand(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_expand(x) for x in v]
    return v


def load_yaml(path: str | Path) -> dict:
    return _expand(yaml.safe_load(Path(path).read_text()))


def model_config(name: str) -> dict:
    return load_yaml(ROOT / "configs" / "models" / f"{name}.yaml")


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
