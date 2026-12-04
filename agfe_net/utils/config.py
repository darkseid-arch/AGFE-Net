"""Lightweight YAML configuration with attribute-style access."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any


class Config:
    def __init__(self, data: dict | None = None):
        self._data = copy.deepcopy(data or {})

    @classmethod
    def from_file(cls, path: str) -> "Config":
        try:
            import yaml
        except ImportError as exc:  # pragma: no cover
            raise ImportError("PyYAML is required to read config files: pip install pyyaml") from exc
        path = Path(path)
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        base = data.pop("_base_", None)
        if base:
            base_path = (path.parent / base).resolve()
            parent = cls.from_file(str(base_path)).to_dict()
            data = _merge(parent, data)
        return cls(data)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            value = self._data[name]
        except KeyError as exc:
            raise AttributeError(f"Config has no key '{name}'") from exc
        return Config(value) if isinstance(value, dict) else value

    def __getitem__(self, key: str) -> Any:
        value = self._data[key]
        return Config(value) if isinstance(value, dict) else value

    def get(self, key: str, default: Any = None) -> Any:
        if key not in self._data:
            return default
        value = self._data[key]
        return Config(value) if isinstance(value, dict) else value

    def to_dict(self) -> dict:
        return copy.deepcopy(self._data)

    def __repr__(self) -> str:
        return f"Config({self._data})"


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out
