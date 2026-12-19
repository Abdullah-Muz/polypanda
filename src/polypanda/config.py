"""Strict construction of (nested) frozen dataclass configs from YAML."""

import dataclasses
import re
import typing
from pathlib import Path

import yaml


def from_dict[T](cls: type[T], data: dict) -> T:
    """Build `cls` from a dict, recursing into dataclass fields; unknown keys are an error."""
    if not isinstance(data, dict):
        raise TypeError(f"{cls.__name__} expects a mapping, got {type(data).__name__}")
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
    kwargs = {}
    for name, value in data.items():
        hint = hints[name]
        # an optional dataclass (`X | None`), given as a mapping
        optional = [a for a in typing.get_args(hint) if dataclasses.is_dataclass(a)]
        if dataclasses.is_dataclass(hint):
            value = from_dict(hint, value)
        elif len(optional) == 1 and type(None) in typing.get_args(hint) and isinstance(value,
                                                                                       dict):
            value = from_dict(optional[0], value)
        elif isinstance(value, list):
            value = tuple(value)
        kwargs[name] = value
    return cls(**kwargs)


# An unfilled template value (v4.4's templates, e.g. configs/cell_place_v2_r1_TEMPLATE.yaml): a
# string with "[[" in it, or a string or key starting with a marker word (an unquoted
# [[MARKER: ...]] in YAML is a nested list of a mapping with the marker as its key). No v4.2 or
# earlier config has one. PENDING_USER_DECISION: a value a design option proposes, not yet decided
# by the user (configs/cell_unload_v2_r1_TEMPLATE.yaml).
_PLACEHOLDER = re.compile(r"\[\[|^\s*(AFTER READINGS|AFTER POOL|TO DECIDE|FOR THE USER"
                          r"|PENDING_USER_DECISION)\b")


def placeholders(data, where: str = "") -> list[str]:
    """Every unfilled placeholder in `data` (nested mappings and lists), as "key.path: value"."""
    out = []
    if isinstance(data, dict):
        for k, v in data.items():
            key = f"{where}.{k}" if where else str(k)
            if isinstance(k, str) and _PLACEHOLDER.search(k):
                out.append(f"{key}: (a key)")
            out += placeholders(v, key)
    elif isinstance(data, (list, tuple)):
        for i, v in enumerate(data):
            out += placeholders(v, f"{where}[{i}]")
    elif isinstance(data, str) and _PLACEHOLDER.search(data):
        out.append(f"{where}: {data}")
    return out


def refuse_placeholders(data, path: str | Path) -> None:
    """ValueError if `data` (loaded from `path`) still has a placeholder: a template is not a
    config until every one is filled."""
    left = placeholders(data)
    if left:
        raise ValueError(f"{path} has unfilled placeholders (a template, not a config): "
                         + "; ".join(left))


def load_yaml[T](cls: type[T], path: str | Path) -> T:
    with open(path) as f:
        data = yaml.safe_load(f) or {}
    refuse_placeholders(data, path)
    return from_dict(cls, data)
