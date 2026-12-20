"""LoRA adapter selection: `base:adapter` model names resolved to the engine's `lora=NAME` key."""
from __future__ import annotations

import re

REQUEST_KEY = "_basalt_lora"
_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _valid_name(name) -> bool:
    return isinstance(name, str) and bool(_NAME_RE.match(name))


def parse_lora_specs(specs: list[str] | None) -> list[tuple[str, str]]:
    """`NAME=PATH` specs (from repeated --lora) as (name, path) pairs; ValueError on a bad spec or duplicate name."""
    if specs is None:
        return []
    if isinstance(specs, str):
        specs = [specs]
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for spec in specs:
        if not isinstance(spec, str) or "=" not in spec:
            raise ValueError(f"lora: expected NAME=PATH, got {spec!r}")
        name, _, path = spec.partition("=")
        if not _valid_name(name):
            raise ValueError(f"lora: invalid adapter name {name!r}")
        if not path:
            raise ValueError(f"lora: empty path for adapter {name!r}")
        if name in seen:
            raise ValueError(f"lora: duplicate adapter name {name!r}")
        seen.add(name)
        out.append((name, path))
    return out


def lora_key(name: str | None) -> str:
    """The engine protocol's ` lora=NAME`, or nothing."""
    return f" lora={name}" if _valid_name(name) else ""


def split_adapter(requested: str | None, base_names: list[str], lora_names: list[str]) -> str | None:
    """The adapter in a `base:adapter` request naming a known base and adapter, else None."""
    if not isinstance(requested, str) or ":" not in requested:
        return None
    base, _, adapter = requested.partition(":")
    if base in base_names and adapter in lora_names:
        return adapter
    return None
