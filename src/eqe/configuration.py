"""Load TOML configuration files with single-base inheritance."""

from __future__ import annotations

import copy
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any


@dataclass(frozen=True)
class LoadedConfiguration:
    """Resolved TOML data and the source files used to produce it.

    Parameters
    ----------
    data : dict[str, Any]
        Deep-copied resolved configuration data.
    sources : tuple[Path, ...]
        Resolved source paths from base to leaf.
    source_text : Mapping[Path, str]
        Read-once text snapshots keyed by resolved source path.
    """

    data: dict[str, Any]
    sources: tuple[Path, ...]
    source_text: Mapping[Path, str]


def _kind(value: Any) -> str:
    """Return a human-readable TOML value category for merge errors.

    Parameters
    ----------
    value : object
        Decoded TOML value.

    Returns
    -------
    str
        Category name used in type-conflict messages.
    """
    if isinstance(value, dict):
        return "table"
    if isinstance(value, list):
        return "list"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, str):
        return "str"
    if isinstance(value, (int, float)):
        return "number"
    return type(value).__name__


def _merge(
    base: dict[str, Any], leaf: dict[str, Any], prefix: str = ""
) -> dict[str, Any]:
    """Merge tables recursively, replacing values of compatible TOML types.

    Parameters
    ----------
    base, leaf : dict
        Decoded tables; neither input is mutated.
    prefix : str, optional
        Parent table path used in qualified error messages.

    Returns
    -------
    dict
        Independent merged table. Arrays are replaced as complete values.
    """
    result = copy.deepcopy(base)
    for key, value in leaf.items():
        qualified = f"{prefix}.{key}" if prefix else key
        if key not in result:
            result[key] = copy.deepcopy(value)
            continue
        previous = result[key]
        if isinstance(previous, dict) and isinstance(value, dict):
            result[key] = _merge(previous, value, qualified)
            continue
        numeric_pair = (
            isinstance(previous, (int, float))
            and not isinstance(previous, bool)
            and isinstance(value, (int, float))
            and not isinstance(value, bool)
        )
        if type(previous) is not type(value) and not numeric_pair:
            raise TypeError(
                f"incompatible TOML types for {qualified}: "
                f"{_kind(previous)} and {_kind(value)}"
            )
        result[key] = copy.deepcopy(value)
    return result


def load_toml(path: str | Path) -> LoadedConfiguration:
    """Load and resolve a TOML file and its optional same-directory base.

    Parameters
    ----------
    path : str | Path
        Path to the leaf TOML file.

    Returns
    -------
    LoadedConfiguration
        Resolved data, base-first source paths, and the exact text snapshots read.

    Raises
    ------
    ValueError
        If inheritance paths are invalid, cross directories, or form a cycle.
    TypeError
        If `extends` is not a nonempty relative string or merged value types conflict.
    OSError
        If a source file cannot be read.
    tomllib.TOMLDecodeError
        If a source file is not valid TOML.
    """
    leaf = Path(path).resolve()
    root_parent = leaf.parent
    chain: list[Path] = []
    texts: dict[Path, str] = {}

    def read(current: Path) -> dict[str, Any]:
        """Read one source and resolve its parent within the active chain.

        Parameters
        ----------
        current : pathlib.Path
            Source to read, constrained to the leaf file's directory.

        Returns
        -------
        dict
            This source's data with inherited values merged beneath it.
        """
        resolved = current.resolve()
        if resolved in chain:
            cycle = chain[chain.index(resolved) :] + [resolved]
            raise ValueError("TOML extends cycle: " + " -> ".join(map(str, cycle)))
        if resolved.parent != root_parent:
            raise ValueError(f"TOML extends path must stay in {root_parent}: {current}")
        chain.append(resolved)
        try:
            try:
                source = resolved.read_bytes().decode("utf-8")
            except OSError as error:
                error.add_note(f"while reading TOML source {resolved}")
                raise
            texts[resolved] = source
            try:
                data = tomllib.loads(source)
            except tomllib.TOMLDecodeError as error:
                error.add_note(f"while parsing TOML source {resolved}")
                raise
            base = data.pop("extends", None)
            if base is None:
                return data
            if not isinstance(base, str) or not base:
                raise TypeError("TOML extends must be a nonempty relative path string")
            base_path = Path(base)
            if base_path.is_absolute():
                raise ValueError("TOML extends path must be relative")
            target = (resolved.parent / base_path).resolve()
            if target.parent != root_parent:
                raise ValueError(
                    f"TOML extends path must stay in {root_parent}: {base}"
                )
            base_data = read(target)
            return _merge(base_data, data)
        finally:
            chain.pop()

    resolved_data = read(leaf)
    sources = tuple(reversed(tuple(texts)))
    return LoadedConfiguration(
        data=copy.deepcopy(resolved_data),
        sources=sources,
        source_text=MappingProxyType({source: texts[source] for source in sources}),
    )
