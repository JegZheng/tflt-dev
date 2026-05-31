#!/usr/bin/env python
"""Check whether the local environment can run the reproduction."""

from __future__ import annotations

import importlib.util
from importlib.metadata import PackageNotFoundError, version


def main() -> None:
    for package in ("torch", "transformers", "lm_eval", "yaml"):
        print(f"{package:13s} {_version_or_missing(package)}")
    print()
    for module in (
        "transformers.masking_utils",
        "transformers.cache_utils",
        "lm_eval.models.huggingface",
    ):
        found = _module_exists(module)
        print(f"{module:35s} {'ok' if found else 'missing'}")


def _version_or_missing(package: str) -> str:
    if importlib.util.find_spec(package) is None:
        return "missing"
    try:
        return version(package)
    except PackageNotFoundError:
        return "installed"


def _module_exists(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:
        return False


if __name__ == "__main__":
    main()
