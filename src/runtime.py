"""Shared configuration and reproducibility metadata helpers."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "experiment.yaml"


def load_config(path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"configuration must be a mapping: {path}")
    revision = config.get("dataset", {}).get("revision")
    if not revision:
        raise ValueError("dataset.revision must be pinned before execution")
    return config


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(64 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_commit() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() or None if result.returncode == 0 else None


def hosted_environment() -> str:
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return "kaggle"
    if os.environ.get("COLAB_RELEASE_TAG"):
        return "colab"
    return "local"


def package_versions() -> dict[str, str]:
    names = (
        "datasets",
        "huggingface_hub",
        "joblib",
        "matplotlib",
        "numpy",
        "pandas",
        "pyarrow",
        "PyYAML",
        "pytest",
        "scikit-learn",
        "scipy",
        "statsmodels",
        "tqdm",
    )
    versions: dict[str, str] = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not-installed"
    return versions


def run_metadata(config_path: Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = load_config(config_path)
    return {
        "git_commit": git_commit(),
        "dataset": config["dataset"]["name"],
        "dataset_revision": config["dataset"]["revision"],
        "config_sha256": sha256_file(config_path),
        "python_version": platform.python_version(),
        "packages": package_versions(),
        "sample_seed": config["sampling"]["seed"],
        "split_seed": config["split"]["seed"],
        "hosted_environment": hosted_environment(),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
