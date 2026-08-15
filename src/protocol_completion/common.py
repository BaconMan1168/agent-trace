"""Shared stage guards, artifact paths, and atomic writers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
import joblib

from src.runtime import ROOT, run_metadata, sha256_file


DEFAULT_COMPLETION_CONFIG = ROOT / "config" / "protocol_completion.yaml"
DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "protocol_completion"

STAGE_DIRECTORIES = {
    "evaluation": "01_evaluation",
    "transfer": "02_transfer",
    "ablation": "03_ablation",
    "controls": "04_controls",
    "importance": "05_importance",
    "confirmation": "06_confirmation",
    "aggregate": "07_aggregate",
}


def load_completion_config(path: Path = DEFAULT_COMPLETION_CONFIG) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"completion configuration must be a mapping: {path}")
    if config.get("base_commit") != "2779fa2":
        raise ValueError("protocol completion must retain frozen base commit 2779fa2")
    return config


def frozen_paths(input_root: Path) -> dict[str, Path]:
    root = input_root.resolve()
    processed = root / "data" / "processed" / "final"
    models = root / "artifacts" / "models"
    return {
        "root": root,
        "prefix_features": processed / "prefix_features.parquet",
        "trajectory_index": processed / "trajectory_index.parquet",
        "events": processed / "events_long.parquet",
        "sample_marginals": processed / "sample_marginals.csv",
        "source_vs_sample": processed / "source_vs_sample.csv",
        "models": models,
        "model_predictions": models / "predictions.parquet",
        "model_metrics": models / "model_metrics.csv",
        "split_mapping": models / "split_mapping.parquet",
        "thresholds": models / "thresholds.json",
        "core_marker": models / "test_evaluation_complete.json",
        "analysis": root / "artifacts" / "analysis",
    }


def require_paths(paths: dict[str, Path], names: list[str]) -> None:
    missing = [str(paths[name]) for name in names if not paths[name].exists()]
    if missing:
        raise FileNotFoundError("missing frozen prerequisites: " + ", ".join(missing))


def prepare_stage(output_root: Path, stage: str) -> tuple[Path, Path]:
    if stage not in STAGE_DIRECTORIES:
        raise ValueError(f"unknown protocol-completion stage: {stage}")
    if output_root.name != "protocol_completion":
        raise ValueError("output root must be named protocol_completion")
    stage_dir = output_root / STAGE_DIRECTORIES[stage]
    marker = stage_dir / "completion.json"
    if marker.exists():
        raise FileExistsError(f"completed stage is immutable: {marker}")
    stage_dir.mkdir(parents=True, exist_ok=True)
    return stage_dir, marker


def _temporary_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.{os.getpid()}.tmp")


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary_path(path)
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary_path(path)
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def atomic_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary_path(path)
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)


def atomic_joblib(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary_path(path)
    joblib.dump(value, temporary)
    temporary.replace(path)


def finish_stage(
    marker: Path,
    *,
    stage: str,
    outputs: list[Path],
    config_path: Path = DEFAULT_COMPLETION_CONFIG,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    missing = [str(path) for path in outputs if not path.exists()]
    if missing:
        raise RuntimeError("cannot complete stage with missing outputs: " + ", ".join(missing))
    metadata = run_metadata()
    metadata.update(
        {
            "stage": stage,
            "frozen_base_commit": "2779fa2",
            "completion_config_sha256": sha256_file(config_path),
            "outputs": {
                str(path.relative_to(marker.parent)): {
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
                for path in outputs
            },
            "compute_contract": {
                "cpu_only": True,
                "gpu_used": False,
                "paid_api_calls": 0,
                "llm_inference_used": False,
                "neural_training_used": False,
            },
        }
    )
    if details:
        metadata.update(details)
    atomic_json(marker, metadata)
    return metadata
