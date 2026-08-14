"""Audit the pinned Hugging Face dataset schema without downloading the corpus."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from datasets import get_dataset_config_names, get_dataset_split_names, load_dataset
from huggingface_hub import HfApi

from src.runtime import DEFAULT_CONFIG, load_config, run_metadata, write_json


EXPECTED_FIELDS = {
    "instance_id",
    "repo",
    "license",
    "language",
    "trajectory_id",
    "trajectory",
    "tools",
    "resolved",
    "metadata",
}


def _truncated_row(row: dict[str, Any]) -> dict[str, Any]:
    trajectory = row.get("trajectory") or []
    metadata = row.get("metadata") or {}
    return {
        "instance_id": row.get("instance_id"),
        "trajectory_id": row.get("trajectory_id"),
        "repo": row.get("repo"),
        "language": row.get("language"),
        "resolved": row.get("resolved"),
        "category": metadata.get("category"),
        "trajectory_messages": len(trajectory),
        "roles": sorted({str(message.get("role")) for message in trajectory}),
        "message_fields": sorted(
            {key for message in trajectory if isinstance(message, dict) for key in message}
        ),
    }


def inspect_dataset(config_path: Path, sample: int = 20) -> dict[str, Any]:
    config = load_config(config_path)
    dataset = config["dataset"]
    dataset_name = dataset["name"]
    revision = dataset["revision"]

    info = HfApi().dataset_info(dataset_name, revision=revision)
    if info.sha != revision:
        raise RuntimeError(f"revision mismatch: expected {revision}, Hub resolved {info.sha}")

    live_configs = get_dataset_config_names(dataset_name, revision=revision)
    configured_domains = dataset["domains"]
    expected_configs = sorted({domain["config"] for domain in configured_domains})
    if sorted(live_configs) != expected_configs:
        raise RuntimeError(
            f"configured dataset configs {expected_configs} != live configs {sorted(live_configs)}"
        )

    per_domain = max(1, sample // len(configured_domains)) if sample else 0
    domains: list[dict[str, Any]] = []
    for domain in configured_domains:
        splits = get_dataset_split_names(
            dataset_name, domain["config"], revision=revision
        )
        if domain["split"] not in splits:
            raise RuntimeError(
                f"missing split {domain['split']} in config {domain['config']}: {splits}"
            )
        stream = load_dataset(
            dataset_name,
            domain["config"],
            split=domain["split"],
            revision=revision,
            streaming=True,
        )
        fields = set(stream.features or {})
        missing = sorted(EXPECTED_FIELDS - fields)
        if missing:
            raise RuntimeError(f"{domain['name']} missing expected fields: {missing}")
        preview = [_truncated_row(row) for row in stream.take(per_domain)]
        domains.append(
            {
                **domain,
                "num_shards": stream.num_shards,
                "fields": sorted(fields),
                "preview": preview,
                "preview_outcomes": dict(Counter(row["resolved"] for row in preview)),
            }
        )

    return {
        "dataset": dataset_name,
        "revision": revision,
        "gated": bool(info.gated),
        "private": bool(info.private),
        "domains": domains,
        "run_metadata": run_metadata(config_path),
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--sample", type=int, default=20)
    parser.add_argument("--output", type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.sample < 0:
        raise SystemExit("--sample must be non-negative")
    audit = inspect_dataset(args.config, args.sample)
    if args.output:
        write_json(args.output, audit)
    else:
        print(json.dumps(audit, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

