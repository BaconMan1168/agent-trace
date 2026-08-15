"""Stream a deterministic domain sample and persist compact normalized artifacts."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset

from src.data.parse_trace import parse_trace
from src.runtime import DEFAULT_CONFIG, load_config, run_metadata, write_json


def _sampling_seed(config: Mapping[str, Any], *, dev_mode: bool) -> int:
    sampling = config["sampling"]
    final_seed = int(sampling["seed"])
    development_seed = int(sampling["development_seed"])
    if development_seed == final_seed:
        raise ValueError("sampling.development_seed must differ from sampling.seed")
    return development_seed if dev_mode else final_seed


def sample_rows(
    rows: Iterable[Mapping[str, Any]],
    domain: Mapping[str, Any],
    *,
    target: int,
    excluded_outcomes: Sequence[int] = (-1,),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Counter[int]]:
    """Collect labeled index rows and compact events from one already-shuffled stream."""
    index_rows: list[dict[str, Any]] = []
    event_rows: list[dict[str, Any]] = []
    encountered: Counter[int] = Counter()
    excluded = set(excluded_outcomes)

    for row in rows:
        outcome = int(row.get("resolved", -1))
        encountered[outcome] += 1
        if outcome in excluded:
            continue
        if outcome not in {0, 1}:
            raise ValueError(f"unexpected outcome value: {outcome}")

        events = parse_trace(row)
        warnings = sum(event["parser_warning"] is not None for event in events)
        metadata = row.get("metadata") or {}
        reference_patch = metadata.get("reference_patch") or {}
        index_rows.append(
            {
                "trajectory_id": str(row.get("trajectory_id") or ""),
                "instance_id": str(row.get("instance_id") or ""),
                "repo": row.get("repo"),
                "language": row.get("language"),
                "category": metadata.get("category"),
                "model_family": domain["model_family"],
                "scaffold": domain["scaffold"],
                "domain": domain["name"],
                "resolved": outcome,
                "parse_ok": bool(events),
                "parse_confidence": (
                    "high" if events and warnings == 0 else "medium" if events else "low"
                ),
                "n_events_total": len(events),
                "reference_patch_files": reference_patch.get("num_modified_files"),
                "reference_patch_lines": reference_patch.get("num_modified_lines"),
            }
        )
        event_rows.extend({**event, "domain": domain["name"]} for event in events)
        if len(index_rows) == target:
            break

    if len(index_rows) != target:
        raise RuntimeError(
            f"domain {domain['name']} exhausted after {len(index_rows)} labeled rows; target={target}"
        )
    return index_rows, event_rows, encountered


class _ParquetWriter:
    def __init__(self, path: Path):
        self.path = path
        self._writer: pq.ParquetWriter | None = None

    def write(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        table = pa.Table.from_pylist(rows)
        if self._writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._writer = pq.ParquetWriter(self.path, table.schema, compression="zstd")
        self._writer.write_table(table)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()


def _stream_domain(
    config: Mapping[str, Any],
    domain: Mapping[str, Any],
    *,
    target: int,
    seed: int,
    output_path: Path,
    flush_trajectories: int = 100,
) -> tuple[list[dict[str, Any]], Counter[int]]:
    dataset = config["dataset"]
    stream = load_dataset(
        dataset["name"],
        domain["config"],
        split=domain["split"],
        revision=dataset["revision"],
        streaming=True,
    ).shuffle(seed=seed, buffer_size=config["sampling"]["shuffle_buffer_size"])

    excluded = set(dataset["excluded_outcomes"])
    encountered: Counter[int] = Counter()
    index_rows: list[dict[str, Any]] = []
    event_buffer: list[dict[str, Any]] = []
    writer = _ParquetWriter(output_path)
    try:
        for row in stream:
            outcome = int(row.get("resolved", -1))
            encountered[outcome] += 1
            if outcome in excluded:
                continue
            if outcome not in {0, 1}:
                raise ValueError(f"unexpected outcome value: {outcome}")

            one_index, events, _ = sample_rows([row], domain, target=1, excluded_outcomes=())
            index_rows.extend(one_index)
            event_buffer.extend(events)
            if len(index_rows) % flush_trajectories == 0:
                writer.write(event_buffer)
                event_buffer.clear()
            if len(index_rows) == target:
                break
        if len(index_rows) != target:
            raise RuntimeError(
                f"domain {domain['name']} exhausted after {len(index_rows)} labeled rows; target={target}"
            )
        writer.write(event_buffer)
    finally:
        writer.close()
    return index_rows, encountered


def _audit_tables(
    index: pd.DataFrame,
    encountered: Mapping[str, Counter[int]],
    domains: Sequence[Mapping[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    sample_rows_out: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    for domain in domains:
        name = domain["name"]
        subset = index[index["domain"] == name]
        sample_prevalence = float(subset["resolved"].mean())
        counts = encountered[name]
        sample_rows_out.append(
            {
                "domain": name,
                "sample_labeled": int(len(subset)),
                "sample_resolved": int(subset["resolved"].sum()),
                "sample_unresolved": int((subset["resolved"] == 0).sum()),
                "encountered_unknown": int(counts.get(-1, 0)),
                "sample_success_prevalence": sample_prevalence,
            }
        )
        source = domain["source_outcomes"]
        source_prevalence = source["resolved"] / (source["resolved"] + source["unresolved"])
        deviation_pp = 100.0 * abs(sample_prevalence - source_prevalence)
        comparison_rows.append(
            {
                "domain": name,
                "source_success_prevalence": source_prevalence,
                "sample_success_prevalence": sample_prevalence,
                "absolute_deviation_pp": deviation_pp,
                "audit_status": "fail" if deviation_pp > 5 else "review" if deviation_pp >= 2 else "pass",
            }
        )
    return pd.DataFrame(sample_rows_out), pd.DataFrame(comparison_rows)


def run_sampling(
    config_path: Path,
    output_root: Path,
    *,
    dev_mode: bool,
    target_per_domain: int | None = None,
) -> dict[str, Any]:
    config = load_config(config_path)
    domains = config["dataset"]["domains"]
    if target_per_domain is None:
        target_per_domain = (
            max(1, config["sampling"]["development_total"] // len(domains))
            if dev_mode
            else config["sampling"]["target_per_domain"]
        )
    if target_per_domain < 1:
        raise ValueError("target_per_domain must be positive")

    events_dir = output_root / "events_long.parquet"
    events_dir.mkdir(parents=True, exist_ok=True)
    all_index: list[dict[str, Any]] = []
    encountered: dict[str, Counter[int]] = {}
    base_seed = _sampling_seed(config, dev_mode=dev_mode)
    for offset, domain in enumerate(domains):
        part_path = events_dir / f"part-{domain['name']}.parquet"
        index_rows, counts = _stream_domain(
            config,
            domain,
            target=target_per_domain,
            seed=base_seed + offset,
            output_path=part_path,
        )
        all_index.extend(index_rows)
        encountered[domain["name"]] = counts

    index = pd.DataFrame(all_index)
    if index["trajectory_id"].duplicated().any():
        raise RuntimeError("trajectory_id is not unique in the sample")
    index["sample_seed"] = base_seed
    index["dataset_revision"] = config["dataset"]["revision"]
    output_root.mkdir(parents=True, exist_ok=True)
    index.to_parquet(output_root / "trajectory_index.parquet", index=False)
    index.to_parquet(output_root / "sample_manifest.parquet", index=False)

    marginals, comparison = _audit_tables(index, encountered, domains)
    marginals.to_csv(output_root / "sample_marginals.csv", index=False)
    comparison.to_csv(output_root / "source_vs_sample.csv", index=False)
    metadata = run_metadata(config_path)
    metadata.update(
        {
            "development_mode": dev_mode,
            "sample_seed": base_seed,
            "target_per_domain": target_per_domain,
            "sample_total": int(len(index)),
            "event_storage": str(events_dir),
        }
    )
    write_json(output_root / "run_metadata.json", metadata)
    return metadata


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--dev-mode", action="store_true")
    parser.add_argument("--target-per-domain", type=int)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    output_root = args.output_root or Path("data/processed") / (
        "dev" if args.dev_mode else "final"
    )
    metadata = run_sampling(
        args.config,
        output_root,
        dev_mode=args.dev_mode,
        target_per_domain=args.target_per_domain,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
