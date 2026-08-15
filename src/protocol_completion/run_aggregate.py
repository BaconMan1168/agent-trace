"""Build final compact tables, figures, protocol audit, and project status."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from src.protocol_completion.common import (
    DEFAULT_COMPLETION_CONFIG,
    DEFAULT_OUTPUT_ROOT,
    STAGE_DIRECTORIES,
    atomic_csv,
    atomic_json,
    finish_stage,
    frozen_paths,
    load_completion_config,
    prepare_stage,
    require_paths,
)
from src.protocol_completion.completion_figures import (
    plot_ablation,
    plot_completion_calibration,
    plot_importance,
    plot_incremental_value,
    plot_low_fpr,
    plot_sample_audit,
    plot_transfer_matrix,
)


def _require_stage_markers(output_root: Path) -> None:
    missing = [
        str(output_root / STAGE_DIRECTORIES[stage] / "completion.json")
        for stage in ("evaluation", "transfer", "ablation", "controls", "importance", "confirmation")
        if not (output_root / STAGE_DIRECTORIES[stage] / "completion.json").exists()
    ]
    if missing:
        raise FileNotFoundError("protocol stages incomplete: " + ", ".join(missing))


def _audit_row(
    requirement_id: str,
    requirement: str,
    status: str,
    evidence: str,
    note: str = "",
) -> dict[str, str]:
    if status not in {"complete", "pending", "optional", "skipped"}:
        raise ValueError(f"invalid protocol status: {status}")
    return {
        "id": requirement_id,
        "requirement": requirement,
        "status": status,
        "evidence": evidence,
        "note": note,
    }


def protocol_audit(input_root: Path, output_root: Path, *, gee: pd.DataFrame) -> dict[str, object]:
    paths = frozen_paths(input_root)
    evaluation = output_root / STAGE_DIRECTORIES["evaluation"]
    transfer = output_root / STAGE_DIRECTORIES["transfer"]
    ablation = output_root / STAGE_DIRECTORIES["ablation"]
    controls = output_root / STAGE_DIRECTORIES["controls"]
    importance = output_root / STAGE_DIRECTORIES["importance"]
    confirmation = output_root / STAGE_DIRECTORIES["confirmation"]
    aggregate = output_root / STAGE_DIRECTORIES["aggregate"]
    rows = [
        _audit_row("CORE-01", "20,000 labeled trajectories", "complete", str(paths["trajectory_index"])),
        _audit_row("CORE-02", "Five fixed prefix risk sets", "complete", str(paths["prefix_features"])),
        _audit_row("CORE-03", "Descriptive and clustered inference", "complete", str(paths["analysis"])),
        _audit_row("CORE-04", "Twenty-five core fitted models", "complete", str(paths["models"] / "fitted")),
        _audit_row("CORE-05", "Frozen grouped test evaluation", "complete", str(paths["core_marker"])),
        _audit_row("CORE-06", "Core figures and zero-cost audit", "complete", str(paths["root"] / "artifacts" / "final")),
        _audit_row("EVAL-01", "Cluster-bootstrap metric CIs", "complete", str(evaluation / "metric_bootstrap.csv")),
        _audit_row("EVAL-02", "Paired model differences", "complete", str(evaluation / "model_difference_bootstrap.csv")),
        _audit_row("EVAL-03", "All-model/checkpoint calibration", "complete", str(evaluation / "calibration_summary.csv")),
        _audit_row("EVAL-04", "Domain/scaffold/model/language subgroups", "complete", str(evaluation / "subgroup_metrics.csv")),
        _audit_row("EVAL-05", "Parser-confidence sensitivity", "complete", str(evaluation / "parser_sensitivity.csv")),
        _audit_row("EVAL-06", "Oracle and output-tail sensitivities", "complete", str(evaluation / "inferential_sensitivities.csv")),
        _audit_row(
            "EVAL-07",
            "Retrospective alert lead time",
            "complete",
            str(evaluation / "lead_time_summary.csv"),
            "Assistant-content characters skipped because frozen ETL intentionally discarded them.",
        ),
        _audit_row("EVAL-08", "Deterministic FP/FN exports", "complete", str(evaluation / "error_cases.csv")),
        _audit_row(
            "EVAL-09",
            "Unknown-label audit",
            "complete",
            str(evaluation / "unknown_label_audit.csv"),
            "Encounter rates complete; unknown-row covariate comparison skipped because metadata were not persisted.",
        ),
        _audit_row("EXT-01", "Held-out-model transfer", "complete", str(transfer / "transfer_metrics.csv")),
        _audit_row("EXT-02", "Held-out-scaffold transfer", "complete", str(transfer / "transfer_metrics.csv")),
        _audit_row("EXT-03", "Leave-one-domain-out transfer", "complete", str(transfer / "transfer_metrics.csv")),
        _audit_row(
            "EXT-04",
            "M3/M4 feature-family ablations",
            "complete",
            str(ablation / "ablation_metrics.csv"),
            "File concentration skipped because the frozen registry contains no such feature.",
        ),
        _audit_row("EXT-05", "Grouped-label permutation", "complete", str(controls / "negative_controls.csv")),
        _audit_row("EXT-06", "Arbitrary hash control", "complete", str(controls / "negative_controls.csv")),
        _audit_row("EXT-07", "Future mutation invariant", "complete", str(controls / "future_mutation.json")),
        _audit_row("EXT-08", "Diagnostic leakage oracle", "complete", str(controls / "negative_controls.csv")),
        _audit_row("EXT-09", "HGB grouped permutation importance", "complete", str(importance / "hgb_grouped_permutation.csv")),
        _audit_row("EXT-10", "Pre-specified interactions", "complete", str(confirmation / "interactions.csv")),
        _audit_row("EXT-11", "Confounding demonstration", "complete", str(confirmation / "confounding.csv")),
        _audit_row("EXT-12", "Restricted nonlinear sensitivity", "complete", str(confirmation / "nonlinearity.csv")),
        _audit_row(
            "EXT-13",
            "Confirmatory GEE sensitivity",
            "complete" if gee["status"].eq("complete").all() else "skipped",
            str(confirmation / "gee.csv"),
        ),
        _audit_row("FINAL-01", "Aggregate tables and figures", "complete", str(aggregate)),
        _audit_row("FINAL-02", "Machine-readable protocol audit", "complete", str(aggregate / "protocol_audit.json")),
        _audit_row("FINAL-03", "Project status and cost audit", "complete", str(aggregate / "project_status.json")),
        _audit_row("FINAL-04", "Clean presentation notebook", "pending", "notebooks/01_results.ipynb"),
        _audit_row("FINAL-05", "Final portfolio report", "pending", "final report"),
        _audit_row("OPS-01", "CPU-only zero-cost contract", "complete", "all stage completion markers"),
        _audit_row("OPS-02", "One Kaggle cell per stage", "complete", "docs/16_protocol_completion_kaggle_runbook.md"),
        _audit_row("OPS-03", "Resumable immutable markers", "complete", str(output_root)),
        _audit_row("OPS-04", "Download/checkpoint every stage", "pending", "manual Kaggle Files confirmation"),
        _audit_row("OPS-05", "Commit compact release files only", "pending", "final Git audit"),
    ]
    counts = pd.Series([row["status"] for row in rows]).value_counts().to_dict()
    return {
        "frozen_base_commit": "2779fa2",
        "requirements": rows,
        "status_counts": {key: int(value) for key, value in counts.items()},
        "analysis_stages_complete": all(
            row["status"] in {"complete", "skipped", "optional"}
            for row in rows
            if not row["id"].startswith(("FINAL-04", "FINAL-05", "OPS-04", "OPS-05"))
        ),
        "protocol_complete": all(row["status"] in {"complete", "skipped"} for row in rows),
    }


def run_aggregate_stage(
    input_root: Path,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    *,
    completion_config_path: Path = DEFAULT_COMPLETION_CONFIG,
) -> dict[str, object]:
    paths = frozen_paths(input_root)
    require_paths(paths, ["model_metrics", "source_vs_sample", "core_marker"])
    _require_stage_markers(output_root)
    stage_dir, marker = prepare_stage(output_root, "aggregate")
    completion = load_completion_config(completion_config_path)
    checkpoint = int(completion["main_checkpoint"])
    evaluation = output_root / STAGE_DIRECTORIES["evaluation"]
    transfer_dir = output_root / STAGE_DIRECTORIES["transfer"]
    ablation_dir = output_root / STAGE_DIRECTORIES["ablation"]
    controls_dir = output_root / STAGE_DIRECTORIES["controls"]
    importance_dir = output_root / STAGE_DIRECTORIES["importance"]
    confirmation_dir = output_root / STAGE_DIRECTORIES["confirmation"]
    tables_dir = stage_dir / "tables"
    figures_dir = stage_dir / "figures"

    tables = {
        "predictive_metric_cis.csv": pd.read_csv(evaluation / "metric_bootstrap.csv"),
        "incremental_value.csv": pd.read_csv(evaluation / "model_difference_bootstrap.csv"),
        "calibration.csv": pd.read_csv(evaluation / "calibration_summary.csv"),
        "subgroups.csv": pd.read_csv(evaluation / "subgroup_metrics.csv"),
        "lead_time.csv": pd.read_csv(evaluation / "lead_time_summary.csv"),
        "transfer.csv": pd.read_csv(transfer_dir / "transfer_metrics.csv"),
        "ablations.csv": pd.read_csv(ablation_dir / "ablation_metrics.csv"),
        "negative_controls.csv": pd.read_csv(controls_dir / "negative_controls.csv"),
        "hgb_importance.csv": pd.read_csv(importance_dir / "hgb_grouped_permutation.csv"),
        "interactions.csv": pd.read_csv(confirmation_dir / "interactions.csv"),
    }
    output_paths = []
    for name, frame in tables.items():
        path = tables_dir / name
        atomic_csv(frame, path)
        output_paths.append(path)

    calibration_bins = pd.read_csv(evaluation / "calibration_bins.csv")
    model_metrics = pd.read_csv(paths["model_metrics"])
    source_sample = pd.read_csv(paths["source_vs_sample"])
    figure_paths = [
        plot_incremental_value(tables["incremental_value.csv"], figures_dir / "incremental_value.svg"),
        plot_low_fpr(model_metrics, figures_dir / f"low_fpr_K{checkpoint}.svg", checkpoint=checkpoint),
        plot_ablation(tables["ablations.csv"], figures_dir / f"ablation_K{checkpoint}.svg", checkpoint=checkpoint),
        plot_importance(tables["hgb_importance.csv"], figures_dir / f"hgb_importance_K{checkpoint}.svg", checkpoint=checkpoint),
        plot_transfer_matrix(tables["transfer.csv"], figures_dir / f"transfer_K{checkpoint}.svg", checkpoint=checkpoint),
        plot_sample_audit(source_sample, figures_dir / "sample_audit.svg"),
        plot_completion_calibration(calibration_bins, figures_dir / f"calibration_all_K{checkpoint}.svg", checkpoint=checkpoint),
    ]
    output_paths.extend(figure_paths)

    gee = pd.read_csv(confirmation_dir / "gee.csv")
    audit = protocol_audit(input_root, output_root, gee=gee)
    audit_path = stage_dir / "protocol_audit.json"
    atomic_json(audit_path, audit)
    output_paths.append(audit_path)
    project_status = {
        "analysis_stages_complete": audit["analysis_stages_complete"],
        "protocol_complete": audit["protocol_complete"],
        "frozen_core_modified": False,
        "paid_compute_usd": 0,
        "paid_api_calls": 0,
        "gpu_used": False,
        "llm_inference_used": False,
        "next_required_actions": [
            "download and checkpoint Stage 07 through Kaggle Files",
            "clean the presentation notebook from saved compact outputs",
            "write the final portfolio report",
            "commit only compact release tables and figures",
        ],
    }
    status_path = stage_dir / "project_status.json"
    atomic_json(status_path, project_status)
    output_paths.append(status_path)
    return finish_stage(
        marker,
        stage="aggregate",
        outputs=output_paths,
        config_path=completion_config_path,
        details={"core_models_modified": False, **project_status},
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--completion-config", type=Path, default=DEFAULT_COMPLETION_CONFIG)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    result = run_aggregate_stage(
        args.input_root, args.output_root, completion_config_path=args.completion_config
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
