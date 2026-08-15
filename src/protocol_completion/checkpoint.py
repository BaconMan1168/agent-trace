"""Package one completed protocol stage for manual Kaggle Files download."""

from __future__ import annotations

import argparse
import json
import zipfile
from collections.abc import Sequence
from pathlib import Path

from src.protocol_completion.common import DEFAULT_OUTPUT_ROOT, STAGE_DIRECTORIES, atomic_json
from src.runtime import sha256_file


def checkpoint_stage(output_root: Path, stage: str) -> dict[str, object]:
    if stage not in STAGE_DIRECTORIES:
        raise ValueError(f"unknown protocol-completion stage: {stage}")
    stage_dir = output_root / STAGE_DIRECTORIES[stage]
    marker = stage_dir / "completion.json"
    if not marker.exists():
        raise FileNotFoundError(f"stage is not complete: {marker}")
    checkpoint_dir = output_root / "checkpoints"
    archive = checkpoint_dir / f"{STAGE_DIRECTORIES[stage]}.zip"
    archive_marker = checkpoint_dir / f"{STAGE_DIRECTORIES[stage]}.json"
    if archive.exists() or archive_marker.exists():
        raise FileExistsError(f"stage checkpoint is immutable: {archive}")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, mode="x", compression=zipfile.ZIP_DEFLATED) as handle:
        for path in sorted(stage_dir.rglob("*")):
            if path.is_file():
                handle.write(path, path.relative_to(output_root))
    metadata = {
        "stage": stage,
        "stage_marker_sha256": sha256_file(marker),
        "archive": str(archive),
        "archive_bytes": archive.stat().st_size,
        "archive_sha256": sha256_file(archive),
        "download_required": True,
    }
    atomic_json(archive_marker, metadata)
    return metadata


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=sorted(STAGE_DIRECTORIES), required=True)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    result = checkpoint_stage(args.output_root, args.stage)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
