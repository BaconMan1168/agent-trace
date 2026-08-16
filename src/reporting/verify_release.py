"""Verify committed research-release artifacts against their SHA-256 manifests."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from src.runtime import ROOT, sha256_file


DEFAULT_MANIFESTS = (
    Path("artifacts/protocol_completion/07_aggregate/completion.json"),
    Path("artifacts/release_supplement/completion.json"),
)


def verify_manifest(manifest_path: Path) -> list[dict[str, object]]:
    """Return one integrity result for every output declared by a manifest."""
    metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
    outputs = metadata.get("outputs")
    if not isinstance(outputs, dict) or not outputs:
        raise ValueError(f"manifest has no outputs: {manifest_path}")
    rows = []
    for relative_path, expected in sorted(outputs.items()):
        artifact_path = manifest_path.parent / relative_path
        exists = artifact_path.is_file()
        actual_bytes = artifact_path.stat().st_size if exists else None
        actual_sha256 = sha256_file(artifact_path) if exists else None
        rows.append(
            {
                "manifest": str(manifest_path),
                "artifact": str(artifact_path),
                "exists": exists,
                "bytes_match": exists and actual_bytes == expected.get("bytes"),
                "sha256_match": exists and actual_sha256 == expected.get("sha256"),
                "verified": bool(
                    exists
                    and actual_bytes == expected.get("bytes")
                    and actual_sha256 == expected.get("sha256")
                ),
            }
        )
    return rows


def verify_release(
    root: Path = ROOT,
    manifests: Sequence[Path] = DEFAULT_MANIFESTS,
) -> dict[str, object]:
    """Verify every committed output in the historical and supplemental releases."""
    rows = []
    for manifest in manifests:
        manifest_path = manifest if manifest.is_absolute() else root / manifest
        if not manifest_path.is_file():
            rows.append(
                {
                    "manifest": str(manifest_path),
                    "artifact": None,
                    "exists": False,
                    "bytes_match": False,
                    "sha256_match": False,
                    "verified": False,
                }
            )
            continue
        rows.extend(verify_manifest(manifest_path))
    return {
        "verified": bool(rows) and all(bool(row["verified"]) for row in rows),
        "artifacts_checked": len(rows),
        "results": rows,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--manifest",
        action="append",
        type=Path,
        help="Manifest to verify; repeat for multiple manifests",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    result = verify_release(
        args.root,
        manifests=args.manifest if args.manifest else DEFAULT_MANIFESTS,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
