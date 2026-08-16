import hashlib
import json

from src.reporting.verify_release import main, verify_manifest, verify_release


def test_verify_manifest_detects_valid_and_modified_outputs(tmp_path):
    artifact = tmp_path / "table.csv"
    artifact.write_text("value\n1\n", encoding="utf-8")
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    manifest = tmp_path / "completion.json"
    manifest.write_text(
        json.dumps(
            {
                "outputs": {
                    "table.csv": {"bytes": artifact.stat().st_size, "sha256": digest}
                }
            }
        ),
        encoding="utf-8",
    )

    assert verify_manifest(manifest)[0]["verified"]
    artifact.write_text("value\n2\n", encoding="utf-8")
    assert not verify_manifest(manifest)[0]["verified"]


def test_verify_release_reports_missing_manifest(tmp_path):
    result = verify_release(tmp_path, manifests=[tmp_path / "missing.json"])

    assert not result["verified"]
    assert result["artifacts_checked"] == 1


def test_main_accepts_an_explicit_manifest(tmp_path):
    artifact = tmp_path / "table.csv"
    artifact.write_text("value\n1\n", encoding="utf-8")
    manifest = tmp_path / "completion.json"
    manifest.write_text(
        json.dumps(
            {
                "outputs": {
                    "table.csv": {
                        "bytes": artifact.stat().st_size,
                        "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    assert main(["--manifest", str(manifest)]) == 0
