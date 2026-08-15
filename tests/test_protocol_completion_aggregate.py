from pathlib import Path

import pandas as pd

from src.protocol_completion.checkpoint import checkpoint_stage
from src.protocol_completion.run_aggregate import protocol_audit


def test_protocol_audit_retains_manual_final_gates(tmp_path: Path) -> None:
    input_root = tmp_path / "frozen"
    output_root = tmp_path / "artifacts" / "protocol_completion"
    gee = pd.DataFrame({"status": ["complete"]})

    audit = protocol_audit(input_root, output_root, gee=gee)
    by_id = {row["id"]: row for row in audit["requirements"]}

    assert by_id["EXT-13"]["status"] == "complete"
    assert by_id["FINAL-04"]["status"] == "pending"
    assert by_id["OPS-04"]["status"] == "pending"
    assert audit["analysis_stages_complete"]
    assert not audit["protocol_complete"]


def test_checkpoint_archive_is_immutable(tmp_path: Path) -> None:
    output_root = tmp_path / "protocol_completion"
    stage = output_root / "01_evaluation"
    stage.mkdir(parents=True)
    (stage / "result.csv").write_text("value\n1\n", encoding="utf-8")
    (stage / "completion.json").write_text("{}\n", encoding="utf-8")

    result = checkpoint_stage(output_root, "evaluation")

    assert Path(result["archive"]).exists()
    assert result["archive_bytes"] > 0
    try:
        checkpoint_stage(output_root, "evaluation")
    except FileExistsError:
        pass
    else:
        raise AssertionError("checkpoint archive should refuse overwrite")
