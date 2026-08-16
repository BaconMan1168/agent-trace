# 16 — Protocol-Completion Kaggle Runbook

Run on a Kaggle **CPU** session after creating the frozen core through the
[public core runbook](12_kaggle_execution_runbook.md). Use exactly one new code
cell per numbered step. After each stage, wait for the cell to finish, inspect its
`completion.json`, download the generated ZIP through Kaggle's Files panel, and
confirm the download before adding the next cell.

Never pass an overwrite flag. There is no overwrite option: completed stage and
checkpoint markers are immutable.

## Step 0 — repository and frozen-input preflight

```python
from pathlib import Path
import os, subprocess, sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
REPO = Path("/kaggle/working/agent-trace")
FROZEN = Path("/kaggle/working/agent-trace-core")
OUTPUT = Path("/kaggle/working/agenttrace-replication/protocol_completion")

assert REPO.joinpath("config/protocol_completion.yaml").exists(), "Update/clone the repository first"
assert FROZEN.joinpath("artifacts/models/test_evaluation_complete.json").exists(), "Frozen input path is wrong"
os.chdir(REPO)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)
subprocess.run([sys.executable, "-m", "pytest", "-q"], check=True)
release = subprocess.check_output(["git", "describe", "--tags", "--exact-match"], text=True).strip()
assert release == "v1.1.0", release
print(release)
print("CPU-only preflight complete; frozen core marker found")
```

Expected: all tests pass, the `v1.1.0` release tag is printed, and the
frozen core marker is found. No protocol output is created.

## Step 1 — evaluation only

```python
import subprocess, sys

subprocess.run([
    sys.executable, "-m", "src.protocol_completion.run_evaluation",
    "--input-root", str(FROZEN),
    "--output-root", str(OUTPUT),
], check=True)
subprocess.run([
    sys.executable, "-m", "src.protocol_completion.checkpoint",
    "--stage", "evaluation",
    "--output-root", str(OUTPUT),
], check=True)
```

Expected: 11 compact CSVs, `01_evaluation/completion.json`, and
`checkpoints/01_evaluation.zip`. Download the ZIP before Step 2.

## Step 2 — true held-out transfer

```python
import subprocess, sys

subprocess.run([
    sys.executable, "-m", "src.protocol_completion.run_transfer",
    "--input-root", str(FROZEN),
    "--output-root", str(OUTPUT),
], check=True)
subprocess.run([
    sys.executable, "-m", "src.protocol_completion.checkpoint",
    "--stage", "transfer",
    "--output-root", str(OUTPUT),
], check=True)
```

Expected: eight source→target experiments across both M3/M4 and all five
checkpoints, per-fit resumable markers, aggregate transfer metrics/predictions, and
`checkpoints/02_transfer.zip`. Download the ZIP before Step 3.

## Step 3 — M3/M4 feature-family ablations

```python
import subprocess, sys

subprocess.run([
    sys.executable, "-m", "src.protocol_completion.run_ablation",
    "--input-root", str(FROZEN),
    "--output-root", str(OUTPUT),
], check=True)
subprocess.run([
    sys.executable, "-m", "src.protocol_completion.checkpoint",
    "--stage", "ablation",
    "--output-root", str(OUTPUT),
], check=True)
```

Expected: full references and leave-family-out M3/M4 fits at every checkpoint.
`file_concentration` is explicitly skipped because the frozen feature registry has
no member in that family. Download `checkpoints/03_ablation.zip` before Step 4.

## Step 4 — required negative controls

```python
import subprocess, sys

subprocess.run([
    sys.executable, "-m", "src.protocol_completion.run_controls",
    "--input-root", str(FROZEN),
    "--output-root", str(OUTPUT),
], check=True)
subprocess.run([
    sys.executable, "-m", "src.protocol_completion.checkpoint",
    "--stage", "controls",
    "--output-root", str(OUTPUT),
], check=True)
```

Expected: grouped-label permutation, arbitrary-hash, diagnostic-oracle results,
future-mutation invariant JSON, and `checkpoints/04_controls.zip`. Stop and
investigate if either negative control has unexpectedly strong discrimination.

## Step 5 — frozen-HGB grouped permutation importance

```python
import subprocess, sys

subprocess.run([
    sys.executable, "-m", "src.protocol_completion.run_importance",
    "--input-root", str(FROZEN),
    "--output-root", str(OUTPUT),
], check=True)
subprocess.run([
    sys.executable, "-m", "src.protocol_completion.checkpoint",
    "--stage", "importance",
    "--output-root", str(OUTPUT),
], check=True)
```

Expected: family-level held-out score deterioration and repeat-level results for
all five frozen HGB models, plus `checkpoints/05_importance.zip`.

## Step 6 — confirmatory extensions

```python
import subprocess, sys

subprocess.run([
    sys.executable, "-m", "src.protocol_completion.run_confirmation",
    "--input-root", str(FROZEN),
    "--output-root", str(OUTPUT),
], check=True)
subprocess.run([
    sys.executable, "-m", "src.protocol_completion.checkpoint",
    "--stage", "confirmation",
    "--output-root", str(OUTPUT),
], check=True)
```

Expected: five interaction tests with Holm adjustment, confounding and nonlinear
sensitivities, GEE results or a recorded skip reason, and
`checkpoints/06_confirmation.zip`.

## Step 7 — final aggregation and protocol audit

```python
import subprocess, sys

subprocess.run([
    sys.executable, "-m", "src.protocol_completion.run_aggregate",
    "--input-root", str(FROZEN),
    "--output-root", str(OUTPUT),
], check=True)
subprocess.run([
    sys.executable, "-m", "src.protocol_completion.checkpoint",
    "--stage", "aggregate",
    "--output-root", str(OUTPUT),
], check=True)
```

Expected: compact release tables, seven new SVG figures,
`protocol_audit.json`, `project_status.json`, and
`checkpoints/07_aggregate.zip`. Download this ZIP before ending the session.

Only after Step 7 outputs have been downloaded should the presentation notebook
and final portfolio report be edited.

## Step 8 — release supplement and integrity check

```python
from pathlib import Path
import hashlib, json, subprocess, sys

SUPPLEMENT = Path("/kaggle/working/agenttrace-replication/release_supplement")
subprocess.run([
    sys.executable, "-m", "src.reporting.release_supplement",
    "--evaluation-dir", str(OUTPUT / "01_evaluation"),
    "--transfer-dir", str(OUTPUT / "02_transfer"),
    "--output-dir", str(SUPPLEMENT),
    "--checkpoint", "10",
    "--bootstrap-resamples", "1000",
], check=True)

manifest_path = SUPPLEMENT / "completion.json"
manifest = json.loads(manifest_path.read_text())
source_paths = {
    "01_evaluation/inferential_sensitivities.csv": OUTPUT / "01_evaluation/inferential_sensitivities.csv",
    "02_transfer/transfer_predictions.parquet": OUTPUT / "02_transfer/transfer_predictions.parquet",
}
for name, path in source_paths.items():
    expected = manifest["source_outputs"][name]
    assert path.stat().st_size == expected["bytes"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected["sha256"]

subprocess.run([
    sys.executable, "-m", "src.reporting.verify_release",
    "--manifest", str(manifest_path),
], check=True)
```

Expected: three supplemental tables, their completion manifest, verified frozen
source hashes, and verified output hashes. The K=10 hypothesis table is a
post-release exploratory seven-coefficient summary; transfer contrasts are
pointwise and unadjusted across supplemental comparisons. Download the supplement
directory before ending the session.

## Historical author replay

The original run attached a private frozen-intermediate Kaggle dataset instead of
regenerating the core in the same session. That path and the subsequent local
seven-ZIP verification are author-attested provenance, not an independently
verifiable public reproduction route: the private dataset and checkpoint archives
are not included in this release. The public procedure above deliberately creates
its own core and writes to a new output root.
