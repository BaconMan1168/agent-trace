# 16 — Protocol-Completion Kaggle Runbook

Run on a Kaggle **CPU** session with the verified private input attached. Use exactly
one new code cell per numbered step. After each stage, wait for the cell to finish,
inspect its `completion.json`, download the generated ZIP through Kaggle's Files
panel, and confirm the download before adding the next cell.

Never pass an overwrite flag. There is no overwrite option: completed stage and
checkpoint markers are immutable.

## Step 0 — repository and frozen-input preflight

```python
from pathlib import Path
import os, subprocess, sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
REPO = Path("/kaggle/working/agent-trace")
FROZEN = Path("/kaggle/input/datasets/beefman69/agent-trace-final-artifacts-2779fa2")

assert REPO.joinpath("config/protocol_completion.yaml").exists(), "Update/clone the repository first"
assert FROZEN.joinpath("artifacts/models/test_evaluation_complete.json").exists(), "Frozen input path is wrong"
os.chdir(REPO)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)
subprocess.run([sys.executable, "-m", "pytest", "-q"], check=True)
print(subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
print("CPU-only preflight complete; frozen core marker found")
```

Expected: all tests pass, the new protocol-completion commit is printed, and the
frozen core marker is found. No protocol output is created.

## Step 1 — evaluation only

```python
import subprocess, sys

subprocess.run([
    sys.executable, "-m", "src.protocol_completion.run_evaluation",
    "--input-root", str(FROZEN),
], check=True)
subprocess.run([
    sys.executable, "-m", "src.protocol_completion.checkpoint",
    "--stage", "evaluation",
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
], check=True)
subprocess.run([
    sys.executable, "-m", "src.protocol_completion.checkpoint",
    "--stage", "transfer",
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
], check=True)
subprocess.run([
    sys.executable, "-m", "src.protocol_completion.checkpoint",
    "--stage", "ablation",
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
], check=True)
subprocess.run([
    sys.executable, "-m", "src.protocol_completion.checkpoint",
    "--stage", "controls",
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
], check=True)
subprocess.run([
    sys.executable, "-m", "src.protocol_completion.checkpoint",
    "--stage", "importance",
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
], check=True)
subprocess.run([
    sys.executable, "-m", "src.protocol_completion.checkpoint",
    "--stage", "confirmation",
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
], check=True)
subprocess.run([
    sys.executable, "-m", "src.protocol_completion.checkpoint",
    "--stage", "aggregate",
], check=True)
```

Expected: compact release tables, seven new SVG figures,
`protocol_audit.json`, `project_status.json`, and
`checkpoints/07_aggregate.zip`. Download this ZIP before ending the session.

Only after Step 7 outputs have been downloaded should the presentation notebook
and final portfolio report be edited.
