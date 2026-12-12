# Historical Kaggle guide — archival reference

Training is permanently closed. Do not execute training, recovery, GPU or inference cells. Past authorization language below records historical instructions and does not confer current permission. Weighted BCE and all remaining training were cancelled. This saved guide is not an authenticated export of the executed notebook. A private Kaggle account identifier has been replaced with `<kaggle-account>` where present.

Original guide SHA-256: `f860f44c7efe2408b6bb0b1fead87bc9b389b41eabaeb5c7a73b02c145d51fc7`

---

# Phase 2.2 core adapter — explicit human gate, no training authorized

Upload **only** `reports/revision/phase2_2/core_adapter.py` to a private Kaggle dataset named `ecg-core-adapter` and attach it to the current notebook. Keep the existing authenticated `WORK`, controller, extracted Train/Val dataset and caches. No pilot replay, parity run, dataset download or environment rebuild is required. Do not run an old multi-job runner. All cells below compile locally; Kaggle execution remains to be verified.

Adapter SHA-256: `e1262e3655b20f1fde8e95c465466e855ccded6442dee01bd39acdc9892fad26` (24,940 bytes). Pilot controller is unchanged: `591b938dbadd20e782e163d3a07a41559ff719704dd42be97386bc8079914d24`.

## 1. Authenticate and activate (CPU only)

Use the actual uploaded module path if Kaggle displays a different mount. This cell requires the intact WORK from the independently recovered pilot session. It does not mutate pilot evidence.

```python
from pathlib import Path
import hashlib, importlib.util, sys, json
HUMAN_ACCEPTED_PHASE2_1=False
HUMAN_AUTHORIZED_CORE=False
ADAPTER=Path('/kaggle/input/datasets/<kaggle-account>/ecg-core-adapter/core_adapter.py')
EXPECTED_ADAPTER='e1262e3655b20f1fde8e95c465466e855ccded6442dee01bd39acdc9892fad26'
assert hashlib.sha256(ADAPTER.read_bytes()).hexdigest()==EXPECTED_ADAPTER
assert 'WORK' in globals() and 'ac' in globals(), 'Select the existing authenticated WORK/controller; do not rebuild them'
WORK=Path(WORK); PILOT=Path(ac.__file__)
spec=importlib.util.spec_from_file_location('core_adapter',ADAPTER)
ca=importlib.util.module_from_spec(spec);spec.loader.exec_module(ca)
assert ca.sha(PILOT)==ca.PILOT_SHA
ca.cuda_free();ca.bound(WORK,ac)
CORE=WORK.parent/'phase2_2_core'
print('Authenticated adapter; no CUDA initialization; core workspace:',CORE)
```

## 2. Prepare all twenty jobs and paired controls (CPU subprocess only)

Runs once. Re-execution refuses to overwrite existing controls. Full GPU assignments are fixed before selecting a pair: GAP/Attention seeds 42,123,2024,3407,7777 are pairs 0–4; XResNet/InceptionTime are pairs 5–9. Each batch alternates GPU assignment across seeds; with five seeds the per-model split is necessarily 3:2. Shared controls are preserved once; pair bundles contain no datasets, caches or pilots.

```python
from IPython.display import display, FileLink
prepared=ca.prepare(WORK,CORE,PILOT)
print(json.dumps(prepared,indent=2))
display(FileLink(prepared['path']))
display(FileLink(prepared['path']+'.sha256'))
```

Download this BIN and sidecar immediately. On Windows, independently verify the BIN against the displayed expected digest with `Get-FileHash -Algorithm SHA256 -LiteralPath 'C:\path\prepared_....bin'`. Store that digest in the experiment ledger separately from the bundle. Upload the verified BIN as a private evidence input and attach it. A generated sidecar alone is not independent authentication. If adding the input resets the session, restore the prepared bundle below; never regenerate controls for existing runs.

## 3. Authenticate prepared controls and run no-training Linux diagnostic

Supply the external input path and the digest independently verified on Windows. The restore rejects collisions and validates every control and the full schedule. No CUDA matmul or Torch import is performed in the notebook. The diagnostic creates only short-lived sleeper processes, including an escaped TERM-resistant child.

```python
PREPARED_EXTERNAL=Path(input('Attached prepared BIN absolute path: ').strip())
PREPARED_TRUSTED_SHA=input('Independently verified prepared SHA256: ').strip().lower()
assert str(PREPARED_EXTERNAL).startswith('/kaggle/input/')
ca.restore_prepared(WORK,CORE,PILOT,PREPARED_EXTERNAL,PREPARED_TRUSTED_SHA)
ca.diagnostics(WORK,CORE,PILOT)
observed=ac.sample(); ac.safe_sample(observed)
print('No-training diagnostic passed; current telemetry:',observed)
print('Readiness still requires five consecutive <=65 C samples on BOTH GPUs at launch')
ca.cuda_free()
```

If process visibility is inaccessible, diagnostics or tracking fail closed. Do not bypass that failure. A notebook CUDA context requires kernel-only restart and re-import, not a dataset rebuild. The 65 C core threshold remains unchanged even if the pilot used an approved warmer policy.

## 4. Explicit human checkpoint — leave false until separately authorized

```python
HUMAN_ACCEPTED_PHASE2_1=False
HUMAN_AUTHORIZED_CORE=False
print('Phase 2.1 human acceptance:',HUMAN_ACCEPTED_PHASE2_1)
print('Twenty core runs authorized:',HUMAN_AUTHORIZED_CORE)
print('No training permitted while either flag is false')
```

Only after explicit human acceptance and authorization, change both flags to True. Manifest text saying APPROVED_CORE is not authorization. Do not execute Cell 5 during this implementation review.

## 5. Execute exactly one selected concurrent pair (blocked by default)

Readiness: <=65 C on both GPUs, five valid samples at 30-second intervals, timeout 180 seconds; >10 GiB free disk; global stop at >=82 C. Cooldown is separate from execution wall time. Independent training workers retain the approved scientific settings; `--keep_last_checkpoint` retains provenance without changing training. No automatic retry or resume flag exists. Validation runs in a CUDA-hidden CPU subprocess after verified cleanup.

```python
PAIR_INDEX=0  # Set explicitly to the next index, 0..9; never put this cell in a loop.
assert HUMAN_ACCEPTED_PHASE2_1 is True and HUMAN_AUTHORIZED_CORE is True
assert PAIR_INDEX==len(ca.verify_registry(CORE))
try:
    evidence=ca.run_pair(WORK,CORE,PILOT,PAIR_INDEX,
                         accepted=HUMAN_ACCEPTED_PHASE2_1,authorized=HUMAN_AUTHORIZED_CORE)
finally:
    export_record=CORE/f'pair{PAIR_INDEX:02d}_export.json'
    if export_record.exists():
        evidence=ca.read(export_record)
        print(json.dumps(evidence,indent=2))
        display(FileLink(evidence['path']))
        display(FileLink(evidence['path']+'.sha256'))
```

The terminal manifest, telemetry, full logs, commands, checkpoints, predictions, histories and checksum inventory are packaged atomically after success or handled failure. If export itself was interrupted, use this **export-only** cell. It never clears the attempt or retries training:

```python
assert (CORE/'pairs'/f'{PAIR_INDEX:02d}').exists()
evidence=ca.export_failure(CORE,PAIR_INDEX,PILOT)
print(json.dumps(evidence,indent=2))
display(FileLink(evidence['path']))
display(FileLink(evidence['path']+'.sha256'))
```

Download each BIN and sidecar before session termination. Independently hash the downloaded BIN on Windows, record its digest and pair number outside Kaggle, then upload it as a private input. Do not use Save & Run All / a commit that re-executes the notebook as a persistence mechanism. Downloading via the links or Output browser does not rerun training. `/kaggle/working` alone is not durable.

## 6. Authenticate external pair evidence before continuation

```python
PAIR_EXTERNAL=Path(input('Attached completed/failed pair BIN absolute path: ').strip())
PAIR_TRUSTED_SHA=input('Independently verified pair SHA256: ').strip().lower()
assert str(PAIR_EXTERNAL).startswith('/kaggle/input/')
result=ca.restore_pair(WORK,CORE,PILOT,PAIR_EXTERNAL,PAIR_TRUSTED_SHA)
print(result)
print('Authenticated completed pairs:',len(ca.verify_registry(CORE)))
HUMAN_ACCEPTED_PHASE2_1=False
HUMAN_AUTHORIZED_CORE=False
```

Successful restoration verifies all bytes, exact run inventory, twenty-epoch scientific artifacts and the predecessor chain before appending the cumulative registry. A failed bundle is restored for audit only and does not advance the registry. Existing attempts block duplicates and unaudited retries. For the next pair, repeat the explicit human checkpoint and select its index in Cell 5. Do not repeat a completed pair.

Fresh-session recovery uses Cell 1 with the already authenticated WORK (if WORK was lost, restore existing approved input state separately), Cell 3 with the same prepared bundle, then Cell 6 for each externally authenticated successful pair **in order**. No retraining occurs. The full module/plan binding must match. Each bundle carries its cumulative predecessor registry; keep the prepared bundle plus every per-pair bundle and their independently recorded hashes externally. No large immutable input is repeatedly included.

After pair 9, independent recovery of all ten pairs in a separate core workspace remains mandatory for final scientific acceptance. Set `CORE=WORK.parent/'phase2_2_independent_recovery'`, restore the same prepared bundle and all ten pair bundles in order, then run:

```python
assert len(ca.verify_registry(CORE))==10
ca.cuda_free()
print('All twenty core runs independently recovered; evaluation/manuscript acceptance still separate')
HUMAN_ACCEPTED_PHASE2_1=False
HUMAN_AUTHORIZED_CORE=False
```

These cells do not authorize Fold-10 evaluation, optional experiments, manuscript edits or scientific claims. No controlled speedup or core completion-time projection is inferred from segmented pilot evidence.
