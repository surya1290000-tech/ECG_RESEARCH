# Historical Kaggle guide — archival reference

Training is permanently closed. Do not execute training, recovery, GPU or inference cells. Past authorization language below records historical instructions and does not confer current permission. Weighted BCE and all remaining training were cancelled. This saved guide is not an authenticated export of the executed notebook. A private Kaggle account identifier has been replaced with `<kaggle-account>` where present.

Original guide SHA-256: `68d6daa940930a534540bcd3872cfbbe35f7a9bb82b9b9ee0e83957365e54df9`

---

# Phase 2.3.3 executable ablation cells

Supersedes the preparation-only 2.3.2 cells. Eight conditions, five canonical seeds, 20 epochs, 40 runs/800 epochs. No core replay or tuning jobs. Training remains **not authorized**. CPU preparation is authorized. Use the intact authenticated WORK; do not run old Stage A/B/core training cells. Notebook stays CUDA-free. No dependency upgrade is requested; reuse the working frozen environment.

Upload the BIN named by Cell 1 (and its sidecar) from `reports/revision/phase2_3/dist/` to a private Kaggle dataset named `ecg-phase2-3-runtime`. Attach it alongside existing private inputs. BIN preserves archive bytes. The small package contains actual runtime code, unchanged controller/adapter, and completed Fold-9 tables; no ECGs or checkpoints. Existing deployment, caches and accepted core preparation are reused. If WORK was lost, first use the accepted recovery guide to restore it; this guide does not rebuild an intact environment.

## Cell 1 — authenticate, activate, inspect without CUDA

```python
from pathlib import Path
import hashlib,json,os,sys,zipfile,stat,subprocess,importlib.util,shutil
from IPython.display import display,FileLink
HUMAN_AUTHORIZED_ABLATIONS=False
HUMAN_PROTOCOL_APPROVED=False
HUMAN_AUTHORIZED_ECG_INFERENCE=False
HUMAN_AUTHORIZED_FOLD10=False
HUMAN_AUTHORIZED_TUNING=False
RELEASE_SHA256='cc23fbb15f5883c4d9d63284bd3fc607bae8300a49e1e93489b9dcd41c856467'
RELEASE_NAME='phase2_3_3_runtime_cc23fbb15f5883c4.bin'
INPUT=Path('/kaggle/input')
roots=[p for p in INPUT.iterdir() if p.is_dir() and p.name!='datasets']
if (INPUT/'datasets').exists():
    roots += [d for owner in (INPUT/'datasets').iterdir() if owner.is_dir() for d in owner.iterdir() if d.is_dir()]
def locate(name):
    hits=[]
    for r in roots:
        hits += [p for p in [r/name,*r.glob('*/'+name)] if p.is_file()]
    hits=list(set(p.resolve() for p in hits))
    assert len(hits)==1, (name,'expected one mounted file',hits)
    return hits[0]
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
archive=locate(RELEASE_NAME);assert sha(archive)==RELEASE_SHA256
PKG=Path('/kaggle/working')/('p233_runtime_'+RELEASE_SHA256[:12]);PKG.mkdir(exist_ok=True)
with zipfile.ZipFile(archive) as z:
    names=z.namelist();assert len(names)==len(set(names))
    manifest=json.loads(z.read('FILES.sha256.json'))
    assert set(names)==set(manifest)|{'FILES.sha256.json'}
    for n in names:
        p=Path(n);info=z.getinfo(n)
        assert not p.is_absolute() and '..' not in p.parts and '\\' not in n and ':' not in n
        assert stat.S_IFMT(info.external_attr>>16) in (0,stat.S_IFREG)
        b=z.read(n)
        if n in manifest:assert hashlib.sha256(b).hexdigest()==manifest[n]
        dst=PKG/n;dst.parent.mkdir(parents=True,exist_ok=True)
        if dst.exists():assert dst.read_bytes()==b,'package collision; restart kernel after investigating'
        else:dst.write_bytes(b)
sys.path.insert(0,str(PKG))
import variant_runtime as vr
assert Path(vr.__file__).resolve()==(PKG/'variant_runtime.py').resolve(),'stale imported runtime; kernel-only restart'
PILOT=PKG/'archive_continuation.py';ADAPTER=PKG/'core_adapter.py'
ca=vr.api(ADAPTER);ac=ca.controller(PILOT);ca.cuda_free()
WORK=Path(globals()['WORK']) if 'WORK' in globals() else Path(input('Absolute existing authenticated WORK directory: ').strip())
ca.bound(WORK,ac)
AB=WORK/'ablations_2_3_3'
missing=[n for n in ('numpy','scipy','pandas','wfdb','psutil','sklearn','torch') if importlib.util.find_spec(n) is None]
assert not missing, ('Restore missing pinned dependencies from the accepted environment before continuing',missing)
names=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).strip().splitlines()
assert len(names)==2 and all('T4' in n for n in names), names
s=ac.sample();ac.safe_sample(s);print('Idle observations, not launch readiness:',s)
print('WORK',WORK,'runtime',sha(PKG/'variant_runtime.py'),'free GiB',shutil.disk_usage(WORK).free/2**30)
os.chdir('/kaggle/working')
def links(bundle):
    p=Path(bundle['path']);print(bundle)
    display(FileLink(p.relative_to(Path.cwd()).as_posix()))
    display(FileLink(p.with_suffix('.bin.sha256').relative_to(Path.cwd()).as_posix()))
```

## Cell 2 — actual CPU controls and alternate-cache preparation

This calls the frozen trainer loader and real model constructors in a CUDA-hidden CPU child. It performs no model forward pass or training. It reuses historical Z-score caches, generates four alternate Train/Val caches, records Train-only channel statistics and BCE weights, proves cache hits with waveform reads forbidden, and materializes every paired initial state. The >18 GiB preflight includes preparation/export headroom above the 10 GiB reserve. If it fails, do not delete evidence to force progress: use a storage-capable restored workspace. Full raw-to-cache parity is not repeated.

```python
assert not HUMAN_AUTHORIZED_ABLATIONS and not HUMAN_AUTHORIZED_ECG_INFERENCE
TRAIN_CACHE=WORK/'cache/split_cache_n17084_2d861dc4feae.npz'
TRAIN_CACHE_SHA='ce606e9b64a44914584f5576ffbe7742bdb109371277612b62bcb656dbc515d6'
assert sha(TRAIN_CACHE)==TRAIN_CACHE_SHA
import numpy as np
from ablation_adapter import verify_train_only_weights
with np.load(TRAIN_CACHE,allow_pickle=False) as z:train_y=z['Y'].copy()
weights=verify_train_only_weights(PKG/'TRAIN_ONLY_CLASS_WEIGHTS.json',train_y)
assert weights['n_train']==17084 and weights['waveform_reads']==0
ACCEPTED=Path(globals()['CORE'])/'prepared' if 'CORE' in globals() else WORK/'core/prepared'
if not ACCEPTED.is_dir():
    prepared=locate('prepared_a9e06b00ad1942ed842c2bb3bd607217.bin')
    ACCEPTED=WORK/'accepted_core_controls'
    assert not ACCEPTED.exists(),'inspect incomplete prior restoration; do not overwrite'
    ca.unpack(prepared,'a81a09900539b266c6c250c2382a66ab9d682a08d34d91f88abe1b4329ef7b62',ACCEPTED,ac)
assert sha(ACCEPTED/'plan.json')=='f2b3646291f965b13a1694dc28a599dff687ac92e188586635dc4305ae2d9d3e'
if AB.exists():
    vr.check_plan(AB,ac,WORK) # completed preparation only; never an automatic retry
    prep=ca.pack(AB/'prepared',AB/'exports','ablation_prepared',ac)
else:prep=vr.prepare(WORK,AB,PILOT,ADAPTER,ACCEPTED)
caches=vr.export_caches(WORK,AB,PILOT,ADAPTER)
ac.atomic(AB/'setup_exports.json',dict(prepared=prep,caches=caches))
links(prep);links(caches)
print('Preparation completed. External authentication of BOTH bundles is mandatory before training.')
ca.cuda_free()
```

Download both BINs and sidecars now. On Windows run `Get-FileHash -Algorithm SHA256 -LiteralPath <downloaded-file>` for each and compare to the printed digest and sidecar. Preserve downloaded originals. Upload verified BINs to a private evidence dataset and attach it. Enter the independently recorded hash below, never auto-read a sidecar as independent authentication. Use notebook **Quick Save** to preserve code; do not choose **Save & Run All** (it could rerun execution cells). Files in `/kaggle/working` alone are not durable.

## Cell 3 — independent setup recovery, or fresh-session setup restore

```python
def external(label):
    p=Path(input(label+' absolute uploaded BIN path under /kaggle/input: ').strip()).resolve()
    h=input(label+' independently recorded SHA256: ').strip().lower()
    assert p.is_file() and p.is_relative_to(INPUT.resolve())
    assert len(h)==64 and set(h)<=set('0123456789abcdef') and sha(p)==h
    return p,h
prep_path,prep_hash=external('Prepared controls')
vr.stage_prepared(WORK,AB,PILOT,ADAPTER,prep_path,prep_hash)
cache_path,cache_hash=external('Alternate caches')
vr.restore_caches(WORK,AB,PILOT,ADAPTER,cache_path,cache_hash)
vr.check_plan(AB,ac,WORK)
print('Prepared controls and all six active caches authenticated; live-session identical files were preserved.')
```

## Cell 4 — module-bound Linux diagnostic (no CUDA context)

```python
ca.cuda_free()
vr.diagnostics(WORK,AB,PILOT,ADAPTER)
ca.cuda_free()
print('Linux worker cleanup diagnostic passed for runtime',sha(PKG/'variant_runtime.py'))
print('Real readiness is checked again immediately before each pair: 65 C, five samples 30 s apart, 180 s timeout.')
```

## Cell 5 — exact next concurrent pair; human review required

Do not enable these flags without explicit human protocol and ablation-training approval. This cell has a real worker command path; it is not a placeholder. Counterbalancing is frozen across all 40 jobs before pair selection. Global stop remains 82 C on either GPU, disk >10 GiB, fail-closed telemetry, tracked TERM/KILL cleanup and immutable failures. The >12.5 GiB launch preflight reserves room for pair artifacts/export. A failed existing pair cannot be retried automatically.

```python
HUMAN_AUTHORIZED_ABLATIONS=False
HUMAN_PROTOCOL_APPROVED=False
assert HUMAN_AUTHORIZED_ABLATIONS is True and HUMAN_PROTOCOL_APPROVED is True, 'Await explicit human approval'
index=len(ca.verify_registry(AB));assert index<20
plan=vr.check_plan(AB,ac,WORK)
print('Dispatch exactly this pair:',plan['jobs'][2*index:2*index+2])
try:
    bundle=vr.run_pair(WORK,AB,PILOT,ADAPTER,index,authorized=HUMAN_AUTHORIZED_ABLATIONS)
finally:
    export=AB/f'pair{index:02d}_export.json'
    if export.exists():links(vr.read(export))
    elif (AB/'pairs'/f'{index:02d}').exists():links(ca.export_failure(AB,index,PILOT))
ca.cuda_free()
```

## Cell 6 — authenticate completed pair before any continuation

Download and independently hash the emitted BIN as above, upload privately, then execute this cell. Failed evidence can be restored for audit but cannot advance the experiment registry. For storage-safe fresh sessions, additionally upload an exact-byte ZIP copy of each verified BIN; Kaggle exposes its extracted payload. Enter its exact extracted root. Prior pairs are then authenticated and read-only mounted, not copied repeatedly. Keep the BIN for independent archive authentication. All prior pairs must be restored in registry order; no training is replayed.

```python
pair_path,pair_hash=external('Completed or failed pair evidence')
mounted=input('Fresh recovery only: absolute extracted payload root under /kaggle/input, or empty for normal restore: ').strip()
if mounted:
    result=vr.mount_pair(WORK,AB,PILOT,ADAPTER,pair_path,pair_hash,Path(mounted))
else:result=vr.restore_pair(WORK,AB,PILOT,ADAPTER,pair_path,pair_hash)
print(result)
print('Externally accepted pair count:',len(ca.verify_registry(AB)))
ca.cuda_free()
```

## Cell 7 — export-only failure recovery

Use only if the original finally-block export was interrupted. It does not clear the failed attempt or authorize any retry.

```python
failed_index=int(input('Existing failed pair index to export (0..19): '))
assert 0<=failed_index<20
assert vr.read(AB/'pairs'/f'{failed_index:02d}'/'result.json')['status']=='failed'
links(ca.export_failure(AB,failed_index,PILOT))
```

## Cell 8 — completed Fold-9 tables and final ablation array-only evaluation

The package already includes the corrected 2,000-replicate core Fold-9 analysis; no repeat computation is needed. These are validation descriptions, not test results. The second block is executable only after all 40 ablations are authenticated and requires the accepted core prediction artifacts. No model or ECG inference is performed. Independent recovery of the final pair remains mandatory.

```python
print(vr.read(PKG/'completed_fold9_analysis/ANALYSIS_VALIDATION.json'))
for p in sorted((PKG/'completed_fold9_analysis').glob('*.csv')):
    display(FileLink(p.relative_to(Path.cwd()).as_posix()))
```

```python
assert len(ca.verify_registry(AB))==20,'All 40 runs and final pair require external recovery'
from evaluate_completed_ablations import evaluate
CORE_EVIDENCE=Path(globals()['CORE']) if 'CORE' in globals() else Path(input('Existing authenticated core evidence directory (prepared and pairs): ').strip())
out=AB/'final_fold9_analysis';assert not out.exists(),'Preserve existing analysis; do not overwrite'
links(evaluate(WORK,AB,PILOT,ADAPTER,CORE_EVIDENCE,out,replicates=2000))
ca.cuda_free()
```

Local Windows tests simulate worker/safety failures and synthetic cache inputs. Kaggle Linux signal semantics, private input mounting, actual alternate-cache hashes and capacity, live GPU readiness and loaded thermal stability remain runtime checks. No training, external-data acquisition, test access or convergence claim follows from these cells. Tuning remains a separate human decision; this fixed-budget ablation path adds no tuning or core-extension runs.
