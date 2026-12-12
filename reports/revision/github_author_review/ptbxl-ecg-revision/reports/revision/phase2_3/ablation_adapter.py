"""Phase 2.3 variant inventory and artifact validation. Runtime: variant_runtime."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

SEEDS = (42, 123, 2024, 3407, 7777)
EXPECTED_CLASS_ORDER = ("NORM", "STTC", "CD", "MI", "HYP")
CONDITIONS = {
    "P1_GMP": {"model": "ecg_resnet_gmp", "control": "ecg_resnet_gap", "factor": "pooling=gmp", "norm": "per_record_zscore", "loss": "bce"},
    "P2_GAP_GMP": {"model": "ecg_resnet_gap_gmp", "control": "ecg_resnet_gap", "factor": "pooling=concatenated_gap_gmp", "norm": "per_record_zscore", "loss": "bce"},
    "P3_SE_GAP": {"model": "ecg_resnet_se_gap", "control": "ecg_resnet_gap", "factor": "pooling=se_gap", "norm": "per_record_zscore", "loss": "bce"},
    "B1_XRESNET_ATTENTION": {"model": "xresnet1d_attention", "control": "xresnet1d", "factor": "temporal_attention", "norm": "per_record_zscore", "loss": "bce"},
    "B2_INCEPTION_ATTENTION": {"model": "inceptiontime1d_attention", "control": "inceptiontime1d", "factor": "temporal_attention", "norm": "per_record_zscore", "loss": "bce"},
    "N1_DATASET_CHANNEL_ZSCORE": {"model": "ecg_resnet_attention", "control": "ecg_resnet_attention", "factor": "normalization=dataset_channel_zscore", "norm": "dataset_channel_zscore", "loss": "bce"},
    "N2_FIXED_MV": {"model": "ecg_resnet_attention", "control": "ecg_resnet_attention", "factor": "normalization=fixed_mv", "norm": "fixed_mv", "loss": "bce"},
    "L1_WEIGHTED_BCE": {"model": "ecg_resnet_attention", "control": "ecg_resnet_attention", "factor": "loss=weighted_bce", "norm": "per_record_zscore", "loss": "weighted_bce"},
}


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def validate_plan(plan: dict) -> dict:
    if plan.get("dispatch_enabled") is not False:
        raise ValueError("ablation dispatch must remain disabled until explicit approval")
    jobs = plan.get("jobs", [])
    if len(jobs) != 40 or len({j.get("job_id") for j in jobs}) != 40:
        raise ValueError("expected 40 unique proposed jobs")
    if {j.get("seed") for j in jobs} != set(SEEDS):
        raise ValueError("canonical five-seed set is required")
    if any(j.get("epochs") != 20 for j in jobs):
        raise ValueError("all ablations require exactly 20 epochs")
    if {j.get("condition_id") for j in jobs} != set(CONDITIONS):
        raise ValueError("condition inventory mismatch")
    if {(j['condition_id'],j['seed']) for j in jobs} != {(c,s) for c in CONDITIONS for s in SEEDS}:
        raise ValueError("exact condition x seed inventory required")
    for j in jobs:
        expected = CONDITIONS[j["condition_id"]]
        for key in ("model", "matched_control", "normalization", "loss"):
            expected_key = "control" if key == "matched_control" else {"normalization": "norm"}.get(key, key)
            if j.get(key) != expected[expected_key]:
                raise ValueError(f"{j['job_id']}: {key} mismatch")
        common = j.get("common", {})
        for k, v in {"epochs": 20, "batch_size": 16, "learning_rate": .001,
                     "weight_decay": .0001, "scheduler": "none"}.items():
            if common.get(k) != v:
                raise ValueError(f"{j['job_id']}: common {k} mismatch")
    return plan


def verify_train_only_weights(weights_path: Path, train_targets) -> dict:
    import numpy as np
    y = np.asarray(train_targets)
    if y.ndim != 2 or y.shape[1] != 5 or not np.isin(y, (0, 1)).all():
        raise ValueError("train targets must be binary (n,5)")
    payload = json.loads(Path(weights_path).read_text())
    actual = np.asarray(payload.get("pos_weight_float32", payload.get("weights", [])), dtype=float)
    if payload.get("class_order", list(EXPECTED_CLASS_ORDER)) != list(EXPECTED_CLASS_ORDER):
        raise ValueError("weighted BCE class order mismatch")
    expected = (len(y) - y.sum(axis=0)) / np.maximum(y.sum(axis=0), 1)
    if actual.shape != (5,) or not np.allclose(actual, expected, rtol=1e-6, atol=1e-7):
        raise ValueError("weighted BCE is not derived exclusively from Train targets")
    return {"n_train": int(len(y)), "class_order": list(EXPECTED_CLASS_ORDER), "weights": actual.tolist(), "waveform_reads": 0}


def verify_cache_binding(cache_path: Path, expected_sha256: str, *, mode: str, expected_n: int) -> dict:
    import numpy as np
    if sha(cache_path) != expected_sha256:
        raise ValueError(f"cache hash mismatch: {cache_path}")
    with np.load(cache_path, allow_pickle=False) as z:
        if "ecg_ids" not in z or "Y" not in z:
            raise ValueError("cache requires ecg_ids and Y")
        if len(z["ecg_ids"]) != expected_n or z["Y"].shape[1] != 5:
            raise ValueError("cache cardinality/class order mismatch")
    if mode not in {"per_record_zscore", "dataset_channel_zscore", "fixed_mv"}:
        raise ValueError("unsupported normalization mode")
    return {"path": str(cache_path), "sha256": expected_sha256, "mode": mode, "records": expected_n,
            "class_order": list(EXPECTED_CLASS_ORDER), "waveform_reads": 0}


def verify_permutation(perm_path: Path, *, epochs: int = 20, records: int = 17084) -> str:
    import numpy as np
    p = np.load(perm_path, allow_pickle=False)
    if p.shape != (epochs, records) or not np.issubdtype(p.dtype, np.integer):
        raise ValueError("permutation shape/dtype mismatch")
    expected = np.arange(records)
    if any(not np.array_equal(np.sort(row), expected) for row in p):
        raise ValueError("permutation row is not a complete train-record permutation")
    return sha(perm_path)


def verify_shared_initialization(control_state: dict, variant_state: dict, *, shared_prefixes):
    """Compare CPU state dictionaries for the explicitly shared tensor names."""
    import numpy as np
    checked = 0
    for key in shared_prefixes:
        if key not in control_state or key not in variant_state:
            raise ValueError(f"missing shared initialization tensor: {key}")
        a, b = control_state[key], variant_state[key]
        if hasattr(a, "detach"): a = a.detach().cpu().numpy()
        if hasattr(b, "detach"): b = b.detach().cpu().numpy()
        if not np.array_equal(np.asarray(a), np.asarray(b)):
            raise ValueError(f"shared initialization differs: {key}")
        checked += 1
    return {"shared_tensors_checked": checked, "status": "PASS"}


def validate_prediction_binding(payload: dict) -> dict:
    import numpy as np
    ids, y, p = (np.asarray(payload[k]) for k in ("ecg_ids", "targets", "probs"))
    thresholds = np.asarray(payload.get("thresholds"))
    if ids.ndim != 1 or y.shape != p.shape or y.ndim != 2 or y.shape[1] != 5:
        raise ValueError("prediction dimensions/class order mismatch")
    if len(np.unique(ids)) != len(ids) or not np.isin(y, (0, 1)).all():
        raise ValueError("prediction IDs/targets invalid")
    if len(ids)!=len(y) or not np.isfinite(p).all() or ((p<0)|(p>1)).any():
        raise ValueError("prediction alignment/probabilities invalid")
    if thresholds.shape != (5,) or not np.isfinite(thresholds).all() or ((thresholds < .05) | (thresholds > .95)).any():
        raise ValueError("thresholds must be five finite Fold-9 values in [0.05,0.95]")
    return {"records": len(ids), "class_order": list(EXPECTED_CLASS_ORDER),
            "threshold_rule": "Fold-9 per-class F1 grid 0.05..0.95; strict > update; probability >= threshold"}


def build_worker_command(repo: Path, job: dict, *, output_dir: Path, data_dir: Path,
                         cache_dir: Path, perm_path: Path, init_path: Path | None = None) -> list[str]:
    """Build one frozen-trainer command; never adds resume or Fold-10 inputs."""
    c = job["common"]
    cmd = [sys.executable, str(Path(repo) / "src/phase2/trainer.py"), "--model", job["model"],
           "--out_dir", str(output_dir), "--seed", str(job["seed"]), "--epochs", "20",
           "--batch_size", "16", "--lr", str(c["learning_rate"]), "--weight_decay", str(c["weight_decay"]),
           "--scheduler", "none", "--norm_mode", job["normalization"], "--loss_mode", job["loss"],
           "--cpu_threads", "2", "--io_workers", "4", "--data_dir", str(data_dir),
           "--cache_dir", str(cache_dir), "--perm_path", str(perm_path), "--keep_last_checkpoint"]
    if init_path is not None:
        cmd += ["--init_weights_path", str(init_path)]
    return cmd


def dispatch_condition(*, plan: dict, condition_id: str, seed: int,
                       human_authorized: bool, protocol_approved: bool,
                       work=None, root=None, pilot=None, core_module=None):
    """Dispatch the precomputed concurrent pair containing the requested job."""
    validate_plan(plan)
    if condition_id not in CONDITIONS or seed not in SEEDS:
        raise ValueError("unknown condition or seed")
    jobs = [j for j in plan["jobs"] if j["condition_id"] == condition_id and j["seed"] == seed]
    if len(jobs) != 1:
        raise ValueError("job lookup is not unique")
    if not (human_authorized and protocol_approved):
        raise PermissionError("human ablation authorization and protocol approval are required")
    if any(v is None for v in (work,root,pilot,core_module)):
        raise RuntimeError("authenticated workspace/controller paths required")
    from variant_runtime import run_pair,schedule
    index=next(j['pair'] for j in schedule() if j['job_id']==jobs[0]['job_id'])
    return run_pair(work,root,pilot,core_module,index,authorized=True)

