"""Frozen, non-dispatching plan for the 40 proposed reviewer ablations."""
from __future__ import annotations
import hashlib, json
from pathlib import Path

SEEDS = (42, 123, 2024, 3407, 7777)
EPOCHS = 20
COMMON = {
    "epochs": EPOCHS,
    "dataset": "PTB-XL-v1.0.3", "train_folds": list(range(1, 9)),
    "validation_fold": 9, "forbidden_fold": 10, "sampling_hz": 100,
    "batch_size": 16, "precision": "float32", "optimizer": "Adam",
    "learning_rate": 0.001, "weight_decay": 0.0001, "scheduler": "none",
    "checkpoint_selection": "best Fold-9 macro AUROC",
    "threshold_selection": "Fold-9 per-class F1; 0.05..0.95 by 0.01; strict > tie-break",
}
CONDITIONS = (
    ("P1_GMP", "ecg_resnet_gmp", "ecg_resnet_gap", "pooling=gmp", "per_record_zscore", "bce"),
    ("P2_GAP_GMP", "ecg_resnet_gap_gmp", "ecg_resnet_gap", "pooling=concatenated_gap_gmp", "per_record_zscore", "bce"),
    ("P3_SE_GAP", "ecg_resnet_se_gap", "ecg_resnet_gap", "pooling=se_gap", "per_record_zscore", "bce"),
    ("B1_XRESNET_ATTENTION", "xresnet1d_attention", "xresnet1d", "temporal_attention", "per_record_zscore", "bce"),
    ("B2_INCEPTION_ATTENTION", "inceptiontime1d_attention", "inceptiontime1d", "temporal_attention", "per_record_zscore", "bce"),
    ("N1_DATASET_CHANNEL_ZSCORE", "ecg_resnet_attention", "ecg_resnet_attention", "normalization=dataset_channel_zscore", "dataset_channel_zscore", "bce"),
    ("N2_FIXED_MV", "ecg_resnet_attention", "ecg_resnet_attention", "normalization=fixed_mv", "fixed_mv", "bce"),
    ("L1_WEIGHTED_BCE", "ecg_resnet_attention", "ecg_resnet_attention", "loss=weighted_bce", "per_record_zscore", "weighted_bce"),
)

def build_plan():
    jobs = []
    for cid, model, control, factor, norm, loss in CONDITIONS:
        for seed in SEEDS:
            if cid.startswith("P"):
                init_policy="same-seed ECGResNet-GAP shared backbone/classifier tensors; variant-only pool modules separately seeded; prove tensor-by-tensor before dispatch"
            elif cid.startswith("B"):
                init_policy="same-seed reference backbone/classifier tensors; attention head separately seeded; prove tensor-by-tensor before dispatch"
            else:
                init_policy="same-seed ECGResNet-Attention initialization reused; preprocessing/loss is the sole planned factor"
            jobs.append({"condition_id": cid, "model": model, "matched_control": control,
                         "seed": seed, "epochs": EPOCHS, "factor": factor,
                         "normalization": norm, "loss": loss,
                         "initialization_pairing": init_policy,
                         "permutation_policy": "reuse the authenticated same-seed 20-epoch permutation control; verify hash before dispatch",
                         "common": COMMON.copy(),
                         "job_id": f"p23_{cid.lower()}_s{seed}"})
    assert len(jobs) == 40 and len({j["job_id"] for j in jobs}) == 40
    return {"schema": "phase2_3_ablation_plan_v1", "status": "PROPOSED_NOT_AUTHORIZED",
            "dispatch_enabled": False, "required_seeds": list(SEEDS),
            "runs": 40, "epochs_per_run": EPOCHS, "total_epochs": 800,
            "common": COMMON, "conditions": list(CONDITIONS),
            "required_prelaunch_proofs": ["all model/seed/control initialization tensors and variant-only keys audited",
                "same-seed 20-epoch permutation hashes verified", "alternate caches/statistics authenticated and disjoint",
                "all 40-job GPU counterbalancing schedule fixed before selecting storage batches",
                "controller safety, descendant cleanup, atomic failure export and external persistence adapter validated"],
            "jobs": jobs}

def write_plan(path: Path):
    payload = json.dumps(build_plan(), indent=2, sort_keys=True) + "\n"
    path.write_text(payload, encoding="utf-8", newline="\n")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(path.suffix + ".sha256").write_text(f"{digest}  {path.name}\n", encoding="ascii")
    return digest

def dispatch_guard(*, human_authorized: bool, protocol_approved: bool):
    """Fails closed. This plan module intentionally has no training dispatcher."""
    if not (human_authorized and protocol_approved):
        raise PermissionError("human protocol approval and exact training authorization required")
    raise RuntimeError("Use variant_runtime.run_pair with authenticated workspace, complete plan and persistence receipts")

