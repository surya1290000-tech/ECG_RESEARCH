"""
Phase 2 Pilot Benchmark Harness: Preflight + Matched Single-GPU vs Concurrent Dual-GPU Workloads.

Modes:
  - preflight_only : Stage 0 dependency, hardware, WFDB roundtrip, golden preprocessing, and
                     optional Train/Val historical parity ONLY (ZERO training — safe preflight).
  - synthetic      : Stage 0 + 4-model Single-GPU Arm A + 2-pair Concurrent Dual-GPU Arm B
                     using synthetic tensors (`epochs=2`, warmup vs measured timing).
  - ptbxl_pilot    : Approval-gated real PTB-XL 2-epoch pilot (`requires confirm_real_pilot=True`).
                     Contains matched Single-GPU Baseline (GAP, Attention, XResNet1D, InceptionTime)
                     and Concurrent Pairs (Pair 1: GAP+Attention; Pair 2: XResNet1D+InceptionTime).
                     Never assumes a 2x dual-GPU speedup; measures empirically and marks artifacts `is_pilot_only`.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase2.dual_gpu_orchestrator import run_manifest
from src.phase2.runtime_env import (
    collect_dependency_report,
    get_disk_free_gib,
    query_nvidia_smi,
    run_golden_preprocessing_sanity_check,
    run_synthetic_wfdb_roundtrip_check,
    verify_historical_cache_parity,
)


def _extract_epoch_breakdown(completed_records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for rec in completed_records:
        ep_rows = rec.get("epoch_timings", [])
        warmup = next((r for r in ep_rows if r.get("epoch") == 1), None)
        measured = [r for r in ep_rows if r.get("epoch", 0) >= 2]
        rows.append(
            {
                "run_id": rec["run_id"],
                "model": rec["model"],
                "gpu": rec["gpu"],
                "warmup_epoch1": warmup,
                "measured_epochs": measured,
            }
        )
    return rows


def run_pilot(
    out_root: Path,
    mode: str = "preflight_only",
    data_dir: str = "",
    cache_dir: str = "",
    val_cache_path: str = "",
    train_cache_path: str = "",
    epochs: int = 2,
    confirm_real_pilot: bool = False,
) -> Dict[str, Any]:
    out_root.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {
        "mode": mode,
        "assumed_speedup_used": False,
        "is_pilot_only": True,
        "env": collect_dependency_report(),
        "disk_free_gib": get_disk_free_gib(out_root),
        "nvidia_smi_idle": query_nvidia_smi(),
        "wfdb_synthetic_roundtrip": run_synthetic_wfdb_roundtrip_check(),
        "golden_preprocessing_sanity": run_golden_preprocessing_sanity_check(),
    }

    if data_dir and val_cache_path:
        report["historical_val_fold9_parity"] = verify_historical_cache_parity(
            ptbxl_dir=data_dir,
            cache_path=val_cache_path,
            split="val",
            sample_limit=200 if mode == "synthetic" else None,
        )
    if data_dir and train_cache_path:
        report["historical_train_folds1_8_parity"] = verify_historical_cache_parity(
            ptbxl_dir=data_dir,
            cache_path=train_cache_path,
            split="train",
            sample_limit=200 if mode == "synthetic" else None,
        )

    if mode == "preflight_only":
        report["training_executed"] = False
        (out_root / "preflight_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    if mode == "ptbxl_pilot" and not confirm_real_pilot:
        raise PermissionError(
            "mode='ptbxl_pilot' launches real PTB-XL GPU training and is approval-gated. "
            "Pass --confirm_real_pilot only after explicit Phase 2.1 human approval."
        )

    is_synth = mode == "synthetic"
    gpu_count = int(report["env"]["gpu_count"])
    if gpu_count == 0 and not is_synth:
        raise RuntimeError("ptbxl_pilot requires CUDA GPUs; none detected.")

    common_pilot = {
        "epochs": int(epochs),
        "batch_size": 16,
        "cpu_threads_per_worker": 2,
        "io_workers": 4,
        "snapshot_epochs": "",
        "data_dir": data_dir,
        "cache_dir": cache_dir,
        "synthetic_only": is_synth,
        "is_pilot": True,
    }

    # Arm A: Single-GPU Baseline across all 4 core architectures (GPU 0 only)
    arm_a_manifest = {
        "manifest_name": "pilot_arm_a_single_gpu_4models",
        "approval_status": "APPROVED_CORE",
        "paired_counterbalance": False,
        "common": common_pilot,
        "jobs": [
            {"run_id": "arm_a_gap", "model": "ecg_resnet_gap", "seed": 42},
            {"run_id": "arm_a_attn", "model": "ecg_resnet_attention", "seed": 42},
            {"run_id": "arm_a_xresnet", "model": "xresnet1d", "seed": 42},
            {"run_id": "arm_a_inception", "model": "inceptiontime1d", "seed": 42},
        ],
    }
    arm_a_res = run_manifest(arm_a_manifest, out_root / "arm_a_single", gpu_ids=[0])
    arm_a_breakdown = _extract_epoch_breakdown(arm_a_res["completed"])
    report["arm_a_single_4models"] = {
        "total_wall_sec": arm_a_res["total_wall_sec"],
        "models": arm_a_breakdown,
        "summary": arm_a_res,
    }

    # Arm B: Concurrent Pairs (Pair 1: GAP + Attention; Pair 2: XResNet1D + InceptionTime1D)
    pair1_manifest = {
        "manifest_name": "pilot_arm_b_pair1_gap_attn",
        "approval_status": "APPROVED_CORE",
        "paired_counterbalance": False,
        "common": common_pilot,
        "jobs": [
            {"run_id": "arm_b_p1_gap", "model": "ecg_resnet_gap", "seed": 42},
            {"run_id": "arm_b_p1_attn", "model": "ecg_resnet_attention", "seed": 42},
        ],
    }
    pair2_manifest = {
        "manifest_name": "pilot_arm_b_pair2_xres_inc",
        "approval_status": "APPROVED_CORE",
        "paired_counterbalance": False,
        "common": common_pilot,
        "jobs": [
            {"run_id": "arm_b_p2_xresnet", "model": "xresnet1d", "seed": 42},
            {"run_id": "arm_b_p2_inception", "model": "inceptiontime1d", "seed": 42},
        ],
    }

    if gpu_count >= 2:
        p1_res = run_manifest(pair1_manifest, out_root / "arm_b_pair1_gap_attn", gpu_ids=[0, 1])
        p2_res = run_manifest(pair2_manifest, out_root / "arm_b_pair2_xres_inc", gpu_ids=[0, 1])

        def _measured_sum(model_keys: List[str]) -> float:
            tot = 0.0
            for m_row in arm_a_breakdown:
                if m_row["model"] in model_keys:
                    tot += sum(e["epoch_time_sec"] for e in m_row["measured_epochs"])
            return tot

        def _pair_measured_wall(comp: List[Dict[str, Any]]) -> float:
            vals = []
            for rec in _extract_epoch_breakdown(comp):
                vals.append(sum(e["epoch_time_sec"] for e in rec["measured_epochs"]))
            return max(vals) if vals else 0.0

        p1_single_measured = _measured_sum(["ecg_resnet_gap", "ecg_resnet_attention"])
        p1_dual_measured = _pair_measured_wall(p1_res["completed"])
        p2_single_measured = _measured_sum(["xresnet1d", "inceptiontime1d"])
        p2_dual_measured = _pair_measured_wall(p2_res["completed"])

        report["arm_b_dual_pairs"] = {
            "pair1_gap_attn": {
                "total_paired_wall_sec": p1_res["total_wall_sec"],
                "measured_epoch_scaling_ratio": round(p1_single_measured / max(1e-6, p1_dual_measured), 3),
                "models": _extract_epoch_breakdown(p1_res["completed"]),
                "nvidia_smi_post": p1_res["nvidia_smi_post"],
                "summary": p1_res,
            },
            "pair2_xres_inc": {
                "total_paired_wall_sec": p2_res["total_wall_sec"],
                "measured_epoch_scaling_ratio": round(p2_single_measured / max(1e-6, p2_dual_measured), 3),
                "models": _extract_epoch_breakdown(p2_res["completed"]),
                "nvidia_smi_post": p2_res["nvidia_smi_post"],
                "summary": p2_res,
            },
            "empirical_overall_measured_speedup": round(
                (p1_single_measured + p2_single_measured) / max(1e-6, p1_dual_measured + p2_dual_measured),
                3,
            ),
        }
    else:
        p1_dry = run_manifest(pair1_manifest, out_root / "arm_b_pair1_dryrun", gpu_ids=[0, 1], dry_run=True)
        p2_dry = run_manifest(pair2_manifest, out_root / "arm_b_pair2_dryrun", gpu_ids=[0, 1], dry_run=True)
        report["arm_b_dual_pairs"] = {
            "status": "DRY_RUN_NO_DUAL_GPU",
            "reason": f"Detected {gpu_count} CUDA GPUs locally; concurrent dual-GPU execution deferred to Kaggle 2xT4.",
            "pair1_scheduled_count": len(p1_dry["scheduled"]),
            "pair2_scheduled_count": len(p2_dry["scheduled"]),
        }

    (out_root / "pilot_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
