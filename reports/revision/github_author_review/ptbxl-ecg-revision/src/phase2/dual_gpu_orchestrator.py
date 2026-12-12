"""
Independent Dual-GPU Worker Orchestrator for Kaggle 2 x Tesla T4 Execution.

Design Principles:
  - Runs 1 independent Python training worker per GPU via CUDA_VISIBLE_DEVICES=0 / 1.
  - Strictly uses experiment-list position for GPU counterbalancing (`paired_counterbalance`).
  - Refuses execution of `UNAPPROVED_OPTIONAL` manifests unless explicitly overridden.
  - Verifies SHA-256 artifact integrity during export and `--resume_from_dir` import.
  - Enforces bounded CPU threads (`OMP/MKL/OPENBLAS_NUM_THREADS`) and working-disk safety margin.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase2.checkpoint_compat import compute_file_sha256, verify_sha256_sidecar
from src.phase2.runtime_env import (
    get_disk_free_gib,
    get_host_memory_gb,
    query_nvidia_smi,
    sample_host_cpu_percent,
)


def assign_balanced_gpus(
    jobs: List[Dict[str, Any]],
    gpu_ids: List[int],
    paired_counterbalance: bool = False,
) -> List[Dict[str, Any]]:
    """
    Assign physical GPUs strictly from **experiment-list position (`list_idx`)**:
      - When `paired_counterbalance=True` (consecutive pairs `[A0, B0, A1, B1, ...]`) and >=2 GPUs:
          `pair_pos = list_idx // 2`, `within_pos = list_idx % 2`, `slot = (pair_pos + within_pos) % len(gpu_ids)`
          -> alternates GPUs across pairs `[0, 1, 1, 0, 0, 1, ...]` so hardware/thermal asymmetry cancels.
      - Otherwise: `slot = list_idx % len(gpu_ids)` (pure list-position round-robin).
    """
    if len(gpu_ids) <= 1:
        g0 = gpu_ids[0] if gpu_ids else 0
        return [{**j, "list_index": idx, "assigned_gpu": g0} for idx, j in enumerate(jobs)]

    assigned: List[Dict[str, Any]] = []
    n_gpus = len(gpu_ids)
    for list_idx, j in enumerate(jobs):
        if paired_counterbalance:
            pair_pos = list_idx // 2
            within_pos = list_idx % 2
            slot = (pair_pos + within_pos) % n_gpus
        else:
            slot = list_idx % n_gpus
        assigned.append({**j, "list_index": list_idx, "assigned_gpu": gpu_ids[slot]})
    return assigned


def _verify_run_dir_checksums(run_dir: Path) -> int:
    """Verify SHA-256 digests in a restored run directory before resuming or skipping."""
    verified = 0
    manifest = run_dir / "artifact_checksums.sha256"
    if manifest.is_file():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            expected, fname = s.split(None, 1)
            fpath = run_dir / fname
            if not fpath.is_file():
                raise FileNotFoundError(f"Missing artifact during resume import: {fpath}")
            actual = compute_file_sha256(fpath)
            if actual != expected:
                raise ValueError(
                    f"Artifact checksum mismatch on import ({fpath}): expected={expected}, actual={actual}"
                )
            verified += 1
        done_marker = run_dir / "COMPLETED.json"
        if done_marker.is_file() and done_marker.with_name("COMPLETED.json.sha256").is_file():
            verify_sha256_sidecar(done_marker, require_sidecar=True)
            verified += 1
        return verified

    last_ckpt = run_dir / "last_checkpoint.pth"
    if last_ckpt.is_file():
        verify_sha256_sidecar(last_ckpt, require_sidecar=True)
        verified += 1
    return verified


def sync_resume_inputs(
    resume_from_dir: Path,
    work_out_root: Path,
    verify_checksums: bool = True,
) -> Dict[str, int]:
    """
    Copy completed jobs and interrupted `last_checkpoint.pth` states cleanly into `work_out_root`
    and verify cryptographic SHA-256 integrity on imported files.
    """
    if not resume_from_dir.exists():
        return {"restored_dirs": 0, "verified_files": 0}
    restored = 0
    verified_total = 0
    for item in sorted(resume_from_dir.iterdir()):
        if not item.is_dir():
            continue
        dst = work_out_root / item.name
        if dst.exists() and (dst / "COMPLETED.json").exists():
            continue
        dst.mkdir(parents=True, exist_ok=True)
        for fp in item.glob("*"):
            if fp.is_file():
                target = dst / fp.name
                if not target.exists():
                    shutil.copy2(str(fp), str(target))
        if verify_checksums:
            verified_total += _verify_run_dir_checksums(dst)
        restored += 1
    return {"restored_dirs": restored, "verified_files": verified_total}


def _build_worker_cmd(job: Dict[str, Any], common_cfg: Dict[str, Any], out_root: Path) -> List[str]:
    run_dir = out_root / job["run_id"]
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "src" / "phase2" / "trainer.py"),
        "--model", str(job["model"]),
        "--out_dir", str(run_dir),
        "--seed", str(job.get("seed", 42)),
        "--epochs", str(job.get("epochs", common_cfg.get("epochs", 20))),
        "--batch_size", str(job.get("batch_size", common_cfg.get("batch_size", 16))),
        "--lr", str(job.get("lr", common_cfg.get("lr", 1e-3))),
        "--weight_decay", str(job.get("weight_decay", common_cfg.get("weight_decay", 1e-4))),
        "--scheduler", str(job.get("scheduler", common_cfg.get("scheduler", "none"))),
        "--norm_mode", str(job.get("norm_mode", common_cfg.get("norm_mode", "per_record_zscore"))),
        "--loss_mode", str(job.get("loss_mode", common_cfg.get("loss_mode", "bce"))),
        "--cpu_threads", str(common_cfg.get("cpu_threads_per_worker", 2)),
        "--io_workers", str(common_cfg.get("io_workers", 4)),
        "--snapshot_epochs", str(job.get("snapshot_epochs", common_cfg.get("snapshot_epochs", "5"))),
        "--resume",
    ]
    if common_cfg.get("data_dir"):
        cmd.extend(["--data_dir", str(common_cfg["data_dir"])])
    if common_cfg.get("cache_dir"):
        cmd.extend(["--cache_dir", str(common_cfg["cache_dir"])])
    if job.get("init_weights_path"):
        cmd.extend(["--init_weights_path", str(job["init_weights_path"])])
    if job.get("perm_path"):
        cmd.extend(["--perm_path", str(job["perm_path"])])
    if job.get("synthetic_only") or common_cfg.get("synthetic_only"):
        cmd.append("--synthetic_only")
    if job.get("is_pilot") or common_cfg.get("is_pilot"):
        cmd.append("--is_pilot")
    return cmd


def run_manifest(
    manifest: Dict[str, Any],
    out_root: Path,
    gpu_ids: List[int],
    resume_from_dir: Optional[Path] = None,
    min_free_disk_gib: float = 2.0,
    dry_run: bool = False,
    allow_unapproved_optional: bool = False,
) -> Dict[str, Any]:
    approval_status = manifest.get("approval_status", "APPROVED_CORE")
    if approval_status == "UNAPPROVED_OPTIONAL" and not allow_unapproved_optional and not dry_run:
        raise PermissionError(
            f"Manifest '{manifest.get('manifest_name', 'unknown')}' has approval_status='UNAPPROVED_OPTIONAL'. "
            "Pass allow_unapproved_optional=True / --allow_unapproved_optional only after explicit approval."
        )

    out_root.mkdir(parents=True, exist_ok=True)
    if resume_from_dir is not None:
        sync_info = sync_resume_inputs(resume_from_dir, out_root, verify_checksums=True)
        print(f"[ORCH] Synced {sync_info['restored_dirs']} folders (verified {sync_info['verified_files']} checksums)")

    common_cfg = manifest.get("common", {})
    raw_jobs = manifest.get("jobs", [])
    paired_cb = bool(manifest.get("paired_counterbalance", False))
    scheduled_jobs = assign_balanced_gpus(raw_jobs, gpu_ids, paired_counterbalance=paired_cb)

    pending_by_gpu: Dict[int, List[Dict[str, Any]]] = {g: [] for g in gpu_ids}
    skipped = []
    for j in scheduled_jobs:
        run_dir = out_root / j["run_id"]
        if (run_dir / "COMPLETED.json").exists():
            skipped.append(j["run_id"])
        else:
            pending_by_gpu[j["assigned_gpu"]].append(j)

    if dry_run:
        plan_path = out_root / "dry_run_schedule.json"
        plan = {
            "manifest_name": manifest.get("manifest_name", ""),
            "approval_status": approval_status,
            "paired_counterbalance": paired_cb,
            "gpu_ids": gpu_ids,
            "skipped": skipped,
            "scheduled": [
                {
                    "run_id": j["run_id"],
                    "model": j["model"],
                    "seed": j.get("seed", 42),
                    "list_index": j["list_index"],
                    "assigned_gpu": j["assigned_gpu"],
                    "cmd": _build_worker_cmd(j, common_cfg, out_root),
                }
                for j in scheduled_jobs
                if j["run_id"] not in skipped
            ],
        }
        plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
        print(f"[DRY-RUN] Scheduled {len(plan['scheduled'])} jobs across GPUs {gpu_ids}; saved {plan_path}")
        return plan

    nvidia_pre = query_nvidia_smi()
    cpu_pre = sample_host_cpu_percent(interval_sec=0.0)
    active: Dict[int, Optional[Tuple[Dict[str, Any], subprocess.Popen, Any]]] = {g: None for g in gpu_ids}
    completed: List[Dict[str, Any]] = []
    failed: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    while any(pending_by_gpu[g] for g in gpu_ids) or any(active[g] is not None for g in gpu_ids):
        for g in gpu_ids:
            slot = active[g]
            if slot is not None:
                job, proc, log_fh = slot
                ret = proc.poll()
                if ret is not None:
                    log_fh.close()
                    active[g] = None
                    rec: Dict[str, Any] = {
                        "run_id": job["run_id"],
                        "model": job["model"],
                        "seed": job.get("seed", 42),
                        "list_index": job["list_index"],
                        "gpu": g,
                        "returncode": ret,
                    }
                    done_fp = out_root / job["run_id"] / "COMPLETED.json"
                    if ret == 0 and done_fp.is_file():
                        done_meta = json.loads(done_fp.read_text(encoding="utf-8"))
                        rec["epoch_timings"] = done_meta.get("epoch_timings", [])
                        rec["best_val_macro_auroc"] = done_meta.get("best_val_macro_auroc")
                        rec["optimizer_steps_cumulative"] = done_meta.get("optimizer_steps_cumulative")
                        completed.append(rec)
                        print(f"[ORCH][GPU {g}] FINISHED {job['run_id']}")
                    else:
                        failed.append(rec)
                        print(f"[ORCH][GPU {g}] FAILED ({ret}) {job['run_id']}")

            if active[g] is None and pending_by_gpu[g]:
                free_gb = get_disk_free_gib(out_root)
                if free_gb < min_free_disk_gib:
                    raise RuntimeError(f"Low working disk ({free_gb:.2f} GiB < {min_free_disk_gib:.2f} GiB); halting cleanly.")
                job = pending_by_gpu[g].pop(0)
                run_dir = out_root / job["run_id"]
                run_dir.mkdir(parents=True, exist_ok=True)
                cmd = _build_worker_cmd(job, common_cfg, out_root)
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = str(g)
                threads = str(common_cfg.get("cpu_threads_per_worker", 2))
                env["OMP_NUM_THREADS"] = threads
                env["MKL_NUM_THREADS"] = threads
                env["OPENBLAS_NUM_THREADS"] = threads
                if common_cfg.get("cache_dir"):
                    env["ECG_CACHE_DIR"] = str(common_cfg["cache_dir"])

                log_fh = open(run_dir / "worker.log", "w", encoding="utf-8")
                proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, env=env)
                active[g] = (job, proc, log_fh)
                print(f"[ORCH][GPU {g}] LAUNCHED {job['run_id']} ({job['model']}, seed={job.get('seed', 42)})")

        time.sleep(0.5)

    summary = {
        "manifest_name": manifest.get("manifest_name", ""),
        "approval_status": approval_status,
        "total_wall_sec": round(time.perf_counter() - t0, 3),
        "nvidia_smi_pre": nvidia_pre,
        "nvidia_smi_post": query_nvidia_smi(),
        "host_cpu_pct_pre": cpu_pre,
        "host_cpu_pct_post": sample_host_cpu_percent(interval_sec=0.0),
        "host_memory_gb": get_host_memory_gb(),
        "disk_free_gib_post": get_disk_free_gib(out_root),
        "skipped": skipped,
        "completed": completed,
        "failed": failed,
    }
    (out_root / "orchestrator_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
