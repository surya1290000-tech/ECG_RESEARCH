"""
Production Resumable Single-GPU Phase 2 Training & Snapshot Engine.

Safeguards:
  - Strictly excludes Fold 10 (`create_train_val_splits_no_test` loads Folds 1-8 train + Fold 9 val only).
  - Pure weight checkpoints (`best_model.pth`, `epoch_*.pth`, `init_weights_path`) load with `weights_only=True`.
  - Resumable bundles (`last_checkpoint.pth`) verify SHA-256 sidecar + config + dataset manifest before `weights_only=False`.
  - Tracks per-epoch warmup vs measured timings, training vs validation time, optimizer step counts,
    peak GPU memory, host RSS, and CPU utilization.
  - Cleans temporary `last_checkpoint.pth` (+ `.sha256`) cleanly on completion unless `--keep_last_checkpoint`.
"""

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import BATCH_SIZE, DATA_DIR, LEARNING_RATE, WEIGHT_DECAY
from src.models.ecg_resnet import CLASS_NAMES, NUM_CLASSES
from src.phase2.checkpoint_compat import (
    atomic_torch_save,
    capture_rng_states,
    compute_dataset_manifest_digest,
    compute_file_sha256,
    load_pure_state_dict_secure,
    load_trusted_resume_bundle,
    restore_rng_states,
    write_sha256_sidecar,
)
from src.phase2.dataset_compat import (
    TensorMultiLabelDataset,
    create_train_val_splits_no_test,
    load_preprocessed_split_arrays,
    load_ptbxl_multilabel_metadata,
)
from src.phase2.model_variants import build_model, create_multilabel_loss
from src.phase2.runtime_env import (
    configure_worker_runtime,
    get_process_rss_mb,
    sample_host_cpu_percent,
)


def compute_sha256(filepath: Path) -> str:
    return compute_file_sha256(filepath)


def find_optimal_thresholds_dt01(val_targets: np.ndarray, val_probs: np.ndarray) -> np.ndarray:
    """
    Standardized Fold-9 per-class F1 maximization (`dt=0.01`, grid `[0.05, 0.95]`,
    strict `>` tie-breaking favoring the lowest threshold achieving the maximum score).
    If a rare class has zero positives in `val_targets`, falls back cleanly to `0.50`.
    """
    thresholds = np.zeros(NUM_CLASSES, dtype=np.float32)
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    for ci in range(NUM_CLASSES):
        y_true = val_targets[:, ci]
        if int(np.sum(y_true)) == 0:
            thresholds[ci] = 0.50
            continue
        y_prob = val_probs[:, ci]
        best_th, best_f1 = 0.50, -1.0
        for th in grid:
            score = f1_score(y_true, (y_prob >= th).astype(int), zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_th = float(th)
        thresholds[ci] = best_th
    return thresholds


def _evaluate_split(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    logits_all: List[torch.Tensor] = []
    targets_all: List[torch.Tensor] = []
    running_loss = 0.0
    total = 0
    with torch.no_grad():
        for batch in loader:
            x = batch["ecg"].to(device, non_blocking=True)
            y = batch["labels"].to(device, non_blocking=True)
            logits = model(x)
            loss = criterion(logits, y)
            bs = x.size(0)
            running_loss += float(loss.item()) * bs
            total += bs
            logits_all.append(logits.cpu())
            targets_all.append(y.cpu())
    logits_cat = torch.cat(logits_all, dim=0).numpy()
    targets_cat = torch.cat(targets_all, dim=0).numpy()
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits_cat, -50.0, 50.0)))
    return running_loss / max(1, total), probs, targets_cat


def _flush_history_csv(csv_path: Path, history: List[Dict[str, Any]]) -> None:
    if not history:
        return
    fieldnames = list(history[0].keys())
    tmp = csv_path.with_name(f".tmp_{csv_path.name}.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)
        f.flush()
        os.fsync(f.fileno())
    os.replace(str(tmp), str(csv_path))


def _write_artifact_checksums(out_dir: Path, artifact_paths: List[Path]) -> Path:
    lines = []
    for p in artifact_paths:
        if p.is_file():
            digest = compute_file_sha256(p)
            lines.append(f"{digest}  {p.name}")
    manifest = out_dir / "artifact_checksums.sha256"
    tmp = manifest.with_name(f".tmp_{manifest.name}.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(str(tmp), str(manifest))
    return manifest


def _load_or_build_datasets(args: argparse.Namespace) -> Tuple[TensorMultiLabelDataset, TensorMultiLabelDataset]:
    if args.synthetic_only:
        rng = np.random.default_rng(args.seed + 777)
        tr_x = rng.standard_normal((args.synthetic_n_train, 12, 1000), dtype=np.float32)
        va_x = rng.standard_normal((args.synthetic_n_val, 12, 1000), dtype=np.float32)
        tr_y = (rng.random((args.synthetic_n_train, NUM_CLASSES)) < 0.25).astype(np.float32)
        va_y = (rng.random((args.synthetic_n_val, NUM_CLASSES)) < 0.25).astype(np.float32)
        va_y[0, :] = 1.0
        va_y[1, :] = 0.0
        tr_ids = np.arange(1, args.synthetic_n_train + 1, dtype=np.int64)
        va_ids = np.arange(10001, 10001 + args.synthetic_n_val, dtype=np.int64)
        return TensorMultiLabelDataset(tr_x, tr_y, tr_ids), TensorMultiLabelDataset(va_x, va_y, va_ids)

    data_dir = Path(args.data_dir)
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    df, _ = load_ptbxl_multilabel_metadata(data_dir=data_dir)
    # Structural Fold-10 exclusion: test_df is never constructed or returned here
    train_df, val_df = create_train_val_splits_no_test(df)

    channel_stats = None
    if args.norm_mode == "dataset_channel_zscore":
        raw_tr_x, _, _ = load_preprocessed_split_arrays(
            train_df, data_dir=data_dir, cache_dir=cache_dir, normalization="fixed_mv", max_workers=args.io_workers
        )
        c_mean = raw_tr_x.mean(axis=(0, 2)).astype(np.float32)
        c_std = raw_tr_x.std(axis=(0, 2)).astype(np.float32)
        channel_stats = (c_mean, c_std)
        del raw_tr_x

    tr_x, tr_y, tr_ids = load_preprocessed_split_arrays(
        train_df,
        data_dir=data_dir,
        cache_dir=cache_dir,
        normalization=args.norm_mode,
        channel_stats=channel_stats,
        max_workers=args.io_workers,
    )
    va_x, va_y, va_ids = load_preprocessed_split_arrays(
        val_df,
        data_dir=data_dir,
        cache_dir=cache_dir,
        normalization=args.norm_mode,
        channel_stats=channel_stats,
        max_workers=args.io_workers,
    )
    return TensorMultiLabelDataset(tr_x, tr_y, tr_ids), TensorMultiLabelDataset(va_x, va_y, va_ids)


def _validate_resume_compatibility(
    ckpt: Dict[str, Any],
    cur_cfg: Dict[str, Any],
    cur_ds_manifest: Dict[str, Any],
) -> None:
    saved_cfg = ckpt.get("config", {})
    immutable_keys = [
        "model",
        "seed",
        "epochs",
        "batch_size",
        "lr",
        "weight_decay",
        "scheduler",
        "norm_mode",
        "loss_mode",
        "synthetic_only",
        "init_weights_sha256",
        "perm_sha256",
    ]
    for k in immutable_keys:
        if k in saved_cfg and saved_cfg.get(k) != cur_cfg.get(k):
            raise ValueError(
                f"Resume configuration mismatch on '{k}': checkpoint={saved_cfg.get(k)!r}, current={cur_cfg.get(k)!r}"
            )

    saved_ds = ckpt.get("dataset_manifest")
    if not isinstance(saved_ds, dict):
        raise ValueError("Resume checkpoint missing dataset_manifest digest")
    for k in ("train_n", "val_n", "train_ids_sha256", "train_y_sha256", "val_ids_sha256", "val_y_sha256", "norm_mode"):
        if saved_ds.get(k) != cur_ds_manifest.get(k):
            raise ValueError(
                f"Resume dataset manifest mismatch on '{k}': checkpoint={saved_ds.get(k)!r}, current={cur_ds_manifest.get(k)!r}"
            )


def run_training_job(args: argparse.Namespace) -> Dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = configure_worker_runtime(seed=args.seed, cpu_threads=args.cpu_threads, deterministic=not args.nondeterministic)

    last_ckpt_path = out_dir / "last_checkpoint.pth"
    last_ckpt_sha_path = out_dir / "last_checkpoint.pth.sha256"
    best_ckpt_path = out_dir / "best_model.pth"
    history_csv_path = out_dir / "training_history.csv"
    done_marker = out_dir / "COMPLETED.json"

    if args.resume and done_marker.exists() and best_ckpt_path.exists():
        done_data = json.loads(done_marker.read_text(encoding="utf-8"))
        expected_best_sha = done_data.get("best_ckpt_sha256")
        if expected_best_sha:
            actual_best_sha = compute_file_sha256(best_ckpt_path)
            if actual_best_sha != expected_best_sha:
                raise RuntimeError(
                    f"Completed checkpoint checksum mismatch for {best_ckpt_path}: "
                    f"expected={expected_best_sha}, actual={actual_best_sha}"
                )
        load_pure_state_dict_secure(best_ckpt_path, map_location="cpu")
        print(f"[SKIP] Job already marked COMPLETED & verified: {done_marker}")
        return done_data

    train_ds, val_ds = _load_or_build_datasets(args)
    pin_mem = device.type == "cuda"
    val_loader = DataLoader(val_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=0, pin_memory=pin_mem)

    perms = np.load(args.perm_path) if args.perm_path else None
    init_weights_sha = compute_file_sha256(args.init_weights_path) if args.init_weights_path else ""
    perm_sha = compute_file_sha256(args.perm_path) if args.perm_path else ""

    cur_cfg = {
        **vars(args),
        "init_weights_sha256": init_weights_sha,
        "perm_sha256": perm_sha,
    }
    cur_ds_manifest = compute_dataset_manifest_digest(
        train_ids=train_ds.ecg_ids,
        train_y=train_ds.Y.numpy(),
        val_ids=val_ds.ecg_ids,
        val_y=val_ds.Y.numpy(),
        norm_mode=args.norm_mode,
    )

    model = build_model(args.model, num_classes=NUM_CLASSES)

    if args.init_weights_path and not (args.resume and last_ckpt_path.exists()):
        init_sd = load_pure_state_dict_secure(args.init_weights_path, map_location="cpu")
        # Strict=False allows identical GAP stem/block1..4/classifier into Attention/Pooling heads
        model.load_state_dict(init_sd, strict=False)

    model = model.to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)

    criterion = create_multilabel_loss(
        loss_mode=args.loss_mode,
        train_targets=train_ds.Y.numpy(),
        device=device,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    scheduler = None
    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    elif args.scheduler == "onecycle":
        steps_per_ep = int(np.ceil(len(train_ds) / args.batch_size))
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=steps_per_ep
        )

    start_epoch = 1
    best_val_auroc = -1.0
    best_epoch = 0
    optimizer_steps_cumulative = 0
    history: List[Dict[str, Any]] = []

    if args.resume and last_ckpt_path.exists():
        print(f"[RESUME] Verifying & loading resumable bundle from {last_ckpt_path}")
        ckpt = load_trusted_resume_bundle(last_ckpt_path, map_location=device, require_sidecar=True)
        _validate_resume_compatibility(ckpt, cur_cfg, cur_ds_manifest)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_auroc = float(ckpt["best_val_macro_auroc"])
        best_epoch = int(ckpt["best_epoch"])
        optimizer_steps_cumulative = int(ckpt.get("optimizer_steps_cumulative", 0))
        history = list(ckpt.get("history", []))
        restore_rng_states(ckpt.get("rng_states", {}))
        print(
            f"[RESUME] Continuing cleanly at epoch {start_epoch}/{args.epochs} "
            f"(best_val_auroc={best_val_auroc:.4f} @ ep {best_epoch}, opt_steps={optimizer_steps_cumulative})"
        )

    snapshot_epochs = set(int(s) for s in args.snapshot_epochs.split(",") if s.strip())
    stop_after = int(args.stop_after_epoch) if args.stop_after_epoch is not None else None
    saved_snapshots: List[Path] = []

    for epoch in range(start_epoch, args.epochs + 1):
        t_ep = time.perf_counter()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        if perms is not None:
            ep_idx = perms[epoch - 1]
            ep_ds = Subset(train_ds, ep_idx.tolist())
            train_loader = DataLoader(ep_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=pin_mem)
        else:
            gen = torch.Generator().manual_seed(args.seed * 1000 + epoch)
            train_loader = DataLoader(
                train_ds, batch_size=args.batch_size, shuffle=True, generator=gen, num_workers=0, pin_memory=pin_mem
            )

        t_tr0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        total = 0
        for batch in train_loader:
            x = batch["ecg"].to(device, non_blocking=True)
            y = batch["labels"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            optimizer_steps_cumulative += 1
            if scheduler is not None and args.scheduler == "onecycle":
                scheduler.step()
            bs = x.size(0)
            running_loss += float(loss.item()) * bs
            total += bs
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        train_time_sec = time.perf_counter() - t_tr0

        if scheduler is not None and args.scheduler == "cosine":
            scheduler.step()

        train_loss = running_loss / max(1, total)

        t_va0 = time.perf_counter()
        val_loss, val_probs, val_y = _evaluate_split(model, val_loader, criterion, device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        val_time_sec = time.perf_counter() - t_va0

        val_auroc = float(roc_auc_score(val_y, val_probs, average="macro"))
        val_ap = float(average_precision_score(val_y, val_probs, average="macro"))
        val_f1_05 = float(f1_score(val_y, (val_probs >= 0.5).astype(int), average="macro", zero_division=0))

        is_best = val_auroc > best_val_auroc
        if is_best:
            best_val_auroc = val_auroc
            best_epoch = epoch
            atomic_torch_save(model.state_dict(), best_ckpt_path, write_sidecar=True)

        if epoch in snapshot_epochs:
            ep_p = out_dir / f"epoch_{epoch}_model.pth"
            atomic_torch_save(model.state_dict(), ep_p, write_sidecar=True)
            saved_snapshots.append(ep_p)
            if best_ckpt_path.exists():
                best_so_far = load_pure_state_dict_secure(best_ckpt_path, map_location="cpu")
                bsf_p = out_dir / f"epoch_{epoch}_best_so_far.pth"
                atomic_torch_save(best_so_far, bsf_p, write_sidecar=True)
                saved_snapshots.append(bsf_p)
            snap_npz = out_dir / f"epoch_{epoch}_val_probs.npz"
            np.savez(
                snap_npz,
                probs=val_probs.astype(np.float32),
                targets=val_y.astype(np.float32),
                ecg_ids=val_ds.ecg_ids,
            )
            saved_snapshots.append(snap_npz)

        elapsed = time.perf_counter() - t_ep
        peak_gpu_mb = (
            round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2), 2)
            if device.type == "cuda"
            else 0.0
        )
        host_rss_mb = get_process_rss_mb()
        cpu_pct = sample_host_cpu_percent(interval_sec=0.0)

        row = {
            "epoch": epoch,
            "timing_phase": "warmup" if epoch == 1 else "measured",
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "val_macro_auroc": round(val_auroc, 6),
            "val_macro_ap": round(val_ap, 6),
            "val_macro_f1_05": round(val_f1_05, 6),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "optimizer_steps_cumulative": int(optimizer_steps_cumulative),
            "train_time_sec": round(train_time_sec, 4),
            "val_time_sec": round(val_time_sec, 4),
            "epoch_time_sec": round(elapsed, 4),
            "peak_gpu_mem_mb": peak_gpu_mb,
            "host_rss_mb": host_rss_mb,
            "cpu_util_pct": cpu_pct,
            "is_best": is_best,
        }
        history.append(row)
        _flush_history_csv(history_csv_path, history)

        resume_payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "best_val_macro_auroc": best_val_auroc,
            "best_epoch": best_epoch,
            "optimizer_steps_cumulative": optimizer_steps_cumulative,
            "history": history,
            "rng_states": capture_rng_states(),
            "config": cur_cfg,
            "dataset_manifest": cur_ds_manifest,
        }
        atomic_torch_save(resume_payload, last_ckpt_path, write_sidecar=True)
        print(
            f"[Ep {epoch}/{args.epochs}][{row['timing_phase']}] train={train_loss:.4f} val={val_loss:.4f} "
            f"auroc={val_auroc:.4f} ap={val_ap:.4f} steps={optimizer_steps_cumulative} "
            f"time={elapsed:.2f}s (tr={train_time_sec:.2f}s val={val_time_sec:.2f}s){' *BEST' if is_best else ''}",
            flush=True,
        )

        if stop_after is not None and epoch >= stop_after:
            print(f"[INTERRUPT-SIM] Stopping cleanly at epoch {epoch} for resume testing.")
            return {
                "status": "interrupted",
                "last_epoch": epoch,
                "best_epoch": best_epoch,
                "optimizer_steps_cumulative": optimizer_steps_cumulative,
            }

    best_sd = load_pure_state_dict_secure(best_ckpt_path, map_location=device)
    model.load_state_dict(best_sd, strict=True)
    _, best_val_probs, best_val_y = _evaluate_split(model, val_loader, criterion, device)
    opt_ths = find_optimal_thresholds_dt01(best_val_y, best_val_probs)

    best_val_npz = out_dir / "best_val_probs.npz"
    np.savez(
        best_val_npz,
        probs=best_val_probs.astype(np.float32),
        targets=best_val_y.astype(np.float32),
        ecg_ids=val_ds.ecg_ids,
        thresholds=opt_ths,
        is_pilot_only=np.array(bool(args.is_pilot)),
    )

    if not args.keep_last_checkpoint:
        for tmp_p in (last_ckpt_path, last_ckpt_sha_path):
            if tmp_p.exists():
                tmp_p.unlink()

    artifact_list = [best_ckpt_path, best_val_npz, history_csv_path, *saved_snapshots]
    if last_ckpt_path.exists():
        artifact_list.append(last_ckpt_path)
    _write_artifact_checksums(out_dir, artifact_list)

    summary = {
        "status": "completed",
        "is_pilot_only": bool(args.is_pilot),
        "promote_to_final_results": not bool(args.is_pilot),
        "model": args.model,
        "seed": args.seed,
        "epochs": args.epochs,
        "best_epoch": best_epoch,
        "best_val_macro_auroc": float(best_val_auroc),
        "optimizer_steps_cumulative": int(optimizer_steps_cumulative),
        "param_count": param_count,
        "norm_mode": args.norm_mode,
        "loss_mode": args.loss_mode,
        "scheduler": args.scheduler,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "device": str(device),
        "synthetic_only": bool(args.synthetic_only),
        "best_ckpt_sha256": compute_file_sha256(best_ckpt_path),
        "best_val_probs_sha256": compute_file_sha256(best_val_npz),
        "history_csv_sha256": compute_file_sha256(history_csv_path),
        "val_thresholds_dt01": {cn: float(opt_ths[i]) for i, cn in enumerate(CLASS_NAMES)},
        "epoch_timings": history,
    }
    done_marker.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_sha256_sidecar(done_marker)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Phase 2 Resumable Single-GPU Trainer")
    p.add_argument("--model", type=str, required=True)
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--data_dir", type=str, default=str(DATA_DIR))
    p.add_argument("--cache_dir", type=str, default="")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    p.add_argument("--eval_batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=LEARNING_RATE)
    p.add_argument("--weight_decay", type=float, default=WEIGHT_DECAY)
    p.add_argument("--scheduler", type=str, default="none", choices=["none", "cosine", "onecycle"])
    p.add_argument("--norm_mode", type=str, default="per_record_zscore", choices=["per_record_zscore", "dataset_channel_zscore", "fixed_mv"])
    p.add_argument("--loss_mode", type=str, default="bce", choices=["bce", "weighted_bce", "focal_bce", "weighted_focal_bce"])
    p.add_argument("--cpu_threads", type=int, default=2)
    p.add_argument("--io_workers", type=int, default=4)
    p.add_argument("--snapshot_epochs", type=str, default="5")
    p.add_argument("--init_weights_path", type=str, default="")
    p.add_argument("--perm_path", type=str, default="")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--keep_last_checkpoint", action="store_true")
    p.add_argument("--is_pilot", action="store_true")
    p.add_argument("--nondeterministic", action="store_true")
    p.add_argument("--synthetic_only", action="store_true")
    p.add_argument("--synthetic_n_train", type=int, default=64)
    p.add_argument("--synthetic_n_val", type=int, default=32)
    p.add_argument("--stop_after_epoch", type=int, default=None)
    return p


if __name__ == "__main__":
    parser = build_arg_parser()
    run_training_job(parser.parse_args())
