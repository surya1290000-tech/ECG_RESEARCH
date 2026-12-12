"""
Kaggle Compartmentalized Batch Execution Driver.

Responsibilities:
  1. Verifies manifest approval status (`APPROVED_CORE` vs `UNAPPROVED_OPTIONAL`).
  2. Warms up shared Train + Val `.npz` cache ONCE sequentially (never loads Fold 10!).
  3. Pre-generates shared initial backbone weights and deterministic epoch sample permutations
     for paired controls (`R2-02`) before dispatching GPU workers.
  4. Launches `dual_gpu_orchestrator.run_manifest()` with list-position counterbalancing,
     SHA-256 resume verification, and disk-space guards.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase2.checkpoint_compat import atomic_torch_save
from src.phase2.dataset_compat import (
    create_train_val_splits_no_test,
    load_preprocessed_split_arrays,
    load_ptbxl_multilabel_metadata,
)
from src.phase2.dual_gpu_orchestrator import run_manifest
from src.phase2.model_variants import build_paired_backbone_pair, generate_epoch_permutations


def prepare_paired_controls(manifest: dict, shared_dir: Path, n_train: int, n_epochs: int) -> dict:
    """Attach shared epoch permutations & shared initial ECGResNet backbone+classifier weights."""
    shared_dir.mkdir(parents=True, exist_ok=True)
    jobs = manifest.get("jobs", [])
    seen_seeds_perm = set()
    seen_seeds_init = set()
    for j in jobs:
        s = int(j.get("seed", 42))
        if "shared_perm_group" in j:
            perm_p = shared_dir / f"paired_perms_seed{s}_n{n_train}_ep{n_epochs}.npy"
            if s not in seen_seeds_perm:
                if not perm_p.exists():
                    perms = generate_epoch_permutations(n_train, n_epochs, seed=s)
                    np.save(perm_p, perms)
                seen_seeds_perm.add(s)
            j["perm_path"] = str(perm_p)

        if j.get("use_paired_ecgresnet_init", False):
            init_p = shared_dir / f"paired_backbone_init_seed{s}.pt"
            if s not in seen_seeds_init:
                if not init_p.exists():
                    gap_m, _ = build_paired_backbone_pair(seed=s)
                    atomic_torch_save(gap_m.state_dict(), init_p, write_sidecar=True)
                seen_seeds_init.add(s)
            j["init_weights_path"] = str(init_p)
    return manifest


def main():
    ap = argparse.ArgumentParser(description="Kaggle Dual-GPU Batch Execution Driver")
    ap.add_argument("--manifest", type=str, required=True)
    ap.add_argument("--data_dir", type=str, required=True)
    ap.add_argument("--cache_dir", type=str, default="/kaggle/working/cache")
    ap.add_argument("--out_root", type=str, required=True)
    ap.add_argument("--resume_from_dir", type=str, default="")
    ap.add_argument("--gpus", type=str, default="0,1")
    ap.add_argument("--io_workers", type=int, default=4)
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument(
        "--allow_unapproved_optional",
        action="store_true",
        help="Explicit authorization flag required to run UNAPPROVED_OPTIONAL ablation manifests.",
    )
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    if (
        manifest.get("approval_status") == "UNAPPROVED_OPTIONAL"
        and not args.allow_unapproved_optional
        and not args.dry_run
    ):
        raise PermissionError(
            f"Manifest '{manifest.get('manifest_name')}' is UNAPPROVED_OPTIONAL. "
            "Execution refused unless --allow_unapproved_optional is explicitly passed."
        )

    manifest.setdefault("common", {})
    manifest["common"]["data_dir"] = args.data_dir
    manifest["common"]["cache_dir"] = args.cache_dir
    manifest["common"]["io_workers"] = args.io_workers

    os.environ["ECG_CACHE_DIR"] = args.cache_dir
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    # Sequential cache warmup for Train (Folds 1-8) + Val (Fold 9) ONLY (never Fold 10!)
    n_train = 17084
    if not args.dry_run:
        df, _ = load_ptbxl_multilabel_metadata(Path(args.data_dir))
        train_df, val_df = create_train_val_splits_no_test(df)
        n_train = len(train_df)
        load_preprocessed_split_arrays(
            train_df, data_dir=Path(args.data_dir), cache_dir=Path(args.cache_dir), max_workers=args.io_workers
        )
        load_preprocessed_split_arrays(
            val_df, data_dir=Path(args.data_dir), cache_dir=Path(args.cache_dir), max_workers=args.io_workers
        )

    n_epochs = int(manifest["common"].get("epochs", 20))
    manifest = prepare_paired_controls(manifest, out_root / "_shared_controls", n_train, n_epochs)

    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    res_dir = Path(args.resume_from_dir) if args.resume_from_dir else None
    summary = run_manifest(
        manifest,
        out_root,
        gpu_ids=gpus,
        resume_from_dir=res_dir,
        dry_run=args.dry_run,
        allow_unapproved_optional=args.allow_unapproved_optional,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
