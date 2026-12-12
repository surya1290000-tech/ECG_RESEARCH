"""
Kaggle Deployment Preflight & Approval-Gated Pilot CLI.

Modes:
  --mode preflight_only : Dependency, hardware, synthetic WFDB, golden preprocessing, and
                          optional Train/Val historical parity check ONLY (ZERO training).
  --mode synthetic      : Runs 4-model Single-GPU + 2-pair Dual-GPU synthetic infrastructure pilot.
  --mode ptbxl_pilot    : Approval-gated real PTB-XL 2-epoch pilot (requires --confirm_real_pilot).
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.phase2.pilot_benchmark import run_pilot


def main():
    ap = argparse.ArgumentParser(description="Kaggle Preflight & Approval-Gated Dual-GPU Pilot")
    ap.add_argument("--mode", type=str, default="preflight_only", choices=["preflight_only", "synthetic", "ptbxl_pilot"])
    ap.add_argument("--data_dir", type=str, default="")
    ap.add_argument("--cache_dir", type=str, default="/kaggle/working/cache")
    ap.add_argument("--out_root", type=str, default="/kaggle/working/pilot_out")
    ap.add_argument("--val_cache_path", type=str, default="")
    ap.add_argument("--train_cache_path", type=str, default="")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--confirm_real_pilot", action="store_true", help="Explicit Phase 2.1 human approval gate for real PTB-XL pilot.")
    args = ap.parse_args()

    res = run_pilot(
        out_root=Path(args.out_root),
        mode=args.mode,
        data_dir=args.data_dir,
        cache_dir=args.cache_dir,
        val_cache_path=args.val_cache_path,
        train_cache_path=args.train_cache_path,
        epochs=args.epochs,
        confirm_real_pilot=args.confirm_real_pilot,
    )
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
