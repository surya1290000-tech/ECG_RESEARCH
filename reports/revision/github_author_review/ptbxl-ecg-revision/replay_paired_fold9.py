"""Optional CPU replay with separately supplied authenticated Fold 9 arrays."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arrays", type=Path, help="Folder containing <checkpoint id>.npz files")
    parser.add_argument("metadata", type=Path, help="PTB-XL v1.0.3 ptbxl_database.csv")
    parser.add_argument("--first", default="ECGResNet-Attention")
    parser.add_argument("--second", default="ECGResNet-GAP")
    parser.add_argument("--kind", choices=["Selected", "Exact epoch 5"], default="Selected")
    args = parser.parse_args()
    if args.first == args.second:
        parser.error("Choose two different configurations.")
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root / "reports/revision/phase2_3"))
    sys.path.insert(0, str(root / "reports/revision/core_evaluation"))
    import numpy as np
    from analysis import aggregate_bootstrap, aligned
    from join_fold9_metadata import load_fold9_metadata
    from protocol import CLASSES, SEEDS

    if hashlib.sha256(args.metadata.read_bytes()).hexdigest() != (
        "7600de9c1b27d181d850b3c6038a35d7c3ddb6bb33b702e3a20252a6859d216b"
    ):
        raise ValueError("Metadata digest differs from the authenticated input.")
    arms = {args.first: {}, args.second: {}}
    reference = None
    with (root / "manifests/checkpoint_bindings.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["configuration"] not in arms or row["kind"] != args.kind:
                continue
            path = args.arrays / (row["id"] + ".npz")
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["predictions_sha256"]:
                raise ValueError(f"Prediction digest mismatch: {row['id']}")
            with np.load(path, allow_pickle=False) as arrays:
                data = {key: arrays[key] for key in ("ecg_ids", "targets", "probs")}
            data["thresholds"] = np.array([float(row[c]) for c in CLASSES])
            aligned(data, reference)
            if reference is None:
                reference = data
            arm = arms[row["configuration"]]
            seed = int(row["seed"])
            if seed in arm:
                raise ValueError(f"Duplicate checkpoint for {row['id']}")
            arm[seed] = data
    if any(set(arm) != set(SEEDS) for arm in arms.values()):
        raise ValueError("This paired comparison requires five bound seeds for each arm.")
    ids = reference["ecg_ids"]
    joined = load_fold9_metadata(args.metadata, ids)
    patients = [joined[int(ecg)]["patient_id"] for ecg in ids]
    if len(ids) != 2146 or len(set(patients)) != 1917:
        raise ValueError("Unexpected Fold 9 cohort.")
    result = aggregate_bootstrap(arms[args.first], arms[args.second], patients)
    print(json.dumps({"partition": "Fold 9 selection-biased validation",
                      "first_minus_second": [args.first, args.second],
                      "checkpoint": args.kind, "result": result}, indent=2))


if __name__ == "__main__":
    main()
