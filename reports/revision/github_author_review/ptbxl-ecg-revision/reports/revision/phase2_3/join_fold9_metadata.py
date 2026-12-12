"""Join authenticated Fold-9 prediction IDs to metadata only.

No waveform, cache, Fold-10 row, or model inference is read. The join is
strict: every prediction ID must occur once, have strat_fold=9, and retain the
five-class target order supplied by the prediction payload.
"""
from __future__ import annotations
import csv
from pathlib import Path
import numpy as np

CLASS_ORDER = ("NORM", "STTC", "CD", "MI", "HYP")


def load_fold9_metadata(csv_path: Path, ecg_ids) -> dict[int, dict]:
    wanted = {int(x) for x in np.asarray(ecg_ids).tolist()}
    rows = {}
    with Path(csv_path).open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            eid = int(row["ecg_id"])
            if eid not in wanted:
                continue
            if eid in rows:
                raise ValueError(f"duplicate metadata ECG ID: {eid}")
            if int(row["strat_fold"]) != 9:
                raise ValueError(f"prediction ECG ID {eid} is not Fold 9")
            rows[eid] = {"ecg_id": eid, "patient_id": int(float(row["patient_id"])),
                         "age": row.get("age", ""), "sex": row.get("sex", ""),
                         "strat_fold": 9}
    if set(rows) != wanted:
        raise ValueError(f"metadata join incomplete: expected {len(wanted)}, got {len(rows)}")
    return rows


def join_prediction_npz(npz_path: Path, metadata_csv: Path, output_csv: Path) -> dict:
    with np.load(npz_path, allow_pickle=False) as z:
        required = {"ecg_ids", "targets", "probs"}
        if not required.issubset(z.files):
            raise ValueError("prediction payload missing IDs/targets/probs")
        ids, y, p = np.asarray(z["ecg_ids"]), np.asarray(z["targets"]), np.asarray(z["probs"])
        if y.shape != p.shape or y.ndim != 2 or y.shape[1] != 5 or len(ids) != len(y):
            raise ValueError("prediction shape/class-order mismatch")
        if len(np.unique(ids)) != len(ids):
            raise ValueError("duplicate prediction ECG IDs")
        metadata = load_fold9_metadata(metadata_csv, ids)
        output_csv = Path(output_csv); output_csv.parent.mkdir(parents=True, exist_ok=True)
        fields = ["ecg_id", "patient_id", "age", "sex", "strat_fold"] + [f"target_{c}" for c in CLASS_ORDER]
        with output_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
            for i, eid in enumerate(ids.tolist()):
                row = metadata[int(eid)].copy()
                row.update({f"target_{c}": int(y[i, j]) for j, c in enumerate(CLASS_ORDER)})
                writer.writerow(row)
    return {"records": len(ids), "unique_patients": len({r["patient_id"] for r in metadata.values()}),
            "fold": 9, "class_order": list(CLASS_ORDER), "waveform_reads": 0,
            "output": str(output_csv)}

