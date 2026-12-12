"""Verify bundled files and reproduce the Fold 9 summary from per-seed metrics."""
import csv
import hashlib
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
SEEDS = {42, 123, 2024, 3407, 7777}


def read_rows(name):
    with (ROOT / "tables" / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"File differs from the candidate manifest: {name}")

    estimates = defaultdict(dict)
    for row in read_rows("FOLD9_PER_SEED_METRICS.csv"):
        key = row["configuration"], row["checkpoint"], row["metric"]
        seed = int(row["seed"])
        if seed in estimates[key]:
            raise ValueError(f"Duplicate seed for {key}")
        estimates[key][seed] = float(row["value"])

    checked = set()
    for row in read_rows("FOLD9_SIX_CONFIGURATION_AND_EXACT5_SUMMARY.csv"):
        key = row["configuration"], row["checkpoint"], row["metric"]
        values = estimates[key]
        if key in checked or values.keys() != SEEDS:
            raise ValueError(f"Unexpected seed or summary inventory: {key}")
        checked.add(key)
        average, sd = mean(values.values()), stdev(values.values())
        for actual, field in [(average, "mean"), (sd, "sd")]:
            if not math.isclose(actual, float(row[field]), rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Summary mismatch: {key} {field}")
        if key[1:] == ("selected", "macro_auroc"):
            print(f"{key[0]:16} Fold 9 macro-AUROC {average:.4f} +/- {sd:.4f}")
    if len(checked) != 24 or checked != estimates.keys():
        raise ValueError("Expected eight configuration/checkpoint groups and three metrics.")
    print("Verified file digests and all 24 five-seed summaries.")


if __name__ == "__main__":
    main()
