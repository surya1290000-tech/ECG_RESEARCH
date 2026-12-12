"""
Isolated Phase 2 Dataset, WFDB 4.x/5.14 Adapter, Amplitude-Preserving Preprocessing,
Read-Only Kaggle Cache Redirection, Stale-Cache Rejection, and Strict Fold-10 Exclusion.

Kept isolated in `src/phase2/` so frozen `src/data/multilabel_dataset.py` remains untouched
at its verified baseline SHA-256 checksum. Re-uses canonical read-only metadata loaders
from `src/data/multilabel_dataset.py`.
"""

import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import wfdb
from scipy.signal import butter, filtfilt
from torch.utils.data import Dataset

from configs.config import DATA_DIR, SAMPLING_RATE, SIGNAL_LENGTH
from src.data.multilabel_dataset import (
    TensorMultiLabelDataset,
    load_ptbxl_multilabel_metadata,
)
from src.models.ecg_resnet import NUM_CLASSES

PIPELINE_SIGNATURE = "butter_o2_0.5_40_filtfilt_v1"


def read_wfdb_signal(record_path: Union[str, Path]) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Cross-version WFDB physical signal reader supporting both WFDB >=5.x (`read_record`)
    and WFDB 4.x (`rdsamp`). Avoids `rdrecord()` deprecation warnings on WFDB 5.14.0+.
    """
    rec_str = str(record_path)
    if hasattr(wfdb, "read_record"):
        rec = wfdb.read_record(rec_str)
        sig = np.asarray(rec.p_signal, dtype=np.float32)
        fields = {
            "fs": getattr(rec, "fs", None),
            "sig_len": getattr(rec, "sig_len", sig.shape[0]),
            "n_sig": getattr(rec, "n_sig", sig.shape[1] if sig.ndim == 2 else None),
            "sig_name": getattr(rec, "sig_name", None),
            "units": getattr(rec, "units", None),
        }
        return sig, fields
    signal, fields = wfdb.rdsamp(rec_str)
    return np.asarray(signal, dtype=np.float32), fields


def preprocess_ecg_signal(
    signal: np.ndarray,
    fs: int = 100,
    lowcut: float = 0.5,
    highcut: float = 40.0,
    order: int = 2,
    normalization: str = "per_record_zscore",
    channel_stats: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> np.ndarray:
    """
    Bit-exact Phase 6/Fold-10 Butterworth bandpass preprocessing with selectable normalization:
      - 'per_record_zscore': historical default zero-mean / unit-std per lead per record
      - 'dataset_channel_zscore': global train-split (mean_12, std_12) preserving voltage ratios
      - 'fixed_mv': physical mV amplitude preserved post-bandpass
    """
    signal = np.asarray(signal, dtype=np.float32)

    if signal.shape[0] != SIGNAL_LENGTH and signal.shape[1] == 12:
        if signal.shape[0] > SIGNAL_LENGTH:
            signal = signal[:SIGNAL_LENGTH, :]
        else:
            padding = SIGNAL_LENGTH - signal.shape[0]
            signal = np.pad(signal, ((0, padding), (0, 0)), mode="edge")

    if signal.shape != (SIGNAL_LENGTH, 12):
        raise ValueError(f"Expected signal shape ({SIGNAL_LENGTH}, 12), got {signal.shape}")

    if not np.isfinite(signal).all():
        raise ValueError("ECG signal contains non-finite values (NaN or Inf)")

    nyquist = fs / 2.0
    low = lowcut / nyquist
    high = highcut / nyquist

    if 0 < low < high < 1:
        b, a = butter(order, [low, high], btype="band")
        filtered_signal = np.zeros_like(signal)
        for i in range(12):
            filtered_signal[:, i] = filtfilt(b, a, signal[:, i])
    else:
        filtered_signal = signal

    filtered_signal = filtered_signal.T

    if normalization == "per_record_zscore":
        normalized_signal = np.zeros_like(filtered_signal)
        for lead_idx in range(12):
            lead = filtered_signal[lead_idx, :]
            mean = np.mean(lead)
            std = np.std(lead)
            if std > 1e-8:
                normalized_signal[lead_idx, :] = (lead - mean) / std
            else:
                normalized_signal[lead_idx, :] = lead - mean
    elif normalization == "dataset_channel_zscore":
        if channel_stats is None:
            raise ValueError("channel_stats=(mean_12, std_12) required for dataset_channel_zscore normalization")
        c_mean = np.asarray(channel_stats[0], dtype=np.float32).reshape(12, 1)
        c_std = np.asarray(channel_stats[1], dtype=np.float32).reshape(12, 1)
        safe_std = np.where(c_std > 1e-8, c_std, np.float32(1.0))
        normalized_signal = (filtered_signal - c_mean) / safe_std
    elif normalization == "fixed_mv":
        normalized_signal = filtered_signal
    else:
        raise ValueError(f"Unknown normalization mode: {normalization}")

    return normalized_signal.astype(np.float32)


def create_train_val_splits_no_test(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Phase 2 training/validation-only PTB-XL partitioner:
      - Train: folds 1-8 (17,084 records)
      - Val: fold 9 (2,146 records)
    Structurally excludes Fold 10 (`test`) so training & threshold tuning never touch Fold 10.
    """
    train_df = df[df["strat_fold"].between(1, 8)].copy()
    val_df = df[df["strat_fold"] == 9].copy()

    assert train_df["strat_fold"].isin(range(1, 9)).all(), "Train split contains non-folds 1-8!"
    assert val_df["strat_fold"].eq(9).all(), "Validation split is not exactly fold 9!"
    assert not train_df["strat_fold"].eq(10).any(), "Fold 10 illegally present in train_df!"
    assert not val_df["strat_fold"].eq(10).any(), "Fold 10 illegally present in val_df!"

    train_patients = set(train_df["patient_id"])
    val_patients = set(val_df["patient_id"])
    assert len(train_patients & val_patients) == 0, "Patient overlap detected between train and val!"
    return train_df, val_df


def _channel_stats_digest(channel_stats: Optional[Tuple[np.ndarray, np.ndarray]]) -> str:
    if channel_stats is None:
        return "none"
    arr = np.concatenate(
        [
            np.asarray(channel_stats[0], dtype=np.float32).ravel(),
            np.asarray(channel_stats[1], dtype=np.float32).ravel(),
        ]
    )
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _resolve_cache_dir(data_dir: Path, cache_dir: Optional[Path]) -> Path:
    if cache_dir is not None:
        return Path(cache_dir)
    env_cache = os.environ.get("ECG_CACHE_DIR")
    if env_cache:
        return Path(env_cache)
    # Protect read-only Kaggle /input mount automatically
    if "/kaggle/input" in Path(data_dir).as_posix():
        return Path("/kaggle/working/cache")
    return Path(data_dir) / "cache"


def _validate_loaded_cache(
    npz_obj: Any,
    cache_path: Path,
    split_df: pd.DataFrame,
    split_hash: str,
    normalization: str,
    channel_stats: Optional[Tuple[np.ndarray, np.ndarray]],
) -> None:
    required = {"X", "Y", "ecg_ids"}
    if not required.issubset(set(npz_obj.files)):
        raise ValueError(f"Stale or malformed cache {cache_path}: missing arrays {required - set(npz_obj.files)}")

    n = len(split_df)
    X = npz_obj["X"]
    Y = npz_obj["Y"]
    ecg_ids = npz_obj["ecg_ids"]

    if X.shape != (n, 12, SIGNAL_LENGTH) or X.dtype != np.float32:
        raise ValueError(f"Stale cache {cache_path}: X shape/dtype {X.shape}/{X.dtype} != ({n}, 12, {SIGNAL_LENGTH})/float32")
    if Y.shape != (n, NUM_CLASSES) or ecg_ids.shape != (n,):
        raise ValueError(f"Stale cache {cache_path}: Y/ecg_ids shape mismatch")

    expected_ids = (
        split_df.index.values if "ecg_id" not in split_df.columns else split_df["ecg_id"].values
    ).astype(np.int64)
    if not np.array_equal(ecg_ids.astype(np.int64), expected_ids):
        raise ValueError(f"Stale cache {cache_path}: ecg_ids sequence mismatch")

    if "multihot_targets" in split_df.columns:
        expected_Y = np.stack(split_df["multihot_targets"].values).astype(np.float32)
        if not np.array_equal(Y.astype(np.float32), expected_Y):
            raise ValueError(f"Stale cache {cache_path}: multi-hot target labels mismatch")

    expected_ch_sha = _channel_stats_digest(channel_stats)
    if "meta_json" in npz_obj.files:
        meta = json.loads(str(npz_obj["meta_json"].item()))
        if (
            meta.get("split_hash") != split_hash
            or meta.get("norm_mode") != normalization
            or int(meta.get("fs", -1)) != SAMPLING_RATE
            or int(meta.get("signal_length", -1)) != SIGNAL_LENGTH
            or meta.get("pipeline") != PIPELINE_SIGNATURE
            or meta.get("channel_stats_sha256") != expected_ch_sha
        ):
            raise ValueError(f"Stale cache {cache_path}: metadata mismatch ({meta})")
    else:
        # Legacy frozen Phase 6/7 cache files contain only X, Y, ecg_ids (per_record_zscore, 100 Hz)
        if normalization != "per_record_zscore" or channel_stats is not None:
            raise ValueError(
                f"Stale or incompatible unversioned cache {cache_path} for norm={normalization}"
            )


def load_preprocessed_split_arrays(
    split_df: pd.DataFrame,
    data_dir: Path = DATA_DIR,
    cache_dir: Optional[Path] = None,
    verbose: bool = True,
    max_workers: Optional[int] = None,
    normalization: str = "per_record_zscore",
    channel_stats: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    strict_cache: bool = True,
    allow_fold10: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load or compute preprocessed split arrays with:
      - Strict Fold-10 exclusion during Phase 2 training/val unless `allow_fold10=True`
      - Read-only `/kaggle/input` redirect / explicit `cache_dir` isolation
      - Stale/corrupted `.npz` cache detection & rejection (`strict_cache=True`)
      - Bounded `ECG_IO_WORKERS` (`default min(4, cpu_count)`)
      - Atomic `.npz` cache commits via temp file + `os.replace`
    """
    if not allow_fold10 and "strat_fold" in split_df.columns and (split_df["strat_fold"] == 10).any():
        raise ValueError("Fold 10 is strictly excluded during Phase 2 training/validation loading!")

    n = len(split_df)
    data_dir = Path(data_dir)
    resolved_cache_dir = _resolve_cache_dir(data_dir, cache_dir)

    ecg_ids_arr = (
        split_df.index.values if "ecg_id" not in split_df.columns else split_df["ecg_id"].values
    ).astype(np.int64)
    split_hash = hashlib.md5(np.ascontiguousarray(ecg_ids_arr).tobytes()).hexdigest()[:12]
    suffix = "" if normalization == "per_record_zscore" else f"_{normalization}"
    cache_fname = f"split_cache_n{n}_{split_hash}{suffix}.npz"
    cache_file = resolved_cache_dir / cache_fname
    ro_input_cache = data_dir / "cache" / cache_fname

    load_target = cache_file if cache_file.exists() else (ro_input_cache if ro_input_cache.exists() else None)
    if load_target is not None:
        if verbose:
            print(f"Loading {n} preprocessed records from cache: {load_target}...")
        with np.load(load_target, allow_pickle=False) as d:
            if strict_cache:
                _validate_loaded_cache(d, load_target, split_df, split_hash, normalization, channel_stats)
            return d["X"].copy(), d["Y"].copy(), d["ecg_ids"].copy()

    t0 = time.time()
    if max_workers is None:
        env_workers = os.environ.get("ECG_IO_WORKERS")
        max_workers = int(env_workers) if env_workers else min(4, max(1, os.cpu_count() or 4))

    if verbose:
        print(f"Loading and preprocessing {n} records (ThreadPool workers={max_workers}, norm={normalization})...")

    df_reset = split_df.copy().reset_index(drop=False)

    def process_item(idx: int):
        row = df_reset.iloc[idx]
        ecg_id = row["ecg_id"]
        rel_path = row["filename_lr"]
        record_path = data_dir / rel_path
        signal, _ = read_wfdb_signal(record_path)
        x = preprocess_ecg_signal(
            signal,
            fs=SAMPLING_RATE,
            normalization=normalization,
            channel_stats=channel_stats,
        )
        y = row["multihot_targets"]
        return idx, x, y, ecg_id

    X = np.empty((n, 12, SIGNAL_LENGTH), dtype=np.float32)
    Y = np.empty((n, NUM_CLASSES), dtype=np.float32)
    ecg_ids = np.empty(n, dtype=np.int64)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for idx, x, y, ecg_id in executor.map(process_item, range(n)):
            X[idx] = x
            Y[idx] = y
            ecg_ids[idx] = ecg_id

    elapsed = time.time() - t0
    if verbose:
        mem_mb = X.nbytes / (1024 * 1024)
        print(f"Preprocessed {n} records in {elapsed:.2f}s ({mem_mb:.1f} MB in RAM).")

    meta_payload = json.dumps(
        {
            "split_hash": split_hash,
            "n": n,
            "norm_mode": normalization,
            "fs": SAMPLING_RATE,
            "signal_length": SIGNAL_LENGTH,
            "pipeline": PIPELINE_SIGNATURE,
            "channel_stats_sha256": _channel_stats_digest(channel_stats),
        },
        sort_keys=True,
    )

    resolved_cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_cache = resolved_cache_dir / f".tmp_{os.getpid()}_{cache_fname}.npz"
    try:
        with open(tmp_cache, "wb") as f:
            np.savez(
                f,
                X=X,
                Y=Y,
                ecg_ids=ecg_ids,
                meta_json=np.array(meta_payload),
            )
            f.flush()
            os.fsync(f.fileno())
        os.replace(str(tmp_cache), str(cache_file))
        if verbose:
            print(f"Saved preprocessed cache to {cache_file}")
    except Exception as e:
        if tmp_cache.exists():
            tmp_cache.unlink()
        raise RuntimeError(f"Failed writing preprocessed cache to {resolved_cache_dir}: {e}") from e

    return X, Y, ecg_ids


__all__ = [
    "PIPELINE_SIGNATURE",
    "TensorMultiLabelDataset",
    "create_train_val_splits_no_test",
    "load_preprocessed_split_arrays",
    "load_ptbxl_multilabel_metadata",
    "preprocess_ecg_signal",
    "read_wfdb_signal",
]
