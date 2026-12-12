"""
Runtime environment configuration, hardware/process telemetry, WFDB/golden sanity checks,
and read-only historical PTB-XL Train/Val preprocessing parity checks.

Strictly forbids Fold-10 access in all parity/preflight helpers.
"""

import hashlib
import importlib
import os
import random
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import wfdb

from src.phase2.dataset_compat import (
    create_train_val_splits_no_test,
    load_ptbxl_multilabel_metadata,
    preprocess_ecg_signal,
    read_wfdb_signal,
)


def configure_worker_runtime(
    seed: int = 42,
    cpu_threads: int = 2,
    deterministic: bool = True,
) -> torch.device:
    """Configure bounded CPU threads (for 4-core dual-GPU Kaggle hosts) and deterministic RNGs."""
    threads_str = str(max(1, int(cpu_threads)))
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = threads_str

    torch.set_num_threads(max(1, int(cpu_threads)))

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = bool(deterministic)
        torch.backends.cudnn.benchmark = not bool(deterministic)

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_host_memory_gb() -> Dict[str, Optional[float]]:
    """Read host total and available RAM in GiB cleanly across Linux (/proc/meminfo) and Windows."""
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        vals: Dict[str, int] = {}
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split(":")
            if len(parts) == 2:
                k = parts[0].strip()
                num = parts[1].strip().split()[0]
                if num.isdigit():
                    vals[k] = int(num)
        total_kb = vals.get("MemTotal")
        avail_kb = vals.get("MemAvailable", vals.get("MemFree"))
        return {
            "total_gib": round(total_kb / (1024 ** 2), 3) if total_kb else None,
            "available_gib": round(avail_kb / (1024 ** 2), 3) if avail_kb else None,
        }
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return {
                "total_gib": round(stat.ullTotalPhys / (1024 ** 3), 3),
                "available_gib": round(stat.ullAvailPhys / (1024 ** 3), 3),
            }
    except Exception:
        pass
    return {"total_gib": None, "available_gib": None}


def get_process_rss_mb() -> Optional[float]:
    """Read current/peak process RSS in MiB across Linux (/proc/self/status) and Windows."""
    status = Path("/proc/self/status")
    if status.exists():
        for key in ("VmHWM:", "VmRSS:"):
            for line in status.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith(key):
                    toks = line.split()
                    if len(toks) >= 2 and toks[1].isdigit():
                        return round(int(toks[1]) / 1024.0, 2)
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        h_proc = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(h_proc, ctypes.byref(counters), counters.cb):
            return round(counters.PeakWorkingSetSize / (1024.0 ** 2), 2)
    except Exception:
        pass
    return None


def sample_host_cpu_percent(interval_sec: float = 0.0) -> Optional[float]:
    """Sample system-wide host CPU utilization (%) cleanly via psutil or Linux /proc/stat."""
    try:
        import psutil  # type: ignore

        return round(float(psutil.cpu_percent(interval=interval_sec)), 2)
    except Exception:
        pass
    stat_file = Path("/proc/stat")
    if stat_file.exists():
        def _read_cpu():
            parts = stat_file.read_text(encoding="utf-8").splitlines()[0].split()[1:]
            vals = [int(x) for x in parts]
            idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
            total = sum(vals)
            return idle, total

        idle1, tot1 = _read_cpu()
        if interval_sec > 0:
            time.sleep(interval_sec)
        else:
            time.sleep(0.05)
        idle2, tot2 = _read_cpu()
        dt = max(1, tot2 - tot1)
        di = idle2 - idle1
        return round(100.0 * (1.0 - di / float(dt)), 2)
    return None


def get_disk_free_gib(path: str | Path = ".") -> float:
    """Return free disk space in GiB for target path."""
    usage = shutil.disk_usage(str(Path(path).resolve()))
    return round(usage.free / (1024 ** 3), 3)


def query_nvidia_smi() -> List[Dict[str, Any]]:
    """Query live GPU index, temperature (C), utilization (%), memory (MiB), and power draw (W)."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,name,temperature.gpu,utilization.gpu,memory.used,memory.total,power.draw",
        "--format=csv,noheader,nounits",
    ]
    def _num(s: str) -> Any:
        try:
            return float(s)
        except Exception:
            return s

    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=5)
        rows = []
        for ln in out.strip().splitlines():
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) >= 7:
                rows.append(
                    {
                        "gpu_index": int(parts[0]) if parts[0].isdigit() else parts[0],
                        "name": parts[1],
                        "temp_c": _num(parts[2]),
                        "util_pct": _num(parts[3]),
                        "mem_used_mib": _num(parts[4]),
                        "mem_total_mib": _num(parts[5]),
                        "power_w": _num(parts[6]),
                    }
                )
        return rows
    except Exception:
        return []


def collect_dependency_report() -> Dict[str, Any]:
    """Collect installed runtime versions and CUDA specs cleanly."""
    pkgs = ["torch", "numpy", "pandas", "scipy", "sklearn", "wfdb", "matplotlib", "seaborn"]
    versions: Dict[str, str] = {}
    for pkg in pkgs:
        try:
            mod = importlib.import_module(pkg)
            versions[pkg] = str(getattr(mod, "__version__", "unknown"))
        except Exception as e:
            versions[pkg] = f"IMPORT_ERROR: {e}"

    gpus = []
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            gpus.append(
                {
                    "index": i,
                    "name": props.name,
                    "vram_gib": round(props.total_memory / (1024 ** 3), 3),
                    "capability": f"{props.major}.{props.minor}",
                }
            )

    return {
        "python_version": f"{os.sys.version_info.major}.{os.sys.version_info.minor}.{os.sys.version_info.micro}",
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": getattr(torch.version, "cuda", None),
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "gpus": gpus,
        "wfdb_has_read_record": hasattr(wfdb, "read_record"),
        "wfdb_has_rdrecord": hasattr(wfdb, "rdrecord"),
        "wfdb_has_rdsamp": hasattr(wfdb, "rdsamp"),
        "cpu_count": os.cpu_count(),
        "host_memory_gb": get_host_memory_gb(),
        "packages": versions,
    }


def make_synthetic_ecg_waveform(seed: int = 123, n_samples: int = 1000, n_leads: int = 12, fs: int = 100) -> np.ndarray:
    """Create a deterministic smooth synthetic 12-lead ECG-like signal in physical mV units."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, n_samples / float(fs), n_samples, endpoint=False, dtype=np.float64)
    sig = np.zeros((n_samples, n_leads), dtype=np.float64)
    for ch in range(n_leads):
        f_hr = 1.15 + 0.01 * ch
        f_harm = 3.45 + 0.03 * ch
        f_high = 8.0 + 0.5 * (ch % 4)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        sig[:, ch] = (
            0.8 * np.sin(2.0 * np.pi * f_hr * t + phase)
            + 0.35 * np.cos(2.0 * np.pi * f_harm * t + 0.5 * phase)
            + 0.12 * np.sin(2.0 * np.pi * f_high * t)
            + 0.05 * np.sin(2.0 * np.pi * 0.2 * t)
        )
    return sig.astype(np.float32)


def run_synthetic_wfdb_roundtrip_check(atol: float = 1e-4, rtol: float = 0.0) -> Dict[str, Any]:
    """
    Execute non-ECG synthetic (1000, 12) 100 Hz WFDB write/read reconstruction check.
    """
    sig_in = make_synthetic_ecg_waveform(seed=2026).astype(np.float64)
    with tempfile.TemporaryDirectory() as tmpdir:
        rec_name = "synthetic_12lead_test"
        wfdb.wrsamp(
            record_name=rec_name,
            fs=100,
            units=["mV"] * 12,
            sig_name=["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"],
            p_signal=sig_in,
            fmt=["16"] * 12,
            write_dir=tmpdir,
        )
        sig_out, fields = read_wfdb_signal(Path(tmpdir) / rec_name)
    max_err = float(np.max(np.abs(sig_out.astype(np.float64) - sig_in)))
    passed = bool(np.allclose(sig_out.astype(np.float64), sig_in, atol=atol, rtol=rtol))
    return {
        "shape": list(sig_out.shape),
        "fs": fields.get("fs"),
        "max_abs_err": max_err,
        "atol": atol,
        "rtol": rtol,
        "passed": passed,
        "wfdb_api_used": "read_record" if hasattr(wfdb, "read_record") else "rdsamp",
    }


def run_golden_preprocessing_sanity_check() -> Dict[str, Any]:
    """Verify deterministic order-2 Butterworth (0.5-40 Hz) filtfilt and all 3 normalization modes."""
    sig = make_synthetic_ecg_waveform(seed=999)
    out_rec = preprocess_ecg_signal(sig, fs=100, normalization="per_record_zscore")
    assert out_rec.shape == (12, 1000) and out_rec.dtype == np.float32
    lead_means = np.max(np.abs(out_rec.mean(axis=1)))
    lead_stds_err = np.max(np.abs(out_rec.std(axis=1) - 1.0))

    stats = (np.zeros(12, dtype=np.float32), np.ones(12, dtype=np.float32) * 0.5)
    out_ds = preprocess_ecg_signal(sig, fs=100, normalization="dataset_channel_zscore", channel_stats=stats)
    out_mv = preprocess_ecg_signal(sig, fs=100, normalization="fixed_mv")
    ds_ratio_err = float(np.max(np.abs(out_ds - 2.0 * out_mv)))

    return {
        "shape": list(out_rec.shape),
        "per_record_max_abs_mean": float(lead_means),
        "per_record_max_std_err_from_1": float(lead_stds_err),
        "dataset_vs_fixed_mv_scaling_err": ds_ratio_err,
        "deterministic_repeat_diff": float(
            np.max(np.abs(out_rec - preprocess_ecg_signal(sig, fs=100, normalization="per_record_zscore")))
        ),
        "passed": bool(lead_means < 1e-6 and lead_stds_err < 1e-5 and ds_ratio_err < 1e-6),
    }


def verify_historical_cache_parity(
    ptbxl_dir: str | Path,
    cache_path: str | Path,
    split: str = "val",
    sample_limit: Optional[int] = None,
    tol: float = 1e-5,
) -> Dict[str, Any]:
    """
    Independently regenerate signals from raw WFDB `.dat/.hea` files via `read_wfdb_signal` +
    `preprocess_ecg_signal` and compare against a historical `.npz` cache.
    Strictly supports `split='train'` (Folds 1-8) and `split='val'` (Fold 9) ONLY; refuses Fold 10.
    """
    if split not in {"train", "val"}:
        raise ValueError(f"Only 'train' (Folds 1-8) and 'val' (Fold 9) are allowed; got split={split!r}")

    df, _ = load_ptbxl_multilabel_metadata(Path(ptbxl_dir))
    train_df, val_df = create_train_val_splits_no_test(df)
    target_df = train_df if split == "train" else val_df

    cache_file = Path(cache_path)
    cache_sha256 = hashlib.sha256(cache_file.read_bytes()).hexdigest()
    with np.load(cache_file, allow_pickle=False) as cache:
        X_cached = cache["X"]
        Y_cached = cache["Y"]
        ids_cached = cache["ecg_ids"]

    expected_ids = target_df.index.values.astype(np.int64)
    expected_Y = np.stack(target_df["multihot_targets"].values).astype(np.float32)
    ids_ok = bool(np.array_equal(ids_cached.astype(np.int64), expected_ids))
    y_ok = bool(np.array_equal(Y_cached.astype(np.float32), expected_Y))
    patient_count = int(target_df["patient_id"].nunique())

    n_check = len(target_df) if sample_limit is None else min(len(target_df), int(sample_limit))
    reset_df = target_df.reset_index(drop=False)
    max_diff = 0.0
    sum_abs_diff = 0.0
    total_elements = 0
    mismatched_elements = 0
    sample_leads = None
    sample_fs = None
    sample_units = None

    for idx in range(n_check):
        row = reset_df.iloc[idx]
        rec_path = Path(ptbxl_dir) / row["filename_lr"]
        sig, fields = read_wfdb_signal(rec_path)
        if idx == 0:
            sample_leads = fields.get("sig_name")
            sample_fs = fields.get("fs")
            sample_units = fields.get("units")
        proc = preprocess_ecg_signal(sig, fs=100, normalization="per_record_zscore")
        abs_diff = np.abs(proc - X_cached[idx])
        d = float(np.max(abs_diff))
        if d > max_diff:
            max_diff = d
        sum_abs_diff += float(np.sum(abs_diff, dtype=np.float64))
        total_elements += int(abs_diff.size)
        mismatched_elements += int(np.sum(abs_diff > tol))

    mean_diff = sum_abs_diff / max(1, total_elements)
    return {
        "split": split,
        "folds": "1-8" if split == "train" else "9",
        "cache_file": cache_file.name,
        "cache_sha256": cache_sha256,
        "n_regenerated_records": n_check,
        "total_split_records": len(target_df),
        "unique_patients": patient_count,
        "total_elements_compared": total_elements,
        "ids_exact_match": ids_ok,
        "targets_exact_match": y_ok,
        "sample_lead_order": sample_leads,
        "sample_fs": sample_fs,
        "sample_units": sample_units,
        "max_abs_diff": max_diff,
        "mean_abs_diff": mean_diff,
        "mismatched_elements": mismatched_elements,
        "tolerance": tol,
        "wfdb_api_used": "read_record" if hasattr(wfdb, "read_record") else "rdsamp",
        "passed": bool(ids_ok and y_ok and max_diff <= tol and mismatched_elements == 0),
    }


def verify_historical_fold9_cache_parity(
    ptbxl_dir: str | Path,
    val_cache_path: str | Path,
    sample_limit: Optional[int] = None,
    tol: float = 1e-5,
) -> Dict[str, Any]:
    """Alias for Validation Fold-9 parity check (`verify_historical_cache_parity(..., split='val')`)."""
    res = verify_historical_cache_parity(
        ptbxl_dir=ptbxl_dir,
        cache_path=val_cache_path,
        split="val",
        sample_limit=sample_limit,
        tol=tol,
    )
    res["n_checked"] = res["n_regenerated_records"]
    return res
