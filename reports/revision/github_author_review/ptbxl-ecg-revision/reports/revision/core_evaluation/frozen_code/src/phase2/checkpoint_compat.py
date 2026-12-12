"""
Isolated Phase 2 Checkpoint Compatibility, Atomic I/O, Integrity Sidecar, and RNG State Utilities.

Kept isolated in `src/phase2/` so original frozen `src/utils/checkpoint.py` remains untouched
at its verified baseline SHA-256 checksum.
"""

import hashlib
import json
import os
import inspect
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch


def compute_file_sha256(path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file cleanly in 1 MiB streaming chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def write_sha256_sidecar(target_path: str | Path) -> str:
    """Atomically write `<target_path>.sha256` sidecar containing the digest and filename."""
    target = Path(target_path)
    digest = compute_file_sha256(target)
    sidecar = target.with_name(f"{target.name}.sha256")
    tmp = sidecar.with_name(f".tmp_{sidecar.name}.{os.getpid()}")
    tmp.write_text(f"{digest}  {target.name}\n", encoding="utf-8")
    os.replace(str(tmp), str(sidecar))
    return digest


def verify_sha256_sidecar(target_path: str | Path, require_sidecar: bool = True) -> str:
    """
    Verify target_path matches its `<target_path>.sha256` sidecar.
    Raises FileNotFoundError if sidecar missing (when require_sidecar=True) or ValueError on mismatch.
    """
    target = Path(target_path)
    sidecar = target.with_name(f"{target.name}.sha256")
    if not sidecar.is_file():
        if require_sidecar:
            raise FileNotFoundError(f"Missing integrity sidecar for trusted checkpoint: {sidecar}")
        return compute_file_sha256(target)
    line = sidecar.read_text(encoding="utf-8").strip()
    expected = line.split()[0] if line else ""
    actual = compute_file_sha256(target)
    if len(expected) != 64 or actual != expected:
        raise ValueError(
            f"Corrupted or tampered checkpoint checksum mismatch for {target.name}: "
            f"expected={expected}, actual={actual}"
        )
    return actual


def torch_load_compat(
    path: str | Path,
    map_location: Any = "cpu",
    weights_only: Optional[bool] = True,
) -> Any:
    """
    Cross-version PyTorch loader supporting PyTorch <2.6 and >=2.6 (including 2.11+cu130).

    Security Policy:
      - Pure model state_dict files (`best_model.pth`, `epoch_*.pth`, shared init `.pt`)
        MUST load with `weights_only=True` (rejects arbitrary pickle payloads).
      - Full resumable training bundles containing optimizer/scheduler/RNG objects MUST be
        verified first via `load_trusted_resume_bundle(..., weights_only=False)` which checks
        SHA-256 provenance before unpickling.
    """
    p = Path(path)
    if not p.is_file() or p.stat().st_size == 0:
        raise RuntimeError(f"Checkpoint file missing or empty (corrupted): {p}")
    sig = inspect.signature(torch.load)
    try:
        if "weights_only" in sig.parameters and weights_only is not None:
            return torch.load(str(p), map_location=map_location, weights_only=weights_only)
        return torch.load(str(p), map_location=map_location)
    except Exception as exc:
        raise RuntimeError(f"Failed to load checkpoint cleanly ({p.name}): {exc}") from exc


def load_pure_state_dict_secure(path: str | Path, map_location: Any = "cpu") -> Dict[str, Any]:
    """Load pure tensor state_dict strictly with `weights_only=True` (rejects arbitrary pickles)."""
    loaded = torch_load_compat(path, map_location=map_location, weights_only=True)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected pure tensor state_dict dict in {path}, got {type(loaded)}")
    return loaded


def atomic_torch_save(
    obj: Any,
    target_path: str | Path,
    write_sidecar: bool = True,
) -> Path:
    """Atomically write PyTorch artifact via sibling `.tmp` + flush + fsync + `os.replace`."""
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".tmp_{target.name}.{os.getpid()}")
    with open(tmp_path, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(str(tmp_path), str(target))
    if write_sidecar:
        write_sha256_sidecar(target)
    return target


def load_trusted_resume_bundle(
    bundle_path: str | Path,
    map_location: Any = "cpu",
    require_sidecar: bool = True,
) -> Dict[str, Any]:
    """
    Load a trusted internal resumable bundle (`last_checkpoint.pth`) after verifying SHA-256
    integrity sidecar and validating expected keys. Rejects corrupted/unverified files.
    """
    p = Path(bundle_path)
    if not p.is_file() or p.stat().st_size == 0:
        raise RuntimeError(f"Resumable checkpoint missing or empty: {p}")
    verify_sha256_sidecar(p, require_sidecar=require_sidecar)
    ckpt = torch_load_compat(p, map_location=map_location, weights_only=False)
    required_keys = {
        "epoch",
        "model_state_dict",
        "optimizer_state_dict",
        "best_val_macro_auroc",
        "best_epoch",
        "config",
    }
    if not isinstance(ckpt, dict) or not required_keys.issubset(ckpt.keys()):
        missing = sorted(required_keys - set(ckpt.keys())) if isinstance(ckpt, dict) else list(required_keys)
        raise RuntimeError(f"Corrupted resumable bundle schema ({p.name}); missing keys: {missing}")
    return ckpt


def capture_rng_states() -> Dict[str, Any]:
    """Capture Python, NumPy, Torch CPU, and Torch CUDA (if active) RNG states."""
    states: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        states["torch_cuda_current"] = torch.cuda.get_rng_state()
        states["torch_cuda_all"] = torch.cuda.get_rng_state_all()
    return states


def restore_rng_states(states: Dict[str, Any]) -> None:
    """Restore RNG states captured by `capture_rng_states()`."""
    if not states:
        return
    if "python" in states:
        random.setstate(states["python"])
    if "numpy" in states:
        np.random.set_state(states["numpy"])
    if "torch_cpu" in states:
        t_cpu = states["torch_cpu"]
        if isinstance(t_cpu, torch.Tensor):
            t_cpu = t_cpu.cpu()
        torch.set_rng_state(t_cpu)
    if torch.cuda.is_available():
        if "torch_cuda_all" in states:
            torch.cuda.set_rng_state_all(
                [t.cpu() if isinstance(t, torch.Tensor) else t for t in states["torch_cuda_all"]]
            )
        elif "torch_cuda_current" in states:
            t_gpu = states["torch_cuda_current"]
            if isinstance(t_gpu, torch.Tensor):
                t_gpu = t_gpu.cpu()
            torch.cuda.set_rng_state(t_gpu)


def compute_dataset_manifest_digest(
    train_ids: np.ndarray,
    train_y: np.ndarray,
    val_ids: np.ndarray,
    val_y: np.ndarray,
    norm_mode: str,
) -> Dict[str, Any]:
    """Compute compact deterministic dataset manifest digests for resume compatibility verification."""
    return {
        "train_n": int(len(train_ids)),
        "val_n": int(len(val_ids)),
        "train_ids_sha256": hashlib.sha256(np.ascontiguousarray(train_ids).tobytes()).hexdigest(),
        "train_y_sha256": hashlib.sha256(np.ascontiguousarray(train_y).tobytes()).hexdigest(),
        "val_ids_sha256": hashlib.sha256(np.ascontiguousarray(val_ids).tobytes()).hexdigest(),
        "val_y_sha256": hashlib.sha256(np.ascontiguousarray(val_y).tobytes()).hexdigest(),
        "norm_mode": str(norm_mode),
    }
