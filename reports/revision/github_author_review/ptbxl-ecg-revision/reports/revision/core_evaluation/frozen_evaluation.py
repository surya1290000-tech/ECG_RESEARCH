"""CPU-only evaluation utilities for authenticated prediction arrays.

This module never loads waveforms or initializes a model. Functions requiring
patient, subgroup, waveform, attention, or hardware inputs accept those inputs
explicitly so callers must supply separately authorized artifacts.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import numpy as np


CLASSES = ("NORM", "STTC", "CD", "MI", "HYP")


def _binary_auc(y, score):
    try:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(y, score))
    except ImportError:
        pass
    y=np.asarray(y,dtype=np.int8);score=np.asarray(score,dtype=float)
    n1=int(y.sum());n0=len(y)-n1
    if n1==0 or n0==0: raise ValueError("AUROC requires positive and negative examples")
    order=np.argsort(score,kind="mergesort")
    ranks=np.empty(len(score),dtype=float);i=0
    while i<len(order):
        j=i+1
        while j<len(order) and score[order[j]]==score[order[i]]: j+=1
        ranks[order[i:j]]=(i+1+j)/2
        i=j
    return float((ranks[y==1].sum()-n1*(n1+1)/2)/(n1*n0))


def _binary_ap(y, score):
    try:
        from sklearn.metrics import average_precision_score
        return float(average_precision_score(y, score))
    except ImportError:
        pass
    y=np.asarray(y,dtype=np.int8);score=np.asarray(score,dtype=float)
    positives=int(y.sum())
    if positives==0: raise ValueError("average precision requires positives")
    order=np.argsort(-score,kind="mergesort")
    tp=fp=0;ap=0.0;i=0
    while i<len(order):
        j=i+1
        while j<len(order) and score[order[j]]==score[order[i]]: j+=1
        group=y[order[i:j]];tp += int(group.sum());fp += len(group)-int(group.sum())
        ap += (int(group.sum())/positives)*(tp/(tp+fp))
        i=j
    return float(ap)


def _arrays(y_true, probs):
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(probs, dtype=np.float64)
    if y.ndim != 2 or p.shape != y.shape or y.shape[1] != 5:
        raise ValueError("targets and probabilities must have matching (n,5) shape")
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("non-finite labels or probabilities")
    if not np.isin(y, (0, 1)).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("labels must be binary and probabilities in [0,1]")
    if not np.all((y.sum(0) > 0) & (y.sum(0) < len(y))):
        raise ValueError("each class requires both positive and negative observations")
    return y, p


def class_metrics(y_true, probs, thresholds):
    y, p = _arrays(y_true, probs)
    th = np.asarray(thresholds, dtype=np.float64)
    if th.shape != (5,) or not np.isfinite(th).all() or ((th < 0) | (th > 1)).any():
        raise ValueError("five finite thresholds in [0,1] required")
    rows = []
    for i, name in enumerate(CLASSES):
        pred = p[:, i] >= th[i]
        yi=y[:,i].astype(bool)
        tp=int(np.sum(yi & pred)); fp=int(np.sum(~yi & pred))
        fn=int(np.sum(yi & ~pred)); tn=int(np.sum(~yi & ~pred))
        rows.append({
            "class": name, "n": len(y), "positives": int(y[:, i].sum()),
            "auroc": _binary_auc(y[:, i], p[:, i]),
            "average_precision": _binary_ap(y[:, i], p[:, i]),
            "sensitivity": float(tp / max(1, tp + fn)),
            "specificity": float(tn / max(1, tn + fp)),
            "precision": float(tp / max(1, tp + fp)),
            "brier": float(np.mean((p[:, i] - y[:, i]) ** 2)),
            "threshold": float(th[i]), "tp": int(tp), "fp": int(fp),
            "tn": int(tn), "fn": int(fn),
        })
    return rows


def fit_f1_thresholds(y_true, probs):
    """Fold-local descriptive thresholds; maximum F1, first grid value wins ties."""
    y,p=_arrays(y_true,probs)
    grid=np.round(np.arange(.05,.951,.01),2)
    chosen=[]
    for j in range(5):
        best_t=float(grid[0]);best_f=-1.0
        for th in grid:
            pred=p[:,j]>=th;actual=y[:,j].astype(bool)
            tp=int(np.sum(pred & actual));fp=int(np.sum(pred & ~actual));fn=int(np.sum(~pred & actual))
            f1=2*tp/max(1,2*tp+fp+fn)
            if f1>best_f:
                best_f=f1;best_t=float(th)
        chosen.append(best_t)
    return np.asarray(chosen)


def fit_fixed_specificity_thresholds(y_true, probs, class_index=4,
                                     targets=(.90,.95,.99)):
    """Fold-local operating points: maximize sensitivity subject to specificity.

    Ties choose the largest threshold. The caller must keep these validation
    thresholds frozen before evaluating any held-out partition.
    """
    y,p=_arrays(y_true,probs)
    if not 0 <= class_index < 5: raise ValueError("class index must be 0..4")
    out=[]
    grid=np.unique(np.r_[np.arange(.001,1,.001),1.0])
    for target in targets:
        best=None
        for th in grid:
            pred=p[:,class_index]>=th;actual=y[:,class_index].astype(bool)
            tp=int(np.sum(pred&actual));fp=int(np.sum(pred&~actual))
            fn=int(np.sum(~pred&actual));tn=int(np.sum(~pred&~actual))
            spec=tn/max(1,tn+fp);sens=tp/max(1,tp+fn)
            if spec+1e-12 >= target:
                candidate=(sens,float(th),spec,tp,fp,fn,tn)
                if best is None or candidate[0]>best[0] or (candidate[0]==best[0] and candidate[1]>best[1]): best=candidate
        if best is None: raise ValueError("no threshold satisfies requested specificity")
        sens,th,spec,tp,fp,fn,tn=best
        out.append({"target_specificity":float(target),"threshold":th,"sensitivity":sens,
                    "specificity":spec,"precision":tp/max(1,tp+fp),"tp":tp,"fp":fp,"fn":fn,"tn":tn})
    return out


def expected_calibration_error(y_true, probs, bins=10):
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.asarray(probs, dtype=float).ravel()
    if y.shape != p.shape or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("finite flattened labels/probabilities of equal length required")
    if bins < 2 or ((p < 0) | (p > 1)).any():
        raise ValueError("invalid bins or probabilities")
    edges = np.linspace(0, 1, bins + 1)
    ids = np.minimum(np.digitize(p, edges[1:-1], right=False), bins - 1)
    ece = 0.0
    table = []
    for b in range(bins):
        mask = ids == b
        if mask.any():
            conf, freq = float(p[mask].mean()), float(y[mask].mean())
            ece += float(mask.mean()) * abs(conf - freq)
            table.append({"bin": b, "n": int(mask.sum()), "confidence": conf,
                          "frequency": freq, "abs_gap": abs(conf - freq)})
        else:
            table.append({"bin": b, "n": 0, "confidence": None,
                          "frequency": None, "abs_gap": None})
    return float(ece), table


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054):
    if n <= 0 or successes < 0 or successes > n:
        raise ValueError("require 0 <= successes <= n and n > 0")
    phat = successes / n
    den = 1 + z*z/n
    center = (phat + z*z/(2*n)) / den
    half = z * np.sqrt(phat*(1-phat)/n + z*z/(4*n*n)) / den
    return float(max(0, center-half)), float(min(1, center+half))


def paired_seed_summary(values_a, values_b, *, confidence=0.95):
    """Paired model differences across seeds; sign is A minus B."""
    a, b = np.asarray(values_a, float), np.asarray(values_b, float)
    if a.ndim != 1 or b.shape != a.shape or len(a) < 2 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("matched finite one-dimensional seed metrics required")
    d = a - b
    se = d.std(ddof=1) / np.sqrt(len(d))
    q = _student_t_critical(confidence, len(d)-1)
    return {"n_seeds": len(d), "sign": "A_minus_B", "mean": float(d.mean()),
            "sd": float(d.std(ddof=1)), "ci_low": float(d.mean()-q*se),
            "ci_high": float(d.mean()+q*se), "differences": d.tolist()}


def _student_t_critical(confidence, df):
    # Two-sided Student-t critical values for common small-sample degrees of
    # freedom; avoids a scipy dependency for this CPU reporting utility.
    table = {
        .90: (6.3138, 2.9200, 2.3534, 2.1318, 2.0150, 1.9432, 1.8946, 1.8595, 1.8331),
        .95: (12.7062, 4.3027, 3.1824, 2.7764, 2.5706, 2.4469, 2.3646, 2.3060, 2.2622),
        .99: (63.6567, 9.9248, 5.8409, 4.6041, 4.0321, 3.7074, 3.4995, 3.3554, 3.2498),
    }
    c = round(float(confidence), 2)
    if c not in table or not 1 <= df <= 9:
        raise ValueError("supported confidence levels are .90/.95/.99 and df 1..9")
    return table[c][df-1]


def patient_cluster_paired_bootstrap(y_true, probs_a, probs_b, patient_ids,
                                    metric="macro_auroc", n_boot=2000, seed=20261208,
                                    thresholds=None, thresholds_b=None):
    """Paired bootstrap by patient clusters; never treats ECGs as independent."""
    y, a = _arrays(y_true, probs_a)
    y2, b = _arrays(y_true, probs_b)
    ids = np.asarray(patient_ids)
    if y2.shape != y.shape or not np.array_equal(y2, y) or ids.shape != (len(y),):
        raise ValueError("paired labels and one patient ID per ECG required")
    if pd_is_missing(ids):
        raise ValueError("patient IDs may not be missing")
    unique, inverse = np.unique(ids, return_inverse=True)
    if len(unique) < 2 or n_boot < 1:
        raise ValueError("at least two patients and one bootstrap replicate required")
    members = [np.flatnonzero(inverse == i) for i in range(len(unique))]

    def score(yy, pp, frozen_thresholds):
        if metric in ("macro_auroc", "macro_ap"):
            fn = _binary_auc if metric == "macro_auroc" else _binary_ap
            return float(np.mean([fn(yy[:, i],pp[:, i]) for i in range(5)]))
        if metric == "macro_f1":
            th = np.full(5, .5) if frozen_thresholds is None else np.asarray(frozen_thresholds, dtype=float)
            if th.shape != (5,): raise ValueError("five F1 thresholds required")
            vals=[]
            for i in range(5):
                actual=yy[:,i].astype(bool); pred=pp[:,i]>=th[i]
                tp=np.sum(actual&pred); fp=np.sum(~actual&pred); fn=np.sum(actual&~pred)
                vals.append(2*tp/max(1,2*tp+fp+fn))
            return float(np.mean(vals))
        raise ValueError("metric must be macro_auroc or macro_ap")

    thresholds_b = thresholds if thresholds_b is None else thresholds_b
    observed = float(score(y, a, thresholds) - score(y, b, thresholds_b))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        sampled = rng.integers(0, len(unique), size=len(unique))
        ix = np.concatenate([members[j] for j in sampled])
        # Degenerate bootstrap draws are skipped and counted, not repaired.
        try:
            draws.append(float(score(y[ix], a[ix], thresholds) - score(y[ix], b[ix], thresholds_b)))
        except ValueError:
            continue
    if len(draws) < max(100, int(.8*n_boot)):
        raise ValueError("too few valid clustered bootstrap replicates")
    lo, hi = np.quantile(draws, [.025, .975])
    return {"metric": metric, "sign": "A_minus_B", "observed": observed,
            "ci_low": float(lo), "ci_high": float(hi), "requested": n_boot,
            "valid": len(draws), "patients": len(unique), "seed": seed}


def pd_is_missing(values):
    # Avoid pandas dependency in the core evaluation utility.
    return np.asarray([x is None or (isinstance(x, float) and np.isnan(x)) for x in values]).any()


def subgroup_metrics(y_true, probs, thresholds, groups: Mapping[str, Sequence]):
    y, p = _arrays(y_true, probs)
    result = []
    for dimension, labels in groups.items():
        labels = np.asarray(labels)
        if labels.shape != (len(y),) or pd_is_missing(labels):
            raise ValueError(f"invalid/missing subgroup labels for {dimension}")
        for value in np.unique(labels):
            ix = labels == value
            if ix.sum() == 0:
                continue
            # Metric may be non-estimable in small groups; report denominators and
            # an explicit status instead of silently excluding them.
            try:
                rows = class_metrics(y[ix], p[ix], thresholds)
                status = "estimable"
            except ValueError:
                rows = []
                status = "insufficient positives/negatives"
            result.append({"dimension": dimension, "group": str(value),
                           "n_ecg": int(ix.sum()), "n_patients": None,
                           "status": status, "class_metrics": rows})
    return result


def attention_entropy(weights, axis=-1):
    w = np.asarray(weights, dtype=float)
    if not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("attention weights must be finite and nonnegative")
    sums = w.sum(axis=axis, keepdims=True)
    if (sums <= 0).any():
        raise ValueError("attention weights must have positive mass")
    q = w / sums
    return -np.sum(np.where(q > 0, q * np.log(np.maximum(q, 1e-300)), 0), axis=axis)


def validate_attention_positions(weights, expected_positions=125):
    w = np.asarray(weights, dtype=float)
    if w.ndim < 1 or w.shape[-1] != expected_positions or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError(f"attention must align to exactly {expected_positions} temporal positions")
    sums = w.sum(axis=-1)
    if (sums <= 0).any():
        raise ValueError("attention rows must have positive mass")
    return {"shape": list(w.shape), "positions": expected_positions,
            "normalized": bool(np.allclose(w / sums[..., None], w, atol=1e-5))}


def perturb_ecg(x, *, kind, severity, rng_seed=0):
    """Deterministic transforms for already-authorized synthetic/ECG arrays."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[0] != 12 or not np.isfinite(x).all():
        raise ValueError("expected finite (12,time) ECG array")
    rng = np.random.default_rng(rng_seed)
    tsec = np.arange(x.shape[1], dtype=np.float32) / 100.0
    if kind == "lead_mask":
        if not 0 <= int(severity) < 12:
            raise ValueError("lead index must be 0..11")
        out = x.copy(); out[int(severity)] = 0
    elif kind == "baseline_wander":
        if severity <= 0: raise ValueError("amplitude must be positive")
        out = x + float(severity)*np.sin(2*np.pi*.2*tsec)[None, :]
    elif kind == "gaussian_snr_db":
        rms = float(np.sqrt(np.mean(x*x)))
        if rms <= 0: raise ValueError("signal RMS must be positive")
        sigma = rms / (10**(float(severity)/20))
        out = x + rng.normal(0, sigma, x.shape).astype(np.float32)
    else:
        raise ValueError("unknown perturbation")
    return out


def validate_batch_schedule(batch_sizes=(1, 16, 32, 64, 128)):
    if not batch_sizes or any(int(x) <= 0 for x in batch_sizes):
        raise ValueError("batch sizes must be positive")
    return tuple(int(x) for x in batch_sizes)


def attention_overlay_figure(signal, attention, *, title="Temporal attention"):
    """Create an explicit 12-lead attention overlay from supplied arrays."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.asarray(signal, dtype=float)
    a = np.asarray(attention, dtype=float).reshape(-1)
    if x.ndim != 2 or x.shape[0] != 12 or not np.isfinite(x).all():
        raise ValueError("signal must be finite (12,time)")
    if len(a) != x.shape[1] or not np.isfinite(a).all() or (a < 0).any() or a.sum() <= 0:
        raise ValueError("attention must be finite nonnegative weights aligned to time")
    a = a / a.max()
    fig, axes = plt.subplots(12, 1, figsize=(12, 15), sharex=True)
    for lead, ax in enumerate(axes):
        ax.plot(x[lead], lw=.65, color="black")
        ax.fill_between(np.arange(len(a)), x[lead].min(), x[lead].max(),
                        where=a >= np.quantile(a, .9), color="tab:red", alpha=.18)
        ax.set_ylabel(str(lead+1), rotation=0, labelpad=12)
    axes[0].set_title(title)
    axes[-1].set_xlabel("100 Hz sample index")
    fig.tight_layout()
    return fig


def parameter_count(model):
    """Count trainable and total parameters without a forward pass."""
    params = list(model.parameters())
    return {"total": sum(int(p.numel()) for p in params),
            "trainable": sum(int(p.numel()) for p in params if p.requires_grad)}


def count_conv_linear_macs(model, *, input_shape=(1, 12, 1000), device="cpu"):
    """Count Conv1d/Linear multiply-accumulates on a synthetic zero input.

    Report as a lower-bound operator count: pooling, normalization, activations,
    residual adds and attention softmax are not counted. FLOPs convention is
    2 x MACs and must be labeled accordingly in results.
    """
    import torch
    dev=torch.device(device)
    if dev.type=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable")
    macs={"value":0}
    handles=[]
    def hook(module, inputs, output):
        if isinstance(module,torch.nn.Conv1d):
            out=output
            macs["value"] += int(out.numel() * (module.in_channels//module.groups) * module.kernel_size[0])
        elif isinstance(module,torch.nn.Linear):
            macs["value"] += int(output.numel() * module.in_features)
    for m in model.modules():
        if isinstance(m,(torch.nn.Conv1d,torch.nn.Linear)): handles.append(m.register_forward_hook(hook))
    try:
        model=model.to(dev).eval()
        with torch.inference_mode(): model(torch.zeros(input_shape,device=dev,dtype=torch.float32))
    finally:
        for h in handles: h.remove()
    return {"conv_linear_macs":macs["value"],"convention":"Conv1d/Linear only; excludes other operators",
            "approx_flops_2_per_mac":2*macs["value"],"synthetic_input_shape":list(input_shape)}


def measure_inference_latency(model, *, batch_sizes=(1, 16, 32, 64, 128),
                              samples=1000, warmup=10, repeats=100, device="cpu"):
    """Synchronized synthetic-shape latency profile; call only in an approved profile.

    This function creates zero-valued synthetic tensors and never reads ECG files.
    It reports per-batch and per-record latency. GPU memory fields are populated
    only when an explicitly selected CUDA device is used.
    """
    import time
    import torch
    if samples <= 0 or warmup < 0 or repeats < 1:
        raise ValueError("invalid profiling dimensions")
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("requested CUDA device is unavailable")
    model = model.to(dev).eval()
    rows = []
    with torch.inference_mode():
        for batch in validate_batch_schedule(batch_sizes):
            x = torch.zeros((batch, 12, samples), dtype=torch.float32, device=dev)
            for _ in range(warmup):
                model(x)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
                torch.cuda.reset_peak_memory_stats(dev)
            timings = []
            for _ in range(repeats):
                if dev.type == "cuda": torch.cuda.synchronize(dev)
                start = time.perf_counter()
                model(x)
                if dev.type == "cuda": torch.cuda.synchronize(dev)
                timings.append(time.perf_counter() - start)
            total = float(np.median(timings))
            rows.append({"batch_size": batch, "median_batch_seconds": total,
                         "median_record_ms": total*1000/batch,
                         "peak_cuda_bytes": int(torch.cuda.max_memory_allocated(dev)) if dev.type == "cuda" else None,
                         "device": str(dev), "warmup": warmup, "repeats": repeats,
                         "boundary": "model forward only; synchronization included"})
    return rows

