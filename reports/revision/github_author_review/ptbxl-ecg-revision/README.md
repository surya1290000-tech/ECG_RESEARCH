# PTB-XL ECG classification revision

This review copy contains implementation code and Fold 9 validation summaries for a controlled comparison of temporal pooling in multi-label ECG classification. The revised experiments comprise 30 runs across six configurations, five seeds and 20 epochs per run.

## Data and study design

The study uses PTB-XL v1.0.3 at 100 Hz, with 12 leads and 1,000 samples per ECG. The diagnostic label order is NORM, STTC, CD, MI and HYP. Patient-isolated folds 1–8 provide training data, and Fold 9 provides validation data. Checkpoints and class-specific thresholds were selected on Fold 9. Fold 10 is the reserved test partition. The new checkpoints have not been evaluated on it.

The four core configurations are ECGResNet-GAP, ECGResNet-Attention, XResNet1D and InceptionTime1D. Two additional conditions use ECGResNet-GMP and ECGResNet-Attention with fixed-mV preprocessing. Seeds are 42, 123, 2024, 3407 and 7777. Each run used 20 epochs and 21,360 optimizer steps.

Preprocessing uses an order-2, 0.5–40 Hz zero-phase Butterworth filter. The standard condition applies per-record, per-lead Z-score normalization. The fixed-mV condition retains the filtered physical values. The implementations and diagnostic-label construction are in `src/phase2/dataset_compat.py` and `src/data/multilabel_dataset.py`.

PTB-XL files are available under CC BY 4.0. Obtain the data and citation details from [PhysioNet](https://physionet.org/content/ptb-xl/1.0.3/). Waveforms are excluded from this candidate.

## Results and reproducibility

All numerical results supplied here are Fold 9 validation estimates and are affected by checkpoint selection. The selected-checkpoint macro-AUROC mean ± sample SD across seeds is 0.9123 ± 0.0021 for GAP, 0.9116 ± 0.0020 for Attention, 0.9129 ± 0.0009 for XResNet1D, 0.9130 ± 0.0013 for InceptionTime1D, 0.9049 ± 0.0021 for GMP and 0.9313 ± 0.0013 for fixed-mV Attention.

The historical benchmark has separate single-run results and training budgets. Those results must be identified separately from the revised five-seed validation.

- `configs/completed_runs.csv` records the completed runs and optimizer settings.
- `configs/revision_protocol.json` records the partition, class order and threshold policy.
- `manifests/checkpoint_bindings.csv` describes 30 selected and 10 exact epoch-5 checkpoint entries. The matching Fold 9 prediction files are available in `artifacts/fold9_predictions/` and checkpoints are in `artifacts/checkpoints/`. Their SHA-256 values are listed in `artifacts/CHECKPOINTS.sha256` and `manifests/checkpoint_bindings.csv`. Checkpoints are stored as ordinary Git files and add approximately 600 MiB to a full clone. Load checkpoints only from a trusted source.
- `tables/` contains aggregate results, thresholds, training histories and paired statistics.
- `KAGGLE_EXECUTION.md` explains the relationship between historical execution guides and verified run evidence.

Thresholds maximize per-class F1 on Fold 9 over 0.05–0.95 in steps of 0.01. The prediction rule is probability greater than or equal to threshold. Ties keep the first maximum. The fallback is 0.50 for a class without positive validation records.

Run `python review_results.py` to check candidate file hashes and recalculate the bundled five-seed summary from per-seed metrics. The optional `replay_paired_fold9.py` uses the supplied authenticated Fold 9 predictions and requires separately obtained PTB-XL metadata. Use `python replay_paired_fold9.py --help` for its inputs.

The historical training code and controller functions can start training. Their inclusion documents the completed work and grants no current training authorization. All remaining training was cancelled. The recorded software versions and known environment limitations are in `configs/recorded_environments.json`. The code's license and third-party provenance require author review before public release.
