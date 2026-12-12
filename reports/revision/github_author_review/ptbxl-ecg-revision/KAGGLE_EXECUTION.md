# Historical execution sequence

The saved guides describe a workflow. The run commands, completion markers, histories and recovered bundle digests establish which jobs finished. A subsequently obtained notebook export contains saved outputs matching all five ablation-wave hashes. Its core cells have no saved execution outputs in that export. A redacted code-only copy is available with the historical guides. The guide text has been condensed here to omit private mount locations, recovery recipes and live launch cells.

| Saved guide | How it relates to the evidence | Training-capable cell (archival only) |
|---|---|---|
| CORE_KAGGLE_CELLS.md | Cells 1–3 prepared the core runtime and paired controls in the documented workflow. The audited core plan lists ten ordered two-run pairs, covering the four models and all five seeds. Each recorded run has 20 epochs. | Core cell 4 is the human gate. Cell 5 dispatches the pair. Cell 6 verifies persistence. |
| PHASE2_3_3_KAGGLE_CELLS.md | Describes the 40-job parent preparation and the normalization-aware runtime. The executed ablations used its common trainer, controls and preprocessing. Its complete proposed schedule was never executed. | Parent cell 5 can dispatch a pair. The completed subset followed the child schedule below. |
| DEADLINE_SCOPE_CELLS.md | The 15-job child selected two stages. Only waves 0–4 completed, one GMP and one fixed-mV Attention run per seed. The run markers, child-plan digest, per-wave bundles and saved commands identify these ten jobs. Weighted BCE in waves 5–7 was cancelled. | Child cell 4 can launch training. Cell 5 handles persistence. |

## Reproduction order

1. Construct the five diagnostic targets from the PTB-XL versioned metadata. Partition by strat_fold. Keep the training and validation records separate, and keep Fold 10 outside the training environment.
2. Apply the assigned preprocessing and use the seed-specific controls. The historical schedule and optimizer settings are recorded in configs/completed_runs.csv. Compare realized control digests with manifests/training_controls.csv. The paired GAP and Attention jobs have matching initial weights for compatible layers and matching epoch batch permutations. The additional attention scorer has its own parameters.
3. In the historical workflow the controller passed the run-specific model, normalization, seed, optimizer settings and paired controls to src/phase2/trainer.py. The trainer saved histories and epoch snapshots, selected by validation macro-AUROC, then determined validation thresholds. The configuration files named APPROVED_CORE retain their historical wording. The study's training authorization is closed.
4. Identify outputs through manifests/checkpoint_bindings.csv. Read the exact epoch-5 GAP/Attention entries separately from the validation-selected entries. A checkpoint file verifies a model identity. It does not establish an independent test result.
5. Review the shared Fold 9 summaries with review_results.py. For an authorized local analysis of saved probabilities, replay_paired_fold9.py uses the original statistical functions. See the README for its input layout.

## Source identity

The following digests identify the historical guides, archived plans and independently recoverable evidence. Guide digests establish the local guide versions only.

- CORE_KAGGLE_CELLS.md — f860f44c7efe2408b6bb0b1fead87bc9b389b41eabaeb5c7a73b02c145d51fc7
- PHASE2_3_3_KAGGLE_CELLS.md — 68d6daa940930a534540bcd3872cfbbe35f7a9bb82b9b9ee0e83957365e54df9
- DEADLINE_SCOPE_CELLS.md — e808b03375e9eb83658686919bf4eab187e1c3f1e876134463bb3d8241c0ff16
- Core plan — f2b3646291f965b13a1694dc28a599dff687ac92e188586635dc4305ae2d9d3e
- Core independent CPU recovery report — b90e40581d8cb290c4c09386649ee75c320c7272a26b5d9ab6bee2eb2147a34a
- Parent ablation plan — b40db9fe662d82ccbfef117db6f156d3a898fd41fc9438c002de273ab9ce3b23
- Child ablation plan — 1b397dbc31297e705e67cc478b163c7b4a17fbb8ff88a0e3be0d081629b94cda
- Child amendment — 5fc2ba3ee9bb954097d1a5ffeab8d798a17c20e5f4bf10b870d3a1a5d07a06e6
- Final ablation wave — 6494da9c11067ea52da248dc895164b33ffe4cfa2fb1c269f5ffc69da56a603b

The recovered core report matched its independently supplied digest. For the ablations, external authentication was author-attested. The first four wave digests matched the final predecessor registry. The final digest was reproduced locally from the preserved bytes and sidecar. An independently supplied final root digest is unavailable.

## Full historical guides

The full saved guide texts are available in [kaggle_historical_guides](kaggle_historical_guides/). Each copy has an archival notice and original SHA-256. A private Kaggle account identifier was replaced by a placeholder where present. They contain historical training and recovery commands and do not authorize execution.

## Recovered notebook export

[Historical redacted notebook](kaggle_historical_guides/ecg_revision_historical_redacted.ipynb) contains the saved source cells with outputs and private Kaggle metadata removed. Its first markdown cell documents the changes and original SHA-256. Do not execute its training, recovery, GPU or inference cells. The original local export includes outputs whose five ablation-wave hashes match the stage-one audit. Core cell execution is not established by those outputs.
