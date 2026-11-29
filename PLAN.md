# Lightweight Anomaly Detection for IoT Edge Devices — Execution Plan

Audience: Claude Code, running directly on the Raspberry Pi.
Goal: find the smallest model that detects IoT attacks with acceptable accuracy, and show the accuracy-vs-cost tradeoff as a Pareto chart.

## 0. Ground rules for Claude Code

- Work only inside the project directory. Never edit raw data; treat `data/raw/` as read-only.
- Do not download datasets. The user places them in `data/raw/`. If they are missing, stop and say what is needed.
- Ask before `sudo`, system-wide installs, changing CPU governor, or anything that persists after the session. Use a venv for Python packages.
- Every experiment is driven by a config file and a fixed seed (default 42). Every run writes results to `results/` as CSV/JSON. Nothing is reported from memory or from console output only.
- Commit after each phase passes its acceptance check.
- If something in this plan contradicts what the data actually looks like (column names, labels, row counts), trust the data, note the discrepancy in `NOTES.md`, and continue.

## 1. Project definition (use this wording in the report)

- **Problem:** IoT devices and edge gateways lack the compute for heavy intrusion detection models.
- **Objective:** find the smallest model that reaches acceptable detection quality.
- **Acceptable:** detection rate (recall) at false-positive rate <= 5%, with macro-F1 reported alongside. Treat FPR <= 1% as a stricter secondary target.
- **Deployment assumption:** the detector runs on an edge gateway (the Pi) scoring pre-extracted flow-feature vectors. Packet capture and flow-feature extraction cost are out of scope and listed as a limitation.

## 2. Phase 1 — Environment and hardware profile

Tasks:
1. Record the Pi model, SoC, RAM, OS and kernel, Python version, CPU governor, and idle temperature into `results/hardware.json`.
2. Create `.venv`, install: numpy, pandas, scikit-learn, psutil, matplotlib, pyarrow, pyyaml, joblib, and `tflite-runtime` (or `onnxruntime` if tflite-runtime has no wheel for this OS). Optional: `emlearn`, `m2cgen`. Pin versions in `requirements.txt`.
3. Decide where the autoencoder is trained (see section 9). Training the autoencoder with full TensorFlow/PyTorch on the Pi may be impractical; the plan allows training elsewhere and copying only the exported artifact to the Pi.

Acceptance: `results/hardware.json` exists; `python -c "import sklearn, psutil"` works in the venv.

## 3. Phase 2 — Data preparation

Primary dataset: CIC-IoT2023 (flow-feature CSVs). Secondary: ToN-IoT network data (cross-dataset check, only if time permits).

Tasks:
1. Inspect the files: row counts, columns, dtypes, label column and label values. Write findings to `NOTES.md`. Do not assume the feature count; read it from the data.
2. Build `configs/label_map.yaml` mapping every raw label to (a) binary class (benign/attack) and (b) one of the attack categories: DDoS, DoS, Recon, Web, BruteForce, Spoofing, Mirai. Print the map and the per-label counts for the user to verify.
3. Clean: drop duplicates, handle inf/NaN, drop constant columns, and drop features that would be expensive or impossible to compute on a gateway if any are identifiable (document each drop).
4. Subsample with stratification so that the Pi can handle it. Target roughly 300k-500k rows total, preserving all attack categories; cap very large classes (DDoS/DoS). Save as parquet in `data/processed/`.
5. Splits (saved to disk so every model sees identical data):
   - **Split A (known attacks):** stratified train/val/test, 60/20/20.
   - **Split B (unseen attacks):** train on benign + {DDoS, DoS, BruteForce}; validate on the same; test on benign + {Recon, Spoofing, Mirai, Web}. Held-out benign for the test set comes from the same benign test portion as Split A.
   - Unsupervised models train on benign rows from the train split only.
6. Fit the scaler (StandardScaler or MinMax) on train only. Save it. Never fit on val/test.

Acceptance: `data/processed/` contains train/val/test files for both splits; a short `results/data_summary.csv` lists class counts per split; no category appears in a split it should not.

## 4. Phase 3 — Models and size sweeps

Each model has a "size knob" sweep so the final chart has curves, not single points. Each configuration gets a unique `model_id`.

| Model | Trains on | Sweep |
|---|---|---|
| Decision tree | benign + attack (supervised) | `max_depth` 2..20, `max_leaf_nodes` 4..512, `ccp_alpha` pruning values; optional int8/fixed-point threshold quantization |
| Isolation Forest | benign only | `n_estimators` in {5, 10, 25, 50, 100, 200}, `max_samples` in {32, 64, 128, 256} |
| Autoencoder | benign only | bottleneck and width variants (e.g. F->16->8->16->F, F->32->16->8->16->32->F, F->8->4->8->F), float32 and int8-quantized |

Optional baselines (only after the three core models work): small Random Forest (accuracy ceiling) and logistic regression (cheap supervised baseline).

Details:
- Unsupervised models produce an anomaly score. Choose the decision threshold on the **validation benign** data so FPR is 5% (also record the 1% threshold). Never choose it on test data.
- The decision tree uses its natural prediction, and additionally its probability output to build an ROC curve.
- Autoencoder: train on benign only with early stopping on validation reconstruction loss. Export to TFLite (int8 via post-training quantization with a representative dataset) or ONNX. If TensorFlow is not installable on the Pi, train on another machine and copy the `.tflite` file plus the scaler.
- Save each trained model to `models/<model_id>.<ext>` and each model's metrics to `results/metrics.csv`.

Metrics per model per split (A and B): detection rate (recall) at FPR 5% and 1%, macro-F1, precision, AUROC, and per-attack-category recall (Split B is the interesting one).

Acceptance: `results/metrics.csv` has one row per (model_id, split) with no NaNs; sanity check passes (e.g., decision tree on Split A is well above chance; unsupervised AUROC > 0.5).

## 5. Phase 4 — Cost benchmark on the Pi

This is the core measurement. Do it carefully and identically for every model.

Protocol:
1. Run each model in a **fresh subprocess** so memory is not polluted by earlier models.
2. Cost metrics:
   - **Model size (KB):** size of the serialized file on disk. For trees, also record compiled C size if `emlearn`/`m2cgen` is used (report separately and label clearly).
   - **Peak RAM (MB):** peak resident memory (`resource.getrusage` max RSS or psutil) during inference, reported both raw and minus the baseline of an empty Python process with the same imports. Record which one is plotted.
   - **Inference latency (ms/sample):** batch size 1, loop over >= 5,000 test samples after 200 warm-up samples. Report median and p95. Also record batch-256 throughput (samples/s).
   - Optional: CPU utilization, energy if a power meter is available.
3. Control conditions: run with the same CPU governor, pin to a single core (`taskset -c 3` or similar, after asking the user), let the Pi cool to a stable temperature before starting, and log CPU temperature and frequency before and after each run. Repeat each benchmark 5 times; report the median and spread.
4. Optional **simulated budget** (also useful if the user wants to show "what if the device were weaker"): run the same inference under constrained memory (cgroup/`ulimit -v`, ask first) and a lower CPU frequency; record which models still run and how latency scales.
5. Results go to `results/costs.csv` keyed by `model_id`.

Acceptance: every model_id in `metrics.csv` has a matching row in `costs.csv`; repeated runs agree within a reasonable margin (flag any with >10% spread).

## 6. Phase 5 — Analysis and the Pareto chart

1. Join `metrics.csv` and `costs.csv`.
2. For each cost axis (model size, latency, peak RAM) plot detection rate (y) against cost (x), one color per model family, one point per configuration. Do one chart for Split A and one for Split B.
3. Compute and highlight the **Pareto front** (points not dominated on both axes) and draw it as a step line.
4. Produce a summary table: for each acceptability threshold (e.g. detection rate >= 90% at FPR 5%), the **smallest/fastest configuration that meets it**, per model family and overall. This table is the headline answer to the objective.
5. Add the per-attack-category recall table for Split B, to show where the tree degrades on unseen attacks and where the unsupervised models hold up.
6. Use log scale on the cost axis if values span orders of magnitude. Label axes with units. Save figures as PNG and PDF in `results/figures/`.

Acceptance: figures regenerate from CSVs with a single command (`make figures` or `python -m src.plot`); no hand-edited numbers.

## 7. Phase 6 — Report materials

Generate, in `report/`:
- Method summary (dataset, preprocessing, splits, models, sweeps, metrics, benchmark protocol, hardware).
- Results section with the figures and tables above.
- Discussion: contributions, which model wins on known attacks vs. unseen attacks, the cost of unsupervised detection, practical recommendation per hardware budget.
- Limitations: offline evaluation on pre-extracted features, flow-feature extraction cost not measured, one primary dataset, lab-generated traffic, quantization applied post-hoc, benchmark on a single Pi model.
- Future work: on-device streaming detection, feature-extraction cost, federated or online learning, more devices, adversarial robustness.
- A reproduction section listing exact commands and versions.

## 8. Suggested repository layout

```
iot-lightweight-ids/
  PLAN.md  NOTES.md  requirements.txt  Makefile
  configs/        # label_map.yaml, experiment.yaml
  data/raw/       # user-provided, read-only
  data/processed/
  models/
  results/        # hardware.json, metrics.csv, costs.csv, figures/
  src/
    data.py       # load, clean, split, scale
    train_tree.py  train_iforest.py  train_ae.py
    evaluate.py   # metrics at fixed FPR
    benchmark.py  # subprocess-isolated cost measurement
    pareto.py     # joins, front, plots
  report/
```

## 9. Open decisions to confirm with the user before Phase 3

1. **Pi model and RAM** (determines subsample size and whether training on-device is feasible).
2. **Where the autoencoder is trained:** on the Pi (slow, may need a tiny model) or on a laptop with only the exported artifact copied to the Pi. Recommended: train elsewhere, benchmark on the Pi.
3. **Acceptability threshold:** confirm recall at FPR 5% (default) or a different target.
4. **Whether to include the ToN-IoT cross-dataset check** and the optional baselines.
5. **Whether the user wants the simulated-budget experiment** in addition to the real Pi.

## 10. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Heavy class imbalance (DDoS/DoS dominate) | Stratified sampling with per-class caps; report macro-F1 and per-category recall |
| Data leakage (scaler/threshold fit on test; duplicate flows across splits) | Fit on train only, deduplicate before splitting, tune thresholds on validation |
| Autoencoder cannot run on the Pi | Train elsewhere, deploy `.tflite`/ONNX with a small runtime |
| Noisy timing on the Pi | Subprocess isolation, warm-up, pinning, cool-down, 5 repeats, median and p95 |
| Tree trivially wins on known attacks | Split B (unseen attacks) and the optional supervised baselines make the comparison fair |
| Time overrun | Phase order is priority order: a working tree + Isolation Forest + Pareto chart is the minimum deliverable; autoencoder, Split B and ToN-IoT are layered on after |

## 11. Definition of done

- `metrics.csv`, `costs.csv`, and the Pareto charts (Split A and B) generated reproducibly from code.
- Headline table: smallest configuration meeting the accuracy threshold, per model family.
- Report text drafted with contributions, limitations and future work.
- Everything committed, with exact commands to reproduce.
