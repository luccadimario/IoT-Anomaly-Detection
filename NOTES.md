# NOTES

Running log of decisions, discrepancies vs. PLAN.md, and data findings.

## Environment (Phase 1)
- Raspberry Pi 5 Model B, 4 GB, Debian 13 (trixie), kernel 6.12.47, Python 3.13.5. See `results/hardware.json`.
- `tflite-runtime` has no wheel for Python 3.13 / aarch64. Installed `ai-edge-litert` (successor) and
  `onnxruntime`; the autoencoder is deployed as ONNX and scored with onnxruntime (1 thread).
- User decision: autoencoder trained **on the Pi** with PyTorch CPU (~1.2 s/epoch per 100k rows).
- User decisions: headline = recall @ FPR 5%; extras = RF + LogReg baselines and simulated budget;
  no ToN-IoT. Allowed: `taskset -c 3`, `performance` governor during benchmarks (restored afterwards).

## Design choices
- Split B reuses split A's benign train/val/test partitions, so benign-only models (IF, AE) are trained
  once and evaluated on both splits. Split B test uses *all* sampled rows of the unseen categories.
- Supervised models are trained separately per split (`<family>_<split>_<config>`).
- Thresholds: `t = quantile(val benign scores, 1-FPR, method="higher")`, attack if `score > t`. For trees,
  scores are discrete, so achieved FPR can be well below target and very small trees may hit 0 recall at
  the 5%/1% points; their natural-prediction metrics are in `results/native_metrics.csv`.
- Scaling: signed log1p then StandardScaler (heavy-tailed flow features), fit on train only.
  Trees / IF use raw features. The AE ONNX graph contains log1p + scaler + MLP + MSE, so its benchmarked
  cost includes preprocessing.
- int8 AE: onnxruntime static quantization (QDQ) with 2000 benign-train calibration rows. For tiny AEs the
  int8 file is larger than fp32 (Q/DQ metadata overhead).
- Benchmark: fresh subprocess per run, all runtimes imported in every worker (identical RAM baseline);
  `rss_delta_mb` = peak RSS minus RSS after imports (plotted); `rss_peak_mb` = raw. RSS has ~0.25-0.5 MB
  granularity, so tiny models are floored at 0.25 MB on the log axis.
- Categorical colours for the 3 core families + neutral greys for baselines; marker shape as secondary
  encoding (the palette validator could not be run: node is not installed; the 3 slots are the
  documented all-pairs-safe ones).

## Data (Phase 2)
- User provided two downloads: `CSV/` (309 per-class files, labels only via folder name, no label column,
  46,777,006 rows) and `MERGED_CSV/` (63 shuffled files with a `Label` column, 45,019,234 rows). Both have
  the **same 39 features**, which differ from the 46 in the paper/UNB page (adds Time_To_Live, IGMP; lacks
  flow_duration, Duration, Srate, Drate, urg_count, Magnitue, Radius, Covariance, Weight). README_CSV.pdf
  says 'label' column, true only for MERGED_CSV. **Used MERGED_CSV** (explicit labels, documented form);
  `data/raw/CICIoT2023` is a symlink to it (raw data left untouched in place).
- 34 labels, all mapped by rule (configs/label_map.yaml); totals in results/raw_label_counts.csv.
  Imbalance: DDoS 32.5M, DoS 7.7M, Mirai 2.5M, Benign 1.05M, Recon 661k, Spoofing 466k, Web 23.8k, BruteForce 12.5k.
- Malformed (truncated) rows: 1 each in Merged42/44/46-52 (9 total) - skipped. Same issue exists in CSV/.
- **Window-size artifact (dropped):** `Number` is the extraction window (100 for every DDoS/DoS/Mirai class,
  10 for benign and all others, ~99.5%+ of rows). ack/syn/fin/rst_count == flag_fraction * Number and
  Tot sum == AVG * Number on 100% of checked rows; Tot size == AVG exactly. A deployed gateway uses one
  fixed window, so these are dropped from model inputs (kept in parquet; `src/ablation_artifacts.py`
  measures how much they inflate tree accuracy). 32 features remain.
- IAT in this release is a genuine inter-arrival time (benign median ~0.007 s), not the timestamp-like
  leaky IAT reported for the 46-feature release; kept.
- Sample: benign cap 200k, attack cap 10k per raw label (small classes whole) -> 485,868 rows after
  cleaning (30 inf/NaN rows, 13,580 duplicates on model features dropped).
- Identical feature vectors with different labels: 10,010 rows overall; across A train/test 1,051, of which
  only 48 are benign-vs-attack conflicts (the rest are DDoS-x vs DoS-x of the same flood type, which flow
  features cannot distinguish). Treated as irreducible label noise.

## Runtime decision (user, 2026-11-09)
- Native sklearn per-call overhead (~0.097 ms for any tree size) swamped model cost, so **all families are
  also exported to ONNX** (`src/export_onnx.py`, skl2onnx; LogReg graph hand-built because of the log1p
  transformer) and the **primary charts/headline use onnxruntime** for every family. Native sklearn results
  are kept as secondary charts (`*_sklearn.*`). ONNX exports are re-evaluated; on the synthetic smoke test
  recall matched sklearn exactly (tree/RF/IF score diffs <= 1.3e-7).
- RAM: creating an onnxruntime session costs ~8 MB regardless of model (arena disabled; did not change it).
  `rss_delta_mb` therefore has a ~8 MB runtime floor for ONNX models; sklearn models show 0.25-1 MB
  (page granularity). Baseline process RSS with all runtimes imported: ~206 MB.

## Training (Phase 3)
- 232 registered models: 116 native (tree 68, iforest 24, rf 16, logreg 4, plus 8 AE ONNX) and 112 ONNX
  exports; ONNX vs sklearn recall@5% identical on all 136 (model, split) pairs (max abs diff 0.0).
- Overfit trees (depth >= 14) put >1% of val-benign in pure-attack leaves, so recall@FPR1% = 0 (no
  threshold reaches 1% FPR). Real behaviour of unpruned trees, kept.
- int8 AE, first attempt quantized Add/Relu too (incl. baked-in log1p/standardize/MSE): AUROC ~0.34,
  unusable. Fixed by quantizing only Gemm/MatMul (per-channel, static QDQ, 2000 benign calib rows);
  re-quantized from the fp32 exports (`python -m src.train_ae --requantize`). Small AEs now match fp32;
  the largest loses accuracy (64-32-16-32-64: split-B recall@5% 0.503 -> 0.373) because int8 noise is
  comparable to its very small benign reconstruction error.
- Dynamic (weight-only) int8 was tried and rejected: activation scales are computed per batch, so a
  sample's score depends on the batch (7x difference alone vs in a 256 batch) and the val threshold gave
  97% test FPR. Unsuitable for fixed-threshold detection.
- AE 16-8-16 and 32-16-8-16-32 hit the 100-epoch cap (no early stop); 8-4-8 stopped at 58, 64-wide at 69.
- Artifact ablation (results/ablation_artifacts.csv): with the 7 window-size features, `Number` is the
  root/top feature of every tree (38/38) and artifact features carry 63% (A) / 95% (B) of importance.
  Split A recall barely changes (+-2 pts), but split B becomes erratic: depth 10 inflates 0.411 -> 0.580
  (Number=100 flags unseen Mirai floods "for free"), depth 2-3 drops 0.42-0.48 -> 0.26.

## Benchmark (Phase 4)

- 232 models x 5 repeats = 1,160 runs, 0 failures; governor restored to `ondemand` afterwards.
- 88 models are flagged for >10% spread. The cause is not heat or clock: every flagged run was at
  2400 MHz, started at 60-63 C, and the slow runs are spread evenly across time and repeats. About 8%
  of runs (96 of 1,160) are uniformly ~1.35x slower for their whole duration, which looks like a
  per-process effect (memory placement or cache aliasing in a fresh process), not drift. Nearly all
  flagged models are ONNX trees and forests with ~16-25 us latencies, where a few microseconds is
  >10%. One slow run in five does not move the median, which is what we report. Spread values
  are kept in costs.csv. We did not re-run, because a re-run would show the same bimodal pattern.

## Simulated budget (Phase 4b)

- `systemd-run --user --scope -p MemoryMax=...` is silently NOT enforced on this system (a 200 MB
  allocation succeeded under a 64 MB cap): the user systemd instance has no memory controller
  delegated. Enabling delegation is a persistent system change, so we did not do it. The budget run
  applies only the real clock cap (scaling_max_freq 1.5 GHz via sudo, restored afterwards). RAM budgets
  (4/10/16 MB above the import baseline) are checked against the measured peak RSS in `src.pareto`.
- 232/232 runs ok. Latency slowdown is 1.57-1.59x for every family, close to the 1.6x clock ratio.
- Headline levels were lowered to 0.40-0.85: nothing reaches 0.90 on split A or 0.70 on split B.
