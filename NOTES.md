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
_Pending: data/raw/ is empty._
