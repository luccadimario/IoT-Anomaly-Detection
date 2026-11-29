# Lightweight Anomaly Detection for IoT Edge Devices

## 1. Problem and objective

**Problem.** IoT devices and edge gateways lack the compute for heavy intrusion-detection models.
**Objective.** Find the smallest model that reaches acceptable detection quality.
**Acceptable.** Detection rate (recall on attack flows) at a false-positive rate (FPR) of at most 5%,
with macro-F1 reported alongside; FPR <= 1% is a stricter secondary target.
**Deployment assumption.** The detector runs on an edge gateway (a Raspberry Pi 5) and scores
pre-extracted flow-feature vectors. Packet capture and feature extraction are out of scope.

## 2. Method

### 2.1 Dataset

CIC-IoT2023 (UNB Canadian Institute for Cybersecurity), `MERGED_CSV` release: 63 shuffled CSV files,
45,019,234 labelled rows, 39 flow features, 34 labels (benign + 33 attacks). This release differs from
the 46-feature version described in the original paper: it adds `Time_To_Live` and `IGMP` and lacks
`flow_duration`, `Duration`, `Srate`, `Drate`, `urg_count`, `Magnitue`, `Radius`, `Covariance` and
`Weight`. The 33 attacks are grouped into seven categories: DDoS (12 labels), DoS (4), Mirai (3),
Recon (5, incl. VulnerabilityScan), Spoofing (2), Web (6) and BruteForce (1)
(`configs/label_map.yaml`).

### 2.2 Preprocessing

1. **Malformed rows.** Nine truncated rows (one in each of nine files) are skipped.
2. **Removal of extraction artefacts.** `Number` is the size of the packet window the extraction
   script aggregated over: 100 for every DDoS/DoS/Mirai class and 10 for benign and all other classes.
   `ack_count`, `syn_count`, `fin_count`, `rst_count` equal the corresponding flag fraction times `Number`, and
   `Tot sum` equals `AVG` times `Number`, on every checked row; `Tot size` is an exact copy of `AVG`.
   A deployed gateway uses one fixed window, so these seven features would not carry class
   information in practice; they are removed, leaving **32 features**. An ablation (Section 3.x)
   quantifies their effect.
3. **Subsampling.** Stratified per raw label: benign capped at 200k rows, each attack label at 10k
   (small labels kept whole), giving 485,868 rows after cleaning.
4. **Cleaning.** Rows with inf/NaN are dropped (30), and duplicates on the 32 model features + label are
   dropped (13,580). No constant columns remained.
5. **Scaling.** Models that need scaled inputs (autoencoder, logistic regression) use a signed `log1p`
   transform followed by standardisation, fit on training data only (benign training rows for the
   autoencoder). Trees and Isolation Forest use raw features.

### 2.3 Splits

- **Split A (known attacks).** Stratified 60/20/20 train/validation/test by raw label.
- **Split B (unseen attacks).** Train and validation contain benign + {DDoS, DoS, BruteForce} (the
  corresponding rows of split A's train/validation). Test contains split A's benign test rows +
  **all** sampled rows of {Recon, Spoofing, Mirai, Web}, none of which appear in training.
- Benign partitions are identical in both splits, so the unsupervised models (trained on benign
  training rows only) are trained once and evaluated on both splits.

Class counts per split are in `results/data_summary.csv`.

### 2.4 Models and size sweeps

| Family | Trains on | Size sweep |
|---|---|---|
| Decision tree | benign + attack | `max_depth` 2-20; `max_leaf_nodes` 4-512; `ccp_alpha` 1e-5 to 1e-2 (34 configs per split) |
| Isolation Forest | benign only | `n_estimators` {5,10,25,50,100,200} x `max_samples` {32,64,128,256} |
| Autoencoder | benign only | 32-8-4-8-32, 32-16-8-16-32, 32-32-16-8-16-32-32, 32-64-32-16-32-64-32; fp32 and int8 |
| Random forest (baseline) | benign + attack | `n_estimators` {5,10,25,50} x `max_depth` {8,16} |
| Logistic regression (baseline) | benign + attack | C in {0.01, 1} |

The autoencoders are trained on the Pi (PyTorch CPU, Adam, lr 1e-3, batch 256, up to 100 epochs, early
stopping on benign validation reconstruction loss, patience 8). The exported ONNX graph takes raw
features and computes `log1p`, standardisation, the MLP and the per-sample reconstruction MSE, so its
measured cost includes preprocessing. The int8 variants use onnxruntime static post-training
quantisation (QDQ, per-channel) of the matrix multiplies only, calibrated on 2,000 benign training
rows.

All seeds are fixed at 42.

### 2.5 Thresholds and metrics

Each model outputs an attack score (tree/forest/logistic: attack probability; Isolation Forest: negated
`score_samples`; autoencoder: reconstruction MSE). The decision threshold is set on **validation
benign** scores so that validation FPR is at most 5% (and separately 1%). It is never tuned on test
data. Test metrics are detection rate (recall), achieved test FPR, precision and macro-F1 at each
threshold, plus AUROC and per-category recall. Supervised models' natural (argmax) predictions are
recorded separately in `results/native_metrics.csv`.

### 2.6 Deployment runtime

All families are exported to ONNX (scikit-learn models via skl2onnx; the logistic regression graph is
built by hand to include the `log1p` transform) and benchmarked in onnxruntime 1.31.1, single-threaded.
ONNX and scikit-learn scores agree exactly at the 5% operating point for all 136 (model, split)
pairs. Native scikit-learn costs are also measured and reported as a secondary result: per-call
overhead of about 0.1 ms dominates scikit-learn latency regardless of model size, which would hide
the size-cost relationship.

### 2.7 Cost benchmark protocol

- **Hardware.** Raspberry Pi 5 Model B (BCM2712, 4x Cortex-A76 @ 2.4 GHz), 4 GB RAM, Debian 13,
  kernel 6.12.47, Python 3.13.5 (`results/hardware.json`).
- **Isolation.** Every measurement runs in a fresh Python subprocess pinned to core 3 (`taskset -c 3`)
  with the `performance` CPU governor, single-threaded runtimes (`OMP_NUM_THREADS=1`, onnxruntime
  intra/inter-op threads = 1). Every worker imports the same libraries, so the memory baseline is
  identical for all models.
- **Latency.** Batch size 1: 200 warm-up samples, then 5,000 timed samples from split A test.
  Median and p95 are reported. Throughput: 40 batches of 256.
- **Memory.** Peak RSS (`getrusage` max RSS) raw, and minus the RSS after imports and before model
  load (`rss_delta_mb`, the plotted value).
- **Model size.** Serialised file size on disk (ONNX or joblib).
- **Repeats and controls.** 5 repeats; model order is shuffled each repeat. Before each run the
  harness waits until CPU temperature is at most 63 °C (idle is ~60 °C), up to 60 s, and logs
  temperature and frequency before and after the run. The median over repeats is reported, with the
  spread (max - min) / median; spreads above 10% are flagged.
