# Lightweight Anomaly Detection for IoT Edge Devices: Complete Project Rundown

**Question:** What is the smallest intrusion-detection model that still detects IoT attacks acceptably,
and what does it actually cost to run on edge hardware?
**Hardware:** Raspberry Pi 5 (4x Cortex-A76 @ 2.4 GHz, 4 GB RAM), Debian 13, Python 3.13.5.
**Dataset:** CIC-IoT2023 (`MERGED_CSV` release). 45,019,234 flows, 39 features, 34 labels.
**Headline metric:** detection rate (recall on attacks) at a false-positive rate (FPR) of at most 5%.

---

## 0. Results in one minute

| Finding | Number |
|---|---|
| Smallest model reaching a detection rate of 0.80 on **known** attacks | 32-leaf decision tree: **2.8 KB, 16 µs/flow** |
| Best model overall (known attacks) | 50-tree random forest: 0.88, but 27 MB (~10,000x larger) |
| Best detection rate on **unseen** attack categories | 0.63 (random forest). Nothing reaches 0.70 |
| Mirai (unseen) vs Recon/Web/Spoofing (unseen) | ~99% detected vs 19-51% detected |
| Benign-only models (autoencoder, Isolation Forest) on unseen attacks | no better than supervised models (0.50 / 0.44) |
| int8 autoencoder | larger files, 1.4x slower, up to -15 points. Not worth it |
| ONNX runtime vs native scikit-learn | 5-60x faster, but about 8 MB fixed RAM per session |
| 1.5 GHz clock cap | every model 1.58x slower (= clock ratio). Compute-bound, predictable |
| Window-size artefact features (`Number` + 6 derived) | 56-98% of tree importance if left in. Removed |

---

## 1. What we did, phase by phase

| Phase | What | Key outputs |
|---|---|---|
| P1 Environment | venv, hardware profile, pinned versions | `results/hardware.json`, `requirements.txt` |
| P2 Data | inspected 63 raw CSVs, built label map, found and removed artefact features, subsampled, cleaned, built splits A and B | `configs/label_map.yaml`, `results/data_summary.csv`, `NOTES.md` |
| P3 Models | 5 model families, 232 model artefacts (sklearn + ONNX), thresholds on validation benign data | `results/metrics.csv`, `per_category.csv`, `models.csv` |
| P4 Benchmark | every model run 5 times in an isolated, pinned process; plus a 1.5 GHz "budget" run | `results/costs.csv`, `costs_budget.csv` |
| P5 Analysis | Pareto fronts, headline table, per-category table, budget table | `results/figures/*`, `headline.csv` |
| P6 Report | method, results, discussion, limitations, reproduction | `report/*.md` |

Every phase was committed to git. Everything is config-driven (`configs/experiment.yaml`, seed 42) and
reproducible with `make`.

### 1.1 Decisions made along the way (and why)

| Decision | Why |
|---|---|
| Use `MERGED_CSV`, not `CSV/` | `CSV/` has labels only as folder names. `MERGED_CSV` has a `Label` column and the same 39 features |
| Drop 7 features (`Number`, `Tot sum`, `ack/syn/fin/rst_count`, `Tot size`) | `Number` is the extraction window (100 for DDoS/DoS/Mirai, 10 for everything else). The others are exact multiples of it or copies of `AVG`, so they leak the label |
| Benign capped at 200k rows, each attack label at 10k | Fits in 4 GB RAM on the Pi and keeps rare classes represented |
| Thresholds set on **validation benign** scores | Never tuned on test data. Achieved test FPR is 2.0-5.3% for the 5% target |
| Autoencoder trained **on the Pi** | Realistic for edge retraining. Training took 1-3 minutes per architecture |
| ONNX as the primary runtime for **all** families | Common runtime, so cost differences reflect the model, not Python overhead |
| Static int8 (QDQ, Gemm/MatMul only) instead of dynamic int8 | Dynamic int8 gave 97% test FPR and depended on the batch |
| Cooldown target 63 °C (not 55 °C) | Idle temperature is ~60 °C, so 55 °C would have stalled every run |
| Memory budget checked against measured peak RSS | `systemd-run --user MemoryMax` is not enforced on this OS, and fixing that would be a persistent system change |
| Headline levels lowered to 0.40-0.85 | Nothing reaches 0.90 on split A, so the original 0.80-0.99 levels were mostly empty |

### 1.2 Problems hit and how they were fixed

| Problem | Fix |
|---|---|
| Pickled scaler referenced `__main__.signed_log1p` | moved the function to `src/preprocess.py` |
| 9 truncated rows in the raw CSVs crashed pyarrow | `invalid_row_handler` skips and counts them |
| First int8 autoencoder had AUROC 0.33 | quantisation had hit the baked-in log1p/MSE ops. Restricted to Gemm/MatMul |
| LogReg ONNX "Unsupported IR version 14" | built the graph by hand at `ir_version=8` |
| Benchmark resume treated failed runs as done | resume now filters on `status == "ok"` |
| Pareto chart showed sklearn duplicates and overlapping labels | separate ONNX and sklearn views. Label only key front points |
| 88/232 models flagged for >10% spread | ~8% of runs are uniformly 1.35x slower (not thermal or clock related). Reported medians are robust to this. Documented |

---

## 2. Data pipeline

### 2.1 Label mapping (34 raw labels to 8 categories): `src/inspect_data.py`

```python
def categorize(label):
    s = label.strip().lower()
    if "benign" in s:
        return "benign", "Benign"
    rules = [(r"^ddos", "DDoS"), (r"^dos", "DoS"), (r"^mirai", "Mirai"),
             (r"^recon|vulnerabilityscan", "Recon"), (r"spoof", "Spoofing"), (r"brute", "BruteForce")]
    for pat, cat in rules:
        if re.search(pat, s):
            return "attack", cat
    if s in WEB:                      # {sqlinjection, commandinjection, xss, browserhijacking, backdoor_malware, uploading_attack}
        return "attack", "Web"
```

### 2.2 The artefact discovery

On every checked row:
- `Number` is 100 for every DDoS/DoS/Mirai label and 10 for all others.
- `ack_count`, `syn_count`, `fin_count` and `rst_count` each equal the matching flag fraction × `Number`.
- `Tot sum` = `AVG` × `Number`.
- `Tot size` is an exact copy of `AVG`.

A real gateway uses one fixed window, so these columns would not carry class information there.

```yaml
# configs/experiment.yaml
drop_features: [Number, Tot sum, ack_count, syn_count, fin_count, rst_count, Tot size]
```

The dropped columns are kept in the parquet files so the ablation (Section 6.6) can measure their effect.

### 2.3 Splits: `src/data.py`

- **Split A (known attacks):** stratified 60/20/20 by raw label.
- **Split B (unseen attacks):** train on benign + {DDoS, DoS, BruteForce}; test on benign + {Recon, Spoofing, Mirai, Web}.

```python
sb = cfg["data"]["split_b"]
seen, unseen = set(sb["train_categories"]), set(sb["test_categories"])
B = {
    "train": A["train"][(A["train"].y == 0) | A["train"].category.isin(seen)],
    "val":   A["val"][(A["val"].y == 0) | A["val"].category.isin(seen)],
    # unseen categories are never trained on, so all their rows can be used for testing
    "test":  pd.concat([A["test"][A["test"].y == 0], df[df.category.isin(unseen)]]),
}
for part in ("train", "val"):
    assert not (set(B[part].category) & unseen), "unseen categories leaked"
```

| Split | Train | Val | Test |
|---|---|---|---|
| A | 291,520 (120k benign) | 97,174 | 97,174 (40k benign) |
| B | 222,000 (120k benign) | 74,000 | 155,868 (40k benign + 115,868 unseen attacks) |

After cleaning, 485,868 rows remain: 30 inf/NaN rows and 13,580 duplicates were removed.

### 2.4 Scaling (logistic regression and autoencoder only): `src/preprocess.py`

```python
def signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))

def make_scaler():
    """Heavy-tailed flow features: signed log1p then standardize. Fit on train only."""
    return make_pipeline(FunctionTransformer(signed_log1p), StandardScaler())
```

---

## 3. Models and size sweeps

| Family | Trains on | Sweep | # configs |
|---|---|---|---|
| Decision tree | benign + attacks | max_depth 2-20, max_leaf_nodes 4-512, ccp_alpha 1e-5 to 1e-2 | 34 per split |
| Isolation Forest | benign only | n_estimators {5..200} × max_samples {32..256} | 24 (shared by both splits) |
| Autoencoder | benign only | 8-4-8, 16-8-16, 32-16-8-16-32, 64-32-16-32-64; fp32 + int8 | 8 |
| Random forest (baseline) | benign + attacks | n_estimators {5,10,25,50} × max_depth {8,16} | 8 per split |
| Logistic regression (baseline) | benign + attacks | C in {0.01, 1} | 2 per split |

Each sklearn model also gets an ONNX copy, for 232 benchmarked artefacts in total.

### 3.1 Supervised sweep: `src/train_supervised.py`

```python
def configs(cfg, seed):
    m = cfg["models"]
    for d in m["tree"]["max_depth"]:
        yield "tree", f"depth{d:02d}", {"max_depth": d}, DecisionTreeClassifier(max_depth=d, random_state=seed)
    for n in m["tree"]["max_leaf_nodes"]:
        yield "tree", f"leaves{n:03d}", {"max_leaf_nodes": n}, DecisionTreeClassifier(max_leaf_nodes=n, random_state=seed)
    for a in m["tree"]["ccp_alpha"]:
        yield "tree", f"ccp{a:g}", {"ccp_alpha": a}, DecisionTreeClassifier(ccp_alpha=a, random_state=seed)
    ...
    for c in m["logreg"]["C"]:
        yield "logreg", f"C{c:g}", {"C": c}, make_pipeline(make_scaler(), LogisticRegression(C=c, max_iter=2000))
```

### 3.2 Autoencoder with preprocessing baked into the exported model: `src/train_ae.py`

```python
class Scorer(nn.Module):
    """Raw features -> anomaly score. Preprocessing baked in so the artifact is self-contained."""
    def __init__(self, ae, mean, scale):
        super().__init__()
        self.ae = ae
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("scale", torch.tensor(scale, dtype=torch.float32))

    def forward(self, x):
        z = (torch.sign(x) * torch.log1p(torch.abs(x)) - self.mean) / self.scale
        return ((self.ae(z) - z) ** 2).mean(dim=1)          # per-sample reconstruction MSE
```

Training: Adam, lr 1e-3, batch 256, up to 100 epochs, early stopping on benign validation loss
(patience 8). On the Pi:

| Architecture | Params | Epochs | Train time |
|---|---|---|---|
| 8-4-8 | 628 | 58 | 61 s |
| 16-8-16 | 1,352 | 100 | 101 s |
| 32-16-8-16-32 | 3,464 | 100 | 160 s |
| 64-32-16-32-64 | 9,456 | 69 | 115 s |

int8 quantisation (static, per-channel, matrix multiplies only):

```python
quantize_static(src, dst, Reader(), quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                # quantizing the baked-in log1p/standardize/MSE ops destroyed the score (AUROC 0.33)
                op_types_to_quantize=["Gemm", "MatMul"], per_channel=True)
```

### 3.3 ONNX export: `src/export_onnx.py`

Trees, forests and Isolation Forest are exported with `skl2onnx`:

```python
m = to_onnx(est, x0, target_opset=OPSET, options={id(est): {"zipmap": False}})
```

The logistic regression graph is built by hand so that the `signed_log1p` transform is inside the model:

```python
nodes = [
    helper.make_node("Abs", ["x"], ["ax"]),  helper.make_node("Add", ["ax", "one"], ["ax1"]),
    helper.make_node("Log", ["ax1"], ["lg"]), helper.make_node("Sign", ["x"], ["sg"]),
    helper.make_node("Mul", ["sg", "lg"], ["sl"]), helper.make_node("Sub", ["sl", "mean"], ["c0"]),
    helper.make_node("Div", ["c0", "scale"], ["z"]), helper.make_node("MatMul", ["z", "W"], ["zw"]),
    helper.make_node("Add", ["zw", "b"], ["logit"]), helper.make_node("Sigmoid", ["logit"], ["p1"]), ...
]
m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
```

**Parity check:** ONNX and sklearn scores agree exactly (max difference 0.0) for all 136 (model, split) pairs.

---

## 4. Evaluation: thresholds without touching test data (`src/evaluate.py`)

Every model outputs an attack score:
- trees, forests and logistic regression: P(attack)
- Isolation Forest: −`score_samples`
- autoencoder: reconstruction MSE

The threshold is set on validation **benign** scores only.

```python
def threshold_at_fpr(benign_scores, fpr):
    """Smallest threshold t from the data with P(benign score > t) <= fpr."""
    return float(np.quantile(benign_scores, 1.0 - fpr, method="higher"))

thr  = threshold_at_fpr(s_val[y_val == 0], fpr)       # 0.05 and 0.01
pred = (s_test > thr).astype(np.int8)
row[f"recall_fpr{tag}"]   = pred[y_test == 1].mean()   # detection rate
row[f"test_fpr_fpr{tag}"] = pred[y_test == 0].mean()   # achieved FPR (sanity check)
```

Reported per model and split: AUROC; then at each FPR target, recall, achieved test FPR, precision,
macro-F1, and per-category recall.

---

## 5. Cost benchmark (`src/benchmark.py` + `src/bench_worker.py`)

**Protocol:**
- Every measurement runs in a **fresh subprocess**, pinned to core 3 (`taskset -c 3`), with the
  `performance` governor and single-threaded runtimes.
- Each model is run 5 times, in a shuffled order each time. The harness waits for the CPU to cool to
  63 °C or below before each run (at most 60 s).
- The median of the 5 runs is reported. Runs whose spread exceeds 10% are flagged.

```python
# worker: identical imports for every model -> identical RAM baseline
base = maxrss_mb()                       # after imports, before model load
m = load(kind, path)
for r in rows[:warmup]:                  # 200 warm-up samples
    m.score(r)
for i, r in enumerate(rows[warmup:]):    # 5,000 timed batch-1 samples
    t = pc(); m.score(r); lat[i] = pc() - t
...                                      # 40 batches of 256 -> throughput
print(json.dumps({"lat_median_ms": ..., "lat_p95_ms": ..., "batch_throughput_sps": thr,
                  "rss_peak_mb": peak, "rss_delta_mb": peak - base}))
```

```python
# harness: isolation and controls
cmd = ["taskset", "-c", "3", sys.executable, "-m", "src.bench_worker", kind, path, ...]
env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
sudo_write(POLICY / "scaling_governor", "performance")   # restored in finally:
waited = cooldown(63)                                    # wait <= 60 s for <= 63 C
```

Scale: 232 models × 5 repeats = 1,160 runs (~3 h), with 0 failures. The budget run added 232 more runs
at 1.5 GHz (~35 min).

---

## 6. Results

### 6.1 Pareto fronts

Figures (in `results/figures/`):
- `pareto_splitA.png`, `pareto_splitB.png`: main figures (ONNX, FPR 5%)
- `pareto_split{A,B}_fpr1.png`: the same at FPR 1%
- `pareto_split{A,B}_sklearn.png`: native scikit-learn runtime

Each figure has three panels: detection rate vs model size, vs latency, and vs RAM. The black
step line is the Pareto front.

### 6.2 Best per family

| Family | Split A @5% | Split A AUROC | Split B @5% | Split B AUROC | Split A @1% |
|---|---|---|---|---|---|
| Decision tree | 0.870 | 0.966 | 0.520 | 0.804 | 0.796 |
| Isolation Forest | 0.537 | 0.879 | 0.439 | 0.816 | 0.193 |
| Autoencoder (fp32) | 0.759 | 0.926 | 0.503 | 0.856 | 0.594 |
| Random forest | 0.882 | 0.971 | 0.627 | 0.880 | 0.811 |
| Logistic regression | 0.789 | 0.935 | 0.503 | 0.814 | 0.721 |

### 6.3 Headline: smallest configuration meeting a target (ONNX, FPR 5%)

| Split | Target | # meeting | Smallest | Size | Detection | Latency |
|---|---|---|---|---|---|---|
| A | >= 0.70 | 88 | logistic regression C=0.01 | 0.8 KB | 0.789 | 0.031 ms |
| A | >= 0.80 | 64 | **tree, 32 leaves** | **2.8 KB** | 0.801 | 0.016 ms |
| A | >= 0.85 | 44 | tree, ccp_alpha 1e-4 | 9.1 KB | 0.850 | 0.016 ms |
| A | >= 0.90 | 0 | - | | | |
| B | >= 0.50 | 21 | logistic regression C=0.01 | 0.8 KB | 0.503 | 0.031 ms |
| B | >= 0.60 | 4 | random forest 25×d16 | 2.5 MB | 0.618 | 0.022 ms |
| B | >= 0.70 | 0 | - | | | |

### 6.4 Unseen attacks by category (split B, FPR 5%)

| Model | Recon | Web | Spoofing | Mirai | Overall |
|---|---|---|---|---|---|
| Tree (ccp 1e-3) | 0.449 | 0.268 | 0.254 | 0.996 | 0.520 |
| Isolation Forest (100×256) | 0.243 | 0.231 | 0.267 | 0.994 | 0.439 |
| Autoencoder 64-32-16-32-64 | 0.406 | 0.229 | 0.291 | 0.997 | 0.503 |
| Random forest (50×d16) | 0.509 | 0.493 | 0.472 | 1.000 | 0.627 |
| Logistic regression | 0.428 | 0.194 | 0.289 | 0.995 | 0.503 |

### 6.5 Runtime cost (medians, 2.4 GHz)

| Family | Runtime | Latency | Throughput (batch 256) | RAM above baseline | Size |
|---|---|---|---|---|---|
| Tree | ONNX | 0.017 ms | 6.3 M/s | 8.3 MB | 10 KB |
| Tree | sklearn | 0.096 ms | 2.2 M/s | 1.5 MB | 21 KB |
| Random forest | ONNX | 0.021 ms | 0.77 M/s | 15.8 MB | 630 KB |
| Random forest | sklearn | 1.21 ms | 0.15 M/s | 5.8 MB | 1.3 MB |
| Isolation Forest | ONNX | 0.60 ms | 87 k/s | 13.7 MB | 171 KB |
| Logistic regression | ONNX | 0.031 ms | 2.4 M/s | 8.9 MB | 0.8 KB |
| Autoencoder fp32 | ONNX | 0.031-0.036 ms | - | ~9 MB | 4.6-40 KB |

**Simulated budget** (clock capped at 1.5 GHz, latency budget 1 ms per flow):
- Every family was 1.57-1.59x slower.
- Under 4 MB of RAM, only native sklearn models fit. The 512-leaf tree still reaches 0.870 at 0.15 ms.

### 6.6 Artefact ablation (decision tree, detection rate @ FPR 5%)

| max_depth | A without | A with | B without | B with |
|---|---|---|---|---|
| 2 | 0.681 | 0.664 | 0.420 | 0.260 |
| 4 | 0.788 | 0.782 | 0.477 | 0.260 |
| 6 | 0.820 | 0.828 | 0.368 | 0.533 |
| 10 | 0.858 | 0.857 | 0.411 | 0.580 |

When the artefact features are left in, `Number` is the top feature at every depth, and the seven artefact columns
together carry 56-83% of the importance on split A and 93-98% on split B.

### 6.7 int8 autoencoder vs fp32

| Arch | fp32 A / B | int8 A / B | Size fp32 / int8 | Latency fp32 / int8 |
|---|---|---|---|---|
| 16-8-16 | 0.722 / 0.465 | 0.719 / 0.468 | 7.4 / 11.9 KB | 0.031 / 0.043 ms |
| 64-32-16-32-64 | 0.759 / 0.503 | 0.607 / 0.373 | 39.7 / 26.7 KB | 0.036 / 0.052 ms |

---

## 7. Limitations (short)

- One dataset and release, and one choice of held-out categories for split B.
- One random seed, so differences of 1-2 points are not significant.
- The data is subsampled, so precision is optimistic. Recall and FPR do not depend on class balance.
- Costs exclude packet capture and feature extraction.
- Benchmark noise: ~8% of runs are 1.35x slower. Medians are reported.
- The memory cap was simulated from measured peak RSS rather than enforced.

---

## 8. Presentation layout (15 slides, ~15 minutes)

| # | Slide title | Content / visual | Talking points |
|---|---|---|---|
| 1 | **How small can an IoT intrusion detector be?** | Title, name, course (CS529) | One-line question |
| 2 | Problem | Photo or icon of IoT gateway; "no GPU, little RAM, must not cry wolf" | IoT devices can't run heavy IDS; FPR matters because benign traffic dominates |
| 3 | Objective and success criterion | Big text: *Detection rate at FPR ≤ 5%* (1% secondary) | Why recall at fixed FPR rather than accuracy |
| 4 | Dataset: CIC-IoT2023 | Table: 45M flows, 39 features, 34 labels → 7 attack categories + benign | Mention MERGED_CSV vs the paper's 46-feature version |
| 5 | **A trap in the data** | `diagram_artifact.png` | We dropped 7 features. Ablation table (6.6) on a small inset: "with artefacts, the model learns the window size" |
| 6 | Two questions, two splits | `diagram_splits.png` | Split B is the realistic "zero-day" scenario |
| 7 | Models and size sweeps | Table from Section 3: 5 families, 232 artefacts | Tiny to large in every family; supervised vs benign-only |
| 8 | Fair thresholds | Code snippet `threshold_at_fpr` + achieved test FPR 2.0-5.3% | Calibrated on validation benign only; never on test |
| 9 | Measuring cost honestly | Bullet diagram: subprocess → taskset core 3 → performance governor → cooldown → 5 shuffled repeats → median | Why ONNX: removes Python overhead so size differences show |
| 10 | **Result: known attacks** | `pareto_splitA.png` | 2.8 KB tree hits 0.80; forest 10,000x bigger gets +8 points |
| 11 | Headline table | Table 6.3 (highlight 2.8 KB row) | "Smallest model that is good enough" answer |
| 12 | **Result: unseen attacks** | `pareto_splitB.png` + per-category table 6.4 | Nothing > 0.63; Mirai ~99% vs Web/Spoofing ~20-50%; benign-only models don't save us |
| 13 | Where the cost really goes | Table 6.5 (ONNX vs sklearn) + budget finding | Latency: all ~20 µs; RAM: ~8 MB runtime floor; 1.5 GHz → 1.58x; under 4 MB only sklearn fits |
| 14 | Things that didn't work | int8 table (6.7), dynamic int8 97% FPR | Quantisation is for big models; negative results are results |
| 15 | Conclusions, limitations and future work | 3 conclusions + 3 limitations + 3 future items | Tiny trees suffice for known attacks; zero-day low-rate attacks need better features; next: C-compiled tree on an MCU, measure feature extraction, ToN-IoT |

Backup slides: FPR 1% Pareto plots, sklearn Pareto plots, AE training table (3.2), benchmark spread analysis.

**Suggested visual style:** keep the figure colours (tree blue `#2a78d6`, Isolation Forest orange
`#eb6834`, autoencoder green `#1baf7a`, baselines grey) on every slide so the families stay recognisable.

---

## 9. What's in the zip

| Path | Content |
|---|---|
| `PROJECT_RUNDOWN.md` | this file |
| `PLAN.md`, `NOTES.md` | original plan; all data findings and decisions as they happened |
| `report/01-04_*.md` | full written report |
| `configs/` | experiment config (all hyperparameters, seed) and label map |
| `src/` | all pipeline code (see below) |
| `Makefile`, `requirements.txt` | how to run, exact versions |
| `results/*.csv, *.json` | every metric and cost number in this document |
| `results/figures/` | all Pareto figures + the two slide diagrams `diagram_artifact`, `diagram_splits` (PNG + PDF) |

| `src/` file | Role |
|---|---|
| `common.py` | paths, config loading, split loader, CSV upsert |
| `hardware.py` | hardware profile, temperature/frequency readers |
| `inspect_data.py` | raw data inspection, label map |
| `preprocess.py` | signed log1p + StandardScaler |
| `data.py` | sampling, cleaning, splits A/B, scalers |
| `models.py` | model registry and uniform `score()` wrappers (sklearn and ONNX) |
| `evaluate.py` | threshold-at-FPR evaluation, per-category recall |
| `train_supervised.py` | tree / random forest / logistic regression sweeps |
| `train_iforest.py` | Isolation Forest sweep |
| `train_ae.py` | autoencoder training, ONNX export, int8 quantisation |
| `export_onnx.py` | sklearn → ONNX export and parity check |
| `ablation_artifacts.py` | with/without artefact features ablation |
| `bench_worker.py`, `benchmark.py` | isolated cost benchmark and budget mode |
| `pareto.py` | joins, Pareto fronts, figures, headline/budget tables |
| `diagrams.py` | slide diagrams: artefact feature and split layout |

**Reproduce:** `make hardware inspect data train ablation bench bench-budget figures`. The raw data goes
in `data/raw/CICIoT2023/`, and is not included in the zip (it is ~8.7 GB).
