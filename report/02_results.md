## 3. Results

Every number below is regenerated from `results/*.csv` by `make figures` (`python -m src.pareto`). "Detection
rate" is test recall on attack flows at the threshold calibrated on validation benign data for FPR <= 5%.
The thresholds transfer well: achieved test FPR ranges from 2.0% to 5.3% (mean 4.7% on split A,
4.5% on split B) for the 5% target, and 0% to 1.2% for the 1% target.

### 3.1 Accuracy vs. cost (ONNX runtime, Raspberry Pi 5)

![Split A Pareto](../results/figures/pareto_splitA.png)

*Figure 1. Split A (known attacks). Detection rate @ FPR 5% against model size, batch-1 latency and RAM.
The black step line is the Pareto front over all families. Isolation Forest variants are shown as one
point per configuration (model size and latency differ, accuracy is shared by both splits).*

![Split B Pareto](../results/figures/pareto_splitB.png)

*Figure 2. Split B (attack categories unseen in training).*

The same plots at FPR 1% are in `results/figures/pareto_split{A,B}_fpr1.png`, and the native
scikit-learn runtime versions are in `pareto_split{A,B}_sklearn.png`.

**Best result per family** (highest detection rate @ FPR 5% over the sweep):

| Family | Split A | Split A AUROC | Split B | Split B AUROC | Split A @ FPR 1% |
|---|---|---|---|---|---|
| Decision tree | 0.870 | 0.966 | 0.520 | 0.804 | 0.796 |
| Isolation Forest | 0.537 | 0.879 | 0.439 | 0.816 | 0.193 |
| Autoencoder (fp32) | 0.759 | 0.926 | 0.503 | 0.856 | 0.594 |
| Random forest (baseline) | 0.882 | 0.971 | 0.627 | 0.880 | 0.811 |
| Logistic regression (baseline) | 0.789 | 0.935 | 0.503 | 0.814 | 0.721 |

### 3.2 Headline: smallest configuration meeting a detection target

From `results/headline.csv` (ONNX runtime, all families, detection rate @ FPR 5%):

| Split | Target | # configs meeting it | Smallest by size | Size | Its detection rate | Batch-1 latency |
|---|---|---|---|---|---|---|
| A | >= 0.70 | 88 | logistic regression (C=0.01) | 0.8 KB | 0.789 | 0.031 ms |
| A | >= 0.80 | 64 | decision tree, 32 leaves | **2.8 KB** | 0.801 | 0.016 ms |
| A | >= 0.85 | 44 | decision tree, ccp_alpha 1e-4 | 9.1 KB | 0.850 | 0.016 ms |
| A | >= 0.90 | 0 | - | - | - | - |
| B | >= 0.50 | 21 | logistic regression (C=0.01) | 0.8 KB | 0.503 | 0.031 ms |
| B | >= 0.60 | 4 | random forest, 25 trees, depth 16 | 2.5 MB | 0.618 | 0.022 ms |
| B | >= 0.70 | 0 | - | - | - | - |

On known attacks a 2.8 KB decision tree reaches a detection rate of 0.80 (precision 0.97, macro-F1 0.87).
The best model of all, a 50-tree random forest at 0.88, is about 10,000x larger (27 MB). A depth-2 tree (3 internal
nodes, 0.8 KB) still reaches 0.68. On unseen attacks no configuration reaches 0.70, and the gain from
0.8 KB to multi-megabyte forests is only 0.50 to 0.63.

### 3.3 Generalisation to unseen attack categories (split B)

Per-category detection rate @ FPR 5% for the best model of each family on split B
(`results/splitB_per_category.csv`):

| Family (model) | Recon | Web | Spoofing | Mirai | Overall |
|---|---|---|---|---|---|
| Decision tree (ccp 1e-3) | 0.449 | 0.268 | 0.254 | 0.996 | 0.520 |
| Isolation Forest (100 trees, 256 samples) | 0.243 | 0.231 | 0.267 | 0.994 | 0.439 |
| Autoencoder (64-32-16-32-64, fp32) | 0.406 | 0.229 | 0.291 | 0.997 | 0.503 |
| Random forest (50 trees, depth 16) | 0.509 | 0.493 | 0.472 | 1.000 | 0.627 |
| Logistic regression (C=0.01) | 0.428 | 0.194 | 0.289 | 0.995 | 0.503 |

Mirai flood traffic is detected almost perfectly by every family, including those that never saw an
attack. Recon, Web and Spoofing traffic sits close to benign traffic in this feature space. The
benign-only models (Isolation Forest, autoencoder) do not generalise better than the supervised ones:
the autoencoder matches logistic regression, and Isolation Forest is the weakest family overall.

### 3.4 Runtime cost

Median over the sweep, per family and runtime (`results/costs.csv`, 5 repeats, 2.4 GHz, core 3):

| Family | Runtime | Batch-1 latency | Throughput (batch 256) | RAM above baseline | Size |
|---|---|---|---|---|---|
| Decision tree | ONNX | 0.017 ms | 6.3 M samples/s | 8.3 MB | 10 KB |
| Decision tree | scikit-learn | 0.096 ms | 2.2 M samples/s | 1.5 MB | 21 KB |
| Random forest | ONNX | 0.021 ms | 0.77 M samples/s | 15.8 MB | 630 KB |
| Random forest | scikit-learn | 1.21 ms | 0.15 M samples/s | 5.8 MB | 1.3 MB |
| Isolation Forest | ONNX | 0.60 ms | 87 k samples/s | 13.7 MB | 171 KB |
| Isolation Forest | scikit-learn | 2.66 ms | 89 k samples/s | 3.5 MB | 179 KB |
| Logistic regression | ONNX | 0.031 ms | 2.4 M samples/s | 8.9 MB | 0.8 KB |
| Autoencoder | ONNX only | 0.031-0.036 ms (fp32) | - | 8.9-9.4 MB | 4.6-40 KB |

- **Latency** for every tree, forest, logistic and autoencoder model in ONNX is 16-52 microseconds per flow, i.e.
  well over 19,000 flows/s on a single core even for the slowest. Isolation Forest is the exception
  (0.1-5 ms), because its ONNX graph evaluates every tree in full.
- **RAM** is dominated by a fixed onnxruntime session cost of about 8 MB. Model-dependent memory only
  becomes visible for random forests and large Isolation Forests. Native scikit-learn has a smaller
  memory footprint (1-6 MB) but 5-60x higher batch-1 latency, which is per-call Python overhead
  rather than model work.
- **Model size** spans five orders of magnitude (0.8 KB to 27 MB). It is the only cost axis that
  separates the small models clearly.

### 3.5 Simulated constrained device

All 232 models were re-run once with the CPU clock capped at 1.5 GHz (`results/costs_budget.csv`).
Latency rose by a nearly constant factor of 1.57-1.59x for every family, close to the 1.6x clock
ratio, so these workloads are compute-bound and the 2.4 GHz results scale predictably. A per-process
memory cap could not be enforced (Section 5), so RAM budgets were applied to the measured peak RSS
instead. Best fitting model with latency <= 1 ms at 1.5 GHz (`results/budget_summary.csv`):

| RAM budget (above baseline) | Split A best | Split B best |
|---|---|---|
| 4 MB | tree, 512 leaves (sklearn), 0.870 | random forest, 5 trees, depth 8 (sklearn), 0.549 |
| 10 MB | random forest, 5 trees, depth 16 (sklearn), 0.874 | random forest, 10 trees, depth 8 (ONNX), 0.561 |
| 16 MB | same as 10 MB | random forest, 50 trees, depth 8 (ONNX), 0.573 |

Under a 4 MB budget no ONNX model fits, because of the session overhead. The native scikit-learn trees
fit, and still meet the 1 ms budget at 1.5 GHz (0.15 ms).

### 3.6 int8 quantisation of the autoencoder

| Architecture | fp32 recall A / B | int8 recall A / B | fp32 / int8 size | fp32 / int8 latency |
|---|---|---|---|---|
| 8-4-8 | 0.486 / 0.373 | 0.489 / 0.374 | 4.6 / 10.9 KB | 0.032 / 0.043 ms |
| 16-8-16 | 0.722 / 0.465 | 0.719 / 0.468 | 7.4 / 11.9 KB | 0.031 / 0.043 ms |
| 32-16-8-16-32 | 0.700 / 0.477 | 0.696 / 0.456 | 16.3 / 19.2 KB | 0.035 / 0.051 ms |
| 64-32-16-32-64 | 0.759 / 0.503 | 0.607 / 0.373 | 39.7 / 26.7 KB | 0.036 / 0.052 ms |

Static int8 quantisation did not help at this scale. The quantise/dequantise nodes add more bytes than
the int8 weights save for the three smaller networks, single-sample inference is about 1.4x *slower*
(the QDQ graph is not fused into integer kernels on this CPU), and the largest network loses 15 points
of detection rate on split A. The smallest useful fp32 autoencoder (16-8-16, 7.4 KB) is already small.

### 3.7 Ablation: window-size artefact features

Decision trees trained with and without the seven artefact features (`results/ablation_artifacts.csv`):

| max_depth | Split A without | Split A with | Split B without | Split B with |
|---|---|---|---|---|
| 2 | 0.681 | 0.664 | 0.420 | 0.260 |
| 4 | 0.788 | 0.782 | 0.477 | 0.260 |
| 6 | 0.820 | 0.828 | 0.368 | 0.533 |
| 10 | 0.858 | 0.857 | 0.411 | 0.580 |
| 20 | 0.854 | 0.859 | 0.358 | 0.443 |

When the artefacts are available, `Number` (the extraction window size) is the top feature at every depth.
Together, the seven artefact columns carry 56-83% of the tree's feature importance on split A and 93-98% on split B. On split A the
artefacts hardly change the detection rate, because the remaining features carry the same
information. On split B they make results unstable: shallow trees learn "window = 100 means attack",
which catches Mirai and misses everything else (0.26). Deeper trees score higher than without the
artefacts (0.58), but only by exploiting a property of how the dataset was produced, not of the
traffic. Removing the artefacts is therefore necessary for an honest split B result.
