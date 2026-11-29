## 4. Discussion

**The smallest model that is good enough is a very small decision tree.** For attack types present in
training, a 32-leaf tree (2.8 KB, 16 microseconds per flow in ONNX) reaches a detection rate of 0.80 at
FPR 5%. A 9 KB tree reaches 0.85. Spending three to four orders of magnitude more on a random forest
buys at most another 3 points (0.88). Detection quality saturates early in model size, so on an
edge gateway the cost of the detector is not the binding constraint. The flow-feature extraction
(not measured here) almost certainly costs more than scoring.

**Cost axes behave differently.** Model size scales with capacity as expected. Latency does not, once a
deployment runtime is used: every ONNX tree, forest, logistic-regression and autoencoder model scores a flow in
16-52 microseconds. With native scikit-learn, per-call overhead (~0.1 ms) hides all differences between
small models. RAM is dominated by fixed runtime cost (~8 MB per onnxruntime session; ~200 MB for a
Python process with the scientific stack). For the smallest devices the runtime choice matters
more than the model choice. In our budget simulation, only native scikit-learn models fit 4 MB above
the interpreter baseline, while ONNX is 5-60x faster. A C implementation of a 32-leaf tree (a few
dozen comparisons, no runtime) would remove both overheads.

**Unseen attacks remain the hard problem.** Split B shows a gap of 25-35 points against split A for
every family. Mirai's high-rate floods are detected by everything (>= 99%), but Recon, Spoofing and
Web attacks are mostly missed (19-51%) at FPR 5%. The benign-only models, which in principle do not depend
on the attack types seen in training, are not better: the best autoencoder ties logistic regression
(0.50), and Isolation Forest is the weakest family on both splits. These low-rate attacks
generate flow statistics that overlap with benign IoT traffic in this feature space, so no detector
size in our sweep separates them at a low false-positive rate. Random forests generalise best (0.63),
but they need megabytes to do it.

**int8 quantisation is not worth it at this scale.** For MLPs with a few thousand parameters, the
quantise/dequantise overhead outweighs the savings: files grow, latency rises ~1.4x, and the largest
model lost 15 points. Quantisation is a tool for models whose weights dominate cost. Ours do not.

**Dataset artefacts can dominate a model.** With the window-size features included, the extraction
window `Number` is the top feature and the artefact columns carry most of the importance. Because it equals 100 for exactly
the DDoS/DoS/Mirai labels, it inflates or destabilises results depending on which attacks are held
out (Section 3.7). Results on CIC-IoT2023 that include these features partly measure how the dataset
was built.

## 5. Limitations

- **One dataset, one release.** All results are on CIC-IoT2023's `MERGED_CSV` release (39 features,
  not the paper's 46). We did not validate on a second dataset (e.g. ToN-IoT), so the absolute numbers
  may not transfer to other networks.
- **Subsampled and deduplicated.** We used 485,868 of 45M rows (benign capped at 200k, attacks at 10k
  per label). Class balance in the test sets does not reflect real traffic, so precision
  values are optimistic for a deployment where attacks are rare. Detection rate and FPR, the headline
  metrics, do not depend on class balance.
- **Label noise.** 1,051 test rows have identical feature vectors to training rows. Most are DDoS/DoS
  variants of the same flood, and 48 are benign/attack conflicts. They were kept, as irreducible noise.
- **Flow features are given.** Costs exclude packet capture and feature extraction, which on a real
  gateway likely dominate. Latencies are per pre-extracted feature vector.
- **One split B partition.** Only one choice of held-out categories was evaluated. A leave-one-category-out
  protocol would show which categories generalise from which.
- **Benchmark noise.** About 8% of benchmark runs were uniformly ~1.35x slower for their whole
  duration. The cause was not thermal or clock-related, and it is likely process-level placement. We
  report medians of 5 repeats, but 88 of 232 models show >10% spread across repeats, mostly
  microsecond-scale ONNX models where a few microseconds is 10%.
- **Simulated budget is partial.** The clock cap was applied for real (1.5 GHz). The memory cap could
  not be enforced, because the cgroup memory controller is not delegated to user sessions on this
  system, and enabling it would be a persistent system change. RAM budgets were applied to measured
  peak RSS instead, which gives the same pass/fail answer for a process that does not adapt to memory
  pressure.
- **Single seed.** All training used seed 42. Variance across seeds was not measured, so differences of
  one or two points between neighbouring configurations should not be read as significant.

## 6. Future work

- **Remove the runtime.** Compile the chosen tree to C (or to a microcontroller via e.g. emlearn / m2cgen)
  and measure on a much smaller device, such as an ESP32-class MCU, where the 8 MB ONNX session floor
  is impossible.
- **Measure feature extraction.** Benchmark a CICFlowMeter-style extractor on the Pi to get the
  true end-to-end per-flow cost.
- **Better features for low-rate attacks.** Recon, Spoofing and Web attacks need protocol- or
  payload-level signals (e.g. DNS/ARP consistency, HTTP request statistics) that flow statistics lack.
- **Cross-dataset and leave-one-category-out evaluation.** Use ToN-IoT or another dataset, plus all
  seven held-out category partitions, to separate dataset-specific from general findings.
- **Multiple seeds and confidence intervals** for the headline table.
- **Hybrid detector.** A tiny supervised tree for known attacks combined with a benign-only model
  for novelty, with the combined FPR calibrated on validation data.
