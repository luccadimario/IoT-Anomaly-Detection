## 7. Reproduction

### Environment

| Item | Version |
|---|---|
| Hardware | Raspberry Pi 5 Model B, BCM2712 4x Cortex-A76 @ 2.4 GHz, 4 GB |
| OS | Debian 13, Linux 6.12.47+rpt-rpi-2712 |
| Python | 3.13.5 (venv at `.venv`) |
| scikit-learn | 1.9.1 |
| PyTorch | 2.15.0+cpu |
| onnx / onnxruntime / skl2onnx | 1.23.2 / 1.31.1 / 1.20.0 |
| numpy / pandas / pyarrow / matplotlib | 2.5.4 / 3.1.1 / 26.0.1 / 3.11.2 |

The full package list is in `requirements.txt`, and the hardware profile is in `results/hardware.json`.

### Data

Place (or symlink) the CIC-IoT2023 `MERGED_CSV` folder at `data/raw/CICIoT2023/`. The raw data is
read-only, and every derived file goes to `data/processed/`.

### Commands

All settings are in `configs/experiment.yaml` (seed 42).

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
make hardware      # results/hardware.json
make inspect       # label counts, schema, configs/label_map.yaml
make data          # splits A/B, scalers -> data/processed/, results/data_summary.csv
make train         # tree, iforest, ae (fp32+int8), rf, logreg, ONNX export + parity check
make ablation      # results/ablation_artifacts.csv
make bench         # needs sudo for the 'performance' governor; ~3 h for 232 models x 5 repeats
make bench-budget  # 1.5 GHz clock cap (sudo), 1 repeat, ~35 min
make figures       # results/figures/*, headline*.csv, splitB_per_category.csv, budget_summary.csv
```

`make bench` is resumable: completed (model, repeat) runs in `results/costs_raw.csv` are skipped.
The governor and maximum frequency are restored when the benchmark exits.

### Outputs

| File | Content |
|---|---|
| `results/models.csv` | registry of all 232 model artefacts (family, runtime, params, path) |
| `results/metrics.csv`, `per_category.csv` | test metrics at FPR 5% and 1%, per split |
| `results/costs_raw.csv`, `costs.csv` | per-run and aggregated benchmark (medians, spreads, flags) |
| `results/costs_budget.csv`, `budget_summary.csv` | simulated budget results |
| `results/headline.csv`, `headline_fpr1.csv`, `headline_sklearn.csv` | smallest config per target |
| `results/joined.csv` | metrics joined with costs, the source for every figure |
| `NOTES.md` | data findings, design decisions and deviations from the plan |
