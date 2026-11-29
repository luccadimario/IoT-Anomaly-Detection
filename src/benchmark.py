"""Phase 4: subprocess-isolated cost benchmark of every registered model.

python -m src.benchmark [--governor performance] [--repeats N] [--only PATTERN]
python -m src.benchmark --budget --max-freq-mhz 1500 --mem-limit-mb 256 --repeats 1   (simulated budget)

Raw runs -> results/costs_raw.csv (resumable). Aggregates -> results/costs.csv
(or results/costs_budget.csv with --budget).
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import MODELS, PROCESSED, RESULTS, ROOT, append_rows, load_config, load_split
from src.hardware import cpu_freq_mhz, cpu_temp_c, governor
from src.models import registry

POLICY = Path("/sys/devices/system/cpu/cpufreq/policy0")
METRICS = ["lat_median_ms", "lat_p95_ms", "lat_mean_ms", "batch_throughput_sps", "rss_peak_mb", "rss_delta_mb",
           "load_ms"]


def sudo_write(path, value):
    subprocess.run(["sudo", "-n", "tee", str(path)], input=str(value), text=True, check=True,
                   stdout=subprocess.DEVNULL)


def cooldown(target_c, max_wait_s=180):
    t0 = time.time()
    while cpu_temp_c() > target_c and time.time() - t0 < max_wait_s:
        time.sleep(2)
    return round(time.time() - t0, 1)


def bench_samples(n):
    p = PROCESSED / "bench_X.npy"
    if not p.exists():
        X, _, _ = load_split("A", "test")
        rng = np.random.default_rng(load_config()["seed"])
        np.save(p, X[rng.permutation(len(X))[:n]])
    return p


def worker_cmd(args, b, kind, path, samples):
    cmd = [sys.executable, "-m", "src.bench_worker", kind, path, str(samples),
           str(b["warmup"]), str(b["n_single"]), str(b["batch_size"]), str(b["n_batches"])]
    if args.mem_limit_mb:
        # transient cgroup scope with a hard memory cap; disappears when the process exits
        cmd = ["systemd-run", "--user", "--scope", "--quiet", "-p", f"MemoryMax={args.mem_limit_mb}M",
               "-p", "MemorySwapMax=0", *cmd]
    return ["taskset", "-c", str(b["core"]), *cmd]


def aggregate(raw, reg):
    g = raw.groupby("model_id")
    out = g[METRICS].median()
    for m in ("lat_median_ms", "batch_throughput_sps", "rss_peak_mb"):
        out[f"{m}_spread"] = (g[m].max() - g[m].min()) / out[m]
    out["n_repeats"] = g.size()
    out["temp_before_c"] = g["temp_before_c"].median()
    out["temp_after_c"] = g["temp_after_c"].median()
    out["freq_after_mhz"] = g["freq_after_mhz"].median()
    out["flag_spread_gt_10pct"] = (out[[c for c in out.columns if c.endswith("_spread")]] > 0.10).any(axis=1)
    out = out.reset_index().merge(reg[["model_id", "family", "path"]], on="model_id")
    out["size_kb"] = [os.path.getsize(ROOT / p) / 1024 for p in out["path"]]
    return out.drop(columns="path")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--governor", default=None, help="set this governor for the run (sudo), restored after")
    ap.add_argument("--repeats", type=int, default=None)
    ap.add_argument("--only", default=None, help="substring filter on model_id")
    ap.add_argument("--budget", action="store_true", help="simulated-budget run (separate output files)")
    ap.add_argument("--max-freq-mhz", type=int, default=None)
    ap.add_argument("--mem-limit-mb", type=int, default=None)
    args = ap.parse_args()

    b = load_config()["benchmark"]
    repeats = args.repeats or b["repeats"]
    tag = "budget" if args.budget else "main"
    raw_path = RESULTS / ("costs_budget_raw.csv" if args.budget else "costs_raw.csv")
    reg = registry()
    if args.only:
        reg = reg[reg.model_id.str.contains(args.only)]
    samples = bench_samples(b["warmup"] + b["n_single"])
    done = set()
    if raw_path.exists():
        r = pd.read_csv(raw_path)
        r = r[r.status == "ok"] if not args.budget else r  # retry failures (budget failures are results)
        done = set(zip(r.model_id, r.repeat))

    old_gov = governor()
    old_max = (POLICY / "scaling_max_freq").read_text().strip()
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    try:
        if args.governor:
            sudo_write(POLICY / "scaling_governor", args.governor)
        if args.max_freq_mhz:
            sudo_write(POLICY / "scaling_max_freq", args.max_freq_mhz * 1000)
        todo = [(rep, r) for rep in range(1, repeats + 1) for r in reg.itertuples()
                if (r.model_id, rep) not in done]
        print(f"[{tag}] governor={governor()} max_freq={int((POLICY / 'scaling_max_freq').read_text()) // 1000}MHz "
              f"models={len(reg)} repeats={repeats} runs_todo={len(todo)}", flush=True)
        t_start = time.time()
        for rep in range(1, repeats + 1):
            batch = [r for rp, r in todo if rp == rep]
            random.Random(rep).shuffle(batch)  # vary order across repeats to decorrelate drift
            for r in batch:
                waited = cooldown(b["cooldown_temp_c"])
                rec = {"model_id": r.model_id, "repeat": rep, "tag": tag, "governor": governor(),
                       "max_freq_mhz": int((POLICY / "scaling_max_freq").read_text()) // 1000,
                       "mem_limit_mb": args.mem_limit_mb or 0, "cooldown_s": waited,
                       "temp_before_c": cpu_temp_c(), "freq_before_mhz": cpu_freq_mhz(b["core"])}
                p = subprocess.run(worker_cmd(args, b, r.kind, r.path, samples), capture_output=True,
                                   text=True, cwd=ROOT, env=env)
                rec.update({"temp_after_c": cpu_temp_c(), "freq_after_mhz": cpu_freq_mhz(b["core"]),
                            "returncode": p.returncode})
                if p.returncode == 0:
                    rec.update(json.loads(p.stdout.strip().splitlines()[-1]))
                    rec["status"] = "ok"
                else:
                    rec["status"] = "failed"
                    rec["error"] = (p.stderr.strip().splitlines() or ["killed"])[-1][:200]
                append_rows(raw_path, [rec], ["model_id", "repeat"])
                n = len(done) + 1
                done.add((r.model_id, rep))
                el = time.time() - t_start
                print(f"[{tag} rep {rep}/{repeats}] {r.model_id:28s} {rec['status']:6s} "
                      f"lat={rec.get('lat_median_ms', float('nan')):.3f}ms "
                      f"ram+={rec.get('rss_delta_mb', float('nan')):.1f}MB "
                      f"T={rec['temp_after_c']:.1f}C", flush=True)
    finally:
        if args.max_freq_mhz:
            sudo_write(POLICY / "scaling_max_freq", old_max)
        if args.governor:
            sudo_write(POLICY / "scaling_governor", old_gov)
        print(f"restored governor={governor()} max_freq={int((POLICY / 'scaling_max_freq').read_text()) // 1000}MHz")

    raw = pd.read_csv(raw_path)
    full_reg = registry()
    if args.budget:
        raw = raw[raw.status == "ok"]
        out = aggregate(raw, full_reg) if len(raw) else pd.DataFrame()
        st = pd.read_csv(raw_path).groupby("model_id")["status"].agg(lambda s: "ok" if (s == "ok").all() else "failed")
        out = st.rename("status").reset_index().merge(out, on="model_id", how="left")
        out.to_csv(RESULTS / "costs_budget.csv", index=False)
    else:
        out = aggregate(raw[raw.status == "ok"], full_reg)
        out.to_csv(RESULTS / "costs.csv", index=False)
        flagged = out[out.flag_spread_gt_10pct]
        print(f"wrote results/costs.csv ({len(out)} models); {len(flagged)} flagged >10% spread: "
              f"{list(flagged.model_id)}")


if __name__ == "__main__":
    main()
