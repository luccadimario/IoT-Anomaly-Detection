"""One isolated benchmark run. Invoked by src.benchmark in a fresh subprocess.

usage: python -m src.bench_worker <kind> <path> <samples.npy> <warmup> <n_single> <batch> <n_batches>
Prints one JSON line. All runtimes are imported up-front for every model so the
RAM baseline (after imports, before model load) is identical across models.
"""
import json
import resource
import sys
import time

import joblib  # noqa: F401
import numpy as np
import onnxruntime  # noqa: F401
import sklearn.ensemble  # noqa: F401
import sklearn.linear_model  # noqa: F401
import sklearn.tree  # noqa: F401

import src.preprocess  # noqa: F401
from src.models import load


def maxrss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # Linux: KiB


def main():
    kind, path, samples, warmup, n_single, batch, n_batches = sys.argv[1:8]
    warmup, n_single, batch, n_batches = map(int, (warmup, n_single, batch, n_batches))
    X = np.load(samples).astype(np.float32)
    base = maxrss_mb()

    t0 = time.perf_counter()
    m = load(kind, path)
    load_ms = (time.perf_counter() - t0) * 1e3

    rows = [X[i:i + 1] for i in range(warmup + n_single)]
    for r in rows[:warmup]:
        m.score(r)
    lat = np.empty(n_single)
    pc = time.perf_counter_ns
    for i, r in enumerate(rows[warmup:]):
        t = pc()
        m.score(r)
        lat[i] = pc() - t
    lat /= 1e6

    batches = [X[(i * batch) % (len(X) - batch):][:batch] for i in range(n_batches)]
    m.score(batches[0])
    t = time.perf_counter()
    for b in batches:
        m.score(b)
    thr = n_batches * batch / (time.perf_counter() - t)

    peak = maxrss_mb()
    print(json.dumps({
        "lat_median_ms": float(np.median(lat)), "lat_p95_ms": float(np.percentile(lat, 95)),
        "lat_mean_ms": float(lat.mean()), "batch_throughput_sps": thr, "load_ms": load_ms,
        "rss_baseline_mb": base, "rss_peak_mb": peak, "rss_delta_mb": peak - base,
    }))


if __name__ == "__main__":
    main()
