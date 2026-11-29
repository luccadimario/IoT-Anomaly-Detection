"""Metrics at fixed FPR. Thresholds are chosen on validation benign scores only.

`python -m src.evaluate` re-scores every registered model on both splits and rewrites
results/metrics.csv and results/per_category.csv from the saved artifacts.
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, roc_auc_score

from src.common import CATEGORIES, RESULTS, SPLITS, append_rows, load_config, load_split

METRICS = RESULTS / "metrics.csv"
PER_CAT = RESULTS / "per_category.csv"


def threshold_at_fpr(benign_scores, fpr):
    """Smallest threshold t from the data with P(benign score > t) <= fpr."""
    return float(np.quantile(benign_scores, 1.0 - fpr, method="higher"))


def evaluate_scores(model_id, family, split, s_val, y_val, s_test, y_test, cat_test, fprs, primary):
    row = {"model_id": model_id, "family": family, "split": split,
           "auroc": roc_auc_score(y_test, s_test), "n_test": len(y_test), "n_test_attack": int(y_test.sum())}
    cats = []
    for fpr in fprs:
        tag = f"{round(fpr * 100)}"
        thr = threshold_at_fpr(s_val[y_val == 0], fpr)
        pred = (s_test > thr).astype(np.int8)
        row[f"threshold_fpr{tag}"] = thr
        row[f"recall_fpr{tag}"] = pred[y_test == 1].mean()
        row[f"test_fpr_fpr{tag}"] = pred[y_test == 0].mean()
        row[f"precision_fpr{tag}"] = precision_score(y_test, pred, zero_division=0)
        row[f"macro_f1_fpr{tag}"] = f1_score(y_test, pred, average="macro")
        for c in CATEGORIES:
            m = cat_test == c
            if m.any():
                cats.append({"model_id": model_id, "family": family, "split": split, "fpr_target": fpr,
                             "category": c, "n": int(m.sum()), "recall": float(pred[m].mean())})
    return row, cats


def evaluate_model(model, model_id, family, splits=SPLITS, extra=None):
    """Score a loaded model on val/test of each split and upsert results."""
    cfg = load_config()["eval"]
    rows, cats = [], []
    for sp in splits:
        Xv, yv, _ = load_split(sp, "val")
        Xt, yt, ct = load_split(sp, "test")
        r, c = evaluate_scores(model_id, family, sp, model.score(Xv), yv, model.score(Xt), yt, ct,
                               cfg["fpr_targets"], cfg["primary_fpr"])
        r["params"] = json.dumps(extra or {}, sort_keys=True)
        rows.append(r)
        cats += c
    append_rows(METRICS, rows, ["model_id", "split"])
    append_rows(PER_CAT, cats, ["model_id", "split", "fpr_target", "category"])
    return rows


def main():
    from src.models import load, registry

    reg = registry()
    for i, r in reg.iterrows():
        splits = [r.trained_on] if r.trained_on in SPLITS else SPLITS
        rows = evaluate_model(load(r.kind, r.path), r.model_id, r.family, splits, json.loads(r.params))
        print(f"[{i + 1}/{len(reg)}] {r.model_id}: " +
              ", ".join(f"{x['split']} recall@5%={x['recall_fpr5']:.3f} auroc={x['auroc']:.3f}" for x in rows))


if __name__ == "__main__":
    main()
