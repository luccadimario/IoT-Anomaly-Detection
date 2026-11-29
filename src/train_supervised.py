"""Supervised models: decision-tree size sweep + RF / logistic-regression baselines.

Usage: python -m src.train_supervised [tree|rf|logreg ...]   (default: all)
Each model is trained per split (A and B) on that split's train set.
"""
import sys
import time

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from src.common import MODELS, RESULTS, SPLITS, append_rows, load_config, load_split, seed_everything
from src.preprocess import make_scaler
from src.evaluate import evaluate_model
from src.models import SklearnProba, register


def configs(cfg, seed):
    m = cfg["models"]
    for d in m["tree"]["max_depth"]:
        yield "tree", f"depth{d:02d}", {"max_depth": d}, DecisionTreeClassifier(max_depth=d, random_state=seed)
    for n in m["tree"]["max_leaf_nodes"]:
        yield "tree", f"leaves{n:03d}", {"max_leaf_nodes": n}, DecisionTreeClassifier(max_leaf_nodes=n, random_state=seed)
    for a in m["tree"]["ccp_alpha"]:
        yield "tree", f"ccp{a:g}", {"ccp_alpha": a}, DecisionTreeClassifier(ccp_alpha=a, random_state=seed)
    for n in m["rf"]["n_estimators"]:
        for d in m["rf"]["max_depth"]:
            yield "rf", f"n{n:03d}_d{d:02d}", {"n_estimators": n, "max_depth": d}, RandomForestClassifier(
                n_estimators=n, max_depth=d, random_state=seed, n_jobs=1)
    for c in m["logreg"]["C"]:
        yield "logreg", f"C{c:g}", {"C": c}, make_pipeline(make_scaler(), LogisticRegression(C=c, max_iter=2000))


def size_info(est):
    if isinstance(est, DecisionTreeClassifier):
        return {"n_leaves": int(est.get_n_leaves()), "depth": int(est.get_depth()), "n_nodes": int(est.tree_.node_count)}
    if isinstance(est, RandomForestClassifier):
        return {"n_nodes": int(sum(t.tree_.node_count for t in est.estimators_))}
    return {}


def main(families):
    cfg = load_config()
    seed = cfg["seed"]
    for split in SPLITS:
        Xtr, ytr, _ = load_split(split, "train")
        Xte, yte, _ = load_split(split, "test")
        for fam, tag, params, est in configs(cfg, seed):
            if fam not in families:
                continue
            seed_everything(seed)
            mid = f"{fam}_{split}_{tag}"
            t0 = time.time()
            est.fit(Xtr, ytr)
            train_s = time.time() - t0
            path = MODELS / f"{mid}.joblib"
            joblib.dump(est, path)
            params = {**params, **size_info(est), "train_s": round(train_s, 2)}
            register(mid, fam, "sklearn_proba", path, split, params)
            row = evaluate_model(SklearnProba(path), mid, fam, [split], params)[0]
            native = est.predict(Xte)
            append_rows(RESULTS / "native_metrics.csv", [{
                "model_id": mid, "split": split, "recall": float(native[yte == 1].mean()),
                "fpr": float(native[yte == 0].mean()), "macro_f1": f1_score(yte, native, average="macro")}],
                ["model_id", "split"])
            print(f"{mid:28s} {train_s:6.1f}s  auroc={row['auroc']:.4f}  recall@5%={row['recall_fpr5']:.4f}  "
                  f"recall@1%={row['recall_fpr1']:.4f}  {size_info(est)}", flush=True)


if __name__ == "__main__":
    MODELS.mkdir(exist_ok=True)
    main(set(sys.argv[1:]) or {"tree", "rf", "logreg"})
