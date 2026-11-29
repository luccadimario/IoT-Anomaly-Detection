"""Ablation: how much do the window-size artifact features inflate decision-tree accuracy?

Trains the tree max_depth sweep twice per split: on the model features (main study) and on the model
features + the dropped artifact features. Results -> results/ablation_artifacts.csv (not part of the
main registry/benchmark).
"""
import json

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from src.common import PROCESSED, RESULTS, SPLITS, feature_names, load_config
from src.evaluate import evaluate_scores


def load(split, part, cols):
    df = pd.read_parquet(PROCESSED / f"split{split}_{part}.parquet")
    return df[cols].to_numpy(np.float32), df["y"].to_numpy(np.int8), df["category"].to_numpy(object)


def main():
    cfg = load_config()
    feats = feature_names()
    extra = json.loads((PROCESSED / "features_dropped.json").read_text())
    rows = []
    for split in SPLITS:
        for name, cols in (("without_artifacts", feats), ("with_artifacts", feats + extra)):
            Xtr, ytr, _ = load(split, "train", cols)
            Xv, yv, _ = load(split, "val", cols)
            Xt, yt, ct = load(split, "test", cols)
            for d in cfg["models"]["tree"]["max_depth"]:
                m = DecisionTreeClassifier(max_depth=d, random_state=cfg["seed"]).fit(Xtr, ytr)
                r, _ = evaluate_scores(f"tree_depth{d:02d}", "tree", split, m.predict_proba(Xv)[:, 1], yv,
                                       m.predict_proba(Xt)[:, 1], yt, ct, cfg["eval"]["fpr_targets"], 0.05)
                imp = dict(zip(cols, m.feature_importances_))
                r.update({"features": name, "max_depth": d, "n_leaves": int(m.get_n_leaves()),
                          "artifact_importance": round(sum(imp.get(c, 0) for c in extra), 4),
                          "top_feature": max(imp, key=imp.get)})
                rows.append(r)
            print(f"split {split} {name:18s} " + " ".join(
                f"d{r['max_depth']}:{r['recall_fpr5']:.3f}" for r in rows if r["split"] == split
                and r["features"] == name and r["max_depth"] in (2, 4, 6, 10, 20)), flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "ablation_artifacts.csv", index=False)


if __name__ == "__main__":
    main()
