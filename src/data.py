"""Phase 2.3-2.6: subsample, clean, split, scale.

Reads data/raw/ (read-only) and results/raw_label_counts.csv (from src.inspect_data).
Writes data/processed/{splitA,splitB}_{train,val,test}.parquet, features.json,
scalers, and results/data_summary.csv + results/cleaning_log.json.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from src.inspect_data import BAD_ROWS, raw_files, read_labeled
from src.preprocess import make_scaler
from src.common import LABEL_MAP, PROCESSED, RESULTS, ROOT, load_config, seed_everything


def sample_raw(cfg, label_col, labels, rng):
    counts = pd.read_csv(RESULTS / "raw_label_counts.csv").set_index("label")["count"]
    d = cfg["data"]
    frac = {}
    for lab, n in counts.items():
        cap = d["benign_cap"] if labels[lab]["binary"] == "benign" else d["attack_label_cap"]
        frac[lab] = min(1.0, cap * d["oversample_factor"] / n)
    parts = []
    files = raw_files(ROOT / d["raw_dir"])
    for i, f in enumerate(files):
        df = read_labeled(f, label_col)
        keep = rng.random(len(df)) < df["label"].map(frac).to_numpy()
        parts.append(df[keep])
        if (i + 1) % 20 == 0 or i + 1 == len(files):
            print(f"  sampled {i + 1}/{len(files)} files, {sum(map(len, parts)):,} rows kept", flush=True)
    return pd.concat(parts, ignore_index=True)


def clean(df, label_col, cfg, log):
    """Returns (df, used_features, extra_features). Configured drops are excluded from model inputs but
    kept as extra parquet columns for the artifact ablation."""
    feats = [c for c in df.columns if c != label_col]
    drop = [c for c in cfg["data"]["drop_features"] if c in df.columns]
    used = [c for c in feats if c not in drop]
    df[feats] = df[feats].apply(pd.to_numeric, errors="coerce")
    n0 = len(df)
    df = df.replace([np.inf, -np.inf], np.nan)
    log["rows_with_inf_or_nan"] = int(df[feats].isna().any(axis=1).sum())
    df = df.dropna(subset=feats)
    df[feats] = df[feats].astype(np.float32)
    n1 = len(df)
    # dedup on the features models actually see (+label), so no identical input crosses splits
    df = df.drop_duplicates(subset=used + [label_col])
    log["duplicates_dropped_on_used_features"] = n1 - len(df)
    dup_feat = df.duplicated(subset=used, keep=False)
    log["rows_sharing_features_with_different_label"] = int(
        (df[dup_feat].groupby(used, observed=True)[label_col].transform("nunique") > 1).sum()
    ) if dup_feat.any() else 0
    log["rows_before_clean"], log["rows_after_clean"] = n0, len(df)

    const = [c for c in used if df[c].nunique() <= 1]
    log["constant_columns_dropped"] = const
    log["configured_features_dropped"] = drop
    return df.drop(columns=const), [c for c in used if c not in const], drop


def enforce_caps(df, label_col, labels, cfg, rng):
    d = cfg["data"]
    out = []
    for lab, g in df.groupby(label_col):
        cap = d["benign_cap"] if labels[lab]["binary"] == "benign" else d["attack_label_cap"]
        out.append(g.sample(n=cap, random_state=int(rng.integers(1 << 31))) if len(g) > cap else g)
    return pd.concat(out).sample(frac=1.0, random_state=int(rng.integers(1 << 31))).reset_index(drop=True)


def main():
    cfg = load_config()
    seed = cfg["seed"]
    seed_everything(seed)
    rng = np.random.default_rng(seed)
    lm = yaml.safe_load(open(LABEL_MAP))
    labels = lm["labels"]
    label_col = "label"  # read_labeled() always normalizes the label into this column
    log = {}

    print("Sampling raw CSVs ...")
    df = sample_raw(cfg, lm["label_column"], labels, rng)
    print("Cleaning ...")
    log["malformed_rows_skipped"] = dict(BAD_ROWS)
    df, feats, extra = clean(df, label_col, cfg, log)
    df = enforce_caps(df, label_col, labels, cfg, rng)
    df = df.rename(columns={label_col: "raw_label"})
    df["y"] = (df["raw_label"].map(lambda l: labels[l]["binary"]) == "attack").astype(np.int8)
    df["category"] = df["raw_label"].map(lambda l: labels[l]["category"])
    log["final_rows"] = len(df)
    log["n_features"] = len(feats)

    # Split A: stratified 60/20/20 by raw label.
    sa = cfg["data"]["split_a"]
    train, rest = train_test_split(df, train_size=sa["train"], stratify=df["raw_label"], random_state=seed)
    val, test = train_test_split(
        rest, test_size=sa["test"] / (sa["val"] + sa["test"]), stratify=rest["raw_label"], random_state=seed
    )
    A = {"train": train, "val": val, "test": test}

    # Split B: same benign partitions as A; seen attack categories in train/val; unseen in test.
    sb = cfg["data"]["split_b"]
    seen, unseen = set(sb["train_categories"]), set(sb["test_categories"])
    B = {
        "train": A["train"][(A["train"].y == 0) | A["train"].category.isin(seen)],
        "val": A["val"][(A["val"].y == 0) | A["val"].category.isin(seen)],
        # unseen categories are never trained on, so all of their rows can be used for testing
        "test": pd.concat([A["test"][A["test"].y == 0], df[df.category.isin(unseen)]]),
    }

    PROCESSED.mkdir(parents=True, exist_ok=True)
    cols = feats + extra + ["y", "category", "raw_label"]
    summary = []
    for name, parts in (("A", A), ("B", B)):
        for part, d in parts.items():
            d[cols].reset_index(drop=True).to_parquet(PROCESSED / f"split{name}_{part}.parquet")
            for cat, n in d["category"].value_counts().items():
                summary.append({"split": name, "part": part, "category": cat, "count": int(n)})
    (PROCESSED / "features.json").write_text(json.dumps(feats))
    (PROCESSED / "features_dropped.json").write_text(json.dumps(extra))

    # Sanity: category placement for Split B.
    for part in ("train", "val"):
        bad = set(B[part].category) & unseen
        assert not bad, f"unseen categories leaked into split B {part}: {bad}"
    assert not (set(B["test"].category) & seen), "seen categories in split B test"
    # Sanity: no feature-vector overlap between A train and A test (dedup before split).
    log["A_train_test_feature_overlap_rows"] = int(
        A["test"][feats].merge(A["train"][feats].drop_duplicates(), how="inner").shape[0]
    )

    # Scalers fit on train only.
    Xb = A["train"].loc[A["train"].y == 0, feats].to_numpy(np.float32)
    joblib.dump(make_scaler().fit(Xb), PROCESSED / "scaler_benign.joblib")
    for name, parts in (("A", A), ("B", B)):
        joblib.dump(make_scaler().fit(parts["train"][feats].to_numpy(np.float32)), PROCESSED / f"scaler_{name}.joblib")

    sm = pd.DataFrame(summary)
    sm.to_csv(RESULTS / "data_summary.csv", index=False)
    (RESULTS / "cleaning_log.json").write_text(json.dumps(log, indent=2))
    print(json.dumps(log, indent=2))
    print(sm.pivot_table(index="category", columns=["split", "part"], values="count", fill_value=0).to_string())


if __name__ == "__main__":
    main()
