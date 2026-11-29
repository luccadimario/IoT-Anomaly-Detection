"""Phase 2.1/2.2: inspect raw CSVs, count labels, and generate configs/label_map.yaml.

Reads only; never modifies data/raw/.
Outputs: results/raw_label_counts.csv, results/raw_schema.json, configs/label_map.yaml
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import pyarrow.csv as pacsv
import yaml

from src.common import CATEGORIES, LABEL_MAP, RESULTS, ROOT, load_config

WEB = {"sqlinjection", "commandinjection", "xss", "browserhijacking", "backdoor_malware", "uploading_attack"}


def categorize(label):
    """Rule-based mapping raw label -> (binary, category). Returns None if no rule matches."""
    s = label.strip().lower()
    if "benign" in s:
        return "benign", "Benign"
    rules = [
        (r"^ddos", "DDoS"),
        (r"^dos", "DoS"),
        (r"^mirai", "Mirai"),
        (r"^recon|vulnerabilityscan", "Recon"),
        (r"spoof", "Spoofing"),
        (r"brute", "BruteForce"),
    ]
    for pat, cat in rules:
        if re.search(pat, s):
            return "attack", cat
    if s.replace("-", "_") in WEB:
        return "attack", "Web"
    return None


def raw_files(raw_dir):
    files = sorted(Path(raw_dir).rglob("*.csv"))
    if not files:
        sys.exit(f"No CSV files found under {raw_dir}. Place the CIC-IoT2023 CSVs there.")
    return files


def detect_label_column(columns, configured=None):
    if configured:
        return configured
    for c in columns:
        if c.strip().lower() == "label":
            return c
    sys.exit(f"Could not find a label column among: {columns}")


def main():
    cfg = load_config()
    files = raw_files(ROOT / cfg["data"]["raw_dir"])
    head = pd.read_csv(files[0], nrows=2000)
    label_col = detect_label_column(list(head.columns), cfg["data"]["label_column"])

    counts, per_file_rows, schemas = Counter(), {}, set()
    for i, f in enumerate(files):
        cols = tuple(pd.read_csv(f, nrows=0).columns)
        schemas.add(cols)
        t = pacsv.read_csv(f, convert_options=pacsv.ConvertOptions(include_columns=[label_col]))
        vc = t.column(0).value_counts().to_pylist()
        n = 0
        for d in vc:
            counts[d["values"]] += d["counts"]
            n += d["counts"]
        per_file_rows[f.name] = n
        if (i + 1) % 20 == 0 or i + 1 == len(files):
            print(f"  scanned {i + 1}/{len(files)} files, {sum(counts.values()):,} rows so far", flush=True)

    RESULTS.mkdir(exist_ok=True)
    lc = pd.DataFrame(sorted(counts.items(), key=lambda kv: -kv[1]), columns=["label", "count"])
    mapping, unmapped = {}, []
    for lab in lc["label"]:
        m = categorize(lab)
        if m is None:
            unmapped.append(lab)
        else:
            mapping[lab] = {"binary": m[0], "category": m[1]}
    lc["binary"] = lc["label"].map(lambda l: mapping.get(l, {}).get("binary"))
    lc["category"] = lc["label"].map(lambda l: mapping.get(l, {}).get("category"))
    lc.to_csv(RESULTS / "raw_label_counts.csv", index=False)

    schema = {
        "n_files": len(files),
        "n_rows": int(sum(counts.values())),
        "label_column": label_col,
        "n_columns": len(head.columns),
        "n_features": len(head.columns) - 1,
        "columns": list(head.columns),
        "dtypes": {c: str(t) for c, t in head.dtypes.items()},
        "consistent_schema_across_files": len(schemas) == 1,
        "n_labels": len(counts),
    }
    (RESULTS / "raw_schema.json").write_text(json.dumps(schema, indent=2))
    with open(LABEL_MAP, "w") as fh:
        yaml.safe_dump({"label_column": label_col, "labels": mapping}, fh, sort_keys=True)

    pd.set_option("display.width", 140)
    print(f"\n{schema['n_files']} files, {schema['n_rows']:,} rows, {schema['n_features']} features, "
          f"label column '{label_col}', consistent schema: {schema['consistent_schema_across_files']}")
    print("\nPer-label counts and mapping:")
    print(lc.to_string(index=False))
    print("\nPer-category totals:")
    print(lc.groupby("category")["count"].sum().sort_values(ascending=False).to_string())
    missing = set(CATEGORIES) - set(lc["category"].dropna())
    if missing:
        print(f"\nWARNING: categories with no labels: {sorted(missing)}")
    if unmapped:
        print(f"\nERROR: unmapped labels (edit {LABEL_MAP} by hand): {unmapped}")
        sys.exit(1)


if __name__ == "__main__":
    main()
