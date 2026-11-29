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
    files = sorted(Path(raw_dir).rglob("*.csv", recurse_symlinks=True))
    if not files:
        sys.exit(f"No CSV files found under {raw_dir}. Place the CIC-IoT2023 CSVs there.")
    return files


FOLDER = "__folder__"  # sentinel: label = name of the file's parent directory


def detect_label_column(columns, configured=None):
    if configured:
        return configured
    for c in columns:
        if c.strip().lower() == "label":
            return c
    print("No label column in CSVs -> using the parent folder name as the label.")
    return FOLDER


BAD_ROWS = Counter()  # malformed (truncated) rows skipped per file


def _skipper(f):
    def handler(row):
        BAD_ROWS[str(f)] += 1
        return "skip"
    return handler


def read_labeled(f, label_col):
    """Read a raw CSV (skipping malformed rows) and return it with a 'label' column."""
    df = pacsv.read_csv(f, parse_options=pacsv.ParseOptions(invalid_row_handler=_skipper(f))).to_pandas()
    if label_col == FOLDER:
        df["label"] = Path(f).parent.name
    elif label_col != "label":
        df = df.rename(columns={label_col: "label"})
    return df


def main():
    cfg = load_config()
    files = raw_files(ROOT / cfg["data"]["raw_dir"])
    head = pd.read_csv(files[0], nrows=2000)
    label_col = detect_label_column(list(head.columns), cfg["data"]["label_column"])

    counts, per_file_rows, schemas = Counter(), {}, set()
    for i, f in enumerate(files):
        cols = tuple(pd.read_csv(f, nrows=0).columns)
        schemas.add(cols)
        if label_col == FOLDER:
            n = pacsv.read_csv(f, convert_options=pacsv.ConvertOptions(include_columns=[cols[0]]),
                               parse_options=pacsv.ParseOptions(invalid_row_handler=_skipper(f))).num_rows
            counts[f.parent.name] += n
        else:
            t = pacsv.read_csv(f, convert_options=pacsv.ConvertOptions(include_columns=[label_col]),
                               parse_options=pacsv.ParseOptions(invalid_row_handler=_skipper(f)))
            n = 0
            for d in t.column(0).value_counts().to_pylist():
                counts[d["values"]] += d["counts"]
                n += d["counts"]
        per_file_rows[str(f.relative_to(ROOT / cfg["data"]["raw_dir"]))] = n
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
        "n_features": len(head.columns) - (0 if label_col == FOLDER else 1),
        "columns": list(head.columns),
        "dtypes": {c: str(t) for c, t in head.dtypes.items()},
        "consistent_schema_across_files": len(schemas) == 1,
        "n_labels": len(counts),
        "malformed_rows_skipped": dict(BAD_ROWS),
    }
    (RESULTS / "raw_schema.json").write_text(json.dumps(schema, indent=2))
    with open(LABEL_MAP, "w") as fh:
        yaml.safe_dump({"label_column": label_col, "labels": mapping}, fh, sort_keys=True)
    pd.DataFrame(list(per_file_rows.items()), columns=["file", "rows"]).to_csv(RESULTS / "raw_file_rows.csv", index=False)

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
