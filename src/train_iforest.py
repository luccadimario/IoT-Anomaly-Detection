"""Isolation Forest sweep, trained on benign train rows only."""
import time

import joblib
from sklearn.ensemble import IsolationForest

from src.common import MODELS, benign_train, load_config, seed_everything
from src.evaluate import evaluate_model
from src.models import SklearnIForest, register


def main():
    cfg = load_config()
    seed = cfg["seed"]
    Xb = benign_train()
    m = cfg["models"]["iforest"]
    for n in m["n_estimators"]:
        for s in m["max_samples"]:
            seed_everything(seed)
            mid = f"iforest_n{n:03d}_s{s:03d}"
            t0 = time.time()
            est = IsolationForest(n_estimators=n, max_samples=s, random_state=seed, n_jobs=1).fit(Xb)
            params = {"n_estimators": n, "max_samples": s, "train_s": round(time.time() - t0, 2)}
            path = MODELS / f"{mid}.joblib"
            joblib.dump(est, path)
            register(mid, "iforest", "sklearn_iforest", path, "benign", params)
            rows = evaluate_model(SklearnIForest(path), mid, "iforest", extra=params)
            print(f"{mid:22s} " + "  ".join(
                f"{r['split']}: auroc={r['auroc']:.4f} recall@5%={r['recall_fpr5']:.4f}" for r in rows), flush=True)


if __name__ == "__main__":
    MODELS.mkdir(exist_ok=True)
    main()
