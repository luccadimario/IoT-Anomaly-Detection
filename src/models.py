"""Uniform load/score interface for every saved model artifact.

score(X) returns an attack score (higher = more likely attack) for raw float32 features.
All preprocessing a model needs is inside its artifact, so the benchmark measures the
same thing that was evaluated.
"""
import json

import numpy as np
import pandas as pd

from src.common import MODELS, RESULTS

REGISTRY = RESULTS / "models.csv"


def register(model_id, family, kind, path, trained_on, params, runtime="sklearn"):
    from src.common import append_rows

    append_rows(
        REGISTRY,
        [{"model_id": model_id, "family": family, "kind": kind, "path": str(path.relative_to(MODELS.parent)),
          "trained_on": trained_on, "runtime": runtime, "params": json.dumps(params, sort_keys=True)}],
        ["model_id"],
    )


def registry():
    return pd.read_csv(REGISTRY)


class SklearnProba:
    def __init__(self, path):
        import joblib

        self.m = joblib.load(path)

    def score(self, X):
        return self.m.predict_proba(X)[:, 1]


class SklearnIForest:
    def __init__(self, path):
        import joblib

        self.m = joblib.load(path)

    def score(self, X):
        return -self.m.score_samples(X)


class Onnx:
    """out/col select the score tensor; sign=-1 flips IF scores so higher = more anomalous."""

    out, col, sign = 0, None, 1.0

    def __init__(self, path):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        # no pre-reserved memory arena: RAM then reflects the model rather than allocator slack
        so.enable_cpu_mem_arena = False
        self.s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.inp = self.s.get_inputs()[0].name

    def score(self, X):
        r = self.s.run(None, {self.inp: np.ascontiguousarray(X, dtype=np.float32)})[self.out]
        if self.col is not None:
            r = r[:, self.col]
        return self.sign * r.reshape(-1)


class OnnxProba(Onnx):
    out, col = 1, 1


class OnnxIForest(Onnx):
    out, sign = 1, -1.0


KINDS = {"sklearn_proba": SklearnProba, "sklearn_iforest": SklearnIForest, "onnx": Onnx, "onnx_proba": OnnxProba, "onnx_iforest": OnnxIForest}


def load(kind, path):
    return KINDS[kind](MODELS.parent / path)
