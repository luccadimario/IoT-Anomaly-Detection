"""Export every registered sklearn model to ONNX, re-evaluate it, and register it with runtime=onnx.

ONNX/onnxruntime is the common deployment runtime for all families (the AE is ONNX already), so
latency compares models rather than Python framework overhead. Native sklearn rows are kept as a
secondary result. Model id of the export: <sklearn model_id>_onnx.
"""
import json

import joblib
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from skl2onnx import to_onnx

from src.common import MODELS, SPLITS
from src.evaluate import evaluate_model
from src.models import OnnxIForest, OnnxProba, register, registry

OPSET = {"": 17, "ai.onnx.ml": 3}


def logreg_graph(pipe, f):
    """signed_log1p -> standardize -> linear -> sigmoid, output 'probabilities' [n,2] like skl2onnx."""
    sc, lr = pipe.steps[0][1].named_steps["standardscaler"], pipe.steps[1][1]
    c = lambda n, a: numpy_helper.from_array(np.asarray(a, dtype=np.float32), n)  # noqa: E731
    init = [c("one", 1.0), c("mean", sc.mean_), c("scale", sc.scale_),
            c("W", lr.coef_.reshape(-1, 1)), c("b", lr.intercept_)]
    nodes = [
        helper.make_node("Abs", ["x"], ["ax"]), helper.make_node("Add", ["ax", "one"], ["ax1"]),
        helper.make_node("Log", ["ax1"], ["lg"]), helper.make_node("Sign", ["x"], ["sg"]),
        helper.make_node("Mul", ["sg", "lg"], ["sl"]), helper.make_node("Sub", ["sl", "mean"], ["c0"]),
        helper.make_node("Div", ["c0", "scale"], ["z"]), helper.make_node("MatMul", ["z", "W"], ["zw"]),
        helper.make_node("Add", ["zw", "b"], ["logit"]), helper.make_node("Sigmoid", ["logit"], ["p1"]),
        helper.make_node("Sub", ["one", "p1"], ["p0"]),
        helper.make_node("Concat", ["p0", "p1"], ["probabilities"], axis=1),
        helper.make_node("Greater", ["p1", "half"], ["label"]),
    ]
    init.append(c("half", 0.5))
    g = helper.make_graph(nodes, "logreg", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, f])],
                          [helper.make_tensor_value_info("label", TensorProto.BOOL, [None, 1]),
                           helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, [None, 2])], init)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    onnx.checker.check_model(m)
    return m


def main():
    reg = registry()
    src = reg[reg.runtime == "sklearn"]
    for r in src.itertuples():
        est = joblib.load(MODELS.parent / r.path)
        f = est.n_features_in_
        x0 = np.zeros((1, f), dtype=np.float32)
        if r.family == "logreg":
            m, kind, cls = logreg_graph(est, f), "onnx_proba", OnnxProba
        elif r.family == "iforest":
            m, kind, cls = to_onnx(est, x0, target_opset=OPSET), "onnx_iforest", OnnxIForest
        else:
            m = to_onnx(est, x0, target_opset=OPSET, options={id(est): {"zipmap": False}})
            kind, cls = "onnx_proba", OnnxProba
        mid = f"{r.model_id}_onnx"
        path = MODELS / f"{mid}.onnx"
        onnx.save(m, path)
        params = json.loads(r.params)
        register(mid, r.family, kind, path, r.trained_on, params, runtime="onnx")
        splits = [r.trained_on] if r.trained_on in SPLITS else SPLITS
        rows = evaluate_model(cls(path), mid, r.family, splits, params)
        print(f"{mid:34s} " + "  ".join(f"{x['split']}: recall@5%={x['recall_fpr5']:.4f}" for x in rows), flush=True)


if __name__ == "__main__":
    main()
