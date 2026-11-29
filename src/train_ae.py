"""Autoencoder sweep (benign-only), trained on the Pi with PyTorch, exported to ONNX fp32 and int8.

The exported graph takes RAW features and outputs the per-sample reconstruction MSE:
  x -> signed_log1p -> standardize (benign-train stats) -> MLP -> MSE(recon, z)
Early stopping on benign validation reconstruction loss.
"""
import time

import joblib
import numpy as np
import torch
from torch import nn

from src.common import MODELS, PROCESSED, load_config, load_split, seed_everything, benign_train
from src.evaluate import evaluate_model
from src.models import Onnx, register

torch.set_num_threads(4)


class AE(nn.Module):
    def __init__(self, f, hidden):
        super().__init__()
        dims = [f, *hidden, f]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z)


class Scorer(nn.Module):
    """Raw features -> anomaly score. Preprocessing baked in so the artifact is self-contained."""

    def __init__(self, ae, mean, scale):
        super().__init__()
        self.ae = ae
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("scale", torch.tensor(scale, dtype=torch.float32))

    def forward(self, x):
        z = (torch.sign(x) * torch.log1p(torch.abs(x)) - self.mean) / self.scale
        return ((self.ae(z) - z) ** 2).mean(dim=1)


def transform(scaler, X):
    return scaler.transform(X).astype(np.float32)


def fit(ae, Ztr, Zva, c, seed):
    seed_everything(seed)
    opt = torch.optim.Adam(ae.parameters(), lr=c["lr"])
    Ztr_t, Zva_t = torch.from_numpy(Ztr), torch.from_numpy(Zva)
    best, best_state, bad, ep = float("inf"), None, 0, 0
    for ep in range(c["epochs"]):
        ae.train()
        perm = torch.randperm(len(Ztr_t))
        for i in range(0, len(perm), c["batch_size"]):
            b = Ztr_t[perm[i:i + c["batch_size"]]]
            loss = ((ae(b) - b) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        ae.eval()
        with torch.no_grad():
            v = ((ae(Zva_t) - Zva_t) ** 2).mean().item()
        if v < best - 1e-6:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in ae.state_dict().items()}
        else:
            bad += 1
            if bad >= c["patience"]:
                break
    ae.load_state_dict(best_state)
    return best, ep + 1


def export_onnx(scorer, f, path):
    scorer.eval()
    x = torch.zeros(4, f)
    torch.onnx.export(scorer, (x,), str(path), input_names=["x"], output_names=["score"],
                      dynamic_axes={"x": {0: "n"}, "score": {0: "n"}}, dynamo=False, opset_version=17)


def quantize_int8(src, dst, calib):
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter([{"x": calib[i:i + 1]} for i in range(len(calib))])

        def get_next(self):
            return next(self.it, None)

    quantize_static(str(src), str(dst), Reader(), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    # only the MLP's matrix multiplies: quantizing the baked-in log1p/standardize/MSE ops
                    # (raw features span ~1e7) destroyed the score (AUROC 0.33) in the first attempt.
                    op_types_to_quantize=["Gemm", "MatMul"], per_channel=True)


def main():
    cfg = load_config()
    seed, c = cfg["seed"], cfg["models"]["ae"]
    scaler = joblib.load(PROCESSED / "scaler_benign.joblib")
    std = scaler.named_steps["standardscaler"]
    Xb = benign_train()
    Xv, yv, _ = load_split("A", "val")
    Ztr, Zva = transform(scaler, Xb), transform(scaler, Xv[yv == 0])
    f = Xb.shape[1]
    rng = np.random.default_rng(seed)
    calib = Xb[rng.choice(len(Xb), size=min(2000, len(Xb)), replace=False)]

    for hidden in c["architectures"]:
        tag = "-".join(map(str, hidden))
        mid = f"ae_{tag}"
        seed_everything(seed)
        ae = AE(f, hidden)
        t0 = time.time()
        val_loss, epochs = fit(ae, Ztr, Zva, c, seed)
        train_s = round(time.time() - t0, 1)
        scorer = Scorer(ae, std.mean_, std.scale_)
        fp32 = MODELS / f"{mid}_fp32.onnx"
        export_onnx(scorer, f, fp32)
        n_params = sum(p.numel() for p in ae.parameters())
        variants = [("fp32", fp32)]
        if c["quantize_int8"]:
            int8 = MODELS / f"{mid}_int8.onnx"
            quantize_int8(fp32, int8, calib)
            variants.append(("int8", int8))
        for prec, path in variants:
            vid = f"{mid}_{prec}"
            params = {"hidden": tag, "precision": prec, "n_params": n_params, "epochs": epochs,
                      "val_loss": round(val_loss, 5), "train_s": train_s}
            register(vid, "ae", "onnx", path, "benign", params, runtime="onnx")
            rows = evaluate_model(Onnx(path), vid, "ae", extra=params)
            print(f"{vid:26s} ep={epochs:3d} val_loss={val_loss:.4f} {train_s:6.1f}s  " + "  ".join(
                f"{r['split']}: auroc={r['auroc']:.4f} recall@5%={r['recall_fpr5']:.4f}" for r in rows), flush=True)


def requantize():
    """Rebuild int8 variants from existing fp32 exports (no retraining) and re-evaluate them."""
    import json

    import pandas as pd

    cfg = load_config()
    Xb = benign_train()
    rng = np.random.default_rng(cfg["seed"])
    calib = Xb[rng.choice(len(Xb), size=min(2000, len(Xb)), replace=False)]
    reg = pd.read_csv(MODELS.parent / "results" / "models.csv")
    for r in reg[(reg.family == "ae") & reg.model_id.str.endswith("_int8")].itertuples():
        fp32 = MODELS / f"{r.model_id.removesuffix('_int8')}_fp32.onnx"
        int8 = MODELS / f"{r.model_id}.onnx"
        quantize_int8(fp32, int8, calib)
        params = json.loads(r.params)
        rows = evaluate_model(Onnx(int8), r.model_id, "ae", extra=params)
        print(f"{r.model_id:26s} requantized  " + "  ".join(
            f"{x['split']}: auroc={x['auroc']:.4f} recall@5%={x['recall_fpr5']:.4f}" for x in rows), flush=True)


if __name__ == "__main__":
    import sys

    MODELS.mkdir(exist_ok=True)
    requantize() if "--requantize" in sys.argv else main()
