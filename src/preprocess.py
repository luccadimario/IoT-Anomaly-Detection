"""Preprocessing shared by models that need scaled inputs (pickle-stable location)."""
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def make_scaler():
    """Heavy-tailed flow features: signed log1p then standardize. Fit on train only."""
    return make_pipeline(FunctionTransformer(signed_log1p), StandardScaler())
