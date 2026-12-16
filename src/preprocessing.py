"""Preprocessing pipeline. Everything here is FITTED INSIDE each CV training
fold (via sklearn Pipeline), so validation/test rows never influence it.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from config import CATEGORICAL, BINARY, NUMERIC, BINARY_TARGET, TRAIN_CSV


def build_preprocessor(categorical=CATEGORICAL, binary=BINARY, numeric=NUMERIC,
                       scale=True):
    """
    categorical -> one-hot; categories seen in < 1% of the TRAINING fold are
                   merged into one 'infrequent' column; unseen codes at
                   prediction time go to that same column (no crash).
    numeric     -> standardised (mean 0, std 1) if scale=True, else raw.
    binary      -> passed through unchanged (already 0/1).
    """
    onehot = OneHotEncoder(min_frequency=0.01,
                           handle_unknown="infrequent_if_exist",
                           sparse_output=False)
    num = StandardScaler() if scale else "passthrough"
    return ColumnTransformer([
        ("cat", onehot, categorical),
        ("num", num, numeric),
        ("bin", "passthrough", binary),
    ])


def load_train(features):
    df = pd.read_csv(TRAIN_CSV)
    return df[features], df[BINARY_TARGET]