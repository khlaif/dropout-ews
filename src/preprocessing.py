"""Preprocessing pipeline. Everything here is FITTED INSIDE each CV training
fold (via sklearn Pipeline), so validation/test rows never influence it.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from config import CATEGORICAL, BINARY, NUMERIC, BINARY_TARGET, TRAIN_CSV


def build_preprocessor(categorical=CATEGORICAL, binary=BINARY, numeric=NUMERIC,
                       scale=True, impute=True):
    """
    categorical -> (fill missing with most frequent code) -> one-hot;
                   categories seen in < 1% of the TRAINING fold are merged into
                   one 'infrequent' column; unseen codes go to that column too.
    numeric     -> (fill missing with training median) -> standardised.
    binary      -> (fill missing with most frequent value) -> unchanged.
    The training data has no missing values, so imputation changes nothing
    there; it protects the deployed model against incomplete inputs
    (see Experiment 5). impute=False reproduces the fragile version.
    """
    onehot = OneHotEncoder(min_frequency=0.01,
                           handle_unknown="infrequent_if_exist",
                           sparse_output=False)
    num_steps, cat_steps, bin_steps = [], [], []
    if impute:
        num_steps.append(("impute", SimpleImputer(strategy="median")))
        cat_steps.append(("impute", SimpleImputer(strategy="most_frequent")))
        bin_steps.append(("impute", SimpleImputer(strategy="most_frequent")))
    num_steps.append(("scale", StandardScaler() if scale else "passthrough"))
    cat_steps.append(("onehot", onehot))
    bin_steps.append(("keep", "passthrough"))
    parts = [("cat", Pipeline(cat_steps), categorical),
             ("num", Pipeline(num_steps), numeric)]
    if binary:
        parts.append(("bin", Pipeline(bin_steps), binary))
    return ColumnTransformer(parts)


def load_train(features):
    df = pd.read_csv(TRAIN_CSV)
    return df[features], df[BINARY_TARGET]
