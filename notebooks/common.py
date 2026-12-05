"""Shared base for every part of the project.

Import from here so that all parts use the same data, the same
train/validation/test split, the same classifier and the same privacy
mechanism. Preprocessing follows the course's explainability practice session.

    from common import load_data, split, make_classifier, X_y, privatize
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

SEED = 1234
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "adult.data"

RAW_COLUMNS = [
    "Age", "Workclass", "fnlwgt", "Education", "Education-Num",
    "Marital Status", "Occupation", "Relationship", "Race", "Sex",
    "Capital Gain", "Capital Loss", "Hours per week", "Country", "label",
]
CATEGORICAL = [
    "Age", "Workclass", "Education", "Occupation", "Relationship",
    "Race", "Sex", "Hours per week", "Country",
]
NUMERICAL = ["Capital Gain", "Capital Loss"]
FEATURES = [
    "Age", "Workclass", "Education", "Occupation", "Relationship",
    "Race", "Sex", "Capital Gain", "Capital Loss", "Hours per week", "Country",
]
TARGET = "label"  # 1 for >50K, 0 for <=50K

# Protected (fairness) and sensitive (privacy) attributes.
SENSITIVE = ["Age", "Sex"]
PRIVILEGED = {"Age": "Older", "Sex": "Male"}
UNPRIVILEGED = {"Age": "Younger", "Sex": "Female"}

# Privacy level of "the private classifier" used in parts 5 and 6.
DEFAULT_EPSILON = 1.0


def load_data(path=DATA_PATH):
    """Load and clean the Adult data. Age is binarized: <=35 Younger, >35 Older."""
    df = pd.read_csv(path, names=RAW_COLUMNS, skipinitialspace=True)
    df = df.drop(columns=["fnlwgt", "Education-Num", "Marital Status"])
    df = df.replace("?", np.nan).dropna().reset_index(drop=True)

    df["Age"] = pd.cut(df["Age"], bins=[16, 35, 90], labels=["Younger", "Older"]).astype(str)
    df["Hours per week"] = pd.cut(
        df["Hours per week"],
        bins=[0.9, 25, 39, 40, 55, 100],
        labels=["PartTime", "MidTime", "FullTime", "OverTime", "Excessive"],
    ).astype(str)
    # "Husband" and "Wife" would reveal Sex directly.
    df["Relationship"] = df["Relationship"].replace({"Husband": "Married", "Wife": "Married"})
    df[TARGET] = (df[TARGET] == ">50K").astype(int)
    return df[FEATURES + [TARGET]]


def split(df, seed=SEED):
    """Split 70/15/15 (train/validation/test), stratified on the label.

    The rows only depend on the index and the label, so a privatized copy of
    the data is split exactly like the original one.
    """
    idx = df.index.to_numpy()
    train_idx, rest_idx = train_test_split(
        idx, train_size=0.70, stratify=df[TARGET], random_state=seed
    )
    val_idx, test_idx = train_test_split(
        rest_idx, test_size=0.50, stratify=df.loc[rest_idx, TARGET], random_state=seed
    )
    return df.loc[train_idx], df.loc[val_idx], df.loc[test_idx]


def X_y(df):
    """Return the model inputs and the label."""
    return df[FEATURES], df[TARGET]


def make_classifier(seed=SEED):
    """Return a new, untrained copy of "the classifier"."""
    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("num", "passthrough", NUMERICAL),
    ])
    return Pipeline([
        ("pre", preprocessor),
        ("clf", HistGradientBoostingClassifier(max_iter=300, max_depth=5, random_state=seed)),
    ])


def keep_probability(epsilon):
    """Probability of answering truthfully in binary randomized response."""
    return np.exp(epsilon) / (1 + np.exp(epsilon))


def randomized_response(values, options, epsilon, rng):
    """Binary randomized response: keep each value with probability e^eps/(1+e^eps),
    otherwise report the other option. Satisfies eps-local differential privacy."""
    values = np.asarray(values)
    a, b = options
    flipped = np.where(values == a, b, a)
    keep = rng.random(len(values)) < keep_probability(epsilon)
    return np.where(keep, values, flipped)


def privatize(df, epsilon=DEFAULT_EPSILON, seed=SEED):
    """Return a copy where every individual's Age and Sex answers went through
    randomized response, each with budget epsilon (2*epsilon in total).

    The returned frame keeps the same index, so real values for an auditor
    are still available in the original frame: original.loc[private.index].
    """
    rng = np.random.default_rng(seed)
    private = df.copy()
    for attr in SENSITIVE:
        options = (UNPRIVILEGED[attr], PRIVILEGED[attr])
        private[attr] = randomized_response(df[attr], options, epsilon, rng)
    return private


if __name__ == "__main__":
    # Quick check that the setup works: python notebooks/common.py
    from sklearn.metrics import accuracy_score

    data = load_data()
    train, val, test = split(data)
    print(f"rows: {len(data)} | train {len(train)}, validation {len(val)}, test {len(test)}")

    model = make_classifier().fit(*X_y(train))
    print(f"classifier test accuracy: {accuracy_score(test[TARGET], model.predict(test[FEATURES])):.4f}")

    private = privatize(data)
    p_train, _, p_test = split(private)
    assert p_test.index.equals(test.index)
    changed = (private[SENSITIVE] != data[SENSITIVE]).mean()
    print(f"eps={DEFAULT_EPSILON}: share of answers flipped -> {changed.round(3).to_dict()}")
    private_model = make_classifier().fit(*X_y(p_train))
    print(f"private classifier test accuracy: {accuracy_score(p_test[TARGET], private_model.predict(p_test[FEATURES])):.4f}")
