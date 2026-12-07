"""Fairness metric and mitigation of section 3, reused in section 5.

Metric: statistical parity difference (SPD) on the predictions,
    SPD = P(pred = >50K | unprivileged) - P(pred = >50K | privileged),
for Age (Younger vs Older), Sex (Female vs Male) and their intersection
(Younger Female vs Older Male). 0 means parity; a negative value means that
the unprivileged group gets the positive prediction less often.

Mitigation: reweighing (Kamiran and Calders) on the four Age x Sex groups,
then "the classifier" trained with these sample weights: "the fair classifier".

    from fairness import fit_fair_classifier, statistical_parity

    fair_model = fit_fair_classifier(train)          # weights from train's Age/Sex
    pred = fair_model.predict(test[FEATURES])
    statistical_parity(test, pred)                   # groups from test's Age/Sex

Each function reads Age and Sex from the frame it receives. In section 5, pass
the private training frame to fit_fair_classifier() (weights from the noisy
values) and the real values to statistical_parity() (the auditor), e.g.
statistical_parity(data.loc[p_test.index], pred).
"""

import logging

import pandas as pd

from common import PRIVILEGED, SENSITIVE, TARGET, UNPRIVILEGED, X_y, make_classifier

# Hide the warnings aif360 logs at import for optional dependencies we do not use.
logging.disable(logging.WARNING)
from aif360.sklearn.metrics import equal_opportunity_difference, statistical_parity_difference  # noqa: E402
from aif360.sklearn.preprocessing import Reweighing  # noqa: E402
logging.disable(logging.NOTSET)

INTERSECTION = "Age x Sex"


def reweighing_weights(df, attrs=SENSITIVE):
    """Reweighing weights w(g, y) = P(g) P(y) / P(g, y), with g the group of attrs.

    With the default attrs (Age and Sex), g is one of the four Age x Sex groups,
    and in the weighted data the label is independent of Age, of Sex and of
    their combination.
    """
    X = df.set_index(list(attrs), drop=False)  # aif360 reads the groups from the index
    _, weights = Reweighing(prot_attr=list(attrs)).fit_transform(X, df[TARGET].to_numpy())
    return weights


def fit_fair_classifier(train):
    """Return "the classifier" trained on train with the reweighing weights."""
    return make_classifier().fit(*X_y(train), clf__sample_weight=reweighing_weights(train))


def selection_rates(df, y_pred):
    """Share of positive predictions in each Age x Sex group of df."""
    return pd.Series(y_pred, index=df.index).groupby([df["Age"], df["Sex"]]).mean()


def statistical_parity(df, y_pred):
    """SPD of the predictions for Age, Sex and Age x Sex, groups taken from df."""
    spd = {attr: statistical_parity_difference(df[TARGET], y_pred, prot_attr=df[attr].to_numpy(),
                                               priv_group=PRIVILEGED[attr])
           for attr in SENSITIVE}
    rates = selection_rates(df, y_pred)
    spd[INTERSECTION] = (rates[tuple(UNPRIVILEGED[a] for a in SENSITIVE)]
                         - rates[tuple(PRIVILEGED[a] for a in SENSITIVE)])
    return pd.Series(spd, name="statistical parity difference")


def equal_opportunity(df, y_pred):
    """Difference in true positive rate (unprivileged - privileged) for Age and Sex."""
    return pd.Series({attr: equal_opportunity_difference(df[TARGET], y_pred, prot_attr=df[attr].to_numpy(),
                                                         priv_group=PRIVILEGED[attr])
                      for attr in SENSITIVE}, name="equal opportunity difference")
