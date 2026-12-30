"""Fit only on training rows. Select using cross-validation before testing once."""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from dataset import ROOT


def evaluate(features, target, models):
    train, test, y_train, y_test = train_test_split(features, target, test_size=.2, random_state=42)
    cv = KFold(n_splits=5, shuffle=True, random_state=19)
    records = []
    for name, model in models.items():
        errors = -cross_val_score(model, train, y_train, scoring="neg_mean_absolute_error", cv=cv)
        records.append({"model": name, "cv_mae": errors.mean(), "fold_sd": errors.std()})
    comparison = pd.DataFrame(records).sort_values("cv_mae")
    name = comparison.iloc[0].model
    best = models[name].fit(train, y_train)
    baseline = DummyRegressor(strategy="median").fit(train, y_train)
    scores = []
    for label, estimator in [("Training median", baseline), (name, best)]:
        pred = estimator.predict(test)
        scores.append({"model": label, "mae": mean_absolute_error(y_test, pred),
                       "rmse": root_mean_squared_error(y_test, pred),
                       "r2": r2_score(y_test, pred), "train_n": len(train), "test_n": len(test)})
    predictions = pd.DataFrame({"observed": y_test, "predicted": pred,
                                "error": pred - y_test, "absolute_error": np.abs(pred - y_test)})
    predictions.index.name = "source_index"
    return best, comparison, pd.DataFrame(scores), predictions


def save(comparison, scores, predictions):
    for key, table in [("cross_validation", comparison), ("metrics", scores),
                       ("predictions", predictions)]:
        table.to_csv(ROOT / f"results/{key}.csv", index=key == "predictions", float_format="%.6f")
    print(comparison.round(4).to_string(index=False), scores.round(4).to_string(index=False), sep="\n")
