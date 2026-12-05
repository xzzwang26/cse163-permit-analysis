"""
Mark Wang and William Wang
CSE 163
Tests for the feature engineering and modeling helpers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from modeling import (feature_columns, make_pipeline, split_features_target)


def _toy_frame() -> pd.DataFrame:
    """A small frame with every column the feature builder expects."""
    return pd.DataFrame({
        "PermitClassMapped": ["Residential", "Non-Residential"] * 5,
        "PermitTypeMapped": ["Building"] * 10,
        "EstProjectCost": [10000, 20000, 30000, 40000, 50000,
                           60000, 70000, 80000, 90000, 100000],
        "HousingUnitsAdded": [1] * 10,
        "med_income": [50000] * 10,
        "population": [1000] * 10,
        "white_share": [0.5] * 10,
        "black_share": [0.1] * 10,
        "asian_share": [0.2] * 10,
        "aian_share": [0.05] * 10,
        "two_or_more_share": [0.15] * 10,
        "NumberReviewCycles": [2] * 10,
        "DaysOutCorrections": [20] * 10,
        "TotalDaysPlanReview": [50, 60, 70, 80, 90,
                                100, 110, 120, 130, 140],
    })


def test_feature_columns() -> None:
    """Process variables only appear in the mid-process feature set."""
    numeric_app, _ = feature_columns(include_process=False)
    numeric_mid, _ = feature_columns(include_process=True)
    assert "NumberReviewCycles" not in numeric_app
    assert "DaysOutCorrections" not in numeric_app
    assert "NumberReviewCycles" in numeric_mid
    assert "DaysOutCorrections" in numeric_mid


def test_split_features_target() -> None:
    """The design matrix has the right columns and a log cost."""
    X, y = split_features_target(_toy_frame(), include_process=False)
    assert "log_cost" in X.columns
    assert "NumberReviewCycles" not in X.columns
    assert np.isclose(X["log_cost"].iloc[0], np.log1p(10000))
    assert (y == _toy_frame()["TotalDaysPlanReview"]).all()


def test_pipeline_fit_predict() -> None:
    """The pipeline fits and predicts non-negative durations."""
    X, y = split_features_target(_toy_frame(), include_process=True)
    numeric, categorical = feature_columns(include_process=True)
    pipe = make_pipeline(
        RandomForestRegressor(n_estimators=10, random_state=42),
        numeric, categorical)
    pipe.fit(X, y)
    pred = pipe.predict(X)
    assert len(pred) == len(y)
    assert (pred >= 0).all()


def test_reproducibility() -> None:
    """The same random seed gives the same predictions."""
    X, y = split_features_target(_toy_frame(), include_process=False)
    numeric, categorical = feature_columns(include_process=False)
    preds = []
    for _ in range(2):
        pipe = make_pipeline(
            RandomForestRegressor(n_estimators=10, random_state=42),
            numeric, categorical)
        pipe.fit(X, y)
        preds.append(pipe.predict(X))
    assert np.allclose(preds[0], preds[1])


def main() -> None:
    test_feature_columns()
    test_split_features_target()
    test_pipeline_fit_predict()
    test_reproducibility()
    print("test_modeling: all tests passed")


if __name__ == "__main__":
    main()
