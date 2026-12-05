"""
Mark Wang and William Wang
CSE 163
Feature engineering, model training, and interpretation for permit duration.

Two models are trained on purpose. The application-time model only uses
attributes known when a permit is filed, so it can forecast duration before
review starts. The mid-process model adds the cycle count and the days spent
outside corrections, which only exist once review is underway. Keeping the
two feature sets separate is what stops the cycle count from leaking the
future into the application-time forecast.
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (GradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             r2_score)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

FIG = "figures"
TARGET = "TotalDaysPlanReview"
RACE_COLS = ["white", "black", "asian", "aian", "two_or_more"]
CATEGORICAL = ["PermitClassMapped", "PermitTypeMapped"]
PROCESS_NUMERIC = ["NumberReviewCycles", "DaysOutCorrections"]

STEEL = "#2C5F8A"
EMBER = "#D9764A"
SLATE = "#3B3B3B"


def style_axes(ax, grid: str = "y") -> None:
    """Strip the top and right spines and soften the gridlines."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid, color="#E3E3E3", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(colors=SLATE)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color("#BBBBBB")


def feature_columns(include_process: bool) -> tuple[list[str], list[str]]:
    """Return the numeric and categorical feature columns for a model."""
    numeric = ["log_cost", "HousingUnitsAdded", "med_income", "population"]
    numeric += [f"{col}_share" for col in RACE_COLS]
    if include_process:
        numeric += PROCESS_NUMERIC
    return numeric, CATEGORICAL


def split_features_target(frame: pd.DataFrame,
                          include_process: bool) -> tuple[pd.DataFrame,
                                                          pd.Series]:
    """Split the modeling frame into a design matrix and the target vector.

    The log cost is computed here because it is a deterministic transform of
    a single column, so it carries no information from the test set.
    """
    numeric, categorical = feature_columns(include_process)
    df = frame.copy()
    df["log_cost"] = np.log1p(df["EstProjectCost"].clip(lower=0))
    return df[numeric + categorical], df[TARGET]


def make_pipeline(model, numeric: list[str],
                  categorical: list[str]) -> Pipeline:
    """Wrap a regressor with median imputation and one-hot encoding.

    Imputation and encoding live inside the pipeline so that cross-validation
    and the held-out split never see statistics fitted on test data.
    """
    preprocessor = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def evaluate_model(best: Pipeline, X_test: pd.DataFrame,
                   y_test: pd.Series, search: GridSearchCV) -> dict:
    """Compute held-out metrics and the cross-validation spread."""
    pred = best.predict(X_test)
    return {
        "mae": mean_absolute_error(y_test, pred),
        "rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
        "r2": r2_score(y_test, pred),
        "cv_mae": -search.best_score_,
        "cv_std": search.cv_results_["std_test_score"][search.best_index_],
        "best_params": search.best_params_,
        "y_test": y_test,
        "pred": pred,
    }


def tune_models(X: pd.DataFrame, y: pd.Series, numeric: list[str],
                categorical: list[str]) -> dict:
    """Grid search a random forest and a gradient boosting regressor.

    Returns the best pipeline and held-out metrics for each model family,
    plus the split so that SHAP and the diagnostic plots reuse the same data.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)
    grids = {
        "RandomForest": (
            RandomForestRegressor(random_state=42, n_jobs=-1),
            {"model__n_estimators": [150],
             "model__max_depth": [10, 15],
             "model__min_samples_split": [2, 5]},
        ),
        "GradientBoosting": (
            GradientBoostingRegressor(random_state=42),
            {"model__n_estimators": [150],
             "model__max_depth": [3, 5],
             "model__learning_rate": [0.05, 0.1]},
        ),
    }
    results = {}
    for name, (model, grid) in grids.items():
        pipe = make_pipeline(model, numeric, categorical)
        search = GridSearchCV(pipe, grid, cv=5,
                              scoring="neg_mean_absolute_error", n_jobs=-1)
        search.fit(X_train, y_train)
        metrics = evaluate_model(search.best_estimator_, X_test, y_test,
                                 search)
        metrics["pipeline"] = search.best_estimator_
        results[name] = metrics
    results["split"] = (X_train, X_test, y_train, y_test)
    return results


def plot_predictions(results: dict, label: str, filename: str) -> None:
    """Predicted versus actual durations as density maps for both families.

    A hexbin density map reads better than thousands of overlapping points
    on the heavily clustered short-duration end.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, name in zip(axes, ["RandomForest", "GradientBoosting"]):
        res = results[name]
        actual = res["y_test"].values
        pred = res["pred"]
        ax.hexbin(actual, pred, gridsize=45, cmap="Blues", mincnt=1,
                  bins="log")
        lim = max(actual.max(), pred.max())
        ax.plot([0, lim], [0, lim], color=EMBER, linewidth=1.5)
        ax.set_xlabel("Actual days")
        ax.set_ylabel("Predicted days")
        ax.set_title(f"{name}  (MAE = {res['mae']:.1f}, "
                     f"$R^2$ = {res['r2']:.2f})", fontsize=11)
        style_axes(ax)
    fig.suptitle(f"Predicted vs actual duration, {label}", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, filename), dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(summary: pd.DataFrame, filename: str) -> None:
    """Grouped bars of held-out MAE by feature set and model family."""
    fig, ax = plt.subplots(figsize=(8, 4.6))
    labels = ["application-time", "mid-process"]
    families = ["RandomForest", "GradientBoosting"]
    colors = {"RandomForest": STEEL, "GradientBoosting": EMBER}
    x = np.arange(len(labels))
    width = 0.36
    for k, family in enumerate(families):
        vals = [summary[(summary["label"] == lab)
                        & (summary["model"] == family)]["mae"].iloc[0]
                for lab in labels]
        pos = x + (k - 0.5) * width
        ax.bar(pos, vals, width, label=family, color=colors[family])
        for xi, v in zip(pos, vals):
            ax.text(xi, v + 2, f"{v:.0f}", ha="center", fontsize=10,
                    color=SLATE)
    ax.set_xticks(x)
    ax.set_xticklabels(["Application-time", "Mid-process"], fontsize=11)
    ax.set_ylabel("Held-out MAE (days)")
    ax.set_ylim(0, max(summary["mae"]) * 1.2)
    ax.set_title("Prediction error by feature set and model", fontsize=13)
    ax.legend(frameon=False)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, filename), dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_shap(best: Pipeline, X_sample: pd.DataFrame, label: str,
             filename: str) -> pd.Series:
    """Global SHAP feature importance for one fitted pipeline.

    SHAP values are computed on a sample so the explainer stays fast on tens
    of thousands of rows. Returns the mean absolute SHAP value per feature,
    which is the global importance ranking used in the report.
    """
    pre = best.named_steps["preprocessor"]
    model = best.named_steps["model"]
    transformed = pre.transform(X_sample)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    names = [n.split("__", 1)[-1] for n in pre.get_feature_names_out()]
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(transformed)
    importance = pd.Series(np.abs(values).mean(axis=0), index=names)
    importance = importance.sort_values(ascending=False)

    top = importance.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.barh(top.index, top.values, color=STEEL, height=0.68)
    for i, v in enumerate(top.values):
        ax.text(v + top.values.max() * 0.01, i, f"{v:.1f}", va="center",
                fontsize=9, color=SLATE)
    ax.set_xlim(0, top.values.max() * 1.12)
    ax.set_xlabel("Mean |SHAP value| (days)")
    ax.set_title(f"SHAP feature importance, {label}", fontsize=13)
    style_axes(ax, grid="x")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, filename), dpi=160, bbox_inches="tight")
    plt.close(fig)
    return importance
