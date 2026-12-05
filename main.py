"""
Mark Wang and William Wang
CSE 163
Runnable entry point for the permit duration project.

Running this file loads the three datasets, builds the permit level modeling
frame, trains the application-time and mid-process models, evaluates them on
a held-out split, and writes the diagnostic plots, the SHAP importance
figures, and a text summary of every number the report quotes.
"""

from __future__ import annotations

import os

import pandas as pd

from data_processing import (build_modeling_frame, load_acs, load_permits,
                             load_tracts)
from modeling import (feature_columns, plot_model_comparison,
                      plot_predictions, run_shap, split_features_target,
                      tune_models)

FIG = "figures"
RESULTS = "model_results.txt"


def _print_metrics(label: str, results: dict, lines: list[str]) -> None:
    """Record held-out metrics for one feature set in the summary lines."""
    for name in ["RandomForest", "GradientBoosting"]:
        res = results[name]
        lines.append(f"{label} | {name}")
        lines.append(f"  held-out MAE  = {res['mae']:.2f} days")
        lines.append(f"  held-out RMSE = {res['rmse']:.2f} days")
        lines.append(f"  held-out R^2  = {res['r2']:.3f}")
        lines.append(f"  CV MAE        = {res['cv_mae']:.2f} "
                     f"(+/- {res['cv_std']:.2f})")
        lines.append(f"  best params   = {res['best_params']}")


def _best_model(results: dict) -> str:
    """Return the model family with the lower held-out MAE."""
    if results["RandomForest"]["mae"] <= results["GradientBoosting"]["mae"]:
        return "RandomForest"
    return "GradientBoosting"


def main() -> None:
    os.makedirs(FIG, exist_ok=True)
    lines: list[str] = []

    permits = load_permits()
    acs = load_acs()
    tracts = load_tracts()
    frame = build_modeling_frame(permits, tracts, acs)
    lines.append(f"modeling frame shape: {frame.shape}")
    lines.append(f"target median: {frame['TotalDaysPlanReview'].median():.1f}")

    summary_rows = []
    for label, include_process in [("application-time", False),
                                   ("mid-process", True)]:
        print(f"[{label}] splitting features...", flush=True)
        X, y = split_features_target(frame, include_process)
        numeric, categorical = feature_columns(include_process)
        print(f"[{label}] tuning models (grid search)...", flush=True)
        results = tune_models(X, y, numeric, categorical)
        _print_metrics(label, results, lines)

        plot_predictions(results, label, f"pred_{label}.png")
        print(f"[{label}] predictions plotted", flush=True)

        best_name = _best_model(results)
        best = results[best_name]["pipeline"]
        X_train = results["split"][0]
        sample = X_train.sample(n=min(500, len(X_train)), random_state=42)
        print(f"[{label}] computing SHAP on {best_name}...", flush=True)
        importance = run_shap(best, sample, f"{label} ({best_name})",
                              f"shap_{label}.png")
        print(f"[{label}] SHAP done", flush=True)
        lines.append(f"{label} SHAP top features ({best_name}):")
        lines.append(importance.head(10).round(3).to_string())

        for name in ["RandomForest", "GradientBoosting"]:
            summary_rows.append({
                "label": label, "model": name,
                "mae": results[name]["mae"],
                "rmse": results[name]["rmse"], "r2": results[name]["r2"],
            })

    summary = pd.DataFrame(summary_rows)
    plot_model_comparison(summary, "model_comparison.png")
    summary.to_csv("model_metrics.csv", index=False)

    with open(RESULTS, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print("\nDone. Figures in", FIG, "| summary in", RESULTS)


if __name__ == "__main__":
    main()
