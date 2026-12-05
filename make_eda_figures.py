"""
Mark Wang and William Wang
CSE 163
Regenerate the two exploratory figures used in the final report with the
same clean styling as the modeling figures.

Produces the tract-level duration choropleth and the correction-rate bar
chart so the whole report shares one visual style.
"""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np

from data_processing import (clean_permits, load_permits, load_reviews,
                             load_tracts, spatial_join_permits)
from modeling import SLATE, STEEL, style_axes

FIG = "figures"


def make_choropleth() -> None:
    """Median review duration by census tract, as a clean filled map."""
    permits = clean_permits(load_permits())
    tracts = load_tracts()
    permit_tracts = spatial_join_permits(permits, tracts)
    med = permit_tracts.groupby("GEOID")["TotalDaysPlanReview"].median()
    merged = tracts[["GEOID", "geometry"]].merge(med, on="GEOID", how="left")
    fig, ax = plt.subplots(figsize=(8.5, 8))
    merged.plot(column="TotalDaysPlanReview", ax=ax, cmap="OrRd",
                legend=True, legend_kwds={"label": "Median review days",
                                          "shrink": 0.7},
                missing_kwds={"color": "#F0F0F0"}, linewidth=0.3,
                edgecolor="#FFFFFF")
    ax.set_axis_off()
    ax.set_title("Median permit review duration by census tract", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "joined_duration_choropleth.png"),
                dpi=160, bbox_inches="tight")
    plt.close(fig)


def make_cycle_rate() -> None:
    """Correction rate by review cycle, with value labels."""
    permits = clean_permits(load_permits())
    reviews = load_reviews()
    permit_keys = ["PermitNum", "PermitClassMapped", "TotalDaysPlanReview",
                   "NumberReviewCycles"]
    review_keys = ["PermitNum", "ReviewCycle", "ReviewType",
                   "ReviewResultDesc"]
    merged = permits[permit_keys].merge(reviews[review_keys],
                                        on="PermitNum", how="inner")
    merged["corrections"] = (merged["ReviewResultDesc"]
                             == "Corrections Required")
    g = merged.groupby("ReviewCycle")["corrections"].agg(["mean", "size"])
    g = g[g["size"] >= 50].head(6)

    fig, ax = plt.subplots(figsize=(8, 4.6))
    x = np.arange(len(g))
    ax.bar(x, g["mean"] * 100, color=STEEL, width=0.62)
    for xi, rate, n in zip(x, g["mean"], g["size"]):
        ax.text(xi, rate * 100 + 1.5, f"{rate*100:.0f}%", ha="center",
                fontsize=10, color=SLATE)
        ax.text(xi, 2, f"n={int(n):,}", ha="center", fontsize=7.5,
                color="white")
    ax.set_xticks(x)
    ax.set_xticklabels([str(int(c)) for c in g.index], fontsize=11)
    ax.set_xlabel("Review cycle")
    ax.set_ylabel("Steps requiring corrections (%)")
    ax.set_ylim(0, 75)
    ax.set_title("Correction rate is highest in the first review cycle",
                 fontsize=13)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "joined_cycle_correction_rate.png"),
                dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    os.makedirs(FIG, exist_ok=True)
    make_choropleth()
    print("choropleth done", flush=True)
    make_cycle_rate()
    print("cycle rate done", flush=True)


if __name__ == "__main__":
    main()
