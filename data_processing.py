"""
Mark Wang and William Wang
CSE 163
Data loading, cleaning, and joining for the permit duration project.

Every function takes and returns plain pandas or geopandas objects so the
modeling module can be tested without touching the raw files. The cleaning
mirrors what the exploratory analysis established: comma formatted numerics,
two timestamp styles, impossible negative durations, and census missing
value codes. The output is one row per permit with the target duration and
the raw feature columns that the modeling module turns into design matrices.
"""

from __future__ import annotations

import os
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd

DATA = "data"

PERMIT_COLS = [
    "PermitNum", "PermitClassMapped", "PermitTypeMapped",
    "EstProjectCost", "TotalDaysPlanReview", "DaysOutCorrections",
    "NumberReviewCycles", "HousingUnitsAdded", "AppliedDate", "IssuedDate",
    "Latitude", "Longitude", "OriginalZip", "StatusCurrent",
    "DaysInitialPlanReview", "DaysPlanReviewCity",
]
REVIEW_COLS = [
    "PermitNum", "ReviewCycle", "ReviewType", "ReviewTeam",
    "ReviewResultDesc", "ReviewComplexityDesc", "ReviewerAssignDate",
    "ReviewerFinishDate", "TotalDaysPlanReview", "DaysOutCorrections",
    "NumberReviewCycles", "Latitude", "Longitude",
]
PERMIT_QUANT = [
    "TotalDaysPlanReview", "DaysInitialPlanReview", "DaysPlanReviewCity",
    "DaysOutCorrections", "NumberReviewCycles", "EstProjectCost",
    "HousingUnitsAdded",
]
RACE_COLS = ["white", "black", "asian", "aian", "two_or_more"]


def _to_numeric(series: pd.Series) -> pd.Series:
    """Convert comma formatted numeric strings to floats.

    Socrata returns some numeric fields as strings like '4,318', so commas
    have to be stripped before the conversion.
    """
    return pd.to_numeric(series.astype(str).str.replace(",", ""),
                         errors="coerce")


def _parse_dates(series: pd.Series) -> pd.Series:
    """Parse either ISO or '2018 Aug 31 12:00:00 AM' style timestamps."""
    return pd.to_datetime(series, errors="coerce", format="mixed")


def load_permits() -> pd.DataFrame:
    """Load and clean the formats in the building permits table."""
    df = pd.read_csv(os.path.join(DATA, "building_permits.csv"),
                     usecols=PERMIT_COLS, low_memory=False)
    for col in PERMIT_QUANT:
        df[col] = _to_numeric(df[col])
    for col in ["AppliedDate", "IssuedDate"]:
        df[col] = _parse_dates(df[col])
    df["Latitude"] = pd.to_numeric(df["Latitude"], errors="coerce")
    df["Longitude"] = pd.to_numeric(df["Longitude"], errors="coerce")
    return df


def load_reviews() -> pd.DataFrame:
    """Load and clean the plan review table.

    The raw CSV has a few rows with unterminated quotes, so the Python
    parser skips the broken lines rather than failing the whole read.
    """
    df = pd.read_csv(os.path.join(DATA, "plan_review.csv"),
                     usecols=REVIEW_COLS, engine="python",
                     on_bad_lines="skip")
    for col in ["ReviewCycle", "TotalDaysPlanReview", "DaysOutCorrections",
                "NumberReviewCycles"]:
        df[col] = _to_numeric(df[col])
    for col in ["ReviewerAssignDate", "ReviewerFinishDate"]:
        df[col] = _parse_dates(df[col])
    df["step_days"] = ((df["ReviewerFinishDate"]
                        - df["ReviewerAssignDate"]).dt.days)
    return df


def load_acs() -> pd.DataFrame:
    """Load census tract demographics; negatives are census missing codes."""
    df = pd.read_csv(os.path.join(DATA, "acs_tracts.csv"),
                     dtype={"GEOID": str})
    for col in df.columns:
        if col not in ("GEOID", "NAME"):
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df.loc[df[col] < 0, col] = np.nan
    return df


def load_tracts() -> gpd.GeoDataFrame:
    """Read the 2020 tract geometry and keep King County only."""
    zpath = os.path.join(DATA, "tl_2020_53_tract.zip")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(DATA)
    shp = os.path.join(DATA, "tl_2020_53_tract.shp")
    tracts = gpd.read_file(shp)
    return tracts[tracts["COUNTYFP"] == "033"].to_crs(epsg=4326)


def clean_permits(permits: pd.DataFrame) -> pd.DataFrame:
    """Keep only permits with a valid non-negative review duration.

    Permits without a duration never entered plan review or predate the
    fields, and negative durations are data entry errors, so both are
    excluded from every downstream analysis.
    """
    return permits[permits["TotalDaysPlanReview"] >= 0].copy()


def spatial_join_permits(permits: pd.DataFrame,
                         tracts: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Attach a census tract GEOID to each permit using its coordinates."""
    located = permits.dropna(subset=["Latitude", "Longitude"]).copy()
    pts = gpd.GeoDataFrame(
        located,
        geometry=gpd.points_from_xy(located["Longitude"],
                                    located["Latitude"]),
        crs="EPSG:4326",
    )
    return gpd.sjoin(pts, tracts[["GEOID", "geometry"]], how="left",
                     predicate="within")


def build_modeling_frame(permits: pd.DataFrame,
                         tracts: gpd.GeoDataFrame,
                         acs: pd.DataFrame) -> gpd.GeoDataFrame:
    """Build one row per permit with the target and raw feature columns.

    The permit is the unit of analysis. Tract income, population, and racial
    composition are attached through the spatial join, and the absolute race
    counts are converted to shares of tract population so they are comparable
    across tracts of different sizes.
    """
    clean = clean_permits(permits)
    joined = spatial_join_permits(clean, tracts)
    merged = joined.merge(acs, on="GEOID", how="left")
    for col in RACE_COLS:
        merged[f"{col}_share"] = merged[col] / merged["population"]
    return merged
