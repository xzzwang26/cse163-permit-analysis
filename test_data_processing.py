"""
Mark Wang and William Wang
CSE 163
Tests for the data loading and cleaning helpers.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Polygon

from data_processing import (_parse_dates, _to_numeric, build_modeling_frame,
                             clean_permits)


def test_to_numeric() -> None:
    """Comma formatted strings become floats, bad values become NaN."""
    series = pd.Series(["4,318", "12", "bad", None])
    out = _to_numeric(series)
    assert out.iloc[0] == 4318
    assert out.iloc[1] == 12
    assert np.isnan(out.iloc[2])
    assert np.isnan(out.iloc[3])


def test_parse_dates() -> None:
    """Both timestamp styles parse to the right year."""
    series = pd.Series(["2006-09-29", "2018 Aug 31 12:00:00 AM"])
    out = _parse_dates(series)
    assert out.iloc[0].year == 2006
    assert out.iloc[1].year == 2018


def test_clean_permits() -> None:
    """Negative and missing durations are dropped, zero is kept."""
    df = pd.DataFrame({"TotalDaysPlanReview": [100, -5, np.nan, 0, 50]})
    out = clean_permits(df)
    assert len(out) == 3
    assert (out["TotalDaysPlanReview"] >= 0).all()


def test_build_modeling_frame() -> None:
    """Race counts become shares of tract population after the join."""
    permits = pd.DataFrame({
        "PermitNum": ["P1"], "TotalDaysPlanReview": [100],
        "Latitude": [47.6], "Longitude": [-122.3],
    })
    tracts = gpd.GeoDataFrame(
        {"GEOID": ["53033000101"]},
        geometry=[Polygon([(-123, 47), (-123, 48), (-122, 48), (-122, 47)])],
        crs="EPSG:4326")
    acs = pd.DataFrame({
        "GEOID": ["53033000101"], "med_income": [50000], "population": [1000],
        "white": [500], "black": [100], "asian": [200], "aian": [50],
        "two_or_more": [150],
    })
    out = build_modeling_frame(permits, tracts, acs)
    assert len(out) == 1
    assert out["white_share"].iloc[0] == 0.5
    assert out["black_share"].iloc[0] == 0.1


def main() -> None:
    test_to_numeric()
    test_parse_dates()
    test_clean_permits()
    test_build_modeling_frame()
    print("test_data_processing: all tests passed")


if __name__ == "__main__":
    main()
