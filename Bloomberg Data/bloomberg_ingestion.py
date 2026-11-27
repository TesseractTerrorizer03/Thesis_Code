"""Shared Bloomberg and as-of economic feature ingestion for Section 1."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


RETURN_LEVELS = [
    "SPXT Index",
    "LT09TRUU Index",
    "LUACTRUU Index",
    "LF98TRUU Index",
    "BCOMTR Index",
    "BBDXT Index",
    "SPVIXSTR Index",
    "NDUEEGF Index",
    "JPEIGLBL Index",
    "GDDUWXUS Index",
]

GROWTH_MARKET = "Market Growth (XLI/XLP)"
INFLATION_MARKET = "Market Inflation (USSWIT2 Curncy)"
GROWTH_ECONOMIC = "Economic Growth (CFNAI)"
INFLATION_ECONOMIC = "Economic Inflation (Core PCE 3-month annualized)"

FEATURES = [
    "SPXT Index",
    "LT09TRUU Index",
    "Credit 80/20",
    "BCOMTR Index",
    "BBDXT Index",
    "SPVIXSTR Index",
    "NDUEEGF Index",
    "JPEIGLBL Index",
    "GDDUWXUS Index",
    GROWTH_MARKET,
    INFLATION_MARKET,
    GROWTH_ECONOMIC,
    INFLATION_ECONOMIC,
]

ECONOMIC_SERIES = {
    GROWTH_ECONOMIC: "CFNAI",
    INFLATION_ECONOMIC: "Core PCE 3-month annualized (%)",
}

ECONOMIC_CSV = "economic_indicators_vintages.csv"
BLOOMBERG_CSV = "Project_Data.xlsx - Daily_Raw_Data.csv"
MARKET_TICKERS = [*RETURN_LEVELS, "XLI US Equity", "XLP US Equity", "USSWIT2 Curncy"]
POSITIVE_LEVELS = [*RETURN_LEVELS, "XLI US Equity", "XLP US Equity"]


def _read_bloomberg_levels(csv_path: Path) -> dict[str, pd.Series]:
    raw = pd.read_csv(csv_path)
    ticker_columns = {
        str(raw.columns[index]).strip(): index
        for index in range(0, len(raw.columns), 2)
    }
    missing = sorted(set(MARKET_TICKERS).difference(ticker_columns))
    if missing:
        raise ValueError(f"Bloomberg CSV is missing required tickers: {missing}")

    levels: dict[str, pd.Series] = {}
    for name in MARKET_TICKERS:
        index = ticker_columns[name]
        if index + 1 >= len(raw.columns):
            raise ValueError(f"Missing value column for Bloomberg ticker {name}")
        dates = pd.to_datetime(raw.iloc[:, index], format="%m/%d/%Y", errors="coerce")
        values = pd.to_numeric(raw.iloc[:, index + 1], errors="coerce")
        valid = dates.notna() & values.notna()
        series = pd.Series(
            values.loc[valid].to_numpy(dtype=float),
            index=pd.DatetimeIndex(dates.loc[valid]),
            name=name,
        )
        series = series[~series.index.duplicated(keep="last")].sort_index()
        if not np.isfinite(series.to_numpy(dtype=float)).all():
            raise ValueError(f"Bloomberg values contain nonfinite values in {name}")
        if name in POSITIVE_LEVELS and (series <= 0).any():
            raise ValueError(f"Nonpositive Bloomberg price/index level in {name}")
        levels[name] = series
    return levels


def _read_economic_vintages(csv_path: Path) -> pd.DataFrame:
    required = {
        "series",
        "observation_month",
        "release_date",
        "available_date",
        "vintage_date",
        "value",
    }
    data = pd.read_csv(csv_path)
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Economic vintage CSV is missing columns: {sorted(missing)}")

    for column in ("observation_month", "release_date", "available_date", "vintage_date"):
        data[column] = pd.to_datetime(data[column], errors="coerce")
    data["value"] = pd.to_numeric(data["value"], errors="coerce")
    if data[list(required)].isna().any().any():
        raise ValueError("Economic vintage CSV contains missing values in required fields")
    if not np.isfinite(data["value"].to_numpy(dtype=float)).all():
        raise ValueError("Economic vintage CSV contains nonfinite values")
    if (data["observation_month"] > data["available_date"]).any():
        raise ValueError("Economic vintage CSV contains observations unavailable on their release date")
    if (data["release_date"] > data["available_date"]).any():
        raise ValueError("Economic release dates cannot be later than their available dates")
    if (data["vintage_date"] > data["available_date"]).any():
        raise ValueError("Economic vintage dates cannot be later than their available dates")
    return data


def _latest_asof_series(
    economic: pd.DataFrame,
    series_name: str,
    feature_name: str,
    market_dates: pd.DatetimeIndex,
) -> pd.Series:
    rows = economic.loc[
        economic["series"].eq(series_name),
        ["observation_month", "available_date", "vintage_date", "value"],
    ].copy()
    rows = rows.dropna(subset=["value"])
    if rows.empty:
        raise ValueError(f"No vintage history found for economic series {series_name!r}")

    # Each vintage contains the full revised monthly history. Select that
    # vintage's latest available observation, then carry the release forward.
    snapshots = (
        rows.sort_values(["available_date", "vintage_date", "observation_month"])
        .drop_duplicates(["available_date", "vintage_date"], keep="last")
        .sort_values(["available_date", "vintage_date"])
        .drop_duplicates("available_date", keep="last")
    )
    left = pd.DataFrame({"market_date": market_dates}).sort_values("market_date")
    right = snapshots[["available_date", "value"]].sort_values("available_date")
    aligned = pd.merge_asof(
        left,
        right,
        left_on="market_date",
        right_on="available_date",
        direction="backward",
        allow_exact_matches=True,
    )
    known = aligned["available_date"].notna()
    if (aligned.loc[known, "available_date"] > aligned.loc[known, "market_date"]).any():
        raise ValueError(f"Future {series_name} vintage entered the daily panel")
    return pd.Series(
        aligned["value"].to_numpy(dtype=float),
        index=pd.DatetimeIndex(aligned["market_date"]),
        name=feature_name,
    )


def load_bloomberg_features(bloomberg_dir: str | Path | None = None) -> pd.DataFrame:
    """Return the 13-feature daily panel with revision-aware economic inputs.

    Daily market features use a strict inner join. Monthly indicators use the
    latest released vintage available on each market date and carry forward.
    """
    folder = Path(bloomberg_dir) if bloomberg_dir is not None else Path(__file__).parent
    levels = _read_bloomberg_levels(folder / BLOOMBERG_CSV)

    level_returns = {
        name: values.pct_change(fill_method=None).dropna()
        for name, values in levels.items()
        if name in RETURN_LEVELS
    }
    credit = (
        0.8 * level_returns["LUACTRUU Index"]
        + 0.2 * level_returns["LF98TRUU Index"]
    ).rename("Credit 80/20")

    return_features = {
        name: level_returns[name].rename(name)
        for name in RETURN_LEVELS
        if name not in {"LUACTRUU Index", "LF98TRUU Index"}
    }
    return_features = {
        "SPXT Index": return_features["SPXT Index"],
        "LT09TRUU Index": return_features["LT09TRUU Index"],
        "Credit 80/20": credit,
        "BCOMTR Index": return_features["BCOMTR Index"],
        "BBDXT Index": return_features["BBDXT Index"],
        "SPVIXSTR Index": return_features["SPVIXSTR Index"],
        "NDUEEGF Index": return_features["NDUEEGF Index"],
        "JPEIGLBL Index": return_features["JPEIGLBL Index"],
        "GDDUWXUS Index": return_features["GDDUWXUS Index"],
    }

    growth_index = levels["XLI US Equity"].index.intersection(levels["XLP US Equity"].index)
    market_growth = (
        levels["XLI US Equity"].reindex(growth_index)
        / levels["XLP US Equity"].reindex(growth_index)
    ).rename(GROWTH_MARKET)
    market_inflation = levels["USSWIT2 Curncy"].rename(INFLATION_MARKET)

    # Strict inner join across all daily market inputs. In particular, missing
    # USSWIT2 dates are not filled or interpolated.
    market = pd.concat(
        [*return_features.values(), market_growth, market_inflation],
        axis=1,
        join="inner",
    ).sort_index()
    if market.empty or not market.index.is_unique or not market.index.is_monotonic_increasing:
        raise ValueError("Daily market panel must have unique, increasing dates")

    economic = _read_economic_vintages(folder / ECONOMIC_CSV)
    economic_features = [
        _latest_asof_series(economic, series_name, feature_name, market.index)
        for feature_name, series_name in ECONOMIC_SERIES.items()
    ]
    frame = pd.concat([market, *economic_features], axis=1, join="inner").dropna().sort_index()

    if frame.columns.tolist() != FEATURES:
        raise ValueError(f"Unexpected Bloomberg feature order: {frame.columns.tolist()}")
    if frame.shape[1] != 13:
        raise ValueError(f"Expected 13 Bloomberg features, got {frame.shape[1]}")
    if frame.empty or not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError("Bloomberg panel dates must be nonempty, unique, and increasing")
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("Bloomberg feature panel contains nonfinite values")

    # Keep the specified market indicators as levels and verify their formulas
    # against the source Bloomberg observations on the final strict-join dates.
    expected_growth = (
        levels["XLI US Equity"].reindex(frame.index)
        / levels["XLP US Equity"].reindex(frame.index)
    ).to_numpy(dtype=float)
    if not np.allclose(frame[GROWTH_MARKET].to_numpy(dtype=float), expected_growth, rtol=0.0, atol=1e-12):
        raise ValueError("Market Growth must equal the XLI / XLP level ratio")
    expected_inflation = levels["USSWIT2 Curncy"].reindex(frame.index).to_numpy(dtype=float)
    if not np.allclose(frame[INFLATION_MARKET].to_numpy(dtype=float), expected_inflation, rtol=0.0, atol=1e-12):
        raise ValueError("Market Inflation must equal the USSWIT2 Curncy level")
    return frame
