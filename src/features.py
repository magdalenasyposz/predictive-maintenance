from __future__ import annotations

import pandas as pd
import numpy as np


def add_rul(df: pd.DataFrame, max_rul: int = 125) -> pd.DataFrame:
    """Add a piecewise-linear RUL column to training data.

    Engines are assumed to operate normally until max_rul cycles before failure,
    then degrade linearly to 0.  This cap (piece-wise linear target) is the
    standard approach in the CMAPSS literature and avoids penalising the model
    for not predicting degradation in the healthy phase.
    """
    max_cycles = df.groupby("engine_id")["cycle"].max().rename("_max_cycle")
    df = df.join(max_cycles, on="engine_id")
    df["RUL"] = (df["_max_cycle"] - df["cycle"]).clip(upper=max_rul)
    return df.drop(columns="_max_cycle")


def rolling_features(
    df: pd.DataFrame,
    windows: list[int] | tuple[int, ...] = (5, 10),
    sensors: list[str] | None = None,
) -> pd.DataFrame:
    """Add per-engine rolling mean and std for each sensor.

    Rolling statistics smooth out cycle-to-cycle noise — the same way a
    low-pass filter is applied to a noisy physical signal before analysis.
    """
    if sensors is None:
        sensors = [c for c in df.columns if c.startswith("s") and "_r" not in c]

    df = df.copy()
    for w in windows:
        for s in sensors:
            grp = df.groupby("engine_id")[s]
            df[f"{s}_rmean{w}"] = grp.transform(
                lambda x, _w=w: x.rolling(_w, min_periods=1).mean()
            )
            df[f"{s}_rstd{w}"] = grp.transform(
                lambda x, _w=w: x.rolling(_w, min_periods=1).std().fillna(0)
            )
    return df


def drop_flat_sensors(
    df: pd.DataFrame, threshold: float = 0.005
) -> tuple[pd.DataFrame, list[str]]:
    """Remove sensors whose coefficient of variation is below threshold.

    Returns the cleaned DataFrame and the list of dropped column names.
    """
    sensor_cols = [c for c in df.columns if c.startswith("s") and "_r" not in c]
    mean_abs = df[sensor_cols].mean().abs().replace(0, 1)
    cv = df[sensor_cols].std() / mean_abs
    flat = cv[cv < threshold].index.tolist()
    return df.drop(columns=flat), flat


def normalize(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Min-max normalise feature_cols to [0, 1] using training-set statistics.

    Fitting only on the training set prevents data leakage from the test set.
    """
    mins = train_df[feature_cols].min()
    maxs = train_df[feature_cols].max()
    rng = (maxs - mins).replace(0, 1)  # avoid division by zero for constant cols

    train_n = train_df.copy()
    test_n = test_df.copy()
    train_n[feature_cols] = (train_df[feature_cols] - mins) / rng
    test_n[feature_cols] = (test_df[feature_cols] - mins) / rng

    return train_n, test_n
