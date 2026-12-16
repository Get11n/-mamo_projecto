from collections.abc import Iterator

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

HORIZON = 3
SEASON = 12
SEED = 42


def seasonal_level_forecast(history, months, units, future_months):
    """Estimate the target month's seasonality and adjust it to the recent sales level."""
    past = history[:, -SEASON:]
    scale = np.maximum(np.abs(past).mean(axis=1), 1.0)
    month_profile = np.maximum(past / scale[:, None], 0.0)

    if history.shape[1] >= 2 * SEASON:
        previous = history[:, -2 * SEASON:-SEASON]
        previous_scale = np.maximum(np.abs(previous).mean(axis=1), 1.0)
        older_profile = np.maximum(previous / previous_scale[:, None], 0.0)
        older_weight = np.where((previous != 0).sum(axis=1) >= 6, 0.35, 0.0)
        month_profile = (1 - older_weight[:, None]) * month_profile + older_weight[:, None] * older_profile

    typical_profile = np.median(month_profile, axis=0)
    for unit in np.unique(units):
        mask = units == unit
        unit_profile = np.median(month_profile[mask], axis=0) if mask.sum() >= 20 else typical_profile
        month_profile[mask] = 0.70 * month_profile[mask] + 0.25 * unit_profile + 0.05

    recent = history[:, -4:] / np.maximum(month_profile[:, -4:], 0.20)
    current_level = 0.65 * np.median(recent, axis=1) + 0.35 * scale
    current_level = np.where(np.any(history[:, -4:] != 0, axis=1), current_level, 0.0)
    month_index = months[-SEASON:].month.get_indexer(future_months.month)
    return current_level[:, None] * month_profile[:, month_index]


def features_at_cutoff(history, months, units, future_months) -> Iterator:
    """Yield the features and sales scale for each of the three target months."""
    scale = np.maximum(np.abs(history[:, -SEASON:]).mean(axis=1), 1.0)
    normalized = history / scale[:, None]
    features = {"unit": units, "log_level": np.log1p(scale)}
    previous_year_start = history.shape[1] - SEASON
    if previous_year_start >= 3:
        previous_recent = normalized[:, previous_year_start - 3:previous_year_start]
        recent_vs_year_ago = (
            normalized[:, -3:].mean(axis=1) / np.maximum(previous_recent.mean(axis=1), 0.15)
        )
    else:
        recent_vs_year_ago = np.nan
    for index in (1, 2, 3, 4, 6, 12):
        features[f"recent_{index}"] = normalized[:, -index]
    for width in (3, 6, 12):
        recent = normalized[:, -width:]
        features[f"mean_{width}"] = recent.mean(axis=1)
        features[f"median_{width}"] = np.median(recent, axis=1)
        features[f"active_share_{width}"] = (recent != 0).mean(axis=1)
    features["spread_12"] = normalized[:, -12:].std(axis=1)

    seasonal = seasonal_level_forecast(history, months, units, future_months) / scale[:, None]
    for horizon, month in enumerate(future_months, start=1):
        season_index = history.shape[1] + horizon - 1 - SEASON
        frame = pd.DataFrame(features)
        frame["horizon"] = horizon
        frame["month_sin"] = np.sin(2 * np.pi * month.month / SEASON)
        frame["month_cos"] = np.cos(2 * np.pi * month.month / SEASON)
        frame["same_month_last_year"] = normalized[:, season_index]
        frame["early_season_level"] = normalized[:, max(0, season_index - 2):season_index + 1].mean(axis=1)
        previous_origin = season_index - horizon
        frame["same_season_recent_mean"] = (
            normalized[:, max(0, previous_origin - 2):previous_origin + 1].mean(axis=1)
            if previous_origin >= 0 else np.nan
        )
        frame["seasonal_forecast"] = seasonal[:, horizon - 1]
        frame["recent_vs_year_ago"] = recent_vs_year_ago
        yield frame, scale


def make_training_examples(history, months, units):
    inputs, targets, scales = [], [], []
    for past_count in range(SEASON, len(months)):
        target_months = months[past_count:past_count + HORIZON]
        examples = features_at_cutoff(history[:, :past_count], months[:past_count], units, target_months)
        for offset, (frame, scale) in enumerate(examples):
            inputs.append(frame)
            targets.append(history[:, past_count + offset] / scale)
            scales.append(scale)
    return pd.concat(inputs, ignore_index=True), np.concatenate(targets), np.concatenate(scales)


def predict_tree(history, months, units, future_months):
    """Train one model across products and forecast the three horizons directly."""
    inputs, targets, scales = make_training_examples(history, months, units)
    model = HistGradientBoostingRegressor(
        loss="absolute_error",
        categorical_features=["unit"],
        max_iter=110,
        max_leaf_nodes=15,
        min_samples_leaf=65,
        learning_rate=0.08,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=SEED,
    )
    with threadpool_limits(limits=2):
        model.fit(inputs, targets, sample_weight=scales ** 0.7)
        examples = features_at_cutoff(history, months, units, future_months)
        predictions = [model.predict(frame) * scale for frame, scale in examples]
    return np.column_stack(predictions)


def baseline_forecasts(history, known_months, target_months):
    return {
        "last_month": np.repeat(history[:, -1:], len(target_months), axis=1),
        "mean_12": np.repeat(history[:, -SEASON:].mean(axis=1, keepdims=True), len(target_months), axis=1),
        "same_month_last_year": history[:, known_months.get_indexer(target_months - SEASON)],
    }



def harmonic_forecast(history):
    """Fit a smooth annual seasonal curve and a trend to each product."""
    month_count = history.shape[1]
    observed_time = np.arange(month_count)
    future_time = np.arange(month_count, month_count + HORIZON)

    def design(time):
        return np.column_stack([
            np.ones(len(time)),
            time / month_count,
            np.sin(2 * np.pi * time / SEASON),
            np.sin(4 * np.pi * time / SEASON),
            np.cos(2 * np.pi * time / SEASON),
            np.cos(4 * np.pi * time / SEASON),
        ])

    observed_design = design(observed_time)
    future_design = design(future_time)

    # A month 24 months older receives half the weight of the latest month.
    weights = 2 ** ((observed_time - month_count + 1) / 24)
    penalty = np.diag([0, 5, 1, 1, 1, 1])
    system = observed_design.T @ (weights[:, None] * observed_design) + penalty
    right_side = observed_design.T @ (weights[:, None] * history.T)
    coefficients = np.linalg.solve(system, right_side)
    return (future_design @ coefficients).T


def forecast_all(history, known_months, units, target_months):
    """Return three competition baselines and the two final forecast variants."""
    predictions = baseline_forecasts(history, known_months, target_months)
    seasonal = seasonal_level_forecast(history, known_months, units, target_months)
    tree = predict_tree(history, known_months, units, target_months)

    # Adjust the same month last year using the change in the latest four months.
    average_volume = np.abs(history[:, -SEASON:]).mean(axis=1)
    smoothing = 0.30 * average_volume + 1
    recent_mean = history[:, -4:].mean(axis=1)
    previous_mean = history[:, -SEASON - 4:-SEASON].mean(axis=1)
    growth = (recent_mean + smoothing) / (np.maximum(previous_mean, 0) + smoothing)
    adjusted_last_year = predictions["same_month_last_year"] * np.clip(growth, 0.4, 2.4)[:, None]

    predictions["seasonal_profile"] = seasonal
    predictions["boosting"] = tree
    predictions["main"] = 0.65 * tree + 0.20 * seasonal + 0.15 * predictions["last_month"]
    predictions["alternative"] = 0.65 * tree + 0.35 * (0.70 * adjusted_last_year + 0.30 * seasonal)
    predictions["harmonic"] = harmonic_forecast(history)
    predictions["improved"] = np.maximum(
        0.50 * predictions["main"] + 0.50 * predictions["harmonic"], 0
    )
    return predictions
