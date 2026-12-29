import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern

STRAPS = ["left_strap_cm", "right_strap_cm"]
ANGLES = ["forward_deg", "sideways_deg", "shoulder_deg"]
SCALES = np.array([3.0, 2.0, 3.0])


def setting(pair, **metrics):
    return dict(zip(STRAPS, map(float, pair)), **metrics)


INITIAL = ["no_backpack", "comfortable", "equal_straps"] + [
    f"{side}_longer_{offset}cm" for side in ("right", "left") for offset in (2, 4, 6)
]
LIMIT = 10
HALF_RANGE = 7.85 / 2
WARNING = "Experimental only. Faulty or uncalibrated sensors can distort both force penalties."


def progress(rows):
    labels = rows["condition"].tolist()
    n = max(0, len(labels) - len(INITIAL))
    expected = INITIAL[:len(labels)] + [f"optimization_{i+1}" for i in range(n)]

    if labels != expected or n > LIMIT:
        raise ValueError("Unexpected, repeated or out-of-order conditions. Check this trial before continuing.")

    return n


def force_terms(fsr, calibration=None):
    if calibration is None:
        total = fsr.sum(axis=1)
        scale = np.median(total[:8])
    else:
        try:
            weight = float(calibration["backpack_mass_kg"]) * 9.81
            columns = []

            for i, side in enumerate(("left", "right")):
                points = np.asarray(calibration[side], dtype=float)

                if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
                    raise ValueError("Provide at least two [reading, newtons] pairs per side")

                raw, force = points.T

                if not np.isfinite(points).all() or (points < 0).any() or (np.diff(raw) <= 0).any():
                    raise ValueError("Invalid calibration points or order")

                if not ((np.diff(force) > 0).all() or (np.diff(force) < 0).all()):
                    raise ValueError("Calibration must be monotonic")

                if fsr[:, i].min() < raw[0] or fsr[:, i].max() > raw[-1]:
                    raise ValueError(f"{side} reading outside calibration range")

                columns.append(np.interp(fsr[:, i], raw, force))

            fsr = np.column_stack(columns)
            total = fsr.sum(axis=1)
            scale = weight

        except (KeyError, TypeError) as exc:
            raise ValueError("Invalid calibration format") from exc

    if not np.isfinite(scale) or scale <= 0 or (total <= 0).any():
        raise ValueError("Invalid combined readings or normalization scale")

    return (total / scale)**2, ((fsr[:, 0] - fsr[:, 1]) / total)**2, float(scale)


def fit_trial(rows, ei_threshold=0.001, calibration=None):
    n = progress(rows)

    if len(rows) < len(INITIAL):
        raise ValueError(f"Missing condition {INITIAL[len(rows)]}")

    if rows["trial_id"].nunique(dropna=False) != 1:
        raise ValueError("Expected one trial_id")

    baseline = rows["condition"].eq("no_backpack")

    if baseline.sum() != 1 or rows["condition"].isna().any():
        raise ValueError("Expected labeled conditions and one no_backpack row")

    loaded = rows.loc[~baseline]

    X = loaded[STRAPS].to_numpy(dtype=float)
    angles = loaded[ANGLES].to_numpy(dtype=float)
    reference = rows.loc[baseline, ANGLES].to_numpy(dtype=float)[0]
    centers = loaded["comfortable_average_cm"].dropna().astype(float).unique()

    if len(centers) != 1 or not np.isfinite(centers[0]) or centers[0] <= HALF_RANGE:
        raise ValueError(f"Expected one consistent comfortable_average_cm above {HALF_RANGE}")

    if not np.isfinite(X).all() or (X <= 0).any() or len(np.unique(X, axis=0)) < 2:
        raise ValueError("Need at least two distinct positive strap settings")

    if not np.isfinite(angles).all() or not np.isfinite(reference).all():
        raise ValueError("Missing or invalid posture angles")

    posture = ((angles - reference) / SCALES) ** 2

    if not {"left_fsr", "right_fsr"}.issubset(loaded.columns):
        raise ValueError("Missing left_fsr or right_fsr")

    fsr = loaded[["left_fsr", "right_fsr"]].to_numpy(dtype=float)

    if not np.isfinite(fsr).all() or (fsr < 0).any():
        raise ValueError("Loaded FSR readings must be finite and nonnegative")

    total = fsr.sum(axis=1)

    if (total == 0).any():
        raise ValueError("Both FSR readings are zero for a loaded setting")

    load_penalty, imbalance, scale = force_terms(fsr, calibration)

    losses = np.column_stack(
        (posture, load_penalty, imbalance)
    ).mean(axis=1)

    valid = np.all(np.abs(X - centers[0]) <= HALF_RANGE, axis=1)
    if not valid.any():
        raise ValueError("No measured configurations within adjustment range")

    best = np.where(valid, losses, np.inf).argmin()
    log_losses = np.log(np.maximum(losses, 1e-10))

    model = GaussianProcessRegressor(
        kernel=Matern(length_scale=[3.0, 3.0], nu=2.5),
        optimizer=None,
        normalize_y=True,
        alpha=0.15
    ).fit(X, log_losses)

    center = centers[0]

    axis = np.arange(
        np.ceil((center - HALF_RANGE) * 10),
        np.floor((center + HALF_RANGE) * 10) + 1
    ) / 10

    grid = np.array(np.meshgrid(axis, axis)).reshape(2, -1).T

    mu, sigma = model.predict(grid, return_std=True)

    mean = np.exp(mu + 0.5 * sigma**2)
    std = mean * np.sqrt(np.expm1(sigma**2))
    optimum = mean.argmin()

    # Use the lowest predicted mean among measured, feasible settings.
    fitted_mu, fitted_sd = model.predict(X[valid], return_std=True)
    incumbent = np.exp(fitted_mu + 0.5 * fitted_sd**2).min()

    z = np.divide(
        np.log(incumbent) - mu,
        sigma,
        out=np.zeros_like(mu),
        where=sigma > 0
    )
    ei = incumbent * norm.cdf(z) - mean * norm.cdf(z - sigma)

    # Convert normalized observation variance to a log-loss standard deviation.
    tau = log_losses.std() * np.sqrt(model.alpha)
    denom = np.hypot(tau, sigma)
    adjustment = 1 - np.divide(
        tau, denom, out=np.ones_like(mu), where=denom > 0
    )
    ei = np.maximum(ei, 0) * adjustment

    for pair in X:
        ei[np.all(np.isclose(grid, pair, rtol=0, atol=1e-8), axis=1)] = -np.inf

    candidate = ei.argmax()
    next_setting = None
    reason = None

    if n >= LIMIT:
        reason = "iteration_limit"
    elif np.isneginf(ei).all():
        reason = "no_candidates"
    elif np.ptp(losses) == 0:
        reason = "identical_losses"
    elif ei[candidate] <= ei_threshold:
        reason = "ei_threshold"
    else:
        next_setting = setting(
            grid[candidate],
            expected_improvement=float(ei[candidate])
        )

    observed = setting(
        X[best],
        condition=str(loaded.iloc[best]["condition"]),
        loss=float(losses[best])
    )

    return {
        "warning": WARNING,
        "iterations": n,
        "stop_reason": reason,
        "final_configuration": observed if reason else None,
        "zero_fsr_rows": int((fsr == 0).any(axis=1).sum()),
        "force_mode": "calibration_curve" if calibration else "raw",
        "force_scale": scale,
        "best_observed": observed,
        "observations": [
            setting(x, condition=label, loss=float(loss))
            for x, label, loss in zip(X, loaded["condition"], losses)
        ],
        "predicted_optimum": setting(
            grid[optimum],
            predicted_loss=float(mean[optimum]),
            std_loss=float(std[optimum])
        ),
        "next_candidate": next_setting,
    }


def calibration_for(path, trial_id):
    file = Path(path).parent / "results" / f"trial_{int(trial_id)}_calibration.json"
    return json.loads(file.read_text()) if file.exists() else None


def fit_trials(path=None):
    if path is None:
        folder = Path(__file__).resolve().parent
        path = folder.parent / "trials.csv" if folder.name == "python" else folder / "trials.csv"

    data = pd.read_csv(
        path,
        dtype={"trial_id": str},
        float_precision="round_trip"
    )

    if data.empty or data["trial_id"].isna().any():
        raise ValueError("Expected nonempty trials with trial IDs")

    results = {}

    for trial_id, rows in data.groupby("trial_id", sort=False):
        try:
            results[trial_id] = fit_trial(
                rows,
                calibration=calibration_for(path, trial_id)
            )
        except ValueError as error:
            results[trial_id] = {"error": str(error)}

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", nargs="?")
    print(json.dumps(fit_trials(parser.parse_args().csv), indent=2, allow_nan=False))