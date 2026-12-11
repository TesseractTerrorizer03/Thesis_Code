"""Refit only the volatility-adjusted GMMs for the Bloomberg 13-feature panel."""

import re
import sys
import warnings
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from bloomberg_ingestion import FEATURES, load_bloomberg_features

BLOOMBERG_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BLOOMBERG_DIR / "model_results"
SCALED_ROOT = RESULTS_DIR / "growth_inflation_13f_30_vmf_starts_scaled_gmm"
RUNS = ("growth_inflation_13f", "growth_inflation_13f_30_vmf_starts")
SUMMARY_FILE = "baseline_gmm_vmf_summary.csv"
SCORES_FILE = "baseline_gmm_vmf_daily_test_scores.csv"
SCALED_DAILY_FILE = "scaled_gmm_daily_scores.csv"
SPLIT_LENGTHS = (3108, 1036, 1037)
COVARIANCES = ("full", "diag")
FLOORS = (1e-6, 1e-4)
COMPONENTS = range(1, 11)
STARTS = 20
SCORE_COLUMNS = ["train_mean_loglik", "validation_mean_loglik", "test_mean_loglik"]


def gmm_scores(bundle, values):
    """Evaluate a saved GMM in the original feature units."""
    scale = bundle["scale"]
    if scale is None:
        return bundle["fit"].score_samples(values)
    return bundle["fit"].score_samples(values / scale) - bundle["scale_logdet"]


def scaled_daily_frame(parts, daily):
    """Build the scaled GMM score table with a date and split for each row."""
    names = ("train", "validation", "test")
    index = pd.MultiIndex.from_arrays(
        [np.concatenate([np.repeat(name, len(part)) for name, part in zip(names, parts)]),
         np.concatenate([part.index.to_numpy() for part in parts])],
        names=["split", "date"],
    )
    return pd.DataFrame(daily, index=index)


def fit_path(root, fit_id):
    slug = re.sub(r"[^A-Za-z0-9._=-]+", "_", fit_id)
    return root / "GMM" / "fits" / f"{slug}.joblib"


def write_atomically(path, write):
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        write(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    thesis = BLOOMBERG_DIR.parent
    for folder in (
        thesis / "GMM",
        thesis / "Kent mixture models" / "Equities",
        thesis / "Kent mixture models" / "Equities" / "Spherical PCA",
    ):
        sys.path.insert(0, str(folder))
    import size_direction_experiment as baseline
    import marginal_equity_experiment as equity_models

    baseline.SEED, baseline.MAX_ITER, baseline.TOL, baseline.MIN_EFFECTIVE = 42, 500, 1e-6, 5.0
    panel = load_bloomberg_features(BLOOMBERG_DIR)
    if list(panel.columns) != FEATURES or len(FEATURES) != 13 or len(panel) != sum(SPLIT_LENGTHS):
        raise ValueError("Expected the existing 5,181-date, 13-feature Bloomberg panel")
    train_end, validation_end = SPLIT_LENGTHS[0], sum(SPLIT_LENGTHS[:2])
    splits = (panel.iloc[:train_end], panel.iloc[train_end:validation_end], panel.iloc[validation_end:])
    train, _, test = splits
    raw_summary = pd.read_csv(RESULTS_DIR / RUNS[-1] / SUMMARY_FILE)
    saved_daily = pd.read_csv(RESULTS_DIR / RUNS[-1] / SCORES_FILE, index_col="date", parse_dates=True)
    pd.testing.assert_index_equal(saved_daily.index, test.index, check_names=False)

    scale = train.std(ddof=1).to_numpy()
    if not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Training scales must be positive and finite")
    scale_logdet = float(np.log(scale).sum())
    train_scaled = train.to_numpy() / scale
    metadata = {f"{name}_dates": [part.index[0].isoformat(), part.index[-1].isoformat()]
                for name, part in zip(("train", "validation", "test"), splits)}
    metadata.update(feature_names=list(panel.columns), data_rows=len(panel))
    rows, daily = [], {}
    # Retain enough information to check all 40 bundles before replacing published results.
    bundles = []
    with threadpool_limits(limits=1):
        for k in COMPONENTS:
            initializations = baseline.make_gmm_initializations(train_scaled, k, start_count=STARTS)
            for covariance in COVARIANCES:
                for floor in FLOORS:
                    equity_models.FLOOR = floor
                    fit_id = f"vol_adjusted|GMM|{covariance}|K={k}|reg={floor:g}"
                    diagnostics = []
                    best = None
                    for start, initialization in enumerate(initializations):
                        with warnings.catch_warnings(record=True) as caught:
                            warnings.simplefilter("always")
                            result = equity_models._fit(
                                {"family": f"GMM {covariance}", "K": k},
                                np.empty((len(train_scaled), 0)), train_scaled, initialization,
                                start, f"cartesian_{k}_{start}",
                            )
                        fit = result["fit"]
                        effective = (fit.predict_proba(train_scaled).sum(axis=0)
                                     if fit is not None else np.array([]))
                        diagnostics.append(dict(
                            start=start, status=result["status"], accepted=result["accepted"],
                            iterations=result["iterations"], min_effective=result.get("min_effective"),
                            effective_counts=effective.tolist(),
                            hard_counts=(np.bincount(fit.predict(train_scaled), minlength=k).tolist()
                                         if fit is not None else []),
                            collapsed_components=int((effective < baseline.MIN_EFFECTIVE).sum()),
                            warning="; ".join(str(item.message) for item in caught),
                            error=result.get("error", ""),
                        ))
                        if result["accepted"] and (best is None or result["fit_objective"] > best["fit_objective"]):
                            best = result
                    failures = Counter(item["status"] for item in diagnostics if not item["accepted"])
                    collapsed = [item["collapsed_components"] for item in diagnostics]
                    fit_file = fit_path(SCALED_ROOT, fit_id)
                    row = dict(
                        fit_id=fit_id, kind="GMM", model=f"GMM {covariance}", variant="vol_adjusted",
                        K=k, covariance=covariance, regularization=floor,
                        parameters=baseline.parameter_count(
                            baseline.Spec("GMM", k, covariance, floor), len(scale)),
                        status="accepted" if best else "no admissible start",
                        accepted_starts=sum(item["accepted"] for item in diagnostics),
                        iterations=best["iterations"] if best else None,
                        min_effective=best["min_effective"] if best else np.nan,
                        covariance_floor_hits=np.nan, concentration_cap_hit=False,
                        rejection_reasons="; ".join(f"{key} × {count}" for key, count in failures.items()),
                        warning_count=sum(bool(item["warning"]) for item in diagnostics),
                        collapsed_components_by_start=collapsed, max_collapsed_components=max(collapsed),
                    )
                    bundle = dict(fit=best["fit"] if best else None, scale=scale,
                                  scale_logdet=scale_logdet, **metadata)
                    if best:
                        scores = [gmm_scores(bundle, part.to_numpy()) for part in splits]
                        if not all(np.isfinite(values).all() for values in scores):
                            raise FloatingPointError(f"Nonfinite original-unit scores for {fit_id}")
                        row.update(zip(SCORE_COLUMNS, (float(values.mean()) for values in scores)))
                        deviance = -2 * scores[0].sum()
                        row["train_aic"] = deviance + 2 * row["parameters"]
                        row["train_bic"] = deviance + np.log(len(train)) * row["parameters"]
                        daily[fit_id] = np.concatenate(scores)
                    bundle["metadata"] = dict(row, diagnostics=diagnostics, scale_logdet=scale_logdet,
                                              fitting_coordinates="volatility_scaled", state_path=str(fit_file))
                    rows.append(row)
                    bundles.append((fit_file, bundle))
                    print(f"{fit_id}: {row['status']} ({row['accepted_starts']}/{STARTS} starts)", flush=True)

        scaled_summary = pd.DataFrame(rows)
        accepted = scaled_summary.loc[scaled_summary.status == "accepted"]
        assert len(rows) == len(COMPONENTS) * len(COVARIANCES) * len(FLOORS)
        assert set(accepted.covariance) == set(COVARIANCES)
        scaled_daily = scaled_daily_frame(splits, daily)
        for label, metric in zip(("train", "validation", "test"), SCORE_COLUMNS):
            np.testing.assert_allclose(scaled_daily.loc[label, accepted.fit_id].mean(),
                                       accepted[metric], atol=1e-10, rtol=0)

        # Reproduce every original raw GMM's saved scores before publishing the merged run.
        for row in raw_summary.query("kind == 'GMM' and variant == 'raw' and status == 'accepted'").itertuples():
            raw_bundle = joblib.load(fit_path(RESULTS_DIR / RUNS[-1], row.fit_id))
            assert all(raw_bundle[key] == value for key, value in metadata.items())
            raw_scores = [gmm_scores(raw_bundle, part.to_numpy()) for part in splits]
            np.testing.assert_allclose([values.mean() for values in raw_scores],
                                       [getattr(row, key) for key in SCORE_COLUMNS], atol=1e-8, rtol=0)
            np.testing.assert_allclose(raw_scores[-1], saved_daily[row.fit_id], atol=1e-8, rtol=0)

    for path, bundle in bundles:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_atomically(path, lambda temporary: joblib.dump(bundle, temporary, compress=3))
    summary = pd.concat([raw_summary, scaled_summary], ignore_index=True)
    scores = pd.concat([saved_daily, scaled_daily.loc["test"]], axis=1)
    write_atomically(SCALED_ROOT / SUMMARY_FILE, lambda path: summary.to_csv(path, index=False))
    write_atomically(SCALED_ROOT / SCORES_FILE, lambda path: scores.to_csv(path, index_label="date"))
    write_atomically(SCALED_ROOT / SCALED_DAILY_FILE, scaled_daily.to_csv)
    champions = (summary.query("kind == 'GMM' and status == 'accepted'")
                 .sort_values("validation_mean_loglik", ascending=False)
                 .drop_duplicates(["variant", "covariance"]))
    print(champions[["variant", "covariance", "K", "regularization", *SCORE_COLUMNS]].to_string(index=False))


if __name__ == "__main__":
    main()
