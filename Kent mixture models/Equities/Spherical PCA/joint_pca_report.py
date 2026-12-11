"""Read saved joint PCA mixtures; plots and verification never refit models."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display

import joint_pca_models as models
import joint_pca_experiment as experiment

COLORS = {"vMF unlinked": "#2878a9", "vMF linked": "#174d83",
          "Kent unlinked": "#c47b4a", "Kent linked": "#9a403d"}


def show(folder, raw, data):
    folder = Path(folder)
    figures = folder / "figures"; figures.mkdir(exist_ok=True)
    search = pd.read_csv(folder / "search.csv")
    selection = pd.read_csv(folder / "selections.csv")
    scores = pd.read_csv(folder / "scores.csv")
    contrasts = pd.read_csv(folder / "contrasts.csv")
    constraints = pd.read_csv(folder / "constraints.csv")
    display(search)
    if (audit := experiment.ci.audit_rows(folder)):
        display(pd.DataFrame(audit))
        display(pd.read_csv(folder / "nesting_gaps.csv"))
    display(selection.merge(scores, on=["id", "family", "K", "parameters"]))
    display(contrasts[contrasts.block == 20])
    def save(fig, label):
        fig.savefig(figures / f"{label}.png", dpi=170, bbox_inches="tight")
        plt.show()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")
    for family in models.FAMILIES:
        part = scores[scores.family == family].sort_values("K")
        if part.empty: continue
        axes[0].plot(part.K, part.test_joint_score, "o-", color=COLORS[family], label=family)
        axes[1].scatter(part.parameters, part.test_joint_score, color=COLORS[family], label=family)
    axes[0].set(xlabel="Mixture components K", ylabel="Test joint log score, nats/date",
                title="Same transformed features")
    axes[1].set(xlabel="Nominal mixture parameters", ylabel="Test joint log score, nats/date",
                title="Declared K grid")
    axes[0].legend(fontsize=8)
    save(fig, "joint_scores")
    main = contrasts[(contrasts.block == 20) & contrasts.comparison.str.contains("Kent", na=False)]
    fig, ax = plt.subplots(figsize=(10, max(3.5, .36 * len(main) + 1)), layout="constrained")
    for i, row in enumerate(main.itertuples()):
        ax.plot([row.lower, row.upper], [i, i], color="#276c91")
        ax.scatter(row.gain, i, color="#276c91")
    ax.axvline(0, color="gray", lw=1)
    ax.set(yticks=range(len(main)),
           yticklabels=[f"{r.view}: {r.comparison} ({r.candidate} vs {r.reference})" for r in main.itertuples()],
           xlabel="Paired test gain, nats/date (95% block interval)",
           title="Kent comparisons; positive favors left model")
    ax.tick_params(axis="y", labelsize=7)
    save(fig, "paired_kent_gains")
    starts = []
    for path in sorted((folder / "fits").glob("*.joblib")):
        record = joblib.load(path)
        fit = record["fit"]
        times = {} if fit is None else fit.get("stage_times", {})
        starts.append(dict(id=f'{record["family"].lower().replace(" ", "_")}_K{record["K"]:03d}',
                           family=record["family"], K=record["K"], start=record["start"],
                           partition_id=record.get("partition_id"),seed=record.get("seed"),error=record.get("error"),
                           status=record["status"], seconds=record["elapsed_seconds"],
                           iterations=0 if fit is None else fit["iterations"],
                           covariance_floor_hits=0 if fit is None else fit["covariance_floor_hits"],
                           gaussian_seconds=times.get("gaussian", 0.),
                           directional_seconds=times.get("directional", 0.),
                           normalizer_seconds=times.get("normalizer", 0.)))
    starts = pd.DataFrame(starts,columns=["id","family","K","start","partition_id","seed","error",
        "status","seconds","iterations","covariance_floor_hits","gaussian_seconds","directional_seconds",
        "normalizer_seconds"])
    if "actual_starts" in search:
        expected = search.set_index("id").actual_starts
        actual = starts.groupby("id").size().reindex(expected.index,fill_value=0)
        np.testing.assert_array_equal(actual,expected)
    starts.to_csv(folder / "starts.csv", index=False)
    display(starts.groupby(["family", "K"]).agg(starts=("start", "size"),
        median_seconds=("seconds", "median"), median_iterations=("iterations", "median"),
        max_covariance_floor_hits=("covariance_floor_hits", "max"),
        median_gaussian_seconds=("gaussian_seconds", "median"),
        median_directional_seconds=("directional_seconds", "median")))
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    for family in models.FAMILIES:
        part = starts[starts.family == family].groupby("K").seconds.median()
        if not part.empty: ax.plot(part.index, part.values, "o-", label=family, color=COLORS[family])
    ax.set(xlabel="Mixture components K", ylabel="Median seconds per start", yscale="log",
           title="Training time; includes Gaussian and directional updates")
    ax.legend(fontsize=8)
    save(fig, "runtime")
    display(constraints)
    if len(constraints):
        fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
        ax.scatter(range(len(constraints)), constraints.positive_ratio, label="2 lambda max / kappa")
        ax.scatter(range(len(constraints)), constraints.absolute_ratio, label="2 max |lambda| / kappa")
        ax.axhline(1, color="gray")
        ax.set(xlabel="Kent component across saved configurations", ylabel="Constraint ratio",
               title="Strict all-axis condition requires absolute ratio < 1")
        ax.legend()
        save(fig, "kent_constraints")
    test_q, test_z = experiment.split(data, "test")
    daily = pd.read_csv(folder / "daily_joint_scores.csv", index_col=0)
    for row in scores.itertuples():
        fit = joblib.load(folder / f"{row.id}.joblib")["fit"]
        fresh = models.score_parts(test_q, test_z, fit)[0]
        np.testing.assert_allclose(fresh, daily[row.id].to_numpy(), atol=1e-10, rtol=0)
    models.equity.fx.save_json(folder / "verification.json",
                               dict(saved_test_scores_recomputed=True,
                                    fit_start_counts_verified="actual_starts" in search))
    return scores, selection, contrasts


def state_profiles(folder, raw, data):
    folder = Path(folder)
    selection = pd.read_csv(folder / "selections.csv")
    q, z = experiment.split(data, "test")
    market = raw.test.mean(axis=1)
    breadth = (raw.test > 0).mean(axis=1)
    cutoff = np.quantile(raw.train.mean(axis=1), .05)
    downside = (market <= cutoff).astype(float)
    rows = []
    for row in selection[selection.view == "best_in_grid"].itertuples():
        fit = joblib.load(folder / f"{row.id}.joblib")["fit"]
        r = models.posterior(q, z, fit)
        for j in range(r.shape[1]):
            weight = r[:, j]; mass = float(weight.sum())
            if mass <= 0: continue
            rows.append(dict(family=row.family, K=row.K, component=j + 1,
                             effective_test_dates=mass,
                             mean_equal_weight_return=float(weight @ market / mass),
                             mean_positive_stock_breadth=float(weight @ breadth / mass),
                             down_market_event_rate=float(weight @ downside / mass)))
    profiles = pd.DataFrame(rows)
    profiles.to_csv(folder / "same_date_state_profiles.csv", index=False)
    display(profiles)
    if profiles.empty: return profiles
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for family in models.FAMILIES:
        part = profiles[profiles.family == family]
        if part.empty: continue
        ax.scatter(100 * part.mean_equal_weight_return, 100 * part.mean_positive_stock_breadth,
                   s=25 + 180 * part.effective_test_dates / len(raw.test),
                   color=COLORS[family], alpha=.7, label=family)
    ax.set(xlabel="Same-date mean equal-weight return (%)",
           ylabel="Same-date mean positive-stock breadth (%)",
           title="Validation-selected states; marker size is test mass")
    ax.legend(fontsize=8)
    fig.savefig(folder / "figures" / "same_date_profiles.png", dpi=170, bbox_inches="tight")
    plt.show()
    return profiles
