"""Train-only spherical/Euclidean PCA, four-family joint mixture search, no import-time run."""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import json
import time

import joblib
import numpy as np
import pandas as pd
from scipy.optimize._numdiff import approx_derivative
from threadpoolctl import threadpool_limits

import spca_experiment as spca
import pca_experiment as linear_pca
import joint_pca_models as models

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "joint_pca_results"
FAMILIES = models.FAMILIES
STARTS = 4
ci = models.equity.ci


def validate_choices(k, p, components):
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 2 <= k <= 49:
        raise ValueError("TANGENT_COMPONENTS must be an integer from 2 to 49.")
    if isinstance(p, bool) or not isinstance(p, (int, np.integer)) or not 1 <= p <= 50:
        raise ValueError("EUCLIDEAN_COMPONENTS must be an integer from 1 to 50.")
    if int(k) + int(p) > 50:
        raise ValueError("Require tangent components + Euclidean components <= 50.")
    return int(k), int(p), ci.component_grid(components)


def preview(raw=None):
    raw = spca.original_data() if raw is None else raw
    sphere, tpca, angular = spca.training_spca(raw)
    ordinary, euclidean = linear_pca.pca_preview(raw)
    diagnostics = spca.preview_diagnostics(raw, sphere, tpca, angular)
    return raw, sphere, tpca, angular, ordinary, euclidean, diagnostics


def numerical_gate(d):
    """vMF limit, independent anisotropic integral, and finite-difference gradient."""
    kn = models.equity.kn
    for kappa in (0., 1., 10., 100.):
        exact = kn.normalizer(kappa, np.zeros(d - 1))
        numeric = kn.normalizer(kappa, np.zeros(d - 1), force_numeric=True)
        np.testing.assert_allclose([numeric.logz, numeric.dkappa],
                                   [exact.logz, exact.dkappa], atol=2e-8, rtol=0)
    lam = np.linspace(-1., 1., d - 1)
    result = kn.normalizer(10., lam)
    if d in (3, 4):
        reference = kn.direct_sphere_log_normalizer(10., lam)
    else:
        reference, _ = kn.reference_normalizer(10., lam)
    np.testing.assert_allclose(result.logz, reference, atol=2e-7, rtol=0)
    point = np.r_[10., lam]
    finite = approx_derivative(
        lambda value: kn.normalizer(value[0], value[1:], constrained=False).logz,
        point).ravel()
    np.testing.assert_allclose(np.r_[result.dkappa, result.dlambda], finite,
                               atol=2e-7, rtol=2e-6)
    return True


def euclidean_reconstruction(raw, pca):
    rows = []
    for split in ("train", "validation"):
        x = getattr(raw, split)
        scores = pca.transform(x)
        squared_tail = np.cumsum(scores[:, ::-1] ** 2, axis=1)[:, ::-1]
        for p in range(1, x.shape[1] + 1):
            omitted = squared_tail[:, p] if p < x.shape[1] else np.zeros(len(x))
            rows.append(dict(split=split, euclidean_components=p,
                             reconstruction_rmse=float(np.sqrt(np.mean(omitted) / x.shape[1]))))
    return pd.DataFrame(rows)


def features(raw, sphere, tpca, pca, k, p):
    k, p, _ = validate_choices(k, p, [1])
    _, coordinates, _ = spca.tangent_coordinates(raw.frame.to_numpy(), sphere, tpca)
    q = spca.compressed_sphere(coordinates, k)
    z = pca.transform(raw.frame.to_numpy())[:, :p]
    models.validate(q, z)
    return dict(q=q, z=z, tangent=coordinates[:, :k], a=raw.a, b=raw.b,
                dates=raw.frame.index, pca_variance=pca.explained_variance_[:p])


def split(data, name):
    sl = {"train": slice(None, data["a"]), "validation": slice(data["a"], data["b"]),
          "test": slice(data["b"], None)}[name]
    return data["q"][sl], data["z"][sl]


def dependence(data, split_name="validation"):
    sl = {"train": slice(None, data["a"]),
          "validation": slice(data["a"], data["b"])}[split_name]
    a, z = data["tangent"][sl], data["z"][sl]
    matrix = np.corrcoef(a.T, z.T)[:a.shape[1], a.shape[1]:]
    return matrix, float(np.nanmax(np.abs(matrix)))


def specifications(k, p, components):
    k, p, components = validate_choices(k, p, components)
    return [dict(id=f"{family.lower().replace(' ', '_')}_K{K:03d}", family=family,
                 K=K, parameters=models.parameter_count(family, K, k + 1, p))
            for K in components for family in FAMILIES]


def directory(raw, data, tpca, pca, k, p, components, floor, config):
    sources = [Path(__file__), ROOT / "joint_pca_models.py", ROOT / "spca_experiment.py",
               ROOT.parent / "equity_experiment.py", ROOT.parent.parent / "kent_models.py",
               ROOT.parent.parent / "kent_numerics.py", Path(models.b.__file__)]
    engine = hashlib.sha256(b"".join(path.read_bytes() for path in sources)).hexdigest()
    protocol = dict(engine=engine, geomstats=importlib.metadata.version("geomstats"),
                    raw_hash=models.b.array_digest(raw.frame.to_numpy()),
                    q_hash=models.b.array_digest(data["q"]), z_hash=models.b.array_digest(data["z"]),
                    tangent_basis_hash=models.b.array_digest(np.asarray(tpca.components_)),
                    tangent_pole_hash=models.b.array_digest(np.asarray(tpca.base_point_)),
                    pca_basis_hash=models.b.array_digest(pca.components_),
                    pca_mean_hash=models.b.array_digest(pca.mean_),
                    tangent_components=k, euclidean_components=p, mixture_components=list(components),
                    initialization=ci.protocol(config,components),
                    covariance="full shared across components; eigenvalue-constrained M-step",
                    covariance_floor=floor, starts=STARTS, families=FAMILIES,
                    splits=models.b.split_table({"equities": raw}).to_dict("records"),
                    fit="train only; validation selection; no development refit",
                    score="joint area(S^k) x Lebesgue(R^p), no original-return Jacobian",
                    bootstrap_blocks=[5, 20, 60], bootstrap_repetitions=1500)
    token = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()[:16]
    folder = OUT / token
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "protocol.json"
    if path.exists():
        assert json.loads(path.read_text()) == protocol
    else:
        models.equity.fx.save_json(path, protocol)
    joblib.dump(dict(pole=np.asarray(tpca.base_point_), tangent_basis=np.asarray(tpca.components_),
                     pca_mean=pca.mean_, pca_basis=pca.components_), folder / "training_transforms.joblib")
    models.equity.fx.save_json(OUT / "latest.json", dict(run=token, k=k, p=p, K=list(components)))
    return folder


def save(path, value):
    temp = path.with_suffix(".tmp")
    joblib.dump(value, temp, compress=3)
    temp.replace(path)


def search(folder, data, specs, floor, config):
    train_q, train_z = split(data, "train")
    val_q, val_z = split(data, "validation")
    fit_dir = folder / "fits"; fit_dir.mkdir(exist_ok=True)
    geometry = ci.TrainingGeometry(train_q,train_z,config)
    rows = []
    for K in sorted(set(s["K"] for s in specs)):
        initial_path = folder / f"initializations_K{K:03d}.joblib"
        pool = ci.checkpoint(initial_path,lambda:geometry.pool(K,STARTS,models.b.SEED))
        ci.audit(folder,K,pool)
        counts = ci.fit_counts(pool)
        for spec in (s for s in specs if s["K"] == K):
            family = spec["family"]
            starts = []
            for start, partition in enumerate(pool["partitions"]):
                path = fit_dir / f"{spec['id']}_start{start}.joblib"
                if path.exists():
                    record = joblib.load(path)
                else:
                    began = time.perf_counter()
                    error = None
                    try:
                        fit = models.fit_model(train_q, train_z, family,
                                               responsibility=np.eye(K)[partition["labels"]], floor=floor)
                        accepted = bool(fit["converged"] and fit["kappa"] < models.b.KAPPA_MAX * (1 - 1e-6))
                        status = ("accepted" if accepted else "concentration_cap"
                                  if fit["converged"] else fit["status"])
                        score = float(models.score_parts(train_q, train_z, fit)[0].mean())
                    except (ValueError, FloatingPointError, AssertionError, np.linalg.LinAlgError) as exc:
                        error = f"{type(exc).__name__}: {exc}"
                        fit, accepted, status, score = None, False, ci.fit_error_status(error), np.nan
                    record = dict(fit=fit, family=family, K=K, start=start, accepted=accepted,
                                  status=status, train_score=score, origin="cylindrical K-means", error=error,
                                  partition_id=partition["partition_id"],seed=partition["seed"],
                                  elapsed_seconds=time.perf_counter() - began)
                    save(path, record)
                starts.append(record)
                print(spec["id"], start, record["status"], f"{record['elapsed_seconds']:.1f}s", flush=True)
            good = [v for v in starts if v["accepted"]]
            best = max(good, key=lambda v: v["train_score"]) if good else None
            if best is not None:
                save(folder / f"{spec['id']}.joblib", best)
            row = dict(spec, status="ok" if good else "unavailable", accepted_starts=len(good),
                       elapsed_seconds=sum(v["elapsed_seconds"] for v in starts),
                       train_mean_loglik=best["train_score"] if best is not None else np.nan,
                       **counts,
                       validation_mean_loglik=float(models.score_parts(val_q, val_z, best["fit"])[0].mean())
                       if best is not None else np.nan)
            rows.append(row)
            pd.DataFrame(rows).to_csv(folder / "search.csv", index=False)
    ci.nesting_gaps(folder,rows,"K")
    return pd.DataFrame(rows)


def evaluate(folder, raw, data, trials, specs):
    good = trials[trials.status == "ok"].copy()
    choices = []
    for K in sorted(good.K.unique()):
        for family, group in good[good.K == K].groupby("family"):
            choice = group.loc[group.validation_mean_loglik.idxmax()]
            choices.append(dict(view=f"same_K_{K}", family=family, id=choice.id,
                                K=K, parameters=int(choice.parameters)))
    for family, group in good.groupby("family"):
        choice = group.loc[group.validation_mean_loglik.idxmax()]
        choices.append(dict(view="best_in_grid", family=family, id=choice.id,
                            K=int(choice.K), parameters=int(choice.parameters)))
    selections = pd.DataFrame(choices, columns=["view", "family", "id", "K", "parameters"])
    freeze = folder / "frozen_selection.json"
    payload = dict(test_used_for_selection=False, selections=choices)
    if freeze.exists():
        assert json.loads(freeze.read_text()) == payload
    else:
        models.equity.fx.save_json(freeze, payload)
    selections.to_csv(folder / "selections.csv", index=False)
    test_q, test_z = split(data, "test")
    daily = {}; direction = {}; conditional = []; summaries = []; constraints = []
    for row in good.itertuples():
        fit = joblib.load(folder / f"{row.id}.joblib")["fit"]
        joint, marginal, cond = models.score_parts(test_q, test_z, fit)
        daily[row.id] = joint
        direction[row.id] = marginal
        conditional.append((row.id, cond))
        summaries.append(dict(id=row.id, family=row.family, K=int(row.K), parameters=int(row.parameters),
                              test_joint_score=float(joint.mean()),
                              test_direction_score=float(marginal.mean()),
                              test_conditional_euclidean_score=float(cond.mean()),
                              accepted_starts=int(row.accepted_starts), seconds=float(row.elapsed_seconds)))
        if row.family.startswith("Kent"):
            for j, lam in enumerate(fit["lambda"]):
                scale = fit["kappa"] if fit["kappa"] > 0 else np.nan
                constraints.append(dict(id=row.id, component=j + 1,
                                        positive_ratio=float(2 * np.max(lam) / scale),
                                        absolute_ratio=float(2 * np.max(np.abs(lam)) / scale)))
    dates = raw.frame.index[raw.b:]
    daily = pd.DataFrame(daily, index=dates)
    daily.to_csv(folder / "daily_joint_scores.csv")
    pd.DataFrame(direction, index=dates).to_csv(folder / "daily_direction_scores.csv")
    pd.DataFrame(dict(conditional), index=dates).to_csv(folder / "daily_conditional_euclidean_scores.csv")
    summary = pd.DataFrame(summaries, columns=["id", "family", "K", "parameters", "test_joint_score",
        "test_direction_score", "test_conditional_euclidean_score", "accepted_starts", "seconds"])
    contrasts = []
    for block in (5, 20, 60):
        bootstrap = models.b.bootstrap_means(daily.to_numpy(), block)
        for view, group in selections.groupby("view"):
            mapping = dict(zip(group.family, group.id))
            for left, right in (("Kent unlinked", "vMF unlinked"),
                                ("Kent linked", "vMF linked"),
                                ("Kent linked", "Kent unlinked"),
                                ("vMF linked", "vMF unlinked")):
                if left not in mapping or right not in mapping:
                    continue
                a, b = mapping[left], mapping[right]
                diffs = bootstrap[:, daily.columns.get_loc(a)] - bootstrap[:, daily.columns.get_loc(b)]
                lo, hi = np.quantile(diffs, [.025, .975])
                contrasts.append(dict(view=view, comparison=f"{left} minus {right}",
                                      candidate=a, reference=b, block=block,
                                      gain=float((daily[a] - daily[b]).mean()), lower=lo, upper=hi))
    # Budget matches are descriptive and restricted to the user's declared K grid.
    for suffix in ("unlinked", "linked"):
        kent = good[good.family == f"Kent {suffix}"]
        vmf = good[good.family == f"vMF {suffix}"]
        for kr in kent.itertuples():
            if vmf.empty: continue
            candidate = vmf.iloc[(np.abs(np.log(vmf.parameters.to_numpy() / kr.parameters))).argmin()]
            ratio = max(kr.parameters, candidate.parameters) / min(kr.parameters, candidate.parameters)
            if ratio <= 1.1:
                a, b = kr.id, candidate.id
                for block in (5, 20, 60):
                    bootstrap = models.b.bootstrap_means(daily[[a, b]].to_numpy(), block)
                    lo, hi = np.quantile(bootstrap[:, 0] - bootstrap[:, 1], [.025, .975])
                    contrasts.append(dict(view="matched_budget", comparison=f"Kent {suffix} minus vMF {suffix}",
                                          candidate=a, reference=b, block=block,
                                          gain=float((daily[a] - daily[b]).mean()), lower=lo, upper=hi,
                                          kent_K=int(kr.K), vmf_K=int(candidate.K),
                                          kent_parameters=int(kr.parameters), vmf_parameters=int(candidate.parameters)))
    summary.to_csv(folder / "scores.csv", index=False)
    pd.DataFrame(contrasts, columns=["view", "comparison", "candidate", "reference", "block",
                                     "gain", "lower", "upper", "kent_K", "vmf_K",
                                     "kent_parameters", "vmf_parameters"]).to_csv(
                                         folder / "contrasts.csv", index=False)
    pd.DataFrame(constraints, columns=["id", "component", "positive_ratio", "absolute_ratio"]).to_csv(
        folder / "constraints.csv", index=False)
    models.equity.fx.save_json(folder / "completion.json", dict(configurations=len(specs),
        admissible=len(good), test_dates=len(test_q), no_refit=True))


def run(k, p, components=ci.DEFAULT_COMPONENTS, prepared=None, *, initialization_settings=None):
    k, p, components = validate_choices(k, p, components)
    config = ci.settings(initialization_settings)
    if prepared is None:
        raw, sphere, tpca, angular, pca, variance, diagnostics = preview()
    else:
        raw, sphere, tpca, angular, pca, variance, diagnostics = prepared
    data = features(raw, sphere, tpca, pca, k, p)
    floor = max(1e-12, 1e-6 * float(np.min(data["pca_variance"])))
    folder = directory(raw, data, tpca, pca, k, p, components, floor, config)
    angular.to_csv(folder / "training_angular_variance.csv", index=False)
    variance.to_csv(folder / "training_euclidean_variance.csv", index=False)
    if (folder / "completion.json").exists():
        return folder, data
    import fcntl
    with (OUT / "run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        numerical_gate(k + 1)
        models.equity.fx.save_json(folder / "numerical_gate.json", dict(passed=True, dimension=k + 1))
        specs = specifications(k, p, components)
        with threadpool_limits(limits=1):
            trials = search(folder, data, specs, floor, config)
            evaluate(folder, raw, data, trials, specs)
    return folder, data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fit spherical PCA direction + PCA-score mixtures.")
    parser.add_argument("--tangent-components", type=int, required=True)
    parser.add_argument("--euclidean-components", type=int, required=True)
    ci.cli_options(parser)
    args = parser.parse_args()
    out, _ = run(args.tangent_components, args.euclidean_components, args.mixture_components,
                 initialization_settings=ci.cli_settings(args,parser))
    print("Completed:", out, flush=True)
