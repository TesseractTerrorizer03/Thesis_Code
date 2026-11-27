"""Compare Gaussian mixtures and vMF–Gaussian mixtures on the same Euclidean marginal."""
from dataclasses import asdict, dataclass
import fcntl
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from scipy.special import logsumexp
from scipy.stats import vonmises_fisher
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "Spherical PCA"), str(ROOT / "PCA")]
import joint_pca_models as joint
import pca_experiment as linear
import spca_experiment as spherical

b, ci, fx = joint.b, joint.equity.ci, joint.equity.fx
FLOOR = 1e-6
STARTS = 4
GMM_INIT_MIN_EFFECTIVE_FRACTION = 0.01
FAMILIES = ("GMM full", "GMM diagonal", "vMF unlinked", "vMF linked")
BLOCKS = (5, 20, 60)


@dataclass
class Preview:
    kind: str
    raw: object
    transform: object
    spectrum: pd.DataFrame
    reconstruction: pd.DataFrame
    sphere: object = None


@dataclass(frozen=True)
class Integration:
    batches: int = 4
    initial_draws: int = 2048
    maximum_draws: int = 16384
    seed: int = 1729

    def __post_init__(self):
        if self.batches < 2 or self.initial_draws < 1 or self.maximum_draws < self.initial_draws:
            raise ValueError("Integration requires two batches and a valid draw range.")


def preview(kind, raw=None):
    raw = spherical.original_data() if raw is None else raw
    if kind == "spherical":
        sphere, transform, spectrum = spherical.training_spca(raw)
        diagnostics = spherical.preview_diagnostics(raw, sphere, transform, spectrum)
        return Preview(kind, raw, transform, spectrum.rename(columns={
            "tangent_components": "components", "cumulative_angular_variance": "cumulative_variance"
        }), diagnostics.rename(columns={"tangent_components": "components"}), sphere)
    if kind != "pca":
        raise ValueError("Choose spherical or pca.")
    transform, spectrum = linear.pca_preview(raw)
    rows = []
    for split in ("train", "validation"):
        scores = transform.transform(getattr(raw, split))
        omitted = np.cumsum((scores**2)[:, ::-1], axis=1)[:, ::-1]
        errors = np.r_[np.sqrt(omitted[:, 1:].mean(axis=0) / scores.shape[1]), 0.]
        rows.extend(dict(split=split, components=k, rmse=float(error))
                    for k, error in enumerate(errors, start=1))
    return Preview(kind, raw, transform,
                   spectrum.rename(columns={"k": "components", "cumulative_explained_variance": "cumulative_variance"}),
                   pd.DataFrame(rows))


def check_dimension(prepared, dimension):
    lo = 2 if prepared.kind == "spherical" else 1
    hi = int(prepared.spectrum.components.max())
    if (isinstance(dimension, (bool, np.bool_)) or not isinstance(dimension, (int, np.integer))
            or not lo <= dimension <= hi):
        raise ValueError(f"Choose a projection dimension from {lo} through {hi}.")
    return int(dimension)


def features(prepared, dimension, split):
    x = getattr(prepared.raw, split)
    if prepared.kind == "spherical":
        _, coordinates, _ = spherical.tangent_coordinates(x, prepared.sphere, prepared.transform)
        return spherical.compressed_sphere(coordinates, dimension), x
    _, q = b.polar(x)
    return q, prepared.transform.transform(x)[:, :dimension]


def projection_state(prepared, dimension):
    """Persist only the numerical transform. Geomstats estimators are not round-trip picklable."""
    transform = prepared.transform
    if prepared.kind == "spherical":
        return dict(kind=prepared.kind, dimension=dimension, pole=np.asarray(transform.base_point_),
                    basis=np.asarray(transform.components_)[:dimension])
    return dict(kind=prepared.kind, dimension=dimension, center=transform.mean_,
                basis=transform.components_[:dimension])


def parameters(family, K, d, p):
    if family.startswith("GMM"):
        return b.parameter_count(b.Spec("GMM", K, "full" if family == "GMM full" else "diag"), p)
    return joint.parameter_count(family, K, d, p)


def specifications(components, d, p):
    return [dict(id=f"{family.lower().replace(' ', '_')}_K{K:03d}", family=family, K=K,
                 parameters=parameters(family, K, d, p))
            for K in components for family in FAMILIES]


def _fit(spec, q, z, initialization, start, partition_id):
    began = perf_counter()
    family, K = spec["family"], spec["K"]
    record = dict(spec=spec, start=start, partition_id=partition_id, fit=None,
                  accepted=False, iterations=0, covariance_floor_hits=None)
    try:
        if family.startswith("GMM"):
            covariance = "full" if family == "GMM full" else "diag"
            weights, means, precision = b.gaussian_initial_parameters(
                z, initialization, b.Spec("GMM", K, covariance, FLOOR))
            fit = b.GaussianMixture(n_components=K, covariance_type=covariance, reg_covar=FLOOR,
                                    n_init=1, tol=b.TOL, max_iter=b.MAX_ITER, random_state=b.SEED+start,
                                    weights_init=weights, means_init=means, precisions_init=precision).fit(z)
            converged, iterations = fit.converged_, fit.n_iter_
            mass = fit.predict_proba(z).sum(axis=0).min()
            objective = fit.score(z)
            status = "converged" if converged else "nonconverged"
        else:
            fit = joint.fit_model(q, z, family,
                                  responsibility=np.eye(K)[initialization], floor=FLOOR)
            converged, iterations = fit["converged"], fit["iterations"]
            mass = joint.posterior(q, z, fit).sum(axis=0).min()
            objective, status = fit["history"][-1], fit["status"]
            record["covariance_floor_hits"] = fit["covariance_floor_hits"]
            if fit["kappa"] >= b.KAPPA_MAX * (1 - 1e-6):
                converged, status = False, "concentration_cap"
        if mass < b.MIN_EFFECTIVE:
            converged, status = False, "posterior_component_collapse"
        if not np.isfinite(objective):
            converged, status = False, "nonfinite_likelihood"
        record.update(fit=fit, accepted=bool(converged), iterations=int(iterations),
                      status=status, fit_objective=float(objective), min_effective=float(mass))
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
        message = f"{type(error).__name__}: {error}"
        record.update(status=ci.fit_error_status(message), error=message)
    record["seconds"] = perf_counter() - began
    return record


def _whiten(values, chol):
    return solve_triangular(chol, values.T, lower=True, check_finite=False).T


def _direction_draws(mu, kappa, draws, rng):
    if kappa == 0:
        sample = rng.standard_normal((draws, len(mu)))
        return sample / np.linalg.norm(sample, axis=1, keepdims=True)
    return vonmises_fisher(mu, kappa).rvs(size=draws, random_state=rng)


def marginal_batches(record, z, budget, integration):
    """Return independent log-density batches, or a single exact log density."""
    fit = record["fit"]
    if record["spec"]["family"].startswith("GMM"):
        return fit.score_samples(z)[None, :]
    chol = np.linalg.cholesky(fit["covariance"])
    intercept = fit["coef"][:, 0]
    slopes = fit["coef"][:, 1:]
    constant = -.5*(z.shape[1]*np.log(2*np.pi) + 2*np.log(chol.diagonal()).sum())
    whitened = _whiten(z, chol)
    weights = np.log(fit["weights"])
    if not np.any(slopes):
        residual = whitened[:, None] - _whiten(intercept, chol)[None, :]
        return logsumexp(weights + constant - .5*np.sum(residual**2, axis=-1), axis=1)[None, :]
    output = np.full((integration.batches, len(z)), -np.inf)
    z_norm = np.sum(whitened**2, axis=1)
    for replicate in range(integration.batches):
        for j, mu in enumerate(fit["mu"]):
            rng = np.random.default_rng(np.random.SeedSequence([integration.seed, replicate, j]))
            q = _direction_draws(mu, fit["kappa"], budget, rng)
            centers = _whiten(intercept[j] + q @ slopes[j], chol)
            center_norm = np.sum(centers**2, axis=1)
            for offset in range(0, len(z), 128):
                sl = slice(offset, offset + 128)
                distances = z_norm[sl, None] + center_norm - 2*(whitened[sl] @ centers.T)
                terms = constant - .5*np.maximum(distances, 0.)
                log_density = weights[j] + logsumexp(terms, axis=1) - np.log(budget)
                output[replicate, sl] = np.logaddexp(output[replicate, sl], log_density)
    return output


def pooled(batches):
    return logsumexp(batches, axis=0) - np.log(len(batches))


def _leave_one_out(batches, count):
    if len(batches) == 1:
        return np.repeat(batches, count, axis=0)
    return np.array([pooled(np.delete(batches, j, axis=0)) for j in range(count)])


def integration_se(left, right=None):
    """Delete-one-batch jackknife SE of the mean log score or paired gain."""
    count = max(len(left), 0 if right is None else len(right))
    if count == 1:
        return 0.
    leave = _leave_one_out(left, count).mean(axis=1)
    if right is not None:
        leave -= _leave_one_out(right, count).mean(axis=1)
    return float(np.sqrt((count-1)/count * np.sum((leave-leave.mean())**2)))


def _uncertain(left, right):
    se = integration_se(left, right)
    return se > 0. and abs(float((pooled(left)-pooled(right)).mean())) <= 2*se


def _rank(group, scores):
    return sorted(group, key=lambda key: (-scores[key], key))


def _comparison_groups(specs, by_spec):
    """Allowed comparisons with validation-selected representatives within each family."""
    groups = {}
    for K in sorted({spec["K"] for spec in specs}):
        groups[f"same_K_{K}"] = [s["id"] for s in specs if s["K"] == K and s["id"] in by_spec]
    groups["best_in_grid"] = list(by_spec)
    counts = sorted({s["parameters"] for s in specs if s["id"] in by_spec})
    for lower in counts:
        ids = [s["id"] for s in specs if s["id"] in by_spec
               and lower <= s["parameters"] <= 1.1*lower]
        if len({by_spec[key]["spec"]["family"] for key in ids}) >= 2:
            groups[f"budget_{lower}"] = ids
    return groups


def validation_selection(folder, specs, candidates, z, integration):
    """Adapt on validation only. Each start is ranked on the Euclidean marginal."""
    budget = integration.initial_draws
    previous_signature = None
    history = []
    while True:
        batches = {}
        for key, record in candidates.items():
            exact = record["spec"]["family"] != "vMF linked" or not np.any(record["fit"]["coef"][:, 1:])
            identifier = "exact" if exact else budget
            path = folder / f"validation_{key}_{identifier}.joblib"
            batches[key] = ci.checkpoint(path, lambda: marginal_batches(record, z, budget, integration))
        scores = {key: float(pooled(value).mean()) for key, value in batches.items()}
        start_winners, start_ambiguity = {}, {}
        for spec in specs:
            group = _rank([key for key, row in candidates.items() if row["spec"] == spec], scores)
            if group:
                start_winners[spec["id"]] = group[0]
                start_ambiguity[spec["id"]] = any(_uncertain(batches[group[0]], batches[key]) for key in group[1:])
        by_spec = {key: candidates[value] for key, value in start_winners.items()}
        selections, ambiguous = [], []
        for view, ids in _comparison_groups(specs, by_spec).items():
            selected = {}
            for key in _rank([start_winners[i] for i in ids], scores):
                family = candidates[key]["spec"]["family"]
                selected.setdefault(family, key)
            identity = tuple(sorted(selected.values()))
            if view.startswith("budget_") and any(
                r["view"].startswith("budget_") and r["selection_signature"] == list(identity)
                for r in selections
            ):
                continue
            for family, key in selected.items():
                spec = candidates[key]["spec"]
                rivals = [start_winners[i] for i in ids if start_winners[i] != key]
                unclear = start_ambiguity[spec["id"]] or any(
                    _uncertain(batches[key], batches[other]) for other in rivals)
                if unclear:
                    ambiguous.append((view, family))
                selections.append(dict(view=view, id=spec["id"], family=family, checkpoint=key,
                                       validation_score=scores[key], validation_integration_unresolved=unclear,
                                       selection_signature=list(identity)))
        signature = [(r["view"], r["family"], r["checkpoint"]) for r in sorted(
            selections, key=lambda row: (row["view"], -row["validation_score"], row["checkpoint"]))]
        changed = previous_signature is not None and previous_signature != signature
        history.append(dict(draws_per_batch=budget, competing_rows=len(ambiguous),
                            ranking_changed=changed, checks=len(selections)))
        if budget >= integration.maximum_draws or not (ambiguous or changed):
            if changed:
                for row in selections:
                    row["validation_integration_unresolved"] = True
            break
        previous_signature = signature
        budget = min(2*budget, integration.maximum_draws)
    for row in selections:
        row.pop("selection_signature")
    return dict(draws_per_batch=budget, history=history, selections=selections,
                start_winners=start_winners, validation_scores=scores,
                validation_integration_se={key: integration_se(value) for key, value in batches.items()})


def _fit_grid(folder, specs, q, z, settings):
    fits = folder / "fits"
    fits.mkdir(exist_ok=True)
    geometry = ci.TrainingGeometry(q, z, settings)
    starts, candidates, availability = [], {}, []
    for K in sorted({spec["K"] for spec in specs}):
        pool = ci.checkpoint(fits / f"cylindrical_K{K:03d}.joblib", lambda: geometry.pool(K, STARTS, b.SEED))
        ci.audit(fits, K, pool)
        gmm_initializations = ci.checkpoint(
            fits / f"soft_gmm_initialization_K{K:03d}.joblib",
            lambda: b.make_gmm_initializations(
                z, K, min_effective_fraction=GMM_INIT_MIN_EFFECTIVE_FRACTION,
                start_count=STARTS))
        initialization_audit = []
        for start, responsibility in enumerate(gmm_initializations):
            effective = responsibility.sum(axis=0)
            initialization_audit.append(dict(
                start=start,
                hard_counts=np.bincount(np.argmax(responsibility, axis=1), minlength=K).tolist(),
                effective_counts=effective.tolist(),
                min_effective=float(effective.min())))
        fx.save_json(fits / f"soft_gmm_initialization_K{K:03d}.json", dict(
            method="standardized K-means distances with soft responsibilities",
            coordinate_space="training-only standardized GMM features",
            parameter_space="original unscaled GMM features",
            min_effective_fraction=GMM_INIT_MIN_EFFECTIVE_FRACTION,
            requested_starts=STARTS, starts=initialization_audit))
        for spec in (s for s in specs if s["K"] == K):
            is_gmm = spec["family"].startswith("GMM")
            start_pool = [(responsibility, None) for responsibility in gmm_initializations] if is_gmm else [
                (part["labels"], part["partition_id"]) for part in pool["partitions"]]
            before = len(candidates)
            for i, (initialization, partition_id) in enumerate(start_pool):
                key = f"{spec['id']}_start{i}"
                record = ci.checkpoint(
                    fits / f"{key}.joblib",
                    lambda: _fit(spec, q, z, initialization, i, partition_id))
                initial_diagnostics = {}
                if is_gmm:
                    effective = initialization.sum(axis=0)
                    initial_diagnostics = dict(
                        initialization_status="standardized_soft_kmeans",
                        initial_hard_counts=np.bincount(
                            np.argmax(initialization, axis=1), minlength=K).tolist(),
                        initial_effective_counts=effective.tolist(),
                        initial_min_effective=float(effective.min()))
                starts.append({**spec, "checkpoint": key, **{
                    key: value for key, value in record.items() if key not in ("spec", "fit")
                }, **initial_diagnostics})
                if record["accepted"]:
                    candidates[key] = record
                print(key, record["status"], f"{record['seconds']:.1f}s", flush=True)
            init_counts = (dict(requested_starts=STARTS, actual_starts=len(gmm_initializations),
                                initialization_status="standardized_soft_kmeans",
                                initialization_seconds=None) if is_gmm else
                           ci.fit_counts(pool, cartesian=False))
            availability.append(dict(**spec, accepted_starts=len(candidates)-before, **init_counts))
    pd.DataFrame(starts, columns=["id", "family", "K", "parameters", "checkpoint", "start",
        "partition_id", "accepted", "iterations", "covariance_floor_hits", "status", "fit_objective",
        "min_effective", "error", "seconds", "initialization_status", "initial_hard_counts",
        "initial_effective_counts", "initial_min_effective"]).to_csv(folder / "starts.csv", index=False)
    pd.DataFrame(availability).to_csv(folder / "search.csv", index=False)
    return candidates


def _summarize(folder, frozen, candidates, train, test, dates, integration, repetitions):
    budget = frozen["draws_per_batch"]
    keys = sorted({row["checkpoint"] for row in frozen["selections"]})
    rows, test_batches = [], {}
    for key in keys:
        record = candidates[key]
        spec = record["spec"]
        started = perf_counter()
        train_batches = marginal_batches(record, train, budget, integration)
        test_batches[key] = marginal_batches(record, test, budget, integration)
        train_score, test_score = pooled(train_batches), pooled(test_batches[key])
        count = spec["parameters"]
        rows.append(dict(**spec, checkpoint=key, train_marginal_log_score=float(train_score.mean()),
                         validation_marginal_log_score=frozen["validation_scores"][key],
                         test_marginal_log_score=float(test_score.mean()),
                         marginal_plugin_aic=2*count - 2*train_score.sum(),
                         marginal_plugin_bic=np.log(len(train))*count - 2*train_score.sum(),
                         train_integration_se=integration_se(train_batches),
                         validation_integration_se=frozen["validation_integration_se"][key],
                         test_integration_se=integration_se(test_batches[key]),
                         fit_seconds=record["seconds"], scoring_seconds=perf_counter()-started,
                         iterations=record["iterations"], covariance_floor_hits=record["covariance_floor_hits"]))
    daily = pd.DataFrame({key: pooled(value) for key, value in test_batches.items()}, index=dates)
    daily.to_csv(folder / "daily_test_marginal.csv")
    pd.DataFrame(rows, columns=[
        "id", "family", "K", "parameters", "checkpoint", "train_marginal_log_score",
        "validation_marginal_log_score", "test_marginal_log_score", "marginal_plugin_aic", "marginal_plugin_bic",
        "train_integration_se", "validation_integration_se", "test_integration_se", "fit_seconds",
        "scoring_seconds", "iterations", "covariance_floor_hits"
    ]).to_csv(folder / "scores.csv", index=False)
    selections = pd.DataFrame(frozen["selections"], columns=[
        "view", "id", "family", "checkpoint", "validation_score", "validation_integration_unresolved"])
    selections.to_csv(folder / "selections.csv", index=False)
    comparisons = []
    if keys:
        from itertools import combinations
        for block in BLOCKS:
            bootstrap = b.bootstrap_means(daily.to_numpy(), block, repetitions=repetitions)
            for view, group in selections.groupby("view"):
                for lhs, rhs in combinations(group.itertuples(index=False), 2):
                    left, right = lhs.checkpoint, rhs.checkpoint
                    differences = bootstrap[:, daily.columns.get_loc(left)] - bootstrap[:, daily.columns.get_loc(right)]
                    low, high = np.quantile(differences, [.025, .975])
                    comparisons.append(dict(view=view, candidate=left, reference=right, block=block,
                                            gain=(daily[left]-daily[right]).mean(), lower=low, upper=high,
                                            integration_se=integration_se(test_batches[left], test_batches[right]),
                                            test_integration_unresolved=_uncertain(test_batches[left], test_batches[right]),
                                            validation_integration_unresolved=(
                                                lhs.validation_integration_unresolved or rhs.validation_integration_unresolved)))
    pd.DataFrame(comparisons, columns=["view", "candidate", "reference", "block", "gain", "lower", "upper",
        "integration_se", "test_integration_unresolved", "validation_integration_unresolved"
    ]).to_csv(folder / "comparisons.csv", index=False)


def run(prepared, dimension, components, initialization_settings, *, integration=Integration(),
        output_root=None, repetitions=1500):
    dimension = check_dimension(prepared, dimension)
    components = ci.component_grid(components)
    settings = ci.settings(initialization_settings)
    if settings.seed_strategy != "kmeans++":
        raise ValueError("This comparison requires cylindrical kmeans++ seeding.")
    with threadpool_limits(limits=1):
        q, train = features(prepared, dimension, "train")
        _, validation = features(prepared, dimension, "validation")
        raw = prepared.raw
        sources = [__file__, joint.__file__, ci.__file__, spherical.__file__, linear.__file__, b.__file__]
        bloomberg_loader = ROOT.parent.parent / "Bloomberg Data" / "PCA-SPCA" / "bloomberg_pca_data.py"
        if bloomberg_loader.is_file():
            sources.append(bloomberg_loader)
        fingerprint = hashlib.sha256(b"".join(Path(path).read_bytes() for path in sources)).hexdigest()
        protocol = dict(kind=prepared.kind, dataset=raw.name, dimension=dimension,
                        engine=fingerprint, floor=FLOOR,
                        data_hash=joblib.hash((raw.name, raw.frame, raw.a, raw.b)),
                        train_features=joblib.hash((q, train)), validation_target=joblib.hash(validation),
                        initialization=ci.protocol(settings, components), integration=asdict(integration),
                        starts=STARTS,
                        gmm_initialization=dict(
                            method="standardized soft K-means distances",
                            min_effective_fraction=GMM_INIT_MIN_EFFECTIVE_FRACTION,
                            parameter_coordinates="original unscaled GMM features"),
                        libraries={name: importlib.metadata.version(name) for name in
                                   ("numpy", "scipy", "scikit-learn", "geomstats")
                                   if name != "geomstats" or prepared.kind == "spherical"},
                        repetitions=repetitions)
        token = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()[:16]
        if output_root is None:
            subdirectory = "Spherical PCA" if prepared.kind == "spherical" else "PCA"
            output_root = ROOT / subdirectory / "vmf_gmm_marginal_results"
        folder = Path(output_root) / token
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if (folder / "completion.json").exists():
                return folder
            fx.save_json(folder / "protocol.json", protocol)
            b.split_table({raw.name: raw}).to_csv(folder / "splits.csv", index=False)
            fits = folder / "fits"
            ci.checkpoint(folder / "projection.joblib", lambda: projection_state(prepared, dimension))
            specs = specifications(components, q.shape[1], train.shape[1])
            candidates = _fit_grid(folder, specs, q, train, settings)
            freeze = folder / "frozen_selection.json"
            if freeze.exists():
                frozen = json.loads(freeze.read_text())
            else:
                frozen = validation_selection(fits, specs, candidates, validation, integration)
                fx.save_json(freeze, frozen)
            _, test = features(prepared, dimension, "test")
            _summarize(folder, frozen, candidates, train, test, raw.frame.index[raw.b:], integration, repetitions)
            fx.save_json(folder / "completion.json", dict(selected=len(frozen["start_winners"]),
                                                          test_dates=len(test)))
            return folder
