"""Training-only, scale-normalized cylindrical K-means starts."""
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from sklearn.cluster import KMeans

DEFAULT_COMPONENTS = (1, 3, 5, 10)
LAMBDA = 1.0
ANGULAR_FLOOR = COVARIANCE_COEFFICIENT = TOLERANCE = 1e-6


@dataclass(frozen=True)
class Settings:
    covariance_floor: str
    cancellation_threshold: float
    seed_strategy: str
    max_iterations: int
    max_attempts: int
    duplicate_tolerance: float
    iteration_limit: str

    def __post_init__(self):
        if self.covariance_floor not in ("absolute", "relative"):
            raise ValueError("covariance_floor must be absolute or relative.")
        if self.seed_strategy not in ("kmeans++", "farthest"):
            raise ValueError("seed_strategy must be kmeans++ or farthest.")
        if self.iteration_limit not in ("reject", "screen"):
            raise ValueError("iteration_limit must be reject or screen.")
        for name in ("max_iterations", "max_attempts"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        for name in ("cancellation_threshold", "duplicate_tolerance"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite, nonnegative number.")
        if self.cancellation_threshold >= 1:
            raise ValueError("cancellation_threshold must be less than 1.")


def settings(value):
    if isinstance(value, Settings):
        return value
    if isinstance(value, dict):
        try:
            return Settings(**value)
        except TypeError as error:
            raise ValueError(f"Invalid cylindrical initialization settings: {error}") from error
    raise ValueError("Supply explicit cylindrical initialization settings before fitting.")


def component_grid(values=DEFAULT_COMPONENTS):
    if (not isinstance(values, (list, tuple)) or not values
            or any(isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer))
                   or k < 1 for k in values) or len(set(values)) != len(values)):
        raise ValueError("MIXTURE_COMPONENTS must be a nonempty list of distinct positive integers.")
    return tuple(sorted(map(int, values)))


def cli_options(parser):
    parser.add_argument("--initialization-config", type=Path, required=True,
                        help="JSON object with all seven cylindrical initialization settings.")
    parser.add_argument("--mixture-components", type=int, nargs="+", default=DEFAULT_COMPONENTS)


def cli_settings(args, parser):
    try:
        return settings(json.loads(args.initialization_config.read_text()))
    except (OSError, ValueError) as error:
        parser.error(str(error))


def protocol(config, components):
    return dict(settings=asdict(settings(config)), components=list(component_grid(components)),
                directional_weight=LAMBDA, angular_floor=ANGULAR_FLOOR,
                covariance_coefficient=COVARIANCE_COEFFICIENT, tolerance=TOLERANCE,
                implementation=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def cartesian_labels(x, K, count, seed):
    if K > len(x):
        return []
    if K == 1:
        return [np.zeros(len(x), dtype=int) for _ in range(count)]
    return [KMeans(n_clusters=K, n_init=1, random_state=seed + start).fit_predict(x)
            for start in range(count)]


def distances(q, z, mu, a, angular_scale):
    """z and a are already whitened and scaled by sqrt(2p)."""
    euclidean = (np.sum(z*z, axis=1)[:, None] + np.sum(a*a, axis=1) - 2*(z @ a.T))
    chordal = 1 - np.clip(q @ mu.T, -1., 1.)
    return np.maximum(euclidean, 0.) + angular_scale * chordal


class TrainingGeometry:
    def __init__(self, q, z, config):
        began = perf_counter()
        self.config = settings(config)
        self.q = np.asarray(q, dtype=np.float64)
        z = np.asarray(z, dtype=np.float64)
        if z.ndim == 1:
            z = z[:, None]
        if (self.q.ndim != 2 or self.q.shape[1] < 2 or z.ndim != 2 or not z.shape[1]
                or not len(z) or len(z) != len(self.q)
                or not np.isfinite(self.q).all() or not np.isfinite(z).all()):
            raise ValueError("Expected finite training directions and Euclidean observations.")
        if not np.allclose(np.linalg.norm(self.q, axis=1), 1., rtol=0., atol=2e-9):
            raise ValueError("Cylindrical initialization requires unit directions.")
        centered = z - z.mean(axis=0)
        covariance = centered.T @ centered / len(z)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        scale = 1. if self.config.covariance_floor == "absolute" else float(eigenvalues[-1])
        floor = COVARIANCE_COEFFICIENT * scale
        if floor <= 0 or not np.isfinite(floor):
            raise ValueError("Relative covariance floor requires positive training variance.")
        self.z = (centered @ eigenvectors) / np.sqrt(2*z.shape[1]*np.maximum(eigenvalues, floor))
        self.design = np.column_stack((np.ones(len(self.q)), self.q))
        self.minimum = max(5, self.q.shape[1] + 2)
        resultant = float(np.linalg.norm(self.q.mean(axis=0)))
        angular_variance = 1 - resultant**2
        self.angular_scale = LAMBDA / max(angular_variance, ANGULAR_FLOOR)
        self.diagnostics = dict(covariance_floor=floor, covariance_floor_hits=int((eigenvalues < floor).sum()),
                                global_resultant=resultant, angular_floor_active=angular_variance < ANGULAR_FLOOR,
                                minimum_cluster_size=self.minimum,
                                shared_geometry_seconds=perf_counter()-began)

    def _seeds(self, K, rng):
        rows = [int(rng.integers(len(self.q)))]
        nearest = np.full(len(self.q), np.inf)
        while len(rows) < K:
            last = rows[-1:]
            nearest = np.minimum(nearest, distances(self.q, self.z, self.q[last], self.z[last],
                                                    self.angular_scale).ravel())
            nearest[rows] = 0.
            if not np.any(nearest > 0):
                available = np.ones(len(self.q), dtype=bool)
                available[rows] = False
                next_row = np.flatnonzero(available)[0]
            elif self.config.seed_strategy == "kmeans++":
                next_row = rng.choice(len(self.q), p=nearest / nearest.sum())
            else:
                next_row = np.argmax(nearest)
            rows.append(int(next_row))
        return rows

    def _fit(self, seeds):
        K = len(seeds)
        mu, a = self.q[seeds].copy(), self.z[seeds].copy()
        previous = None
        previous_objective = None
        history, repairs = [], []
        status = "max_iterations"
        for iteration in range(1, self.config.max_iterations + 1):
            matrix = distances(self.q, self.z, mu, a, self.angular_scale)
            labels = matrix.argmin(axis=1)
            counts = np.bincount(labels, minlength=K)
            resultant = np.zeros_like(mu)
            euclidean = np.zeros_like(a)
            np.add.at(resultant, labels, self.q)
            np.add.at(euclidean, labels, self.z)
            lengths = np.linalg.norm(resultant, axis=1)
            valid = (counts > 0) & (lengths > self.config.cancellation_threshold * counts)
            mu[valid] = resultant[valid] / lengths[valid, None]
            a[valid] = euclidean[valid] / counts[valid, None]
            if not valid.all():
                used = np.zeros(len(labels), dtype=bool)
                for j in np.flatnonzero(~valid):
                    if valid.any():
                        nearest = distances(self.q, self.z, mu[valid], a[valid],
                                            self.angular_scale).min(axis=1)
                        nearest[used] = -np.inf
                        row = int(nearest.argmax())
                    else:
                        row = int(np.flatnonzero(~used)[0])
                    mu[j], a[j] = self.q[row], self.z[row]
                    valid[j], used[row] = True, True
                    repairs.append(dict(iteration=iteration, component=int(j), row=row,
                                        reason="empty" if not counts[j] else "directional_cancellation"))
                history.append(None)
                previous, previous_objective = None, None
                continue
            updated = distances(self.q, self.z, mu, a, self.angular_scale)
            objective = float(updated[np.arange(len(labels)), labels].mean())
            if not np.isfinite(objective):
                status = "numerical_failure"
                break
            history.append(objective)
            if (K == 1 or np.array_equal(previous, labels) or
                    (previous_objective is not None and abs(objective-previous_objective) <= TOLERANCE)):
                status = "converged"
                break
            previous, previous_objective = labels, objective
        return labels, mu, a, dict(status=status, iterations=iteration, objectives=history, repairs=repairs)

    def _screen(self, labels, mu, a):
        counts, ranks, conditions, resultants = [], [], [], []
        for j in range(len(mu)):
            group = labels == j
            count = int(group.sum())
            counts.append(count)
            resultants.append(float(np.linalg.norm(self.q[group].mean(axis=0))) if count else None)
            singular = np.linalg.svd(self.design[group], compute_uv=False)
            threshold = max(count, self.design.shape[1])*np.finfo(float).eps*singular[0] if count else 0.
            ranks.append(int((singular > threshold).sum()))
            conditions.append(float(singular[0]/singular[-1])
                              if ranks[-1] == self.design.shape[1] else None)
        reason = None
        if min(counts) < self.minimum:
            reason = "undersized_initial_cluster"
        elif any(v <= self.config.cancellation_threshold for v in resultants):
            reason = "directional_cancellation"
        elif min(ranks) < self.design.shape[1]:
            reason = "rank_deficient_linked_design"
        elif len(mu) > 1:
            pairwise = distances(mu, a, mu, a, self.angular_scale)
            left, right = np.triu_indices(len(mu), 1)
            exact = ((mu[left] == mu[right]).all(axis=1) & (a[left] == a[right]).all(axis=1))
            if exact.any() or np.any(pairwise[left, right] <= self.config.duplicate_tolerance):
                reason = "duplicate_centroids"
        return reason, dict(cluster_counts=counts, design_ranks=ranks,
                            design_condition_numbers=conditions, resultants=resultants)

    def pool(self, K, cap, base_seed):
        began = perf_counter()
        requested = 1 if K == 1 else cap
        attempts, partitions = [], []
        seen = set()
        if K*self.minimum <= len(self.q):
            for attempt in range(1 if K == 1 else self.config.max_attempts):
                seed = base_seed + attempt
                seeds = self._seeds(K, np.random.default_rng(seed))
                labels, mu, a, info = self._fit(seeds)
                reason, diagnostics = self._screen(labels, mu, a)
                if info["status"] == "numerical_failure" or (
                    info["status"] == "max_iterations" and self.config.iteration_limit == "reject"
                ):
                    reason = reason or info["status"]
                _, first, inverse = np.unique(labels, return_index=True, return_inverse=True)
                canonical = np.argsort(np.argsort(first))[inverse].astype("<i8")
                partition_id = hashlib.sha256(canonical.tobytes()).hexdigest()
                if reason is None and partition_id in seen:
                    reason = "duplicate_partition"
                attempts.append(dict(seed=seed, seed_rows=seeds, partition_id=partition_id,
                                     rejection_reason=reason, **info, **diagnostics))
                if reason is None:
                    seen.add(partition_id)
                    partitions.append(dict(labels=labels, partition_id=partition_id, seed=seed))
                if len(partitions) == requested:
                    break
        status = ("insufficient_training_support" if K*self.minimum > len(self.q) else
                  "complete" if len(partitions) == requested else
                  "start_shortfall" if partitions else "no_valid_initializations")
        return dict(partitions=partitions, attempts=attempts, requested=requested,
                    actual=len(partitions), status=status, seconds=perf_counter()-began,
                    **self.diagnostics)


def checkpoint(path, build):
    if path.exists():
        return joblib.load(path)
    value = build()
    temporary = path.with_suffix(".tmp")
    joblib.dump(value, temporary, compress=3)
    temporary.replace(path)
    return value


def audit(folder, K, pool):
    """Expose start diagnostics without loading checkpoint arrays."""
    path = folder / f"initialization_K{K:03d}.json"
    if not path.exists():
        temporary = path.with_suffix(".tmp")
        summary = {key: value for key, value in pool.items() if key != "partitions"}
        temporary.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)


def audit_rows(folder):
    rows = []
    for path in sorted(folder.glob("initialization_K*.json")):
        summary = json.loads(path.read_text())
        attempts = summary.pop("attempts")
        rows.append(dict(K=int(path.stem.split("K")[-1]), seed_attempts=len(attempts), **summary))
    return rows


def fit_counts(pool, cartesian=False, cap=0, cartesian_count=0):
    if cartesian:
        return dict(requested_starts=cap, actual_starts=cartesian_count,
                    initialization_status="cartesian" if cartesian_count else "K_exceeds_training_rows",
                    initialization_seconds=None)
    return dict(requested_starts=pool["requested"], actual_starts=pool["actual"],
                initialization_status=pool["status"], initialization_seconds=pool["seconds"])


def fit_error_status(error):
    message = error.lower()
    if "collapsed" in message:
        return "posterior_component_collapse"
    if "nonfinite" in message or "decreased by nan" in message or "decreased by -inf" in message:
        return "nonfinite_likelihood"
    if "decreasing" in message or "decreased" in message:
        return "decreasing_likelihood"
    if "normaliz" in message or "fourier" in message:
        return "kent_normalizer_failure"
    return "fitting_error"


def nesting_gaps(folder, rows, k_field):
    """Write likelihood differences for admissible nested fits at the same K."""
    import pandas as pd
    pairs = (("vMF linked", "vMF unlinked"), ("Kent linked", "Kent unlinked"),
             ("Kent linked", "vMF linked"), ("Kent unlinked", "vMF unlinked"))
    by_key = {(r[k_field], r["family"]): r for r in rows if r["status"] == "ok"}
    output = []
    for K in sorted({r[k_field] for r in rows}):
        for larger, smaller in pairs:
            if (K, larger) in by_key and (K, smaller) in by_key:
                gap = (by_key[K, larger]["train_mean_loglik"] - by_key[K, smaller]["train_mean_loglik"])
                output.append((K, larger, smaller, gap))
    pd.DataFrame(output, columns=["K", "larger_family", "nested_family", "training_log_score_gap"]
                 ).to_csv(folder / "nesting_gaps.csv", index=False)
