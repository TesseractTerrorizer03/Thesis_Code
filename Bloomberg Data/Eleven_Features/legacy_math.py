"""Numerical routines from the original Bloomberg GMM/vMF pipeline."""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg.lapack import dpocon
from scipy.optimize import brentq
from scipy.special import gammaln, ive
from scipy.stats import vonmises_fisher
from sklearn.cluster import KMeans

SEED, STARTS, MAX_ITER, TOL = 42, 30, 500, 1e-6
KAPPA_MAX, MIN_EFFECTIVE = 1e4, 5.0


def polar(x):
    x = np.asarray(x, dtype=float)
    radii = np.linalg.norm(x, axis=1)
    if not np.isfinite(x).all() or np.any(radii <= 0):
        raise ValueError("Nonfinite or zero return vector; direction is undefined.")
    y, u = np.log(radii), x / radii[:, None]
    np.testing.assert_allclose(np.exp(y[:, None])*u, x, atol=1e-14)
    return y, u


@dataclass(frozen=True)
class Spec:
    family: str
    k: int
    covariance: str = ""
    regularization: float = 0.0

    @property
    def key(self):
        return (f"gmm_k{self.k:02d}_{self.covariance}_{self.regularization:g}"
                if self.family == "GMM" else f"{self.family.lower()}_k{self.k:02d}")


def parameter_count(spec, d):
    k = spec.k
    if spec.family == "Unlinked":
        return k*(d+1)+1
    if spec.family == "Linked":
        return k*(2*d+1)+1
    covariance = {"spherical": k, "diag": k*d,
                  "tied": d*(d+1)//2, "full": k*d*(d+1)//2}[spec.covariance]
    return k-1+k*d+covariance


def log_vmf_normalizer(kappa, d):
    if kappa == 0:
        return gammaln(d/2)-np.log(2)-d/2*np.log(np.pi)
    # Delegate the normalized distribution to SciPy; orthogonal vectors remove
    # its linear directional term. This includes scaled-Bessel stabilization.
    a, b = np.zeros(d), np.zeros(d)
    a[0], b[1] = 1, 1
    return float(vonmises_fisher(a, kappa).logpdf(b))


def concentration_from_resultant(r, d):
    if r <= 1e-10:
        return 0.0
    nu = d/2-1
    def ratio(k):
        return ive(nu+1, k)/ive(nu, k)
    if r >= ratio(KAPPA_MAX):
        return KAPPA_MAX
    return float(brentq(lambda k: ratio(k)-r, 1e-8, KAPPA_MAX, xtol=1e-10))


def weighted_regression(design, y, weights, return_method=False):
    """Exact unpenalized WLS; fast well-conditioned solve, reference SVD fallback.

    A reciprocal-condition estimate protects the normal-equation solution.
    No ridge or coefficient threshold is introduced. Degenerate and poorly
    conditioned problems retain numpy's rank-revealing least-squares behavior.
    """
    weighted_transpose = design.T*weights
    gram = weighted_transpose @ design
    target = weighted_transpose @ y
    try:
        factor, lower = cho_factor(gram, lower=True, check_finite=False)
        reciprocal_condition, info = dpocon(factor, np.linalg.norm(gram, 1), uplo="L")
        if info == 0 and reciprocal_condition >= 1e-7:
            coef = cho_solve((factor, lower), target, check_finite=False)
            if np.isfinite(coef).all():
                return (coef, "cholesky") if return_method else coef
    except np.linalg.LinAlgError:
        pass
    root = np.sqrt(weights)
    weighted_y = y * (root if y.ndim == 1 else root[:, None])
    coef = np.linalg.lstsq(design*root[:, None], weighted_y, rcond=None)[0]
    return (coef, "svd") if return_method else coef


def make_initializations(x, k):
    """Reuse deterministic K-means starts across covariance/reg candidates."""
    y, u = polar(x)
    gaussian, cylindrical = [], []
    joint = np.column_stack([y, u])
    for start in range(STARTS):
        if k == 1:
            labels_g = labels_c = np.zeros(len(x), dtype=int)
        else:
            labels_g = KMeans(n_clusters=k, n_init=1, random_state=SEED+start).fit_predict(x)
            labels_c = KMeans(n_clusters=k, n_init=1, random_state=SEED+start).fit_predict(joint)
        gaussian.append(labels_g)
        cylindrical.append(np.eye(k)[labels_c])
    return gaussian, cylindrical


def make_gmm_initializations(x, k, min_effective_fraction=0.01, start_count=None):
    """Build seeded soft GMM starts from K-means distances in standardized space."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not np.isfinite(x).all() or x.shape[0] == 0:
        raise ValueError("GMM initialization data must be a nonempty finite matrix")
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)):
        raise ValueError("k must be a positive integer")
    k = int(k)
    if not 1 <= k <= len(x):
        raise ValueError("k must be between one and the number of observations")
    if (not np.isfinite(min_effective_fraction)
            or min_effective_fraction <= 0 or min_effective_fraction > 1/k):
        raise ValueError("min_effective_fraction must be positive and no greater than 1/k")
    start_count = STARTS if start_count is None else start_count
    if (isinstance(start_count, (bool, np.bool_))
            or not isinstance(start_count, (int, np.integer)) or start_count < 1):
        raise ValueError("start_count must be a positive integer")

    scale = x.std(axis=0)
    scale[scale == 0] = 1.0
    standardized = (x - x.mean(axis=0)) / scale
    initializations = []
    n = len(x)
    target_mass = min_effective_fraction * n

    for start in range(start_count):
        if k == 1:
            responsibility = np.ones((n, 1), dtype=float)
        else:
            model = KMeans(n_clusters=k, n_init=1,
                           random_state=SEED+start).fit(standardized)
            squared_distances = model.transform(standardized) ** 2
            nearest_squared_distance = squared_distances.min(axis=1)
            temperature = float(np.median(nearest_squared_distance))
            if not np.isfinite(temperature) or temperature <= 0:
                positive = nearest_squared_distance[nearest_squared_distance > 0]
                temperature = float(np.median(positive)) if len(positive) else 1.0
            logits = -squared_distances / (2.0 * temperature)
            logits -= logits.max(axis=1, keepdims=True)
            responsibility = np.exp(logits)
            responsibility /= responsibility.sum(axis=1, keepdims=True)

            current_minimum = float(responsibility.sum(axis=0).min())
            if current_minimum < target_mass:
                uniform_mass = n / k
                mixing = (target_mass - current_minimum) / (uniform_mass - current_minimum)
                responsibility = ((1.0 - mixing) * responsibility + mixing / k)
                responsibility /= responsibility.sum(axis=1, keepdims=True)

        initializations.append(responsibility)
    return initializations


def gaussian_initial_parameters(x, initialization, spec):
    """Return GMM initial parameters from hard labels or soft responsibilities."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2:
        raise ValueError("GMM initialization data must be a matrix")
    n, d = x.shape
    initialization = np.asarray(initialization)
    if initialization.ndim == 1:
        if (not np.issubdtype(initialization.dtype, np.integer)
                or len(initialization) != n
                or np.any(initialization < 0) or np.any(initialization >= spec.k)):
            raise ValueError("Hard initialization labels must be valid component indices")
        responsibility = np.eye(spec.k)[initialization]
    elif initialization.ndim == 2:
        responsibility = np.asarray(initialization, dtype=float)
        if (responsibility.shape != (n, spec.k)
                or not np.isfinite(responsibility).all()
                or np.any(responsibility < 0)
                or not np.allclose(responsibility.sum(axis=1), 1.0,
                                   rtol=1e-8, atol=1e-10)):
            raise ValueError("Soft initial responsibilities must be finite, nonnegative, and row-normalized")
    else:
        raise ValueError("Initialization must be labels or an N-by-K responsibility matrix")

    masses = responsibility.sum(axis=0)
    if np.any(masses <= 0):
        raise FloatingPointError("Empty initialization group")
    weights = masses/n
    means = responsibility.T @ x / masses[:, None]
    centered = x[:, None, :] - means[None, :, :]
    reg = spec.regularization
    if spec.covariance in ("diag", "spherical"):
        covariances = (np.einsum("nk,nkd->kd", responsibility, centered**2)
                       / masses[:, None] + reg)
        if spec.covariance == "spherical":
            covariances = covariances.mean(axis=1)
        precision = 1/covariances
    elif spec.covariance == "tied":
        covariance = (np.einsum("nk,nki,nkj->ij", responsibility, centered, centered)
                      / n + reg*np.eye(d))
        precision = np.linalg.inv(covariance)
    else:
        covariance = (np.einsum("nk,nki,nkj->kij", responsibility, centered, centered)
                      / masses[:, None, None] + reg*np.eye(d))
        precision = np.array([np.linalg.inv(cov) for cov in covariance])
    return weights, means, precision


