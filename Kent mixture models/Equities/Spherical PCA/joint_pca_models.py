"""Mixtures on S^k x R^p: vMF or generalized Kent with a multivariate Gaussian."""
import copy
import time
from pathlib import Path
import sys
import numpy as np
from scipy.special import logsumexp
from scipy.linalg import solve_triangular

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import equity_experiment as equity

b, km = equity.b, equity.km
FAMILIES = ("vMF unlinked", "vMF linked", "Kent unlinked", "Kent linked")


def parameter_count(family, K, d, p):
    """Shared kappa and full shared covariance; d is ambient sphere dimension."""
    if family not in FAMILIES:
        raise ValueError(family)
    directional = d - 1 if family.startswith("vMF") else d * (d - 1) // 2 + d - 2
    gaussian = p * (d + 1) if family.endswith("linked") and not family.endswith("unlinked") else p
    return K * (directional + gaussian + 1) + p * (p + 1) // 2


def validate(q, z):
    q, z = np.asarray(q, float), np.asarray(z, float)
    if q.ndim != 2 or z.ndim != 2 or len(q) != len(z) or q.shape[1] < 3 or z.shape[1] < 1:
        raise ValueError("Expected matching (n,d>=3) sphere and (n,p>=1) score arrays.")
    if not np.isfinite(q).all() or not np.isfinite(z).all():
        raise ValueError("Nonfinite transformed feature.")
    np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1, atol=2e-10)
    return q, z


def directional_terms(q, fit):
    if fit["family"].startswith("Kent"):
        return km.directional_terms(q, fit)
    return b.log_vmf_normalizer(fit["kappa"], q.shape[1]) + fit["kappa"] * q @ fit["mu"].T


def gaussian_terms(q, z, fit):
    design = np.column_stack((np.ones(len(q)), q))
    mean = np.einsum("na,kab->nkb", design, fit["coef"], optimize=True)
    residual = z[:, None, :] - mean
    chol = np.linalg.cholesky(fit["covariance"])
    whitened = solve_triangular(chol, residual.reshape(-1, z.shape[1]).T,
                                lower=True, check_finite=False).T.reshape(residual.shape)
    quadratic = np.sum(whitened**2, axis=2)
    return -.5 * (z.shape[1] * np.log(2 * np.pi)
                  + 2 * np.log(np.diag(chol)).sum() + quadratic)


def score_parts(q, z, fit):
    q, z = validate(q, z)
    direction = directional_terms(q, fit)
    log_weights = np.log(fit["weights"])
    marginal = logsumexp(log_weights + direction, axis=1)
    joint = logsumexp(log_weights + direction + gaussian_terms(q, z, fit), axis=1)
    return joint, marginal, joint - marginal


def posterior(q, z, fit):
    q, z = validate(q, z)
    terms = np.log(fit["weights"]) + directional_terms(q, fit) + gaussian_terms(q, z, fit)
    return np.exp(terms - logsumexp(terms, axis=1, keepdims=True))


def gaussian_update(q, z, responsibility, linked, floor):
    n, p = z.shape
    K = responsibility.shape[1]
    masses = responsibility.sum(axis=0)
    if np.min(masses) < b.MIN_EFFECTIVE:
        raise FloatingPointError("Collapsed component")
    design = np.column_stack((np.ones(n), q))
    coef = np.zeros((K, q.shape[1] + 1, p))
    if linked:
        for j in range(K):
            coef[j] = b.weighted_regression(design, z, responsibility[:, j])
    else:
        coef[:, 0, :] = responsibility.T @ z / masses[:, None]
    residual = z[:, None, :] - np.einsum("na,kab->nkb", design, coef, optimize=True)
    covariance = np.einsum("nk,nki,nkj->ij", responsibility, residual, residual,
                           optimize=True) / n
    covariance = .5 * (covariance + covariance.T)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    covariance = (eigenvectors * np.maximum(eigenvalues, floor)) @ eigenvectors.T
    return coef, covariance, int(np.count_nonzero(eigenvalues <= floor))


def vmf_update(q, responsibility):
    n, d = q.shape
    masses = responsibility.sum(0)
    resultant = responsibility.T @ q
    length = np.linalg.norm(resultant, axis=1)
    mu = np.zeros((len(masses), d)); mu[:, 0] = 1.
    nz = length > 1e-14
    mu[nz] = resultant[nz] / length[nz, None]
    return mu, b.concentration_from_resultant(float(length.sum() / n), d)


def initialize(q, z, responsibility, family, floor):
    linked = family.endswith("linked") and not family.endswith("unlinked")
    mu, kappa = vmf_update(q, responsibility)
    coef, covariance, hits = gaussian_update(q, z, responsibility, linked, floor)
    fit = dict(family=family, weights=responsibility.mean(axis=0), mu=mu, kappa=kappa,
               coef=coef, covariance=covariance, covariance_floor_hits=hits)
    if family.startswith("Kent"):
        second = np.einsum("nk,ni,nj->kij", responsibility, q, q, optimize=True)
        second /= responsibility.sum(0)[:, None, None]
        fit = km.from_vmf(fit, second)
    return fit


def fit_model(q, z, family, responsibility=None, warm=None, floor=1e-10,
              max_iter=b.MAX_ITER, tol=b.TOL):
    """EM for vMF, ECM/GEM for Kent; rejects a decreasing joint objective."""
    q, z = validate(q, z)
    linked = family.endswith("linked") and not family.endswith("unlinked")
    if warm is None:
        if responsibility is None:
            raise ValueError("Provide responsibilities or a nested warm fit.")
        fit = initialize(q, z, responsibility, family, floor)
    else:
        fit = copy.deepcopy(warm)
        fit["family"] = family
        if family.startswith("Kent") and "frame" not in fit:
            fit = km.from_vmf(fit)
        if not linked:
            fit["coef"][:, 1:, :] = 0
    history = [float(score_parts(q, z, fit)[0].mean())]
    stage_times = dict(gaussian=0., directional=0., normalizer=0.)
    inner = []
    started = time.perf_counter()
    converged = False
    status = "max_iter"
    for iteration in range(1, max_iter + 1):
        old = copy.deepcopy(fit)
        r = posterior(q, z, fit)
        mass = r.sum(0)
        if np.min(mass) < b.MIN_EFFECTIVE:
            raise FloatingPointError("Collapsed component")
        fit["weights"] = mass / len(q)
        t = time.perf_counter()
        fit["coef"], fit["covariance"], fit["covariance_floor_hits"] = gaussian_update(
            q, z, r, linked, floor)
        stage_times["gaussian"] += time.perf_counter() - t
        t = time.perf_counter()
        if family.startswith("vMF"):
            fit["mu"], fit["kappa"] = vmf_update(q, r)
            frame_ok = shape_ok = True
        else:
            means = r.T @ q / mass[:, None]
            second = np.einsum("nk,ni,nj->kij", r, q, q, optimize=True) / mass[:, None, None]
            frame_info = []
            for j in range(len(mass)):
                frame, info = equity.optimize_frame_limited_memory(
                    fit["frame"][j], means[j], second[j], fit["kappa"], fit["lambda"][j])
                fit["frame"][j] = frame
                frame_info.append(info)
            shape = km.optimize_shape(fit, means, second, mass / len(q))
            frame_ok = all(v["success"] or v["gradient"] <= 1e-5 for v in frame_info)
            shape_ok = shape["success"]
            stage_times["directional"] += time.perf_counter() - t
            t = time.perf_counter()
            km.refresh(fit)
            stage_times["normalizer"] += time.perf_counter() - t
        if family.startswith("vMF"):
            stage_times["directional"] += time.perf_counter() - t
        value = float(score_parts(q, z, fit)[0].mean())
        gain = value - history[-1]
        if not np.isfinite(value):
            raise FloatingPointError("Nonfinite joint EM/ECM likelihood")
        if gain < -1e-8:
            fit = old
            raise FloatingPointError(f"Joint EM/ECM likelihood decreased by {gain}")
        history.append(value)
        if family.startswith("Kent"):
            inner.append(dict(iteration=iteration, gain=gain, shape=shape, frames=frame_info))
        if abs(gain) < tol:
            converged = bool(frame_ok and shape_ok)
            status = "converged" if converged else "optimizer_stalled"
            break
    fit.update(history=np.asarray(history), iterations=iteration, converged=converged,
               status=status, elapsed_seconds=time.perf_counter() - started,
               stage_times=stage_times, floor=floor, inner=inner)
    if family.startswith("Kent"):
        km.constraints(fit)
    return fit
