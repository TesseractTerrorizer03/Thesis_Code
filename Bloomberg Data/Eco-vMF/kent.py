"""S² Kent numerical routines adapted from the Bloomberg Kent backend."""
from dataclasses import dataclass
from functools import lru_cache
import time

import numpy as np
from scipy.linalg import expm, expm_frechet, helmert
from scipy.optimize import Bounds, LinearConstraint, brentq, minimize
from scipy.special import erfc, gammaln, ive


KAPPA_MAX = 1e4
MARGIN = 1e-6
LOGZ_TOL = 1e-10
GRAD_TOL = 2e-10
MAX_NODES = 131072
SHAPE_FTOL = 1e-10
ORIENTATION_GTOL = 1e-7
INNER_MAXITER = 100
STATS = dict(calls=0, seconds=0., nodes=0, max_error=0., failures=0)

@dataclass
class NormalizerResult:
    logz: float
    dkappa: float
    dlambda: np.ndarray
    nodes: int
    error: float
    gradient_error: float
def reset_stats():
    STATS.update(calls=0, seconds=0.0, nodes=0, max_error=0.0, failures=0)
def validate(kappa, lam, constrained=True):
    lam = np.asarray(lam, float)
    if lam.ndim != 1 or len(lam) < 2 or (not np.isfinite(lam).all()) or (not np.isfinite(kappa)):
        raise ValueError('Finite concentration and at least two tangent eigenvalues required')
    if kappa < 0:
        raise ValueError('Negative concentration')
    if constrained:
        if abs(lam.sum()) > 1e-08 * max(1.0, np.max(abs(lam))):
            raise ValueError('Tangent quadratic matrix must have zero trace')
        if 2 * lam.max() > (1 - MARGIN) * kappa + 1e-08:
            raise ValueError('Unimodality margin violated')
    return lam
def contour(kappa, lam):
    a = np.r_[0.0, lam]
    low = max(0.0, a.max())

    def derivative(c):
        return 1 - 0.5 * np.sum(1 / (c - a)) - kappa * kappa / (4 * c * c)
    upper = low + max(10.0, kappa + len(a))
    c = brentq(derivative, low + 1e-09, upper, xtol=1e-12)
    logh0 = -0.5 * np.log(c - a).sum() + kappa * kappa / (4 * c)
    return (a, c, logh0)
@lru_cache(maxsize=48)
def grid(n, strip):
    h = np.sqrt(12 * np.pi * strip / n)
    t = np.arange(n + 1) * h
    (p, q) = (np.sqrt(2 * n * h), np.sqrt(n * h / 8))
    weight = 0.5 * erfc(t / p - q)
    weight[1:] *= 2
    return (h, t, weight)
def _integrand(t, kappa, a, c):
    z = c + 1j * t
    denom = z[:, None] - a
    exponent = 1j * t - 0.5 * np.log(denom / (c - a)).sum(axis=1) + kappa * kappa / 4 * (1 / z - 1 / c)
    value = np.exp(exponent)
    derivative = np.column_stack([kappa / (2 * z), 0.5 / denom[:, 1:]])
    return (value, derivative)
def normalizer(kappa, lam, tol=LOGZ_TOL, force_numeric=False, constrained=True):
    """Return log Z and derivatives w.r.t. kappa and all tangent eigenvalues.

Eigenvalue derivatives are unconstrained partials; apply the trace-zero
coordinate chain rule in the optimizer. Agreement under refinement is a
numerical diagnostic, not a rigorous error bound.
"""
    started = time.perf_counter()
    STATS['calls'] += 1
    try:
        lam = validate(float(kappa), lam, constrained)
        d = len(lam) + 1
        if not force_numeric and np.all(lam == 0):
            if kappa == 0:
                result = NormalizerResult(np.log(2) + d / 2 * np.log(np.pi) - gammaln(d / 2), 0.0, np.full(d - 1, 1 / d), 0, 0.0, 0.0)
            else:
                nu = d / 2 - 1
                ratio = ive(nu + 1, kappa) / ive(nu, kappa)
                logz = d / 2 * np.log(2 * np.pi) + np.log(ive(nu, kappa)) + kappa - nu * np.log(kappa)
                result = NormalizerResult(float(logz), float(ratio), np.full(d - 1, ratio / kappa), 0, 0.0, 0.0)
            return result
        (a, c, logh0) = contour(kappa, lam)
        strip = min(1.0, 0.8 * np.min(c - a))
        previous = None
        n = 128
        while n <= MAX_NODES:
            (h, t, w) = grid(n, strip)
            (value, derivative) = _integrand(t, kappa, a, c)
            integral = h * np.sum(w * value.real)
            if integral > 0 and np.isfinite(integral):
                logz = (d / 2 - 1) * np.log(np.pi) + c + logh0 + np.log(integral)
                gradient = h * np.sum(w[:, None] * (value[:, None] * derivative).real, axis=0) / integral
                if previous is not None:
                    error = abs(logz - previous[0])
                    ge = float(np.max(abs(gradient - previous[1])))
                    if error < tol and ge < min(GRAD_TOL, 2 * tol):
                        STATS['nodes'] += 2 * n + 1
                        STATS['max_error'] = max(STATS['max_error'], error)
                        return NormalizerResult(float(logz), float(gradient[0]), gradient[1:], 2 * n + 1, float(error), ge)
                previous = (logz, gradient)
            n *= 2
        raise FloatingPointError('Fourier normalizer refinement did not converge')
    except Exception:
        STATS['failures'] += 1
        raise
    finally:
        STATS['seconds'] += time.perf_counter() - started


def orientation_objective(v, frame, mean, second, kappa, lam, gradient=True):
    d = len(mean)
    indices = np.triu_indices(d, 1)
    skew = np.zeros((d, d))
    skew[indices] = v
    skew -= skew.T
    rotation = expm(skew)
    candidate = frame @ rotation
    eigen = np.r_[0.0, lam]
    q = kappa * (candidate[:, 0] @ mean) + np.sum(eigen * np.diag(candidate.T @ second @ candidate))
    if not gradient:
        return -q
    ambient = 2 * (second @ candidate) * eigen
    ambient[:, 0] += kappa * mean
    adjoint = expm_frechet(skew.T, frame.T @ ambient, compute_expm=False)
    grad = (adjoint - adjoint.T)[indices]
    return (-float(q), -grad)
def shape_objective(v, mean_projection, second_projection, masses, trace_basis):
    kappa = v[0]
    k = len(masses)
    lam = v[1:].reshape(k, -1) @ trace_basis
    value = 0.0
    gradient = np.zeros_like(v)
    for j in range(k):
        z = normalizer(kappa, lam[j], constrained=False)
        value += masses[j] * (z.logz - kappa * mean_projection[j] - lam[j] @ second_projection[j])
        gradient[0] += masses[j] * (z.dkappa - mean_projection[j])
        gradient[1 + j * len(trace_basis):1 + (j + 1) * len(trace_basis)] = masses[j] * (trace_basis @ (z.dlambda - second_projection[j]))
    return (float(value), gradient)
def optimize_shape(fit, means, seconds, masses):
    (k, d) = fit['frame'].shape[:2]
    basis = helmert(d - 1, full=False)
    mean_projection = np.einsum('ki,ki->k', fit['frame'][:, :, 0], means)
    second_projection = np.array([np.diag(f.T @ s @ f)[1:] for (f, s) in zip(fit['frame'], seconds)])
    v = np.r_[fit['kappa'], (fit['lambda'] @ basis.T).ravel()]
    linear = np.zeros((k * (d - 1), len(v)))
    linear[:, 0] = 1 - MARGIN
    for j in range(k):
        linear[j * (d - 1):(j + 1) * (d - 1), 1 + j * (d - 2):1 + (j + 1) * (d - 2)] = -2 * basis.T
    args = (mean_projection, second_projection, masses, basis)
    before = shape_objective(v, *args)[0]
    bounds = Bounds(np.r_[0.0, np.full(len(v) - 1, -np.inf)], np.r_[KAPPA_MAX, np.full(len(v) - 1, np.inf)])
    result = minimize(shape_objective, v, args=args, jac=True, method='SLSQP', bounds=bounds, constraints=LinearConstraint(linear, 0, np.inf), options={'ftol': SHAPE_FTOL, 'maxiter': INNER_MAXITER})
    feasible = np.min(linear @ result.x) >= -1e-08
    improved = np.isfinite(result.fun) and result.fun <= before + 1e-11 and feasible
    if improved:
        fit['kappa'] = float(result.x[0])
        fit['lambda'] = result.x[1:].reshape(k, d - 2) @ basis
    return dict(nit=int(result.nit), nfev=int(result.nfev), success=bool(result.success), improved=bool(improved and result.fun < before - 1e-12), message=str(result.message), change=float(before - result.fun))
def constraints(fit):
    frames = fit['frame']
    d = frames.shape[1]
    np.testing.assert_allclose(np.einsum('kji,kjl->kil', frames, frames), np.broadcast_to(np.eye(d), frames.shape), atol=2e-09)
    for lam in fit['lambda']:
        validate(fit['kappa'], lam)
    return True


def optimize_frame_limited_memory(frame,mean,second,kappa,lam):
    """Equities L-BFGS-B update for a frame rotation and its analytic gradient."""
    d=len(mean);indices=np.triu_indices(d,1);zero=np.zeros(d*(d-1)//2)
    initial=orientation_objective(zero,frame,mean,second,kappa,lam)[0]
    result=minimize(orientation_objective,zero,args=(frame,mean,second,kappa,lam),jac=True,
        method="L-BFGS-B",options={"gtol":ORIENTATION_GTOL,"ftol":1e-12,
                                   "maxiter":INNER_MAXITER,"maxcor":10,"maxls":30})
    improved=np.isfinite(result.fun) and result.fun<=initial+1e-11
    if not improved:
        return frame,dict(nit=result.nit,nfev=result.nfev,success=False,improved=False,
            gradient=float(np.linalg.norm(result.jac)),message=str(result.message))
    skew=np.zeros((d,d));skew[indices]=result.x;skew-=skew.T
    return frame@expm(skew),dict(nit=result.nit,nfev=result.nfev,success=bool(result.success),
        improved=result.fun<initial-1e-12,gradient=float(np.linalg.norm(result.jac)),message=str(result.message))


