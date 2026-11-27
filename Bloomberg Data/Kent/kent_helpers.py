"""Self-contained Kent–Gaussian backend for the Bloomberg return notebooks.

Adapted from the Equities Kent implementation: Fourier/Laplace normalizer,
trace-zero shape update, and analytic-gradient L-BFGS-B frame optimization.
Only NumPy and SciPy are required by this module.
"""
from dataclasses import dataclass
from functools import lru_cache
import copy
import time
import numpy as np
from scipy.integrate import quad
from scipy.optimize import (brentq, minimize, LinearConstraint, Bounds)
from scipy.linalg import (null_space, expm, expm_frechet, helmert)
from scipy.special import (erfc, gammaln, ive, logsumexp, roots_jacobi)
from scipy.stats import norm

MAX_ITER = 500
TOL = 1e-6
MIN_EFFECTIVE = 5.0
VAR_FLOOR = 1e-6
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
def reference_normalizer(kappa, lam):
    """Independent adaptive, undamped contour integration (validation only)."""
    lam = validate(kappa, lam)
    (a, c, logh0) = contour(kappa, lam)

    def integrand(t):
        return _integrand(np.array([t]), kappa, a, c)[0][0].real
    total = 0.0
    error = 0.0
    stop = 256.0
    while stop <= 32768:
        start = 0.0 if stop == 256 else stop / 2
        chunk = 0.0
        for lo in np.arange(start, stop, 8 * np.pi):
            (val, err) = quad(integrand, lo, min(lo + 8 * np.pi, stop), epsabs=1e-12, epsrel=1e-11, limit=150)
            chunk += val
            error += err
        total += chunk
        if stop > 256 and abs(chunk) < 1e-10 * max(abs(total), 1e-30):
            return (float((len(a) / 2 - 1) * np.log(np.pi) + c + logh0 + np.log(2 * total)), error)
        stop *= 2
    raise FloatingPointError('Independent contour tail did not settle')
def direct_sphere_log_normalizer(kappa, lam):
    """Independent tensor quadrature for the S² and S³ numerical gates."""
    lam = validate(kappa, lam)
    dimension = len(lam) + 1
    if dimension not in (3, 4):
        raise ValueError('Direct quadrature supports ambient dimensions 3 and 4.')
    (t, weights) = np.polynomial.legendre.leggauss(160) if dimension == 3 else roots_jacobi(160, 0.5, 0.5)
    phi = 2 * np.pi * np.arange(256) / 256
    pair = lam[-2] * np.cos(phi) ** 2 + lam[-1] * np.sin(phi) ** 2
    if dimension == 3:
        quadratic = pair
        angular_weights = np.full(len(phi), 2 * np.pi / len(phi))
    else:
        (s, inner_weights) = np.polynomial.legendre.leggauss(96)
        quadratic = (lam[0] * s[:, None] ** 2 + (1 - s[:, None] ** 2) * pair).ravel()
        angular_weights = np.repeat(inner_weights * 2 * np.pi / len(phi), len(phi))
    log_terms = kappa * t[:, None] + (1 - t[:, None] ** 2) * quadratic[None, :] + np.log(weights[:, None]) + np.log(angular_weights[None, :])
    return float(logsumexp(log_terms))

def polar(x):
    x=np.asarray(x,dtype=float)
    radius=np.linalg.norm(x,axis=1)
    if not np.isfinite(x).all() or np.any(radius<=0):
        raise ValueError("Nonfinite or zero return vector; direction is undefined.")
    return np.log(radius),x/radius[:,None]

def weighted_regression(design,y,weights):
    root=np.sqrt(np.asarray(weights,float))
    return np.linalg.lstsq(design*root[:,None],np.asarray(y)*root,rcond=None)[0]

def concentration_from_resultant(r,d):
    if r<=1e-10: return 0.0
    nu=d/2-1
    def ratio(k): return ive(nu+1,k)/ive(nu,k)
    if r>=ratio(KAPPA_MAX): return KAPPA_MAX
    return float(brentq(lambda k:ratio(k)-r,1e-8,KAPPA_MAX,xtol=1e-10))

def cylinder_m_step(y,u,r,linked):
    n,d=u.shape;mass=r.sum(axis=0)
    if np.min(mass)<MIN_EFFECTIVE: raise FloatingPointError("Collapsed component")
    vec=r.T@u;length=np.linalg.norm(vec,axis=1)
    mu=np.zeros((len(mass),d));mu[:,0]=1.0
    nz=length>1e-14;mu[nz]=vec[nz]/length[nz,None]
    design=np.column_stack([np.ones(n),u]);coef=np.zeros((len(mass),d+1))
    for j in range(len(mass)):
        if linked: coef[j]=weighted_regression(design,y,r[:,j])
        else: coef[j,0]=r[:,j]@y/mass[j]
    residual=y[:,None]-design@coef.T
    variance=max(float(np.sum(r*residual**2)/n),VAR_FLOOR)
    return dict(weights=mass/n,mu=mu,coef=coef,variance=variance,
                kappa=concentration_from_resultant(float(length.sum()/n),d))

def frame_from_mean(mu, second=None):
    tangent = null_space(mu[None, :])
    if second is not None:
        (_, vectors) = np.linalg.eigh(tangent.T @ second @ tangent)
        tangent = tangent @ vectors
    return np.column_stack([mu, tangent])
def from_vmf(fit, second=None):
    out = copy.deepcopy(fit)
    out['frame'] = np.array([frame_from_mean(mu, None if second is None else second[j]) for (j, mu) in enumerate(fit['mu'])])
    out['lambda'] = np.zeros((len(fit['mu']), fit['mu'].shape[1] - 1))
    out.pop('history', None)
    refresh(out)
    return out
def refresh(fit, tol=LOGZ_TOL):
    fit['logz'] = np.array([normalizer(fit['kappa'], lam, tol=tol).logz for lam in fit['lambda']])
def directional_terms(u, fit):
    coordinates = np.einsum('nd,kde->nke', u, fit['frame'], optimize=True)
    return fit['kappa'] * coordinates[:, :, 0] + np.einsum('nkj,kj->nk', coordinates[:, :, 1:] ** 2, fit['lambda']) - fit['logz']
def components(y, u, fit):
    means = fit['coef'][:, 0] + u @ fit['coef'][:, 1:].T
    return np.log(fit['weights']) + directional_terms(u, fit) + norm.logpdf(y[:, None], means, np.sqrt(fit['variance']))
def e_step(y, u, fit):
    terms = components(y, u, fit)
    ll = logsumexp(terms, axis=1)
    return (np.exp(terms - ll[:, None]), ll)
def score(x, fit):
    (y, u) = polar(x)
    return e_step(y, u, fit)[1] - x.shape[1] * y
def posterior(x, fit):
    (y, u) = polar(x)
    return e_step(y, u, fit)[0]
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
def fit_kent(x, linked, responsibility=None, warm=None, max_iter=MAX_ITER, *, frame_optimizer=None):
    frame_optimizer = optimize_frame_limited_memory if frame_optimizer is None else frame_optimizer
    (y, u) = polar(x)
    (n, d) = u.shape
    if warm is None:
        vfit = cylinder_m_step(y, u, responsibility, linked)
        second = np.einsum('nk,ni,nj->kij', responsibility, u, u) / responsibility.sum(0)[:, None, None]
        fit = from_vmf(vfit, second)
    else:
        fit = copy.deepcopy(warm)
    if not linked:
        fit['coef'][:, 1:] = 0
    refresh(fit)
    (r, ll) = e_step(y, u, fit)
    history = [float(ll.mean())]
    times = [0.0]
    inner = []
    began = time.perf_counter()
    converged = False
    status = 'nonconverged'
    for iteration in range(1, max_iter + 1):
        old = copy.deepcopy(fit)
        mass = r.sum(axis=0)
        if mass.min() < MIN_EFFECTIVE:
            raise FloatingPointError('Collapsed Kent component')
        means = r.T @ u / mass[:, None]
        seconds = np.einsum('nk,ni,nj->kij', r, u, u, optimize=True) / mass[:, None, None]
        fit['weights'] = mass / n
        design = np.column_stack([np.ones(n), u])
        for (j, w) in enumerate(r.T):
            if linked:
                fit['coef'][j] = weighted_regression(design, y, w)
            else:
                fit['coef'][j, 0] = w @ y / mass[j]
        residual = y[:, None] - design @ fit['coef'].T
        fit['variance'] = max(float(np.sum(r * residual ** 2) / n), VAR_FLOOR)
        frame_diagnostics = []
        for j in range(len(mass)):
            (fit['frame'][j], diagnostic) = frame_optimizer(fit['frame'][j], means[j], seconds[j], fit['kappa'], fit['lambda'][j])
            frame_diagnostics.append(diagnostic)
        shape = optimize_shape(fit, means, seconds, mass / n)
        refresh(fit)
        (r_new, ll_new) = e_step(y, u, fit)
        gain = float(ll_new.mean()) - history[-1]
        if gain < -1e-08:
            refresh(fit, tol=1e-12)
            refresh(old, tol=1e-12)
            old_ll = e_step(y, u, old)[1].mean()
            (r_new, ll_new) = e_step(y, u, fit)
            gain = float(ll_new.mean() - old_ll)
            if gain < -1e-08:
                raise FloatingPointError(f'Decreasing GEM likelihood {gain}')
        if not np.isfinite(gain):
            raise FloatingPointError('Nonfinite GEM likelihood')
        history.append(float(ll_new.mean()))
        times.append(time.perf_counter() - began)
        inner.append(dict(iteration=iteration, gain=gain, shape=shape, frames=frame_diagnostics))
        r = r_new
        if abs(gain) < TOL:
            bad_frame = any((not v['success'] and v['gradient'] > 1e-05 for v in frame_diagnostics))
            if shape['success'] and (not bad_frame):
                converged = True
                status = 'converged'
                break
            if not shape['improved'] and (not any((v['improved'] for v in frame_diagnostics))):
                status = 'optimizer_stalled'
                break
    constraints(fit)
    boundary = fit['variance'] <= VAR_FLOOR * (1 + 1e-06) or fit['kappa'] >= KAPPA_MAX * (1 - 1e-06) or (fit['kappa'] > 0 and 2 * fit['lambda'].max() >= (1 - MARGIN - 1e-07) * fit['kappa'])
    reasons = []
    if fit['variance'] <= VAR_FLOOR * (1 + 1e-06):
        reasons.append('radial_variance_floor')
    if fit['kappa'] >= KAPPA_MAX * (1 - 1e-06):
        reasons.append('concentration_cap')
    if fit['kappa'] > 0 and 2 * fit['lambda'].max() >= (1 - MARGIN - 1e-07) * fit['kappa']:
        reasons.append('unimodality_margin')
    fit.update(history=np.array(history), times=np.array(times), inner=inner, iterations=iteration, boundary_reasons=reasons, converged=converged, boundary=bool(boundary), status='boundary' if boundary else status)
    return fit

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


def parameter_count(family,k,d):
    directional=d*(d-1)//2+d-2
    radial=d+1 if family=="Kent linked" else 1
    return k*(directional+radial+1)+1

def fit(x,family,responsibility=None,warm=None,max_iter=MAX_ITER,tol=TOL):
    if family not in ("Kent linked","Kent unlinked"):
        raise ValueError("family must be Kent linked or Kent unlinked")
    global TOL
    previous_tol=TOL
    TOL=tol
    try:
        return fit_kent(x,family=="Kent linked",responsibility=responsibility,warm=warm,
                        max_iter=max_iter,frame_optimizer=optimize_frame_limited_memory)
    finally:
        TOL=previous_tol

def cartesian_logpdf(x,fit):
    y,u=polar(x)
    return e_step(y,u,fit)[1]-x.shape[1]*y

def reset_stats():
    STATS.update(calls=0,seconds=0.,nodes=0,max_error=0.,failures=0)
