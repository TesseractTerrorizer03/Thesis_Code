"""Gaussian mixtures and Gaussian × spherical mixtures with common EM updates."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import null_space, solve_triangular
from scipy.optimize import brentq
from scipy.special import ive, logsumexp, softmax
from sklearn.cluster import KMeans

import kent


MARKET_DIM = 9
ANCHORS = np.array([0.0, 2.0])
SEED = 42
TOL = 1e-6
MIN_EFFECTIVE = 5
STARTS = {'gmm': 20, 'vmf': 30, 'kent': 4}
LOG_2PI = np.log(2 * np.pi)


def project(gaps, c):
    squared_radius = np.sum(gaps ** 2, axis=1)
    denominator = c * c + squared_radius
    sphere = np.column_stack((2 * c * gaps, c * c - squared_radius)) / denominator[:, None]
    log_area = 2 * (np.log(2 * c) - np.log(denominator))
    return sphere, log_area


def unproject(sphere, c):
    return c * sphere[:, :2] / (1 + sphere[:, 2, None])


@dataclass(frozen=True)
class Transform:
    market_scale: np.ndarray
    econ_scale: np.ndarray
    radius: float

    @classmethod
    def from_training(cls, observations, variant):
        if variant not in ('raw', 'vol_adjusted'):
            raise ValueError(f'Unknown return variant {variant}')
        market, econ = observations[:, :MARKET_DIM], observations[:, MARKET_DIM:]
        market_scale = (market.std(axis=0, ddof=1) if variant == 'vol_adjusted'
                        else np.ones(MARKET_DIM))
        lo, hi = np.quantile(econ, [0.25, 0.75], axis=0)
        econ_scale = (hi - lo) / 1.349
        if any(not np.isfinite(s).all() or np.any(s <= 0) for s in (market_scale, econ_scale)):
            raise ValueError('Expected finite, positive training scales')
        radius = float(np.median(np.linalg.norm((econ - ANCHORS) / econ_scale, axis=1)))
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError('Expected finite, positive median training radius')
        return cls(market_scale, econ_scale, radius)

    def apply(self, observations):
        market = observations[:, :MARKET_DIM] / self.market_scale
        gaps = (observations[:, MARKET_DIM:] - ANCHORS) / self.econ_scale
        sphere, log_area = project(gaps, self.radius)
        return Coordinates(market, gaps, sphere, log_area)

    def metadata(self):
        return dict(market_scale=self.market_scale.tolist(), economic_scale=self.econ_scale.tolist(),
                    anchors=ANCHORS.tolist(), projection_radius=self.radius)


@dataclass(frozen=True)
class Coordinates:
    market: np.ndarray
    gaps: np.ndarray
    sphere: np.ndarray
    log_area: np.ndarray

    @property
    def flat(self):
        return np.column_stack((self.market, self.gaps))


@dataclass(frozen=True, order=True)
class Spec:
    family: str
    k: int
    linked: bool
    covariance: str
    floor: float

    @property
    def label(self):
        return f'{self.family}-k{self.k:02d}-{"linked" if self.linked else "fixed"}-{self.covariance}-{self.floor:g}'

    @property
    def model(self):
        return self.family if self.family == 'gmm' else f'{self.family}_{"linked" if self.linked else "unlinked"}'

    @property
    def parameters(self):
        dim = MARKET_DIM + 2 if self.family == 'gmm' else MARKET_DIM
        covariance = dim if self.covariance == 'diag' else dim * (dim + 1) // 2
        gaussian = self.k * (dim * (4 if self.linked else 1) + covariance)
        directional = {'gmm': 0, 'vmf': 2 * self.k + 1, 'kent': 4 * self.k + 1}[self.family]
        return self.k - 1 + gaussian + directional


def initializations(flat, k, count):
    if k == 1:
        fixed = np.ones((len(flat), 1))
        return [fixed] * count
    scale = flat.std(axis=0)
    standardized = (flat - flat.mean(axis=0)) / np.where(scale > 0, scale, 1)
    result = []
    target_mass = 0.01 * len(flat)
    for index in range(count):
        centers = KMeans(n_clusters=k, n_init=1, random_state=SEED + index).fit(standardized)
        distance = centers.transform(standardized) ** 2
        nearest = distance.min(axis=1)
        temperature = np.median(nearest)
        if temperature <= 0:
            positive = nearest[nearest > 0]
            temperature = np.median(positive) if positive.size else 1.0
        responsibility = softmax(-distance / (2 * temperature), axis=1)
        minimum = responsibility.sum(axis=0).min()
        if minimum < target_mass:
            fraction = (target_mass - minimum) / (len(flat) / k - minimum)
            responsibility = (1 - fraction) * responsibility + fraction / k
        result.append(responsibility)
    return result


def gaussian_update(values, design, probabilities, spec):
    coefficients, covariances, minimum_eigenvalues = [], [], []
    for weights in probabilities.T:
        mass = weights.sum()
        if design.shape[1] == 1:
            coef = (weights @ values / mass)[None, :]
        else:
            root = np.sqrt(weights)[:, None]
            coef = np.linalg.lstsq(root * design, root * values, rcond=None)[0]
        residual = values - design @ coef
        if spec.covariance == 'diag':
            diagonal = np.maximum(weights @ (residual ** 2) / mass, spec.floor)
            covariance = np.diag(diagonal)
            minimum = diagonal.min()
        else:
            empirical = (residual.T * weights) @ residual / mass
            eigenvalues, eigenvectors = np.linalg.eigh(empirical)
            eigenvalues = np.maximum(eigenvalues, spec.floor)
            covariance = (eigenvectors * eigenvalues) @ eigenvectors.T
            minimum = eigenvalues.min()
        coefficients.append(coef)
        covariances.append(covariance)
        minimum_eigenvalues.append(minimum)
    return np.array(coefficients), np.array(covariances), min(minimum_eigenvalues)


def gaussian_logpdf(residual, covariance):
    chol = np.linalg.cholesky(covariance)
    whitened = solve_triangular(chol, residual.T, lower=True, check_finite=False)
    return -0.5 * (residual.shape[1] * LOG_2PI + np.sum(whitened ** 2, axis=0)) - np.log(chol.diagonal()).sum()


def concentration(resultant):
    if resultant < 1e-10:
        return 0.0

    def ratio(kappa):
        return ive(1.5, kappa) / ive(0.5, kappa)

    if resultant >= ratio(kent.KAPPA_MAX):
        return kent.KAPPA_MAX
    return brentq(lambda kappa: ratio(kappa) - resultant, 1e-9, kent.KAPPA_MAX)


def frame_from_moments(mean, second):
    tangent = null_space(mean[None, :])
    _, rotation = np.linalg.eigh(tangent.T @ second @ tangent)
    return np.column_stack((mean, tangent @ rotation))


def update_direction(fit, sphere, probabilities, mass, previous):
    resultant = probabilities.T @ sphere
    lengths = np.linalg.norm(resultant, axis=1)
    directions = np.tile([1.0, 0.0, 0.0], (len(mass), 1))
    nonzero = lengths > 1e-14
    directions[nonzero] = resultant[nonzero] / lengths[nonzero, None]
    if fit['spec'].family == 'vmf' or previous is None:
        fit['kappa'] = concentration(lengths.sum() / len(sphere))
    if fit['spec'].family == 'vmf':
        fit['direction'] = directions
        fit['logz'] = kent.normalizer(fit['kappa'], np.zeros(2)).logz
        return True, True, {}

    mean = resultant / mass[:, None]
    second = np.einsum('nk,ni,nj->kij', probabilities, sphere, sphere, optimize=True)
    second /= mass[:, None, None]
    if previous is None:
        fit['frame'] = np.array([frame_from_moments(u, s) for u, s in zip(directions, second)])
        fit['lambda'] = np.zeros((len(mass), 2))
    else:
        fit.update(kappa=previous['kappa'], frame=previous['frame'].copy(),
                   **{'lambda': previous['lambda'].copy()})
    # The existing Kent frame and shape updates increase the weighted directional objective.
    frames = []
    for j in range(len(mass)):
        fit['frame'][j], status = kent.optimize_frame_limited_memory(
            fit['frame'][j], mean[j], second[j], fit['kappa'], fit['lambda'][j])
        frames.append(status)
    shape = kent.optimize_shape(fit, mean, second, mass / mass.sum())
    kent.constraints(fit)
    fit['logz'] = np.array([kent.normalizer(fit['kappa'], lam).logz for lam in fit['lambda']])
    success = shape['success'] and all(s['success'] or s['gradient'] <= 1e-5 for s in frames)
    improved = shape['improved'] or any(s['improved'] for s in frames)
    return success, improved, {'shape': shape, 'frames': frames}


def response_and_design(spec, data):
    values = data.flat if spec.family == 'gmm' else data.market
    ones = np.ones((len(values), 1))
    design = np.column_stack((ones, data.sphere)) if spec.linked else ones
    return values, design


def joint_components(fit, data, values, design):
    terms = np.column_stack([
        gaussian_logpdf(values - design @ coef, covariance)
        for coef, covariance in zip(fit['coefficients'], fit['covariances'])
    ]) + np.log(fit['weights'])
    if fit['spec'].family != 'gmm':
        terms += directional_logpdf(fit, data.sphere)
    return terms


def directional_logpdf(fit, sphere):
    if fit['spec'].family == 'vmf':
        return fit['kappa'] * (sphere @ fit['direction'].T) - fit['logz']
    positions = np.einsum('nd,kde->nke', sphere, fit['frame'], optimize=True)
    shape = np.einsum('nkj,kj->nk', positions[:, :, 1:] ** 2, fit['lambda'])
    return fit['kappa'] * positions[:, :, 0] + shape - fit['logz']


def fit_model(spec, data, initial, max_iter):
    values, design = response_and_design(spec, data)
    probabilities = initial
    previous = None
    history = []
    diagnostic = {}
    status = 'iteration_limit'
    for iteration in range(max_iter + 1):
        mass = probabilities.sum(axis=0)
        if mass.min() < MIN_EFFECTIVE:
            raise FloatingPointError(f'Collapsed component, effective size {mass.min():.6g}')
        coefficients, covariances, min_eigenvalue = gaussian_update(values, design, probabilities, spec)
        fit = dict(spec=spec, weights=mass / mass.sum(), coefficients=coefficients,
                   covariances=covariances)
        success, improved = True, True
        if spec.family != 'gmm':
            success, improved, diagnostic = update_direction(fit, data.sphere, probabilities, mass, previous)
        terms = joint_components(fit, data, values, design)
        totals = logsumexp(terms, axis=1)
        probabilities = np.exp(terms - totals[:, None])
        value = float(totals.mean())
        if not np.isfinite(value):
            raise FloatingPointError('Nonfinite training likelihood')
        gain = value - history[-1] if history else np.inf
        if gain < -1e-8:
            raise FloatingPointError(f'Decreasing EM likelihood, gain {gain:.6g}')
        history.append(value)
        if abs(gain) < TOL:
            if success:
                status = 'converged'
                break
            if not improved:
                status = 'optimizer_stalled'
                break
        previous = fit
    minimum = float(probabilities.sum(axis=0).min())
    if minimum < MIN_EFFECTIVE:
        status = 'collapsed'
    boundary = []
    if min_eigenvalue <= spec.floor * (1 + 1e-6):
        boundary.append('covariance_floor')
    if fit.get('kappa', 0.0) >= kent.KAPPA_MAX * (1 - 1e-6):
        boundary.append('concentration_cap')
    if (spec.family == 'kent' and fit['kappa'] > 0
            and 2 * fit['lambda'].max() >= (1 - kent.MARGIN - 1e-7) * fit['kappa']):
        boundary.append('kent_shape_limit')
    return fit, dict(status=status, iterations=iteration, min_effective=minimum,
                     min_covariance_eigenvalue=float(min_eigenvalue), kappa=fit.get('kappa'),
                     boundary=boundary, optimizer=diagnostic, history=history)


def score(fit, data, transform):
    """Return original-unit joint and conditional scores and joint responsibilities."""
    spec = fit['spec']
    joint = joint_components(fit, data, *response_and_design(spec, data))
    log_weights = np.log(fit['weights'])
    if spec.family == 'gmm':
        economic = np.column_stack([
            gaussian_logpdf(data.gaps - coef[0, MARKET_DIM:], covariance[MARKET_DIM:, MARKET_DIM:])
            for coef, covariance in zip(fit['coefficients'], fit['covariances'])
        ]) + log_weights
        log_area = 0.0
    else:
        economic = directional_logpdf(fit, data.sphere) + log_weights
        log_area = data.log_area
    log_flat = logsumexp(joint, axis=1)
    log_econ = logsumexp(economic, axis=1)
    log_return_scale = np.log(transform.market_scale).sum()
    joint_original = log_flat + log_area - np.log(transform.econ_scale).sum() - log_return_scale
    conditional_original = log_flat - log_econ - log_return_scale
    return joint_original, conditional_original, np.exp(joint - log_flat[:, None])
