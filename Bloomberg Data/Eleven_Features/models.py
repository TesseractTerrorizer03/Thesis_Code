"""Adapt the original Bloomberg fits to the independent 11-column run."""
from dataclasses import dataclass

import numpy as np
from sklearn.mixture import GaussianMixture

import kent
import legacy_math as legacy
import legacy_vmf as vmf

SEED = legacy.SEED
TOL = legacy.TOL
MIN_EFFECTIVE = legacy.MIN_EFFECTIVE
STARTS = {'gmm': 20, 'vmf': 30, 'kent': 4}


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
        if self.family == 'gmm':
            return 'gmm'
        return f'{self.family}_{"linked" if self.linked else "unlinked"}'

    @property
    def legacy_family(self):
        return f'{"Kent" if self.family == "kent" else "vMF"} {"linked" if self.linked else "unlinked"}'

    @property
    def gaussian_spec(self):
        return legacy.Spec('GMM', self.k, self.covariance, self.floor)

    @property
    def parameters(self):
        if self.family == 'gmm':
            return legacy.parameter_count(self.gaussian_spec, 11)
        if self.family == 'vmf':
            return vmf.parameter_count(self.legacy_family, self.k, 11, 1)
        return kent.parameter_count(self.legacy_family, self.k, 11)


def variant_scale(train, variant):
    scale = train.std(axis=0, ddof=1) if variant == 'vol_adjusted' else np.ones(train.shape[1])
    if (scale <= 0).any() or not np.isfinite(scale).all():
        raise ValueError('Invalid training scale')
    return scale


def scale_rows(values, scale):
    return values @ np.diag(1.0 / scale)


def initializations(train, k, gmm_count, polar_count):
    gmm = legacy.make_gmm_initializations(train, k, start_count=gmm_count)
    # Unchanged K-means coordinates and seeds. Kent uses the first four polar starts.
    _, polar = legacy.make_initializations(train, k)
    return {'gmm': gmm, 'vmf': polar[:polar_count], 'kent': polar[:polar_count]}


def score(spec, fit, transformed, scale):
    if spec.family == 'gmm':
        values = fit.score_samples(transformed)
    elif spec.family == 'kent':
        values = kent.cartesian_logpdf(transformed, fit)
    else:
        y, u = legacy.polar(transformed)
        values = vmf.score_parts(u, y[:, None], fit)[0] - transformed.shape[1] * y
    return values - np.log(scale).sum()


def fit_model(spec, train, initialization, start, max_iter):
    if spec.family == 'gmm':
        weights, means, precisions = legacy.gaussian_initial_parameters(train, initialization, spec.gaussian_spec)
        fit = GaussianMixture(n_components=spec.k, covariance_type=spec.covariance,
                              reg_covar=spec.floor, n_init=1, tol=TOL, max_iter=max_iter,
                              random_state=SEED + start, weights_init=weights,
                              means_init=means, precisions_init=precisions).fit(train)
        status = 'converged' if fit.converged_ else 'nonconverged'
        return fit, dict(status=status, accepted=bool(fit.converged_), iterations=int(fit.n_iter_),
                         min_effective=float(fit.predict_proba(train).sum(axis=0).min()), boundary=[])

    y, u = legacy.polar(train)
    if spec.family == 'vmf':
        fit = vmf.fit_model(u, y[:, None], spec.legacy_family, responsibility=initialization,
                            floor=spec.floor, max_iter=max_iter, tol=TOL)
        mass = vmf.posterior(u, y[:, None], fit).sum(axis=0)
        at_cap = fit['kappa'] >= legacy.KAPPA_MAX * (1 - 1e-6)
        boundary = ['concentration_cap'] if at_cap else []
        accepted = bool(fit['converged'] and not at_cap and np.isfinite(fit['history'][-1]))
        status = 'concentration_cap' if at_cap else fit['status']
    else:
        fit = kent.fit(train, spec.legacy_family, responsibility=initialization, max_iter=max_iter, tol=TOL)
        mass = kent.posterior(train, fit).sum(axis=0)
        boundary = list(fit['boundary_reasons'])
        accepted = bool(fit['converged'])
        status = 'converged_boundary' if accepted and boundary else fit['status']
    return fit, dict(status=status, accepted=accepted, iterations=int(fit['iterations']),
                     min_effective=float(mass.min()), boundary=boundary, kappa=float(fit['kappa']),
                     covariance_floor_hits=fit.get('covariance_floor_hits'),
                     optimizer=fit['inner'][-1] if fit['inner'] else None)
