import unittest

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
from threadpoolctl import threadpool_limits

import dataset
import kent
import models


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.limiter = threadpool_limits(limits=1)
        cls.panel = dataset.load()
        cls.parts = dataset.split_panel(cls.panel)

    @classmethod
    def tearDownClass(cls):
        cls.limiter.restore_original_limits()

    def test_frozen_panel_and_vintages(self):
        self.assertEqual(tuple(self.panel.columns), dataset.FEATURES)
        self.assertEqual([len(x) for x in self.parts.values()], [3130, 1044, 1044])
        self.assertEqual([x.index[-1].date().isoformat() for x in self.parts.values()],
                         ['2018-07-11', '2022-09-14', '2026-11-24'])
        audit = pd.read_csv(dataset.DATA_DIR / 'vintage_alignment.csv',
                            parse_dates=['date', *dataset.DATE_FIELDS])
        self.assertEqual(len(audit), 2 * len(self.panel))
        self.assertEqual(len(self.panel[list(dataset.ECONOMIC)].drop_duplicates()), 494)
        for name in dataset.ECONOMIC:
            rows = audit[audit['feature'] == name]
            np.testing.assert_array_equal(rows['date'], self.panel.index)
            self.assertTrue((rows['available_date'] <= rows['date']).all())
            for col in ('observation_month', 'release_date', 'vintage_date'):
                self.assertTrue((rows[col] <= rows['available_date']).all())

    def test_projection_inverse_and_area(self):
        gaps = np.array([[0, 0], [1, 2], [-4, 0.5], [7, -3.4]])
        c = 1.6
        sphere, log_area = models.project(gaps, c)
        np.testing.assert_allclose(np.linalg.norm(sphere, axis=1), 1.0)
        np.testing.assert_allclose(models.unproject(sphere, c), gaps, atol=1e-12)
        eps = 1e-5
        steps = np.eye(2) * eps
        dx, dy = [(models.project(gaps + step, c)[0] - models.project(gaps - step, c)[0])
                  / (2 * eps) for step in steps]
        np.testing.assert_allclose(np.log(np.linalg.norm(np.cross(dx, dy), axis=1)),
                                   log_area, atol=1e-8)

    def test_return_variants_only_change_market_coordinates(self):
        as_array = self.parts['train'].to_numpy()
        raw, adjusted = [models.Transform.from_training(as_array, name)
                         for name in ('raw', 'vol_adjusted')]
        np.testing.assert_array_equal(raw.econ_scale, adjusted.econ_scale)
        self.assertEqual(raw.radius, adjusted.radius)
        np.testing.assert_array_equal(raw.apply(as_array).market, as_array[:, :models.MARKET_DIM])
        np.testing.assert_allclose(adjusted.apply(as_array).market.std(axis=0, ddof=1), 1.0)

    def test_kent_reduces_to_vmf_at_zero_shape(self):
        transform = models.Transform.from_training(self.parts['train'].to_numpy(), 'raw')
        sphere = transform.apply(self.parts['test'].to_numpy()).sphere[:50]
        frame = np.array([np.eye(3), np.eye(3)[:, [1, 0, 2]]])
        for kappa in (0.0, 2.0, 20.0, 1e4):
            z = kent.normalizer(kappa, np.zeros(2)).logz
            vmf = dict(spec=models.Spec('vmf', 2, False, 'diag', 1e-6),
                       kappa=kappa, logz=z, direction=frame[:, :, 0])
            kfit = dict(spec=models.Spec('kent', 2, False, 'diag', 1e-6),
                        kappa=kappa, logz=np.array([z, z]), frame=frame, **{'lambda': np.zeros((2, 2))})
            np.testing.assert_allclose(models.directional_logpdf(vmf, sphere),
                                       models.directional_logpdf(kfit, sphere), atol=1e-12)

    def test_nonzero_kent_normalizer_integrates_to_one(self):
        from scipy.special import i0e

        x, weights = np.polynomial.legendre.leggauss(160)
        for kappa, beta in ((5, 2), (70, 34), (500, 190)):
            w = beta * (1 - x ** 2)
            expected = np.log(2 * np.pi) + logsumexp(np.log(weights * i0e(w)) + w + kappa * x)
            actual = kent.normalizer(kappa, np.array([beta, -beta])).logz
            self.assertAlmostEqual(expected, actual, places=9)

    def test_mixture_scores_match_gaussian_conditionals(self):
        rng = np.random.default_rng(21)
        matrix = rng.normal(size=(2, 11, 11))
        covariances = np.array([a @ a.T + np.eye(11) for a in matrix])
        means = rng.normal(size=(2, 11))
        weights = np.array([0.35, 0.65])
        transform = models.Transform(np.arange(1.0, 10.0), np.array([0.6, 1.4]), 1.5)
        readings = transform.apply(rng.normal(size=(12, 11)))
        fit = dict(spec=models.Spec('gmm', 2, False, 'full', 1e-6),
                   weights=weights, coefficients=means[:, None, :], covariances=covariances)
        joint, conditional, posterior = models.score(fit, readings, transform)
        expected_joint, expected_econ, expected_given_econ = [], [], []
        for w, mean, cov in zip(weights, means, covariances):
            econ_block = cov[9:, 9:]
            modeled_econ = np.log(w) + multivariate_normal.logpdf(readings.gaps, mean[9:], econ_block)
            slope = np.linalg.solve(econ_block, cov[9:, :9]).T
            centered_return = readings.market - (mean[:9] + (readings.gaps - mean[9:]) @ slope.T)
            given_econ = cov[:9, :9] - slope @ cov[9:, :9]
            expected_given_econ.append(modeled_econ + multivariate_normal.logpdf(centered_return, cov=given_econ))
            expected_econ.append(modeled_econ)
            expected_joint.append(np.log(w) + multivariate_normal.logpdf(readings.flat, mean, cov))
        market_scale = np.log(transform.market_scale).sum()
        original_scale = market_scale + np.log(transform.econ_scale).sum()
        np.testing.assert_allclose(joint, logsumexp(expected_joint, axis=0) - original_scale)
        np.testing.assert_allclose(conditional, logsumexp(expected_given_econ, axis=0)
                                   - logsumexp(expected_econ, axis=0) - market_scale)
        np.testing.assert_allclose(posterior.sum(axis=1), 1.0)


if __name__ == '__main__':
    unittest.main()
