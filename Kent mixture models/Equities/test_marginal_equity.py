"""Synthetic verification of Euclidean marginal comparisons."""
from contextlib import redirect_stdout
from io import StringIO
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.stats import norm
from threadpoolctl import threadpool_limits

import marginal_equity_experiment as m

SETTINGS = m.ci.Settings("absolute", 1e-6, "kmeans++", 50, 6, 1e-10, "reject")


def synthetic(x):
    return m.b.MarketData("equities",
        pd.DataFrame(x, index=pd.bdate_range("2000-01-01", periods=len(x))), 82, 103)


class MarginalEquityTests(unittest.TestCase):
    def test_parameter_counts(self):
        K, d, p = 3, 50, 6
        gaussian = K*p + p*(p+1)//2
        directional = (K-1) + K*(d-1) + 1
        self.assertEqual(m.parameters("vMF unlinked", K, d, p), directional+gaussian)
        self.assertEqual(m.parameters("vMF linked", K, d, p), directional+gaussian+K*d*p)
        self.assertEqual(m.parameters("GMM diagonal", K, d, p), K-1+2*K*p)
        self.assertEqual(m.parameters("GMM full", K, d, p), K-1+K*(p+p*(p+1)//2))

    def test_linked_marginal_against_sphere_quadrature(self):
        z = np.array([[-.5], [.2], [.85]])
        integration = m.Integration(initial_draws=8192, maximum_draws=8192)
        fit = dict(weights=np.array([1.]), covariance=np.array([[.3]]), kappa=1.7,
                   mu=np.array([[1., 0., 0.]]), coef=np.array([[[.1], [.7], [0.], [0.]]]))
        record = dict(spec=dict(family="vMF linked"), fit=fit)
        actual = m.pooled(m.marginal_batches(record, z, integration.initial_draws, integration))
        denominator = 2*np.sinh(fit["kappa"])/fit["kappa"]
        expected = [np.log(quad(lambda t: np.exp(1.7*t)*norm.pdf(x, .1+.7*t, np.sqrt(.3)),
                                -1, 1)[0]/denominator) for x in z[:, 0]]
        np.testing.assert_allclose(actual, expected, atol=.012, rtol=0.)
        fit["coef"][:, 1:] = 0
        exact_linked = m.pooled(m.marginal_batches(record, z, 5, integration))
        record["spec"]["family"] = "vMF unlinked"
        exact_unlinked = m.pooled(m.marginal_batches(record, z, 10, integration))
        np.testing.assert_array_equal(exact_linked, exact_unlinked)
        np.testing.assert_allclose(exact_unlinked, norm.logpdf(z[:, 0], .1, np.sqrt(.3)))

    def test_validation_adapts_and_flags_unresolved_ranking(self):
        linked = dict(id="linked", family="vMF linked", K=1, parameters=8)
        unlinked = dict(id="unlinked", family="vMF unlinked", K=1, parameters=5)
        candidates = {
            "a": dict(spec=linked, fit=dict(coef=np.ones((1, 3, 1)))),
            "b": dict(spec=unlinked, fit={}),
        }
        def marginal(record, z, budget, integration):
            if record["spec"] == linked:
                return np.array([[.1], [-.1], [.1], [-.1]])
            return np.zeros((1, 1))
        with TemporaryDirectory() as folder, patch.object(m, "marginal_batches", side_effect=marginal):
            from pathlib import Path
            frozen = m.validation_selection(Path(folder), [linked, unlinked], candidates,
                                            np.zeros((1, 1)), m.Integration(initial_draws=4, maximum_draws=8))
        self.assertEqual([row["draws_per_batch"] for row in frozen["history"]], [4, 8])
        self.assertTrue(all(row["validation_integration_unresolved"] for row in frozen["selections"]))

    def test_both_paths_training_only_checkpoints_and_scores(self):
        rng = np.random.default_rng(82)
        x = rng.normal(0, .008, (124, 50))
        x[:, 0] += .003
        changed = x.copy()
        changed[103:] *= -1.3
        integration = m.Integration(initial_draws=64, maximum_draws=128)
        for kind, dimension, d, p in (("spherical", 2, 3, 50), ("pca", 2, 50, 2)):
            with self.subTest(kind=kind), TemporaryDirectory() as directory, redirect_stdout(StringIO()), (
                threadpool_limits(limits=1)
            ):
                prepared = m.preview(kind, synthetic(x))
                other = m.preview(kind, synthetic(changed))
                q, z = m.features(prepared, dimension, "train")
                q_other, z_other = m.features(other, dimension, "train")
                self.assertEqual(q.shape, (82, d))
                self.assertEqual(z.shape, (82, p))
                np.testing.assert_allclose(q, q_other)
                np.testing.assert_allclose(z, z_other)
                np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1.)
                folder = m.run(prepared, dimension, [1, 200], SETTINGS, integration=integration,
                               output_root=directory, repetitions=40)
                ledger = pd.read_csv(folder / "starts.csv")
                vmf = ledger[ledger.family.str.startswith("vMF")]
                self.assertEqual(set(vmf.family), {"vMF linked", "vMF unlinked"})
                self.assertEqual(vmf.partition_id.nunique(), 1)
                search = pd.read_csv(folder / "search.csv")
                self.assertTrue((search[search.K == 200].actual_starts == 0).all())
                frozen = json.loads((folder / "frozen_selection.json").read_text())
                self.assertTrue((folder / "projection.joblib").exists())
                self.assertIn("vMF linked", {row["family"] for row in frozen["selections"]})
                daily = pd.read_csv(folder / "daily_test_marginal.csv", index_col=0)
                scores = pd.read_csv(folder / "scores.csv")
                _, test = m.features(prepared, dimension, "test")
                for checkpoint in daily:
                    model = joblib.load(folder / "fits" / f"{checkpoint}.joblib")
                    budget = frozen["draws_per_batch"]
                    recomputed = m.pooled(m.marginal_batches(model, test, budget, integration))
                    np.testing.assert_allclose(daily[checkpoint], recomputed, atol=1e-10)
                    train = m.pooled(m.marginal_batches(model, z, budget, integration))
                    row = scores.set_index("checkpoint").loc[checkpoint]
                    self.assertAlmostEqual(row.marginal_plugin_aic, 2*row.parameters-2*sum(train))
                    self.assertAlmostEqual(row.marginal_plugin_bic, np.log(len(z))*row.parameters-2*sum(train))
                (folder / "completion.json").unlink()
                with patch.object(m, "_fit", side_effect=AssertionError("completed start was refitted")):
                    self.assertEqual(m.run(prepared, dimension, [1, 200], SETTINGS, integration=integration,
                                           output_root=directory, repetitions=40), folder)


if __name__ == "__main__":
    unittest.main()
