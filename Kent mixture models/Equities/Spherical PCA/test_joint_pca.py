"""Synthetic checks only; never fits the equity dataset."""
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import joblib
import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal
from threadpoolctl import threadpool_limits

import joint_pca_models as models
import joint_pca_experiment as experiment


class JointPcaTests(unittest.TestCase):
    def test_kent_normalizer_gate_at_low_dimensions(self):
        self.assertTrue(experiment.numerical_gate(3))
        self.assertTrue(experiment.numerical_gate(4))
        self.assertTrue(experiment.linear_pca.numerical_gate(3))
        self.assertTrue(experiment.linear_pca.numerical_gate(4))

    def test_multivariate_gaussian_logpdf_and_counts(self):
        rng = np.random.default_rng(3)
        q = rng.normal(size=(30, 3)); q /= np.linalg.norm(q, axis=1)[:, None]
        z = rng.normal(size=(30, 2))
        covariance = np.array([[1.2, .3], [.3, .8]])
        fit = dict(family="vMF unlinked", weights=np.array([1.]),
                   mu=np.array([[1., 0., 0.]]), kappa=0.,
                   coef=np.zeros((1, 4, 2)), covariance=covariance)
        actual = models.gaussian_terms(q, z, fit)[:, 0]
        expected = multivariate_normal(mean=np.zeros(2), cov=covariance).logpdf(z)
        np.testing.assert_allclose(actual, expected, atol=1e-12)
        self.assertEqual(models.parameter_count("vMF unlinked", 1, 3, 2), 8)
        self.assertEqual(models.parameter_count("vMF linked", 1, 3, 2), 14)
        self.assertEqual(models.parameter_count("Kent unlinked", 1, 3, 2), 10)
        self.assertEqual(models.parameter_count("Kent linked", 1, 3, 2), 16)

    def test_transforms_training_only_and_dimensions(self):
        rng = np.random.default_rng(4)
        x = rng.normal(scale=.01, size=(115, 50)); x[:, 0] += .008
        original = models.b.MarketData("synthetic", pd.DataFrame(x), 70, 92)
        altered = x.copy(); altered[70:] += .1
        other = models.b.MarketData("synthetic", pd.DataFrame(altered), 70, 92)
        _, _, spca_a, _, pca_a, _, _ = experiment.preview(original)
        _, _, spca_b, _, pca_b, _, _ = experiment.preview(other)
        np.testing.assert_allclose(spca_a.base_point_, spca_b.base_point_, atol=1e-12)
        np.testing.assert_allclose(spca_a.components_, spca_b.components_, atol=1e-12)
        np.testing.assert_allclose(pca_a.mean_, pca_b.mean_, atol=1e-12)
        np.testing.assert_allclose(pca_a.components_, pca_b.components_, atol=1e-12)
        sphere = experiment.spca._geomstats()[0](dim=49)
        data = experiment.features(original, sphere, spca_a, pca_a, 2, 3)
        self.assertEqual(data["q"].shape, (115, 3))
        self.assertEqual(data["z"].shape, (115, 3))
        np.testing.assert_allclose(np.linalg.norm(data["q"], axis=1), 1, atol=1e-12)
        with self.assertRaises(ValueError):
            experiment.validate_choices(49, 2, [1])

    def test_ordinary_and_proxy_runners_use_new_starts(self):
        rng = np.random.default_rng(24)
        x = rng.normal(0,.01,(105,50))
        x[:,0] += .01
        raw = models.b.MarketData("equities",pd.DataFrame(
            x,index=pd.bdate_range("2000-01-01",periods=len(x))),65,84)
        config = experiment.ci.Settings("absolute",1e-9,"kmeans++",50,3,0.,"reject")
        paths = ((experiment.linear_pca,3),(experiment.spca,2))
        for runner,k in paths:
            with self.subTest(runner=runner.__name__), TemporaryDirectory() as location, (
                redirect_stdout(StringIO())
            ), patch.object(runner,"ROOT",Path(location)), (
                patch.object(runner,"original_data",return_value=raw)
            ), patch.object(runner,"output_folder",return_value=Path(location)) as create:
                folder, reduced = runner.run(k,initialization_settings=config,components=[1])
                self.assertEqual(create.call_args.args[-2:],(config,(1,)))
                self.assertEqual(reduced.train.shape,(65,3))
                self.assertEqual(pd.read_csv(folder/"search.csv").k.unique().tolist(),[1])
                self.assertTrue((folder/"initialization_K001.json").exists())
                self.assertTrue((folder/"completion.json").exists())

    def test_em_ecm_monotonic_and_zero_anisotropy_nesting(self):
        rng = np.random.default_rng(8)
        n = 140
        labels = np.r_[np.zeros(n // 2, dtype=int), np.ones(n // 2, dtype=int)]
        q = rng.normal(scale=.4, size=(n, 3)); q[:, 0] += (labels * 2 - 1) * 1.2
        q /= np.linalg.norm(q, axis=1)[:, None]
        z = rng.normal(scale=.3, size=(n, 2)); z[:, 0] += .4 * labels
        responsibility = np.eye(2)[labels]
        vmf = models.fit_model(q, z, "vMF unlinked", responsibility=responsibility,
                               max_iter=12, tol=1e-5)
        nested = models.km.from_vmf(dict(vmf, family="Kent unlinked"))
        np.testing.assert_allclose(models.score_parts(q, z, vmf)[0],
                                   models.score_parts(q, z, nested)[0], atol=1e-9)
        kent = models.fit_model(q, z, "Kent unlinked", warm=vmf, max_iter=12, tol=1e-5)
        self.assertGreaterEqual(float(np.min(np.diff(vmf["history"]))), -1e-8)
        self.assertGreaterEqual(float(np.min(np.diff(kent["history"]))), -1e-8)
        self.assertGreaterEqual(kent["history"][-1], vmf["history"][-1] - 1e-8)
        np.testing.assert_allclose(models.posterior(q, z, kent).sum(axis=1), 1, atol=1e-12)

    def test_search_matches_partitions_and_resumes(self):
        rng = np.random.default_rng(123)
        q = rng.normal(0, .4, (111, 3))
        labels = np.arange(len(q)) % 2
        q[:, 0] += 1.4*(2*labels - 1)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        z = rng.normal(0, .3, (len(q), 2)) + labels[:, None]
        data = dict(q=q,z=z,a=75,b=93)
        specs = experiment.specifications(2,2,[2,100])
        config = experiment.ci.Settings("relative",1e-9,"kmeans++",50,1,0.,"reject")
        with TemporaryDirectory() as location, threadpool_limits(limits=1):
            folder = Path(location)
            trials = experiment.search(folder,data,specs,1e-8,config)
            self.assertTrue((trials[trials.K == 2].actual_starts == 1).all())
            self.assertTrue((trials[trials.K == 100].actual_starts == 0).all())
            checkpoints = [joblib.load(path) for path in sorted((folder/"fits").glob("*.joblib"))]
            self.assertEqual({c["family"] for c in checkpoints},set(experiment.FAMILIES))
            self.assertEqual(len({c["partition_id"] for c in checkpoints}),1)
            self.assertTrue(any(c["fit"] is not None and c["fit"]["inner"]
                                for c in checkpoints if c["family"].startswith("Kent")))
            with patch.object(models,"fit_model",side_effect=AssertionError("unexpected fit on resume")):
                pd.testing.assert_frame_equal(trials,experiment.search(folder,data,specs,1e-8,config))
            raw = models.b.MarketData("synthetic",pd.DataFrame(
                z,index=pd.bdate_range("2000-01-01",periods=len(z))),75,93)
            experiment.evaluate(folder,raw,data,trials,specs)
            self.assertTrue((folder/"frozen_selection.json").exists())
            daily = pd.read_csv(folder/"daily_joint_scores.csv",index_col=0)
            for ident in daily.columns:
                fit = joblib.load(folder/f"{ident}.joblib")["fit"]
                np.testing.assert_allclose(daily[ident],models.score_parts(q[93:],z[93:],fit)[0],atol=1e-10)


if __name__ == "__main__":
    unittest.main()
