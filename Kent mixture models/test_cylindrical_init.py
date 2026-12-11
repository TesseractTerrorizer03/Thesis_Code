"""Synthetic checks for cylindrical starts and the saved-training FX workflow."""
from contextlib import redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

import cylindrical_init as ci
import kent_experiment as fx
import kent_report

CONFIG = ci.Settings("absolute", 1e-9, "kmeans++", 50, 6, 0., "reject")


def observations():
    rng = np.random.default_rng(30)
    group = np.repeat((-1, 1), 32)
    q = rng.normal(0, .08, (len(group), 3))
    q[:, 0] += group
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    z = rng.normal(0, .08, (len(group), 2))
    z[:, 0] += group
    return q, z


class CylindricalInitializationTests(unittest.TestCase):
    def test_distances_centers_and_duplicates(self):
        q, z = observations()
        geometry = ci.TrainingGeometry(q, z, CONFIG)
        observed = ci.distances(q[:3], geometry.z[:3], q[-2:], geometry.z[-2:],
                                geometry.angular_scale)
        covariance = np.cov(z, rowvar=False, bias=True)
        delta = z[:3, None] - z[None, -2:]
        expected = np.einsum("ijp,pq,ijq->ij", delta, np.linalg.inv(covariance), delta)/4
        expected += (1-q[:3] @ q[-2:].T)/(1-np.linalg.norm(q.mean(0))**2)
        np.testing.assert_allclose(observed, expected, atol=1e-12)
        labels, mu, a, history = geometry._fit([0, len(q)-1])
        self.assertEqual(history["status"], "converged")
        for j in (0, 1):
            resultant = q[labels == j].sum(0)
            np.testing.assert_allclose(mu[j], resultant/np.linalg.norm(resultant), atol=1e-12)
            np.testing.assert_allclose(a[j], geometry.z[labels == j].mean(0), atol=1e-12)
        first = geometry.pool(2, 4, 42)
        repeat = geometry.pool(2, 4, 42)
        self.assertEqual(first["attempts"], repeat["attempts"])
        self.assertEqual(first["status"], "start_shortfall")
        self.assertEqual(first["actual"], 1)
        self.assertEqual(first["attempts"][-1]["rejection_reason"], "duplicate_partition")
        self.assertEqual(geometry.pool(1, 10, 42)["actual"], 1)
        self.assertEqual(geometry.pool(100, 4, 42)["status"], "insufficient_training_support")

    def test_repairs_and_screening(self):
        q, z = observations()
        q[1], z[1] = q[0], z[0]
        geometry = ci.TrainingGeometry(q, z, CONFIG)
        _, _, _, info = geometry._fit([0, 1])
        self.assertEqual(info["repairs"][0]["reason"], "empty")
        _, _, _, again = geometry._fit([0, 1])
        self.assertEqual(info["repairs"], again["repairs"])
        cancelled = ci.TrainingGeometry(np.vstack((q, -q)), np.tile(z, (2, 1)), CONFIG)
        self.assertEqual(cancelled.pool(1, 4, 42)["attempts"][0]["rejection_reason"],
                         "directional_cancellation")
        q[:, 2] = 0
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        rank = ci.TrainingGeometry(q, z, CONFIG).pool(1, 4, 42)
        self.assertEqual(rank["attempts"][0]["rejection_reason"], "rank_deficient_linked_design")

    def test_iteration_limit_and_covariance_floors(self):
        q, z = observations()
        strict = ci.TrainingGeometry(q, z, replace(CONFIG, max_iterations=1))
        screen = ci.TrainingGeometry(q, z, replace(CONFIG, max_iterations=1, iteration_limit="screen"))
        self.assertEqual(strict.pool(2, 4, 42)["actual"], 0)
        screened = screen.pool(2, 4, 42)
        self.assertGreater(screened["actual"], 0)
        self.assertTrue(all(attempt["status"] == "max_iterations" for attempt in screened["attempts"]))
        absolute = ci.TrainingGeometry(q, np.ones(len(q)), CONFIG)
        self.assertEqual(absolute.diagnostics["covariance_floor_hits"], 1)
        self.assertRaises(ValueError, ci.TrainingGeometry, q, np.ones(len(q)),
                          replace(CONFIG, covariance_floor="relative"))
        self.assertNotEqual(ci.protocol(CONFIG, [1]), ci.protocol(replace(CONFIG, max_attempts=7), [1]))

    def test_regression_svd_weights_rows(self):
        x = np.column_stack((np.ones(8), np.ones(8), np.arange(8)))
        weights = np.linspace(.1, .9, len(x))
        root = np.sqrt(weights)
        z = np.cos(np.arange(24)).reshape(8, 3)
        for y in (z, z[:, 0]):
            actual, method = fx.b.weighted_regression(x, y, weights, return_method=True)
            expected = np.linalg.lstsq(x*root[:, None],
                y*(root if y.ndim == 1 else root[:, None]), rcond=None)[0]
            self.assertEqual(method, "svd")
            np.testing.assert_allclose(actual, expected, atol=1e-12)

    def test_fx_scores_frozen_training_fits_and_resumes(self):
        rng = np.random.default_rng(11)
        x = rng.normal(.002, .01, (95, 9))
        raw = fx.b.MarketData("fx", pd.DataFrame(x, index=pd.bdate_range("2000-01-01", periods=len(x))),
                              57, 76)
        def gate(folder):
            fx.save_json(folder/"numerical_gate.json", {"passed": True})
            return True
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()), (
            patch.object(fx, "ROOT", Path(directory))
        ), patch.object(fx, "fingerprint", return_value="synthetic"), (
            patch.object(fx.b, "load_data", return_value={"fx": raw})
        ), patch.object(fx, "run_gate", side_effect=gate):
            folder = fx.run("search", initialization_settings=CONFIG, components=[1, 99])
            snapshot = (folder/"frozen_selection.json").read_bytes()
            with patch.object(fx, "fit_baseline", side_effect=AssertionError("unexpected refit")), (
                patch.object(fx.km, "candidate", side_effect=AssertionError("unexpected Kent refit"))
            ):
                self.assertEqual(fx.run(initialization_settings=CONFIG, components=[1, 99]), folder)
            self.assertEqual((folder/"frozen_selection.json").read_bytes(), snapshot)
            self.assertFalse((folder/"refit").exists())
            partition_ids = set()
            for family in fx.FAMILIES[1:]:
                fit_id = family.lower().replace(" ", "_") + "_k01"
                record = joblib.load(folder/"search"/f"{fit_id}.joblib")
                partition_ids.add(record["diagnostics"][0]["partition_id"])
                self.assertEqual(record["input_hash"], fx.b.array_digest(raw.train))
            self.assertEqual(len(partition_ids), 1)
            report = kent_report.load(folder)
            self.assertEqual(report["fitting_sample"], "training")
            self.assertGreater(kent_report.verify(report, raw)["verified_models"], 0)
            self.assertEqual(json.loads((folder/"initialization_K099.json").read_text())["actual"], 0)
            trials = report["search"]
            self.assertTrue((trials[(trials.k == 1) & trials.family.eq("GMM")].actual_starts == 10).all())
            self.assertNotEqual(fx.run_directory(raw, replace(CONFIG, max_attempts=7), (1, 99)), folder)


if __name__ == "__main__":
    unittest.main()
