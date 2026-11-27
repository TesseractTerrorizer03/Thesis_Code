"""Training-only Geomstats tangent PCA for equity directions; fitting is explicit."""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import sys

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT.parent / "PCA"))
import equity_experiment as equity
import pca_experiment as linear_pca

b, fx = equity.b, equity.fx


def _geomstats():
    try:
        from geomstats.geometry.hypersphere import Hypersphere
        from geomstats.learning.pca import TangentPCA
    except ImportError as exc:
        raise ImportError(
            "Geomstats is needed for spherical PCA. In the notebook kernel run "
            "`%pip install geomstats`, restart the kernel, then rerun the preview."
        ) from exc
    return Hypersphere, TangentPCA


def original_data():
    return b.load_data()["equities"]


def _validate_components(k, ambient):
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 2 <= k <= ambient - 1:
        raise ValueError(f"Choose an integer TANGENT_COMPONENTS from 2 through {ambient - 1}.")
    return int(k)


def training_spca(data=None):
    """Fit the reference direction and full tangent basis on training dates only."""
    data = original_data() if data is None else data
    _, train_u = b.polar(data.train)
    d = train_u.shape[1]
    Hypersphere, TangentPCA = _geomstats()
    sphere = Hypersphere(dim=d - 1)
    model = TangentPCA(sphere, n_components=d - 1, whiten=False)
    with threadpool_limits(limits=1):
        model.fit(train_u)
    base = np.asarray(model.base_point_, dtype=float).reshape(d)
    basis = np.asarray(model.components_, dtype=float)
    if basis.shape != (d - 1, d):
        raise ValueError(f"Unexpected Geomstats tangent basis shape: {basis.shape}.")
    np.testing.assert_allclose(np.linalg.norm(base), 1, atol=1e-6)
    np.testing.assert_allclose(basis @ basis.T, np.eye(d - 1), atol=1e-6)
    np.testing.assert_allclose(basis @ base, 0, atol=1e-6)
    explained = np.asarray(model.explained_variance_ratio_, dtype=float)
    if not np.isfinite(explained).all() or (explained < -1e-10).any():
        raise ValueError("Geomstats produced invalid training angular eigenvalues.")
    variance = pd.DataFrame({
        "tangent_components": np.arange(1, d),
        "eigenvalue": np.asarray(model.explained_variance_, dtype=float),
        "explained_angular_variance": explained,
        "cumulative_angular_variance": np.cumsum(explained),
    })
    return sphere, model, variance


def tangent_coordinates(x, sphere, model):
    """Return uncentered log-map coordinates; PCA's internal centering is not used as a new pole."""
    magnitude, direction = b.polar(x)
    base = np.asarray(model.base_point_, dtype=float)
    tangent = np.asarray(sphere.metric.log(direction, base_point=base), dtype=float)
    basis = np.asarray(model.components_, dtype=float)
    coordinates = tangent @ basis.T
    angles = np.linalg.norm(tangent, axis=1)
    if not np.isfinite(coordinates).all() or not np.isfinite(angles).all():
        raise ValueError("Spherical log map produced nonfinite coordinates.")
    if np.max(angles) > np.pi - 1e-5:
        raise ValueError("A return direction is too close to the tangent PCA antipode.")
    # All tangent axes must reconstruct an orthogonal coordinate view of u.
    reconstructed = compressed_sphere(coordinates, coordinates.shape[1])
    direct = np.column_stack((direction @ base, direction @ basis.T))
    np.testing.assert_allclose(reconstructed, direct, atol=2e-6, rtol=0)
    return magnitude, coordinates, angles


def compressed_sphere(coordinates, k):
    """Exponential map at the north pole of S^k, retaining tangent radius and sign."""
    k = _validate_components(k, coordinates.shape[1] + 1)
    a = np.asarray(coordinates[:, :k], dtype=float)
    radius = np.linalg.norm(a, axis=1)
    q = np.column_stack((np.cos(radius), np.sinc(radius / np.pi)[:, None] * a))
    np.testing.assert_allclose(np.linalg.norm(q, axis=1), 1, atol=2e-12)
    return q


def angular_reconstruction(coordinates, original_angles):
    """Exact geodesic error of each tangent truncation, without repeated exp maps."""
    projection_norm = np.sqrt(np.cumsum(np.asarray(coordinates) ** 2, axis=1))
    original_angles = np.asarray(original_angles, dtype=float)[:, None]
    ratio = np.divide(projection_norm, original_angles,
                      out=np.zeros_like(projection_norm), where=original_angles > 1e-14)
    cosine = (np.cos(original_angles) * np.cos(projection_norm)
              + np.sin(original_angles) * np.sin(projection_norm) * ratio)
    return np.arccos(np.clip(cosine, -1, 1))


def preview_diagnostics(data, sphere, model, variance):
    """Training and validation only; test is held back until after fitting."""
    train_r = np.linalg.norm(data.train, axis=1)
    magnitude_cutoff = np.quantile(train_r, .95)
    market_cutoff = np.quantile(data.train.mean(axis=1), .05)
    rows = []
    for split in ("train", "validation"):
        x = getattr(data, split)
        _, coordinates, angles = tangent_coordinates(x, sphere, model)
        errors = angular_reconstruction(coordinates, angles)
        high_magnitude = np.linalg.norm(x, axis=1) >= magnitude_cutoff
        down_market = x.mean(axis=1) <= market_cutoff
        for k in range(2, x.shape[1]):
            e = errors[:, k - 1]
            rows.append({
                "split": split, "tangent_components": k,
                "median_angle_degrees": float(np.degrees(np.median(e))),
                "p90_angle_degrees": float(np.degrees(np.quantile(e, .9))),
                "high_magnitude_p90_degrees": float(np.degrees(np.quantile(e[high_magnitude], .9))) if high_magnitude.any() else np.nan,
                "down_market_p90_degrees": float(np.degrees(np.quantile(e[down_market], .9))) if down_market.any() else np.nan,
                "high_magnitude_dates": int(high_magnitude.sum()),
                "down_market_dates": int(down_market.sum()),
                "max_log_map_angle_degrees": float(np.degrees(angles.max())),
            })
    result = pd.DataFrame(rows).merge(variance, on="tangent_components", how="left")
    return result


def transformed_data(original, sphere, model, k):
    """Proxy vector has polar pair (compressed direction, ORIGINAL log norm)."""
    d = original.frame.shape[1]
    k = _validate_components(k, d)
    original_x = original.frame.to_numpy()
    magnitude, coordinates, _ = tangent_coordinates(original_x, sphere, model)
    q = compressed_sphere(coordinates, k)
    proxy = np.exp(magnitude[:, None]) * q
    recovered_m, recovered_q = b.polar(proxy)
    np.testing.assert_allclose(recovered_m, magnitude, atol=2e-14)
    np.testing.assert_allclose(recovered_q, q, atol=2e-14)
    columns = ["SPCA pole"] + [f"SPCA tangent {j}" for j in range(1, k + 1)]
    frame = pd.DataFrame(proxy, index=original.frame.index, columns=columns)
    return b.MarketData("equities", frame, original.a, original.b)


def output_folder(original, transformed, model, k, config, components):
    sources = [Path(__file__), ROOT.parent / "equity_experiment.py",
               ROOT.parent / "PCA" / "pca_experiment.py",
               ROOT.parent.parent / "kent_models.py",
               ROOT.parent.parent / "kent_numerics.py",
               ROOT.parent.parent / "kent_experiment.py", Path(b.__file__)]
    engine = hashlib.sha256(b"".join(path.read_bytes() for path in sources)).hexdigest()
    protocol = dict(
        engine=engine, geomstats=importlib.metadata.version("geomstats"),
        tangent_components=k, proxy_dimension=k + 1,
        original_hash=b.array_digest(original.frame.to_numpy()),
        proxy_hash=b.array_digest(transformed.frame.to_numpy()),
        base_point_hash=b.array_digest(np.asarray(model.base_point_)),
        tangent_basis_hash=b.array_digest(np.asarray(model.components_)),
        method="Geomstats TangentPCA on training unit directions; full tangent SVD; no whitening; exponential map to S^k; original log norm",
        splits=b.split_table({"equities": transformed}).to_dict("records"),
        starts=equity.STARTS, grid=list(components), specs=equity.specs(k + 1, components),
        initialization=equity.ci.protocol(config,components),training_hash=b.array_digest(transformed.train),
        fitting="training only; validation selects; no development refit",
        score="proxy-vector Cartesian density in R^(k+1), not original 50D return density",
        bootstrap_blocks=[5, 20, 60], bootstrap_repetitions=1500,
    )
    token = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()[:16]
    folder = ROOT / "results" / token
    folder.mkdir(parents=True, exist_ok=True)
    saved = folder / "protocol.json"
    if saved.exists():
        assert json.loads(saved.read_text()) == protocol
    else:
        fx.save_json(saved, protocol)
    model_path = folder / "training_tangent_pca.joblib"
    geometry = dict(base_point=np.asarray(model.base_point_),
                    components=np.asarray(model.components_),
                    tangent_mean=np.asarray(model.mean_),
                    explained_variance=np.asarray(model.explained_variance_),
                    explained_variance_ratio=np.asarray(model.explained_variance_ratio_))
    if model_path.exists():
        old = joblib.load(model_path)
        for key, value in geometry.items():
            np.testing.assert_allclose(old[key], value, atol=0, rtol=0)
    else:
        joblib.dump(geometry, model_path)
    fx.save_json(ROOT / "results" / "latest.json", dict(run=token, tangent_components=k))
    return folder


def run(k, prepared=None, *, initialization_settings=None, components=equity.BASE):
    """Only notebook's explicit final cell invokes fitting and test evaluation."""
    import fcntl
    config = equity.ci.settings(initialization_settings)
    components = equity.ci.component_grid(components)
    if prepared is None:
        raw = original_data()
        sphere, model, variance = training_spca(raw)
    else:
        raw, sphere, model, variance = prepared
    k = _validate_components(k, raw.frame.shape[1])
    proxy = transformed_data(raw, sphere, model, k)
    folder = output_folder(raw, proxy, model, k, config, components)
    variance.to_csv(folder / "training_angular_variance.csv", index=False)
    if (folder / "completion.json").exists():
        return folder, proxy
    with (ROOT / "run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        linear_pca.numerical_gate(k + 1)
        fx.save_json(folder / "numerical_gate.json", dict(passed=True, ambient_dimension=k + 1))
        with threadpool_limits(limits=1):
            trials, records = equity.search(folder, proxy, config, components)
            equity.evaluate(folder, proxy, trials, records)
    return folder, proxy


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run the selected spherical-PCA equity mixture grid.")
    parser.add_argument("--tangent-components", type=int, required=True,
                        help="Number of retained tangent eigenvalues, from 2 to 49.")
    equity.ci.cli_options(parser)
    args = parser.parse_args()
    result_folder, _ = run(args.tangent_components, initialization_settings=equity.ci.cli_settings(args,parser),
                           components=args.mixture_components)
    print(f"Completed spherical PCA grid: {result_folder}", flush=True)
