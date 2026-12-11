"""Train one Bloomberg search shard or evaluate completed shards."""
import argparse
from contextlib import contextmanager
from dataclasses import asdict
import fcntl
from hashlib import sha256
from importlib.metadata import version
from itertools import product
import json
from pathlib import Path
import platform
import warnings

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

import dataset
import models
import kent


VARIANTS = ('raw', 'vol_adjusted')
COVARIANCES = ('full', 'diag')
FLOORS = (1e-6, 1e-4)


def specs_for(k, smoke):
    covariances = ('full',) if smoke else COVARIANCES
    floors = (1e-6,) if smoke else FLOORS
    for covariance, floor in product(covariances, floors):
        yield models.Spec('gmm', k, False, covariance, floor)
    for family, linked in product(('vmf', 'kent'), (False, True)):
        yield models.Spec(family, k, linked, 'scalar', 1e-6)


def fingerprint(data_dir, smoke):
    inputs = ('dataset.py', 'models.py', 'kent.py', 'legacy_math.py', 'legacy_vmf.py', 'run.py', 'report.py', 'requirements.txt')
    metadata = dict(
        dataset=dataset.sha256(data_dir / 'manifest.json'),
        code={name: dataset.sha256(dataset.ROOT / name) for name in inputs},
        python=platform.python_version(), platform=platform.system(), machine=platform.machine(),
        packages={name: version(name) for name in
                  ('numpy', 'scipy', 'pandas', 'scikit-learn', 'joblib', 'threadpoolctl')},
        smoke=smoke, starts={name: 2 for name in models.STARTS} if smoke else models.STARTS,
        variants=list(VARIANTS), k_values=list(range(1, 3 if smoke else 11)),
        max_iter=500, seed=models.SEED, tolerance=models.TOL,
        min_effective=models.MIN_EFFECTIVE, kappa_cap=kent.KAPPA_MAX,
        kent_margin=kent.MARGIN, covariances=['full'] if smoke else list(COVARIANCES),
        gmm_regularization=[1e-6] if smoke else list(FLOORS))
    metadata['fingerprint'] = sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    return metadata


@contextmanager
def exclusive(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'Another process owns {path}') from exc
        yield


@contextmanager
def numerical_threads(*, capture_warnings=False):
    with threadpool_limits(limits=1), warnings.catch_warnings(record=capture_warnings) as captured:
        if capture_warnings:
            warnings.simplefilter('always')
        # Apple Accelerate can leave spurious floating flags on finite matmul results.
        if platform.system() == 'Darwin' and 'accelerate' in str(np.__config__.CONFIG).lower():
            warnings.filterwarnings('ignore', category=RuntimeWarning,
                                    message=r'(divide by zero|overflow|invalid value) encountered in matmul')
        yield captured


def validate_metadata(path, expected, *, create):
    if path.exists():
        if json.loads(path.read_text()) != expected:
            raise ValueError(f'Mismatched run configuration in {path}. Choose a fresh output directory.')
    elif create:
        dataset.write_json(path, expected)
    else:
        raise FileNotFoundError(f'Missing run configuration {path}')


def start_path(shard, spec, index):
    return shard / spec.label / f'start-{index:02d}.joblib'


def read_start(path, config, spec, index):
    record = joblib.load(path)
    if (record['fingerprint'] != config['fingerprint'] or record['spec'] != spec
            or record['start'] != index):
        raise ValueError(f'Checkpoint identity mismatch: {path}')
    return record


def fit_start(fingerprint_value, spec, index, train, validation, scale, initial, max_iter):
    with numerical_threads(capture_warnings=True) as captured:
        record = dict(fingerprint=fingerprint_value, spec=spec, start=index, fit=None,
                      training=None, validation=None, scale=scale)
        try:
            fit, diagnostics = models.fit_model(spec, train, initial, index, max_iter)
            if diagnostics['min_effective'] < models.MIN_EFFECTIVE:
                diagnostics.update(status='posterior_component_collapse', accepted=False)
            if diagnostics['accepted']:
                tr = models.score(spec, fit, train, scale)
                va = models.score(spec, fit, validation, scale)
                if not (np.isfinite(tr).all() and np.isfinite(va).all()):
                    raise FloatingPointError('Nonfinite training or validation score')
                objective = float(fit.score(train)) if spec.family == 'gmm' else float(tr.mean())
                if spec.family != 'gmm':
                    for field in ('elapsed_seconds', 'stage_times', 'times'):
                        fit.pop(field, None)
                record.update(fit=fit, training=float(tr.mean()), validation=float(va.mean()),
                              selection_objective=float(va.mean()) if spec.family == 'kent' else objective)
        except (FloatingPointError, ValueError, np.linalg.LinAlgError, AssertionError) as exc:
            diagnostics = dict(status='failed', accepted=False, error=f'{type(exc).__name__}: {exc}')
        record['diagnostics'] = diagnostics
        record['warnings'] = sorted({f'{w.category.__name__}: {w.message}' for w in captured})
    return record


def train_shard(parts, output, config, variant, k, workers, limit):
    shard = output / 'shards' / variant / f'k{k:02d}'
    values = parts['train'].to_numpy()
    scale = models.variant_scale(values, variant)
    with numerical_threads():
        train, validation = (models.scale_rows(parts[name].to_numpy(), scale) for name in ('train', 'validation'))
    with exclusive(shard / '.lock'):
        validate_metadata(shard / 'configuration.json', config, create=True)
        tasks = []
        for spec in specs_for(k, config['smoke']):
            for index in range(config['starts'][spec.family]):
                path = start_path(shard, spec, index)
                if path.exists():
                    read_start(path, config, spec, index)
                else:
                    tasks.append((spec, index, path))
        pending = len(tasks)
        if limit is not None:
            tasks = tasks[:limit]
        if tasks:
            with numerical_threads():
                initial = models.initializations(train, k, config['starts']['gmm'], config['starts']['vmf'])
            pool = joblib.Parallel(n_jobs=workers, backend='loky', return_as='generator_unordered')
            for record in pool(joblib.delayed(fit_start)(
                    config['fingerprint'], spec, index, train, validation, scale,
                    initial[spec.family][index], config['max_iter']) for spec, index, _ in tasks):
                spec, index = record['spec'], record['start']
                path = start_path(shard, spec, index)
                dataset.atomic_write(path, lambda temp: joblib.dump(record, temp, compress=3))
                print(f'{variant} {spec.label} start={index} {record["diagnostics"]["status"]}', flush=True)
        complete = pending == len(tasks)
        if complete:
            dataset.write_json(shard / 'complete.json', dict(fingerprint=config['fingerprint']))
        print(f'{variant} K={k}: {"complete" if complete else "checkpointed, work remains"}', flush=True)


def select(output, config):
    """Select only from saved train and validation scores."""
    retained, starts, configurations = [], [], []
    for variant, k in product(config['variants'], config['k_values']):
        shard = output / 'shards' / variant / f'k{k:02d}'
        validate_metadata(shard / 'configuration.json', config, create=False)
        if not (shard / 'complete.json').exists():
            raise ValueError(f'Shard has not completed: {shard}')
        validate_metadata(shard / 'complete.json', dict(fingerprint=config['fingerprint']), create=False)
        for spec in specs_for(k, config['smoke']):
            records = []
            for index in range(config['starts'][spec.family]):
                path = start_path(shard, spec, index)
                rec = read_start(path, config, spec, index)
                records.append((rec, path.relative_to(output).as_posix()))
                diagnostics = {name: value for name, value in rec['diagnostics'].items() if name != 'history'}
                for name in ('optimizer', 'boundary'):
                    diagnostics[name] = json.dumps(diagnostics.get(name), sort_keys=True)
                starts.append(dict(variant=variant, spec=spec.label, **asdict(spec),
                                   start=index, training_joint=rec['training'],
                                   validation_joint=rec['validation'], warnings=json.dumps(rec['warnings']),
                                   **diagnostics))
            eligible = [(r, p) for r, p in records if r['fit'] is not None]
            base = dict(variant=variant, spec=spec.label, **asdict(spec), model=spec.model,
                        parameters=spec.parameters, attempted=len(records), eligible=len(eligible))
            configurations.append(base)
            if eligible:
                winner, path = max(eligible, key=lambda entry: (entry[0]['selection_objective'],
                                                                  -entry[0]['start']))
                retained.append(dict(base, start=winner['start'], checkpoint=path,
                                     checkpoint_sha256=dataset.sha256(output / path),
                                     training_joint=winner['training'], validation_joint=winner['validation'],
                                     boundary=winner['diagnostics']['boundary']))

    return retained, starts, configurations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('train', 'evaluate'))
    parser.add_argument('--data', type=Path, default=dataset.DATA_DIR)
    parser.add_argument('--output', type=Path, default=dataset.ROOT / 'results')
    parser.add_argument('--variant', choices=VARIANTS)
    parser.add_argument('--k', type=int)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=1)
    parser.add_argument('--smoke', action='store_true', help='Fit K=1 and K=2 with two starts and one covariance setting')
    parser.add_argument('--limit-new-starts', type=int, help='Checkpoint after this many new starts for resume testing')
    args = parser.parse_args()
    if args.command == 'train' and (not args.variant or args.k is None):
        parser.error('train requires --variant and --k')
    if args.limit_new_starts is not None and (args.command != 'train' or args.limit_new_starts < 1):
        parser.error('--limit-new-starts must be positive and used with train')
    parts = dataset.split_panel(dataset.load(args.data))
    config = fingerprint(args.data, args.smoke)
    if args.command == 'train':
        if args.k not in config['k_values']:
            parser.error(f'--k must be in {config["k_values"]}')
        train_shard(parts, args.output, config, args.variant, args.k, args.workers, args.limit_new_starts)
        return

    from report import evaluate
    with exclusive(args.output / '.evaluate.lock'), numerical_threads():
        retained, starts, configurations = select(args.output, config)
        evaluate(args.output, config, parts, retained, starts, configurations)


if __name__ == '__main__':
    main()
