"""Freeze validation choices and report original-unit joint scores."""
import json

import joblib
import numpy as np
import pandas as pd

import dataset
import models


def rank(row):
    return (-row['validation_joint'], row['parameters'], row['variant'], row['spec'], row['start'])


def best_by(rows, fields):
    results = {}
    for row in sorted(rows, key=rank):
        results.setdefault(tuple(row[field] for field in fields), row)
    return results


def write_artifacts(output, config, parts, retained, starts, configurations):
    report = output / 'report'
    dataset.write_csv(report / 'start_diagnostics.csv', pd.DataFrame(starts))
    dataset.write_csv(report / 'search_grid.csv', pd.DataFrame(configurations))
    winners = best_by(retained, ('family',))
    missing = sorted(set(models.STARTS) - {family for (family,) in winners})
    if missing:
        raise ValueError(f'No validation winner for {missing}. See start_diagnostics.csv.')
    freeze = dict(fingerprint=config['fingerprint'], dataset_manifest_sha256=config['dataset'],
                  candidates=retained, family_winners=list(winners.values()))
    freeze_path = report / 'frozen_selection.json'
    if freeze_path.exists() and json.loads(freeze_path.read_text()) != freeze:
        raise ValueError('Saved validation selection differs from current selection')
    dataset.write_json(freeze_path, freeze)

    scores = {split: {} for split in ('validation', 'test')}
    transforms, rows = {}, []
    n_train = len(parts['train'])
    for row in retained:
        path = output / row['checkpoint']
        if dataset.sha256(path) != row['checkpoint_sha256']:
            raise ValueError(f'Frozen checkpoint changed: {path}')
        record = joblib.load(path)
        variant, spec = row['variant'], record['spec']
        fit_id = f'{variant}:{spec.label}:start-{row["start"]:02d}'
        scale = record['scale']
        if variant not in transforms:
            transforms[variant] = scale.tolist()
        np.testing.assert_array_equal(scale, transforms[variant])
        for split in scores:
            values = models.scale_rows(parts[split].to_numpy(), scale)
            score = models.score(spec, record['fit'], values, scale)
            if not np.isfinite(score).all():
                raise ValueError(f'Nonfinite score for {fit_id} on {split}')
            scores[split][fit_id] = score
        np.testing.assert_allclose(scores['validation'][fit_id].mean(), row['validation_joint'], atol=1e-10)
        deviance = -2 * n_train * row['training_joint']
        rows.append(dict(
            row, fit_id=fit_id, test_joint=float(scores['test'][fit_id].mean()),
            train_aic=deviance + 2 * row['parameters'],
            train_bic=deviance + np.log(n_train) * row['parameters'],
            winner_by_family=row is winners[(row['family'],)]))
    for split, values in scores.items():
        table = pd.DataFrame(values, index=parts[split].index)
        dataset.write_csv(report / f'daily_{split}_joint.csv', table, index=True)
    summary = pd.DataFrame(rows)
    dataset.write_csv(report / 'performance.csv', summary)
    dataset.write_csv(report / 'family_winners.csv', summary[summary['winner_by_family']])
    dataset.write_json(report / 'scales.json', transforms)
    print(f'Scored {len(summary)} fits on {len(parts["test"])} common test dates.')


evaluate = write_artifacts
