"""Compare downloaded Eleven_Features and Eco-vMF reports on common test dates."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import dataset


def pick(rows, keys):
    order = ['validation_joint', 'parameters', 'variant', 'spec', 'start']
    return rows.sort_values(order, ascending=[False, True, True, True, True]).drop_duplicates(keys)


def read_scores(report, test_dates):
    daily = pd.read_csv(report / 'daily_test_joint.csv', index_col='date', parse_dates=True)
    if not daily.index.equals(test_dates):
        raise ValueError(f'Test dates differ from the frozen common panel: {report}')
    if not daily.columns.is_unique:
        raise ValueError(f'Duplicate score IDs: {report}')
    return daily


def compare(run_root, eco_root, output):
    local_manifest = dataset.DATA_DIR / 'manifest.json'
    eco_data = eco_root / 'data'
    eco_manifest = eco_data / 'manifest.json'
    left, right = (json.loads(path.read_text()) for path in (local_manifest, eco_manifest))
    if left['features'] != right['features'] or left['artifacts']['panel.csv'] != right['artifacts']['panel.csv']:
        raise ValueError('Eco-vMF and Eleven_Features must use identical features and the same frozen panel')
    if left['splits'] != right['splits']:
        raise ValueError('Eco-vMF and Eleven_Features use different date splits')
    pd.testing.assert_frame_equal(dataset.load(), dataset.load(eco_data))
    test_dates = dataset.split_panel(dataset.load())['test'].index
    legacy_report = run_root / 'report'
    eco_report = eco_root / 'results/full/report'
    freeze = json.loads((legacy_report / 'frozen_selection.json').read_text())
    if freeze['dataset_manifest_sha256'] != dataset.sha256(local_manifest):
        raise ValueError('Downloaded Eleven_Features run used a different panel manifest')

    legacy = pd.read_csv(legacy_report / 'performance.csv')
    eco = pd.read_csv(eco_report / 'performance.csv').query("budget == 'prior'")
    if legacy.empty or eco.empty:
        raise ValueError('Both reports must contain retained historical-budget fits')
    legacy_daily, eco_daily = (read_scores(report, test_dates) for report in (legacy_report, eco_report))
    for fits, daily in ((legacy, legacy_daily), (eco, eco_daily)):
        np.testing.assert_allclose(daily[fits['fit_id']].mean().to_numpy(), fits['test_joint'], atol=1e-10)

    comparisons = []
    for kind, keys in [('family_winner', ['family']), ('same_k_and_variant', ['family', 'k', 'variant'])]:
        matched = pick(legacy, keys).merge(pick(eco, keys), on=keys, suffixes=('_legacy', '_eco'))
        if kind == 'family_winner' and set(matched['family']) != {'gmm', 'vmf', 'kent'}:
            raise ValueError('Expected one winner from both experiments for each model family')
        for row in matched.to_dict('records'):
            comparisons.append((kind, row['family'], row.get('k_legacy', row.get('k')),
                                row.get('k_eco', row.get('k')), row.get('variant_legacy', row.get('variant')),
                                row.get('variant_eco', row.get('variant')), row))
    if not comparisons:
        raise ValueError('No comparable fits')

    ids = [(row['fit_id_legacy'], row['fit_id_eco']) for *_, row in comparisons]
    deltas = eco_daily[[eco_id for _, eco_id in ids]].to_numpy() - legacy_daily[
        [legacy_id for legacy_id, _ in ids]].to_numpy()
    if not np.isfinite(deltas).all():
        raise ValueError('Nonfinite paired test score')
    n = len(test_dates)
    block = 20
    starts = np.random.default_rng(42).integers(0, n, size=(1500, (n + block - 1) // block))
    indices = ((starts[:, :, None] + np.arange(block)) % n).reshape(1500, -1)[:, :n]
    counts = np.array([np.bincount(row, minlength=n) for row in indices], dtype=float)
    with threadpool_limits(limits=1):
        intervals = np.quantile((counts / n).dot(deltas), [0.025, 0.975], axis=0)
    output_rows = []
    for i, (kind, family, legacy_k, eco_k, legacy_variant, eco_variant, row) in enumerate(comparisons):
        output_rows.append(dict(comparison=kind, family=family, legacy_k=legacy_k, eco_k=eco_k,
                                legacy_variant=legacy_variant, eco_variant=eco_variant,
                                legacy_model=row['model_legacy'], eco_model=row['model_eco'],
                                legacy_fit_id=row['fit_id_legacy'], eco_fit_id=row['fit_id_eco'],
                                legacy_test_joint=row['test_joint_legacy'], eco_test_joint=row['test_joint_eco'],
                                eco_minus_legacy=deltas[:, i].mean(), low_20d=intervals[0, i],
                                high_20d=intervals[1, i], test_dates=n))
    table = pd.DataFrame(output_rows)
    dataset.write_csv(output, table)
    return table.query("comparison == 'family_winner'")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=dataset.ROOT / 'results/full')
    parser.add_argument('--eco', type=Path, required=True, help='Eco-vMF directory with downloaded report')
    parser.add_argument('--output', type=Path, default=dataset.ROOT / 'results/cross_experiment.csv')
    args = parser.parse_args()
    winners = compare(args.run, args.eco, args.output)
    print(winners[['family', 'legacy_k', 'eco_k', 'legacy_test_joint', 'eco_test_joint',
                   'eco_minus_legacy', 'low_20d', 'high_20d']].to_string(index=False))
