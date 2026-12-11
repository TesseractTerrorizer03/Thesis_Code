"""Freeze validation selections, then score paired comparisons on held-out dates."""
import json

import joblib
import numpy as np
import pandas as pd

import dataset
import models


def rank(row):
    return (-row['validation_joint'], row['parameters'], row['spec'], row['start'])


def best_by(rows, fields):
    winners = {}
    for row in sorted(rows, key=rank):
        key = tuple(row[field] for field in fields)
        winners.setdefault(key, row)
    return winners


def comparisons(retained):
    by_model = ('budget', 'variant', 'model')
    champions = best_by(retained, by_model)
    family_champions = best_by(retained, ('budget', 'variant', 'family'))
    at_k = best_by(retained, (*by_model, 'k'))
    pools = {}
    for row in retained:
        pools.setdefault(tuple(row[key] for key in by_model), []).append(row)
    for (budget, variant, model, k), target in sorted(at_k.items()):
        baselines = ['gmm'] if model != 'gmm' else []
        if target['family'] == 'kent':
            baselines.append('vmf_linked' if target['linked'] else 'vmf_unlinked')
        if target['linked']:
            baselines.append(f'{target["family"]}_unlinked')
        for base in baselines:
            pool = pools.get((budget, variant, base), [])
            same_k = at_k.get((budget, variant, base, k))
            if same_k is not None:
                yield 'same_K', target, same_k
            if pool:
                closest = min(pool, key=lambda row: (
                    abs(row['parameters'] - target['parameters']), *rank(row)))
                yield 'closest_parameter_count', target, closest
    for (budget, variant, model), target in sorted(champions.items()):
        baseline = champions.get((budget, variant, 'gmm'))
        if model != 'gmm' and baseline is not None:
            yield 'validation_winner_vs_gmm', target, baseline
    for (budget, variant, family), target in sorted(family_champions.items()):
        if family == 'kent':
            baseline = family_champions.get((budget, variant, 'vmf'))
            if baseline is not None:
                yield 'family_validation_winner', target, baseline
    matched = {(r['budget'], r['variant'], r['family'], r['k'], r['linked'],
                r['covariance'], r['floor']): r for r in retained}
    for key, target in sorted(matched.items()):
        budget, variant, family, k, linked, covariance, floor = key
        if family == 'kent':
            baseline = matched.get((budget, variant, 'vmf', k, linked, covariance, floor))
            if baseline is not None:
                yield 'same_K_covariance_and_floor', target, baseline


def bootstrap_scores(scores, length, repetitions=1500):
    n = len(scores)
    rng = np.random.default_rng(models.SEED)
    blocks = (n + length - 1) // length
    starts = rng.integers(0, n, size=(repetitions, blocks))
    indices = ((starts[:, :, None] + np.arange(length)) % n).reshape(repetitions, -1)[:, :n]
    counts = np.array([np.bincount(row, minlength=n) for row in indices], dtype=float)
    return (counts / n) @ scores


def comparison_table(pairs, path_ids, score_arrays):
    if not pairs:
        return pd.DataFrame(columns=['comparison', 'budget', 'variant', 'model', 'baseline_model'])
    lookups = ['joint', 'conditional']
    summaries = []
    for kind, target, baseline in pairs:
        summaries.append(dict(
            comparison=kind, budget=target['budget'], variant=target['variant'], model=target['model'],
            baseline_model=baseline['model'], fit_id=path_ids[target['checkpoint']],
            baseline_fit_id=path_ids[baseline['checkpoint']], k=target['k'], baseline_k=baseline['k'],
            parameters=target['parameters'], baseline_parameters=baseline['parameters'],
            parameter_gap=abs(target['parameters'] - baseline['parameters'])))
    lhs = [row['fit_id'] for row in summaries]
    rhs = [row['baseline_fit_id'] for row in summaries]
    needed = sorted(set(lhs) | set(rhs))
    indices = {key: i for i, key in enumerate(needed)}
    left = [indices[key] for key in lhs]
    right = [indices[key] for key in rhs]
    for index, metric in enumerate(lookups):
        daily = np.column_stack([score_arrays[key][index] for key in needed])
        means = daily.mean(axis=0)
        for row, i, j in zip(summaries, left, right):
            row[f'{metric}_gain'] = float(means[i] - means[j])
        for length in (5, 20, 60):
            resampled = bootstrap_scores(daily, length)
            bounds = np.quantile(resampled[:, left] - resampled[:, right], [0.025, 0.975], axis=0)
            for row, (low, high) in zip(summaries, bounds.T):
                row[f'{metric}_low_{length}d'] = low
                row[f'{metric}_high_{length}d'] = high
    return pd.DataFrame(summaries)


def evaluate(output, config, parts, retained, starts, configurations):
    report = output / 'report'
    dataset.write_csv(report / 'start_diagnostics.csv', pd.DataFrame(starts))
    dataset.write_csv(report / 'search_grid.csv', pd.DataFrame(configurations))
    if not retained:
        raise ValueError('No eligible fits. See report/start_diagnostics.csv.')
    selected_models = best_by(retained, ('budget', 'variant', 'model'))
    selected_families = best_by(retained, ('budget', 'variant', 'family'))
    missing = []
    expected_models = sorted({row['model'] for row in configurations})
    for budget in ('prior', 'first_four'):
        for variant in config['variants']:
            for model in expected_models:
                if (budget, variant, model) not in selected_models:
                    missing.append(dict(budget=budget, variant=variant, model=model))

    pairs = list(comparisons(retained))
    freeze = dict(fingerprint=config['fingerprint'], models=retained,
                  model_winners=list(selected_models.values()), family_winners=list(selected_families.values()),
                  missing_winners=missing, comparisons=[
                      [kind, a['budget'], a['checkpoint'], b['checkpoint']] for kind, a, b in pairs])
    freeze_path = report / 'frozen_selection.json'
    if freeze_path.exists():
        if json.loads(freeze_path.read_text()) != freeze:
            raise ValueError('Existing frozen selections differ. Use a separate output directory.')
    else:
        dataset.write_json(freeze_path, freeze)

    test = parts['test']
    by_path, scores, probability_tables = {}, {}, []
    coordinates, transforms = {}, {}
    probability_paths = {r['checkpoint'] for r in selected_models.values()}
    for row in retained:
        checkpoint = row['checkpoint']
        if checkpoint in by_path:
            continue
        path = output / checkpoint
        if row['checkpoint_sha256'] != dataset.sha256(path):
            raise ValueError(f'Frozen checkpoint changed: {path}')
        record = joblib.load(path)
        transform = record['transform']
        variant = row['variant']
        if variant not in coordinates:
            coordinates[variant] = transform.apply(test.to_numpy())
            transforms[variant] = transform.metadata()
        elif transform.metadata() != transforms[variant]:
            raise ValueError(f'Inconsistent training transformations: {path}')
        joint, conditional, posterior = models.score(record['fit'], coordinates[variant], transform)
        if not np.isfinite(joint).all() or not np.isfinite(conditional).all():
            raise ValueError(f'Nonfinite frozen-model test score: {path}')
        np.testing.assert_allclose(posterior.sum(axis=1), 1, atol=1e-10)
        fit_id = f'{variant}:{row["spec"]}:start-{row["start"]:02d}'
        by_path[checkpoint] = fit_id
        scores[fit_id] = (joint, conditional)
        if checkpoint in probability_paths:
            table = pd.DataFrame(posterior, columns=[f'regime_{i+1}' for i in range(posterior.shape[1])])
            probability_tables.append(table.assign(date=test.index, fit_id=fit_id))
    n_train = len(parts['train'])
    performance = []
    for item in retained:
        fit_id = by_path[item['checkpoint']]
        joint, conditional = scores[fit_id]
        p = item['parameters']
        train_deviance = -2 * n_train * item['training_joint']
        performance.append(dict(
            item, fit_id=fit_id, test_joint=float(joint.mean()), test_conditional=float(conditional.mean()),
            train_aic=train_deviance + 2 * p, train_bic=train_deviance + np.log(n_train) * p,
            winner_by_model=item is selected_models[(item['budget'], item['variant'], item['model'])],
            winner_by_family=item is selected_families[(item['budget'], item['variant'], item['family'])]))
    summary = pd.DataFrame(performance)
    dataset.write_csv(report / 'performance.csv', summary)
    dataset.write_json(report / 'transforms.json', transforms)
    dataset.write_csv(report / 'validation_winners.csv', summary[summary['winner_by_model']])
    dataset.write_csv(report / 'family_winners.csv', summary[summary['winner_by_family']])
    for i, metric in enumerate(('joint', 'conditional')):
        daily = pd.DataFrame({key: values[i] for key, values in scores.items()}, index=test.index)
        dataset.write_csv(report / f'daily_test_{metric}.csv', daily, index=True)
    probabilities = pd.concat(probability_tables, ignore_index=True)
    columns = ['date', 'fit_id', *[name for name in probabilities if name.startswith('regime_')]]
    dataset.write_csv(report / 'regime_probabilities.csv', probabilities[columns])
    dataset.write_csv(report / 'paired_comparisons.csv', comparison_table(pairs, by_path, scores))
    print(f'Scored {len(scores)} frozen fits on {len(test)} common dates. Report: {report}', flush=True)
    if missing:
        print(f'{len(missing)} model groups have no eligible winner. See frozen_selection.json.', flush=True)
