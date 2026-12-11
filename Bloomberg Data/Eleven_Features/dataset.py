"""Build and verify the frozen Bloomberg panel and its vintage audit trail."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'data'
RETURNS = (
    'SPXT Index', 'LT09TRUU Index', 'Credit 80/20', 'BCOMTR Index',
    'BBDXT Index', 'SPVIXSTR Index', 'NDUEEGF Index', 'JPEIGLBL Index',
    'GDDUWXUS Index',
)
CREDIT_LEVELS = ('LUACTRUU Index', 'LF98TRUU Index')
LEVELS = (*RETURNS[:2], *CREDIT_LEVELS, *RETURNS[3:])
ECONOMIC = {
    'Economic Growth (CFNAI)': 'CFNAI',
    'Economic Inflation (Core PCE 3-month annualized)': 'Core PCE 3-month annualized (%)',
}
FEATURES = (*RETURNS, *ECONOMIC)
DATE_FIELDS = ('observation_month', 'release_date', 'available_date', 'vintage_date')
SPLITS = ('train', 'validation', 'test')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def atomic_write(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, suffix=path.suffix)
    os.close(fd)
    temporary = Path(name)
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, data):
    atomic_write(path, lambda output: output.write_text(
        json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8'))


def write_csv(path, frame, *, index=False):
    atomic_write(path, lambda output: frame.to_csv(
        output, index=index, float_format='%.17g', date_format='%Y-%m-%d'))


def split_panel(frame):
    n = len(frame)
    a, b = 3 * n // 5, 4 * n // 5
    return dict(zip(SPLITS, (frame.iloc[:a], frame.iloc[a:b], frame.iloc[b:])))


def market_returns(path):
    raw = pd.read_csv(path)
    columns = {str(name).strip(): i for i, name in enumerate(raw.columns) if i % 2 == 0}
    missing = sorted(set(LEVELS) - columns.keys())
    if missing:
        raise ValueError(f'Missing market return inputs: {missing}')
    changes = {}
    for name in LEVELS:
        i = columns[name]
        if i + 1 == len(raw.columns):
            raise ValueError(f'Missing Bloomberg value column for {name}')
        dates = pd.to_datetime(raw.iloc[:, i], format='%m/%d/%Y', errors='coerce')
        values = pd.to_numeric(raw.iloc[:, i + 1], errors='coerce')
        valid = dates.notna() & values.notna()
        level = pd.Series(values.loc[valid].to_numpy(), index=dates.loc[valid])
        level = level.loc[~level.index.duplicated(keep='last')].sort_index()
        if level.empty or not np.isfinite(level).all() or (level <= 0).any():
            raise ValueError(f'Expected finite positive index levels for {name}')
        changes[name] = level.pct_change(fill_method=None).dropna()
    changes['Credit 80/20'] = 0.8 * changes[CREDIT_LEVELS[0]] + 0.2 * changes[CREDIT_LEVELS[1]]
    return pd.concat({name: changes[name] for name in RETURNS}, axis=1, join='inner').dropna()


def vintage_align(path, dates):
    raw = pd.read_csv(path, usecols=['series', *DATE_FIELDS, 'value'])
    for column in DATE_FIELDS:
        raw[column] = pd.to_datetime(raw[column], errors='raise')
    raw['value'] = pd.to_numeric(raw['value'], errors='raise')
    if raw.isna().any().any() or not np.isfinite(raw['value']).all():
        raise ValueError('Incomplete or nonfinite economic vintage input')
    for column in ('observation_month', 'release_date', 'vintage_date'):
        if (raw[column] > raw['available_date']).any():
            raise ValueError(f'Economic {column} is later than availability')
    result = {}
    for name, source in ECONOMIC.items():
        rows = raw.loc[raw['series'].eq(source), [*DATE_FIELDS, 'value']]
        if rows.empty:
            raise ValueError(f'No economic history for {source}')
        order = ['available_date', 'vintage_date', 'observation_month']
        releases = rows.sort_values(order).drop_duplicates('available_date', keep='last')
        result[name] = pd.merge_asof(
            pd.DataFrame({'date': dates}), releases, left_on='date',
            right_on='available_date', direction='backward').set_index('date')
    return result


def build(bloomberg, vintages, output):
    market = market_returns(bloomberg)
    if market.empty or not market.index.is_unique or not market.index.is_monotonic_increasing:
        raise ValueError('Bloomberg returns must have unique, increasing dates')
    alignments = vintage_align(vintages, market.index)
    panel = market.assign(**{name: values['value'] for name, values in alignments.items()})
    panel = panel.dropna().rename_axis('date')
    if not np.isfinite(panel.to_numpy()).all() or any(part.empty for part in split_panel(panel).values()):
        raise ValueError('Prepared panel has nonfinite values or an empty split')
    audit = pd.concat([
        values.loc[panel.index, list(DATE_FIELDS)].assign(feature=name).reset_index()
        for name, values in alignments.items()
    ], ignore_index=True)
    output = Path(output)
    write_csv(output / 'panel.csv', panel, index=True)
    write_csv(output / 'vintage_alignment.csv', audit)
    manifest = {
        'features': list(FEATURES),
        'sources': {role: {'file': path.name, 'sha256': sha256(path)}
                    for role, path in [('bloomberg', Path(bloomberg)), ('vintages', Path(vintages))]},
        'artifacts': {name: sha256(output / name) for name in ('panel.csv', 'vintage_alignment.csv')},
        'vintage_metadata': {'file': 'vintage_alignment.csv', 'fields': list(DATE_FIELDS)},
        'rows': len(panel),
        'distinct_economic_pairs': len(panel[list(ECONOMIC)].drop_duplicates()),
        'splits': {name: {'rows': len(part), 'first': part.index[0].date().isoformat(),
                          'last': part.index[-1].date().isoformat()}
                   for name, part in split_panel(panel).items()},
    }
    write_json(output / 'manifest.json', manifest)
    return manifest


def load(directory=DATA_DIR):
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    for name in ('panel.csv', 'vintage_alignment.csv'):
        if sha256(directory / name) != manifest['artifacts'][name]:
            raise ValueError(f'Dataset checksum mismatch: {name}')
    panel = pd.read_csv(directory / 'panel.csv', index_col='date', parse_dates=True,
                        float_precision='round_trip')
    if (tuple(panel.columns) != FEATURES or len(panel) != manifest['rows']
            or not panel.index.is_unique or not panel.index.is_monotonic_increasing
            or not np.isfinite(panel.to_numpy()).all()):
        raise ValueError('Panel does not match the expected schema')
    return panel


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bloomberg', type=Path, required=True)
    parser.add_argument('--vintages', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=DATA_DIR)
    args = parser.parse_args()
    print(json.dumps(build(args.bloomberg, args.vintages, args.output), indent=2))
