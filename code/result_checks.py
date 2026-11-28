"""Numerical comparisons and fixed-event inputs for the released analyses."""
from pathlib import Path
import json
import numpy as np
import pandas as pd


def compare_tables(actual, reference, excluded=()):
    expected = {p.name: p for pattern in ('*.csv', '*.csv.gz')
                for p in Path(reference).glob(pattern) if p.name not in set(excluded)}
    observed = {p.name: p for pattern in ('*.csv', '*.csv.gz')
                for p in Path(actual).glob(pattern)}
    if set(expected) != set(observed):
        raise ValueError('Table coverage differs: ' + str(sorted(set(expected) ^ set(observed))))
    checks = {}
    for name, path in sorted(expected.items()):
        old = pd.read_csv(path, float_precision='round_trip', low_memory=False)
        new = pd.read_csv(observed[name], float_precision='round_trip', low_memory=False)
        pd.testing.assert_frame_equal(old, new, check_exact=False, atol=1e-12, rtol=1e-12)
        maximum = 0.0
        for column in old.select_dtypes(include='number'):
            left, right = old[column].to_numpy(dtype=float), new[column].to_numpy(dtype=float)
            finite = np.isfinite(left) & np.isfinite(right)
            if finite.any():
                maximum = max(maximum, float(np.max(abs(left[finite] - right[finite]))))
        checks[name] = {'rows': len(old), 'columns': len(old.columns),
                        'maximum_absolute_difference': maximum, 'status': 'PASS'}
    return checks


def compare_receipt(actual, reference, ignored=()):
    left, right = json.loads(Path(reference).read_text()), json.loads(Path(actual).read_text())
    for key in ignored:
        left.pop(key, None)
        right.pop(key, None)
    if left != right:
        raise ValueError('Scientific receipt differs: ' + str(reference))


def calculator_events(evaluation, predictions):
    events = pd.read_csv(evaluation / 'persistence_individual_actions.csv.gz')
    events = events.loc[events.lag.eq(0) & events.ordering.eq('score_first'),
                        ['quarter', 'variant', 'learner', 'first_bin', 'persistent']]
    scores = pd.read_csv(predictions / 'persistence_predictions.csv.gz', float_precision='round_trip')
    fields = ['p_history', 'p_price_only', 'p_t8f0', 'p_t8f10', 'p_t8full',
              'p_t10f0', 'p_t10f10', 'p_t10full']
    merged = events.merge(scores[['quarter', 'variant', 'learner'] + fields],
                          on=['quarter', 'variant', 'learner'], validate='one_to_one')
    if len(merged) != 2144 or not merged.groupby(['variant', 'learner']).size().eq(536).all():
        raise ValueError('Unexpected persistence event population')
    if merged[fields].isna().any().any():
        raise ValueError('Missing persistence probability')
    merged.to_csv(evaluation / 'persistence_calculator_events.csv', index=False)
