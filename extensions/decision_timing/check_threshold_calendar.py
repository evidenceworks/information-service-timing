"""Independent finite-path checks of threshold/clock withdrawal certificates.

Does not import transition enumeration, optimization or witness routines from
the production calculation. Reads authenticated provider bodies directly.
"""
from __future__ import annotations
import argparse
from fractions import Fraction
from functools import lru_cache
import hashlib
import itertools
import json
import lzma
from pathlib import Path
import time
import numpy as np
import pandas as pd


@lru_cache(maxsize=None)
def enumerate_local(pattern, final, cutoff):
    unknown = [i for i, x in enumerate(pattern) if x < 0]
    n = 1 << len(unknown)
    paths = np.broadcast_to(np.asarray(pattern, np.int8), (n, len(pattern))).copy()
    if unknown:
        masks = np.arange(n, dtype=np.uint32)
        paths[:, unknown] = ((masks[:, None] >> np.arange(len(unknown))) & 1)
    result = set()
    for initial in (0, 1):
        predecessor = np.c_[np.full(n, initial, np.int8), paths[:, :-1]]
        cross = (predecessor == 0) & (paths == 1)
        first = np.where(cross.any(axis=1), cross.argmax(axis=1) + 1, 0)
        for label in ((0, 1) if final < 0 else (final,)):
            packed = np.c_[np.full(n, initial), paths[:, -1],
                           (first > 0) & (label == 1),
                           (first > 0) & (first < cutoff) & (label == 0)]
            result.update(map(tuple, np.unique(packed, axis=0).astype(int).tolist()))
    return tuple(sorted(result))


def maximum_linear(options, initial, coefficient_p, coefficient_e):
    # Backward Bellman recursion: different state direction and objective
    # implementation from the forward pair-carrying production optimizer.
    future = [0, 0]
    for choices in reversed(options):
        value = [None, None]
        for incoming, outgoing, persistent, early in choices:
            z = coefficient_p * persistent + coefficient_e * early + future[outgoing]
            if value[incoming] is None or z > value[incoming]:
                value[incoming] = z
        assert all(z is not None for z in value)
        future = value
    return future[initial]


def run(repository, reference, output):
    start = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)
    grid = pd.date_range('2026-01-01', '2026-11-01', inclusive='left', freq='15min', tz='UTC')
    ledger = pd.read_csv(repository / 'provenance/source_snapshots.csv')
    rows = []
    for month in ['2025-12'] + [f'2026-{m:02d}' for m in range(1, 11)]:
        body = lzma.decompress((repository / 'source_snapshots' / f'ods133_{month}.json.xz').read_bytes())
        expected = ledger.query('dataset == "ods133" and month == @month').iloc[0]
        assert hashlib.sha256(body).hexdigest() == expected.body_sha256
        items = json.loads(body)
        assert len(items) == expected['rows']
        for item in items:
            stamp = pd.Timestamp(item['datetime'])
            quarter = pd.Timestamp(item['quarterhour'])
            rows.append((quarter, int((stamp - quarter).total_seconds()/60) + 1,
                         item['imbalanceprice']))
    prices = pd.DataFrame(rows, columns=['quarter', 'bin', 'price']).pivot(index='quarter', columns='bin', values='price')
    panel = pd.read_csv(repository/'data/quarters.csv.gz', float_precision='round_trip', parse_dates=['quarter']).set_index('quarter').reindex(grid)
    bounds = pd.read_csv(reference/'threshold_calendar_bounds.csv', dtype={'exact_exclusion_ratio':str})
    witnesses = pd.read_csv(reference/'threshold_calendar_witnesses.csv.gz',
        dtype={'completed_pattern':str, 'observed_pattern':str}, parse_dates=['quarter'])
    verified = []
    for row in bounds.itertuples(index=False):
        threshold, lag = row.threshold, row.receipt_lag
        last = 14-lag
        data = prices.reindex(grid).reindex(columns=range(1, last+1)).to_numpy(float)
        sides = np.where(np.isfinite(data), data < 0 if threshold == 0 else data > threshold, -1).astype(int)
        known = panel.final_status.eq('validated').to_numpy() & np.isfinite(panel.final_price.to_numpy())
        labels = np.where(known, panel.final_price.to_numpy() < 0 if threshold == 0 else panel.final_price.to_numpy() > threshold, -1).astype(int)
        predecessor = prices[last].reindex(grid-pd.Timedelta(minutes=15)).to_numpy(float)
        initial = int(predecessor[0] < 0 if threshold == 0 else predecessor[0] > threshold)
        cutoff = row.input_cutoff + int(row.ordering == 'event_first')
        options = [enumerate_local(tuple(map(int, p)), int(y), cutoff) for p, y in zip(sides, labels)]
        max_p = maximum_linear(options, initial, 1, 0)
        min_e = -maximum_linear(options, initial, 0, -1)
        ratio = Fraction(row.exact_exclusion_ratio)
        residual = maximum_linear(options, initial, ratio.denominator, -ratio.numerator)
        assert max_p == row.maximum_persistent and min_e == row.minimum_early_transient and residual == 0
        selected = witnesses.query('threshold == @threshold and receipt_lag == @lag and input_cutoff == @row.input_cutoff and ordering == @row.ordering')
        idx = grid.get_indexer(selected.quarter)
        assert (idx >= 0).all() and len(set(idx)) == len(idx)
        for i, w in zip(idx, selected.itertuples(index=False)):
            path = np.array(list(map(int, w.completed_pattern)))
            assert np.array_equal(sides[i][sides[i]>=0], path[sides[i]>=0])
            assert labels[i] < 0 or labels[i] == w.completed_label
            sides[i] = path; labels[i] = w.completed_label
        assert (sides >= 0).all() and (labels >= 0).all()
        previous = np.r_[initial, sides[:-1, -1]]
        assert np.array_equal(previous[idx], selected.incoming)
        prev = np.c_[previous, sides[:, :-1]]
        crossings = (prev == 0) & (sides == 1)
        first = np.where(crossings.any(axis=1), crossings.argmax(axis=1)+1, 0)
        p = int(((first>0)&(labels==1)).sum())
        e = int(((first>0)&(first<cutoff)&(labels==0)).sum())
        a = int(((first>=cutoff)&(labels==0)).sum())
        assert (p, e, a) == (row.witness_persistent, row.witness_early_transient, row.witness_open_transient)
        assert Fraction(p, e) == ratio and (p,e) == (max_p,min_e)
        assert np.array_equal(first[idx], selected.first_bin)
        # Check observed complete-case totals without using completed values.
        complete = np.isfinite(data).all(axis=1) & np.isfinite(predecessor) & known
        before = predecessor < 0 if threshold == 0 else predecessor > threshold
        observed_sides = data < 0 if threshold == 0 else data > threshold
        comparisons = (np.c_[before, observed_sides[:, :-1]] == 0) & observed_sides
        first_observed = np.where(comparisons.any(axis=1), comparisons.argmax(axis=1)+1, 0)
        totals = (int(complete.sum()), int((complete & (first_observed>0) & (labels==1)).sum()),
                  int((complete & (first_observed>0) & (labels==0)).sum()),
                  int((complete & (first_observed>0) & (first_observed<cutoff) & (labels==0)).sum()))
        assert totals == (row.complete_quarters,row.complete_persistent,row.complete_transient,row.complete_early_transient)
        verified.append(dict(threshold=threshold,receipt_lag=lag,input_cutoff=row.input_cutoff,
            ordering=row.ordering,maximum_persistent=max_p,minimum_early_transient=min_e,
            exact_exclusion_ratio=str(ratio),optimality_residual=residual,status='PASS'))
    pd.DataFrame(verified).to_csv(output/'independent_threshold_certificate_checks.csv', index=False)
    receipt=dict(status='PASS', settings=len(verified), source_bodies=11,
        direct_witness_quarter_replays=len(verified)*len(grid),
        independently_enumerated_local_patterns=enumerate_local.cache_info().currsize,
        production_analysis_functions_imported=False, observed_signs_and_outcomes_preserved=True,
        shared_boundaries_preserved=True, all_integer_optimality_residuals_zero=True,
        all_joint_extrema_independently_verified=True, seconds=round(time.monotonic()-start,3))
    (output/'independent_threshold_checks.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repository',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();run(a.repository.resolve(),a.reference.resolve(),a.output_dir.resolve())
