"""Attainable withdrawal exclusions for all released alert settings.

Exploratory extension. Source outcomes end on 2026-10-31. No model fitting.
Each setting has its own compatible calendar and common within-class penalties.
"""
from __future__ import annotations
import argparse
from fractions import Fraction
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd


def run(repository: Path, output: Path):
    start = time.monotonic()
    ext = repository / 'extensions/decision_timing'
    sys.path.insert(0, str(ext))
    from verify_coherent_bounds import (load_inputs, quarter_options, quarter_paths,
                                       optimize_linear, optimize_ratio, GRID)
    output.mkdir(parents=True, exist_ok=True)
    minute, panel, sources = load_inputs(repository)
    valid = panel.final_status.eq('validated').to_numpy() & np.isfinite(panel.final_price.to_numpy())
    records, witnesses, grid = [], [], []

    @lru_cache(maxsize=None)
    def transitions(pattern, label, cutoff):
        result = set()
        for incoming in (0, 1):
            for outgoing, first in quarter_options(pattern, incoming):
                for final in ((0, 1) if label == -1 else (label,)):
                    result.add((incoming, outgoing,
                                int(first > 0 and final == 1),
                                int(0 < first < cutoff and final == 0)))
        return tuple(sorted(result))

    for threshold, lag in itertools.product((0, 100, 150, 200, 300, 500, 1000), (0, 1)):
        last = 14 - lag
        values = minute.reindex(GRID).reindex(columns=range(1, last + 1)).to_numpy(float)
        side = values < 0 if threshold == 0 else values > threshold
        patterns = [tuple(x) for x in np.where(np.isfinite(values), side, -1).astype(int)]
        final_side = panel.final_price.to_numpy() < 0 if threshold == 0 else panel.final_price.to_numpy() > threshold
        labels = np.where(valid, final_side, -1).astype(int)
        previous_prices = minute[last].reindex(GRID - pd.Timedelta(minutes=15)).to_numpy(float)
        assert np.isfinite(previous_prices[0])
        initial = int(previous_prices[0] < 0 if threshold == 0 else previous_prices[0] > threshold)
        complete = np.isfinite(values).all(axis=1) & np.isfinite(previous_prices) & valid
        before = previous_prices < 0 if threshold == 0 else previous_prices > threshold
        first = np.zeros(len(GRID), int)
        for b in range(last):
            new = (~before) & side[:, b] & (first == 0)
            first[new] = b + 1
            before = side[:, b]
        for deadline, ordering in itertools.product((5, 10), ('score_first', 'event_first')):
            cutoff = deadline + int(ordering == 'event_first')
            opts = [transitions(p, int(y), cutoff) for p, y in zip(patterns, labels)]
            minimum, _ = optimize_linear(opts, initial, (1, 0), True)
            maximum, _ = optimize_linear(opts, initial, (0, 1), True)
            assert minimum[1] > 0, 'Handle a zero early-event denominator explicitly.'
            pair, iterations, trace = optimize_ratio(opts, initial, True, True)
            ratio = Fraction(*pair)
            residual, _ = optimize_linear(opts, initial, (ratio.numerator, ratio.denominator), True)
            assert residual[0] * ratio.denominator - residual[1] * ratio.numerator == 0
            joint = pair == (maximum[0], minimum[1])
            old = initial
            count_p = count_e = count_a = 0
            for q, pattern, label, tr in zip(GRID, patterns, labels, trace):
                incoming, outgoing, dp, de = tr
                assert incoming == old
                found = None
                for (end, event), path in sorted(quarter_paths(pattern, incoming).items()):
                    if end != outgoing:
                        continue
                    for final in ((0, 1) if label == -1 else (int(label),)):
                        if (int(event > 0 and final == 1), int(0 < event < cutoff and final == 0)) == (dp, de):
                            found = path, final, event
                            break
                    if found is not None:
                        break
                assert found is not None
                path, final, event = found
                replay = next((j for j, (a, b) in enumerate(zip((incoming,) + path[:-1], path), 1) if a == 0 and b == 1), 0)
                assert replay == event and path[-1] == outgoing
                assert all(x == -1 or x == y for x, y in zip(pattern, path))
                count_p += int(event > 0 and final == 1)
                count_e += int(0 < event < cutoff and final == 0)
                count_a += int(event >= cutoff and final == 0)
                old = outgoing
                if -1 in pattern or label == -1:
                    witnesses.append(dict(threshold=threshold, receipt_lag=lag, input_cutoff=deadline,
                        ordering=ordering, quarter=q, incoming=incoming, outgoing=outgoing,
                        first_bin=event, observed_label=int(label), completed_label=final,
                        observed_pattern=''.join('?' if x == -1 else str(x) for x in pattern),
                        completed_pattern=''.join(map(str, path))))
            assert (count_p, count_e) == pair
            complete_p = int((complete & (first > 0) & (labels == 1)).sum())
            complete_t = int((complete & (first > 0) & (labels == 0)).sum())
            complete_e = int((complete & (first > 0) & (first < cutoff) & (labels == 0)).sum())
            row = dict(threshold=threshold, direction='downward' if threshold == 0 else 'upward',
                receipt_lag=lag, input_cutoff=deadline, availability_minute=deadline + lag,
                ordering=ordering, calendar_quarters=len(GRID), complete_quarters=int(complete.sum()),
                complete_persistent=complete_p, complete_transient=complete_t,
                complete_early_transient=complete_e, complete_open_transient=complete_t-complete_e,
                maximum_persistent=maximum[0], minimum_early_transient=minimum[1],
                witness_persistent=count_p, witness_early_transient=count_e,
                witness_open_transient=count_a, exact_exclusion_ratio=str(ratio),
                exclusion_ratio=float(ratio), jointly_attained=joint, iterations=iterations)
            records.append(row)
            # Ratios verify the bound, not a second selection exercise.
            for weight in (0, 1, 4, 20, 50):
                best, _ = optimize_linear(opts, initial, (weight, 1), True)
                weighted = best[0] - weight * best[1]
                if joint:
                    assert weighted == maximum[0] - weight * minimum[1]
                grid.append(dict(threshold=threshold, receipt_lag=lag, input_cutoff=deadline,
                    ordering=ordering, ratio=weight, maximum_oracle_gain_over_withdrawal=weighted))
            print(threshold, lag, deadline, ordering, str(ratio), 'joint', joint, flush=True)
    bounds = pd.DataFrame(records)
    bounds.to_csv(output / 'threshold_calendar_bounds.csv', index=False)
    pd.DataFrame(witnesses).to_csv(output / 'threshold_calendar_witnesses.csv.gz', index=False,
                                  compression={'method': 'gzip', 'mtime': 0})
    pd.DataFrame(grid).to_csv(output / 'threshold_calendar_weight_checks.csv', index=False)
    previous = pd.read_csv(ext / 'reference_service_calendar/service_calendar_bounds.csv')
    for old in previous.itertuples(index=False):
        new = bounds.query('threshold == 100 and receipt_lag == 0 and input_cutoff == @old.deadline and ordering == @old.ordering').iloc[0]
        for field in ('maximum_persistent', 'minimum_early_transient', 'witness_persistent', 'witness_early_transient', 'exact_exclusion_ratio'):
            assert new[field] == getattr(old, field), field
    receipt = dict(status='PASS', settings=len(records), weighted_checks=len(grid),
        witness_quarter_rows=len(witnesses), reconstructed_quarter_paths=len(records)*len(GRID),
        prior_four_settings_exact=True, all_jointly_attained=bool(bounds.jointly_attained.all()),
        source_bodies=sources, outcome_end='2026-10-31', new_fits=0, prospective_protocol_executed=False,
        seconds=round(time.monotonic()-start, 3))
    (output / 'threshold_calendar_receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps({k:v for k,v in receipt.items() if k != 'source_bodies'}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    run(args.repository.resolve(), args.output_dir.resolve())
