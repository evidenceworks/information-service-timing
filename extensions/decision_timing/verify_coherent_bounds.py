"""Independent reconstruction and coherent incomplete-history bounds.

This independent check imports no analysis functions from the delivered repository. It reads
the original authenticated ODS133 bodies, the archived outcome panel and saved
gate decisions. Outputs are written exclusively to an explicit external folder.
The coherent bounds couple the last usable sign of one quarter to the first
transition in its successor. They are separate, one-threshold-at-a-time bounds.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import itertools
import json
import lzma
from pathlib import Path
import time

import numpy as np
import pandas as pd

THRESHOLDS = (0, 100, 150, 200, 300, 500, 1000)
GRID = pd.date_range('2026-01-01', '2026-11-01', freq='15min',
                     inclusive='left', tz='UTC')


def load_inputs(repo):
    ledger = pd.read_csv(repo / 'provenance/source_snapshots.csv')
    panels, identities = [], []
    for month in ['2025-12'] + [f'2026-{m:02d}' for m in range(1, 11)]:
        path = repo / 'source_snapshots' / f'ods133_{month}.json.xz'
        compressed = path.read_bytes()
        body = lzma.decompress(compressed)
        digest = hashlib.sha256(body).hexdigest()
        recorded = ledger.query('dataset == "ods133" and month == @month').iloc[0]
        assert digest == recorded.body_sha256, month
        records = json.loads(body)
        assert len(records) == recorded['rows'], month
        df = pd.DataFrame(records)
        qt = pd.to_datetime(df.quarterhour, utc=True)
        tm = pd.to_datetime(df.datetime, utc=True)
        assert tm.is_unique and tm.dt.floor('15min').equals(qt), month
        assert ((tm - qt).dt.total_seconds() % 60 == 0).all(), month
        panels.append(pd.DataFrame({'quarter': qt,
                                    'bin': tm.dt.minute % 15 + 1,
                                    'price': df.imbalanceprice}))
        identities.append({'source': str(path.relative_to(repo)),
                           'rows': len(records), 'body_sha256': digest,
                           'compressed_sha256': hashlib.sha256(compressed).hexdigest()})
    long = pd.concat(panels, ignore_index=True)
    assert not long.duplicated(['quarter', 'bin']).any()
    minute = long.pivot(index='quarter', columns='bin', values='price')
    panel = pd.read_csv(repo / 'data/quarters.csv.gz', float_precision='round_trip',
                        parse_dates=['quarter']).set_index('quarter').reindex(GRID)
    assert panel.index.is_unique
    return minute, panel, identities


def observed_first(values, predecessor, threshold):
    """Explicit chronological scan, as a second implementation of event rules."""
    side = values < 0 if threshold == 0 else values > threshold
    old = predecessor < 0 if threshold == 0 else predecessor > threshold
    first = np.zeros(len(values), dtype=np.int16)
    for j in range(values.shape[1]):
        newly_crossed = (~old) & side[:, j] & (first == 0)
        first[newly_crossed] = j + 1
        old = side[:, j]
    return first


@lru_cache(maxsize=None)
def quarter_options(pattern, initial):
    """Return (ending sign, first-event bin) for every compatible quarter.

    pattern uses -1 for unknown and 0/1 for observed threshold sides. Keeping
    the ending sign is essential: it becomes the next quarter's predecessor.
    """
    states = {(initial, 0)}
    for j, observed in enumerate(pattern, 1):
        next_states = set()
        choices = (0, 1) if observed == -1 else (observed,)
        for old, first in states:
            for new in choices:
                next_states.add((new, first if first else (j if old == 0 and new else 0)))
        states = next_states
    return tuple(sorted(states))


@lru_cache(maxsize=None)
def quarter_paths(pattern, initial):
    """One explicit sign completion for each feasible (end,first) pair."""
    states = {(initial, 0): ()}
    for j, observed in enumerate(pattern, 1):
        nxt = {}
        for (old, first), path in sorted(states.items()):
            for new in ((0, 1) if observed == -1 else (observed,)):
                key = (new, first if first else (j if old == 0 and new else 0))
                nxt.setdefault(key, path + (new,))
        states = nxt
    return states


@lru_cache(maxsize=100000)
def completed_quarter(pattern, final, transition, cutoff):
    incoming, outgoing, dl, dn = transition
    for (end, first), path in sorted(quarter_paths(pattern, incoming).items()):
        if end != outgoing:
            continue
        for label in ((0, 1) if final == -1 else (final,)):
            total = int(first > 0 and label == 0)
            late = int(total == 1 and first >= cutoff)
            if (late, total) == (dl, dn):
                return path, label, first
    raise AssertionError((pattern, final, transition, cutoff))


def verify_and_compress_witness(patterns, finals, initial, deadline, strict,
                                witness, expected):
    """Construct and check a feasible calendar, then retain its unknown part.

    Known complete prices remain fixed. Therefore the uncertain quarter paths,
    outcome labels and initial sign are sufficient to reconstruct the entire
    witness without publishing 29,184 rows per endpoint and setting.
    """
    assert len(witness) == len(patterns) == len(finals) == len(GRID)
    observed = np.asarray(patterns, dtype=np.int8)
    completed = observed.copy()
    labels = np.asarray(finals).copy()
    transitions = np.asarray(witness)
    incoming, outgoing, dl, dn = transitions.T
    assert incoming[0] == initial
    assert np.array_equal(incoming[1:], outgoing[:-1])

    uncertain = np.flatnonzero((observed == -1).any(axis=1) | (labels == -1))
    chosen_first = []
    for j in uncertain:
        path, label, first = completed_quarter(
            patterns[j], int(finals[j]), tuple(transitions[j]), deadline + int(strict))
        completed[j] = path
        labels[j] = label
        chosen_first.append(first)
    assert ((observed == -1) | (observed == completed)).all()
    assert ((finals == -1) | (finals == labels)).all()
    assert ((completed == 0) | (completed == 1)).all()
    assert ((labels == 0) | (labels == 1)).all()

    # Replay every completed quarter in chronological bin order, independently
    # of the DP. Array operations retain exact integer signs and counts.
    first = np.zeros(len(GRID), dtype=np.int16)
    before = incoming
    for j in range(completed.shape[1]):
        now = completed[:, j]
        crossing = (before == 0) & (now == 1) & (first == 0)
        first[crossing] = j + 1
        before = now
    actual_total = (first > 0) & (labels == 0)
    actual_late = actual_total & (first > deadline if strict else first >= deadline)
    assert np.array_equal(first[uncertain], chosen_first)
    assert np.array_equal(before, outgoing)
    assert np.array_equal(actual_total, dn)
    assert np.array_equal(actual_late, dl)
    assert (int(actual_late.sum()), int(actual_total.sum())) == expected

    changed = []
    for j in uncertain:
        changed.append(dict(quarter=GRID[j], incoming=int(incoming[j]), outgoing=int(outgoing[j]),
            first_bin=int(first[j]), late=int(dl[j]), total=int(dn[j]),
            observed_final_side=int(finals[j]), completed_final_side=int(labels[j]),
            observed_pattern=''.join('?' if x == -1 else str(x) for x in patterns[j]),
            completed_pattern=''.join(str(x) for x in completed[j])))
    return changed


@lru_cache(maxsize=None)
def contribution_options(pattern, persistent, deadline, strict):
    """Transition options as (incoming sign, outgoing sign, late, total)."""
    options = set()
    for old in (0, 1):
        for end, first in quarter_options(pattern, old):
            if first == 0 or persistent != 0:
                options.add((old, end, 0, 0))
            if first and persistent != 1:
                late = int(first > deadline if strict else first >= deadline)
                options.add((old, end, late, 1))
    return tuple(sorted(options))


def optimize_linear(options, initial, ratio, maximize, traceback=False):
    """Optimize sum(L * ratio_den - N * ratio_num) with a two-state DP.

    Integer arithmetic gives an exact optimizer at every rational iterate.
    Each state retains a feasible pair (L,N), including the common boundary.
    """
    r_num, r_den = ratio
    states = [None, None]
    for s in ((0, 1) if initial == -1 else (initial,)):
        states[s] = (0, 0)
    trace = [] if traceback else None
    for transitions in options:
        nxt = [None, None]
        chosen = [None, None]
        for incoming, outgoing, dl, dn in transitions:
            if states[incoming] is None:
                continue
            candidate = (states[incoming][0] + dl, states[incoming][1] + dn)
            score = candidate[0] * r_den - candidate[1] * r_num
            existing = nxt[outgoing]
            if existing is None:
                take = True
            else:
                other = existing[0] * r_den - existing[1] * r_num
                take = score > other if maximize else score < other
            if take:
                nxt[outgoing] = candidate
                chosen[outgoing] = (incoming, dl, dn)
        states = nxt
        if traceback:
            trace.append(chosen)
    eligible = [(s, pair) for s, pair in enumerate(states) if pair is not None]
    choose = max if maximize else min
    end, result = choose(eligible, key=lambda x: x[1][0] * r_den - x[1][1] * r_num)
    witness = None
    if traceback:
        witness = []
        for chosen in reversed(trace):
            incoming, dl, dn = chosen[end]
            witness.append((incoming, end, dl, dn))
            end = incoming
        witness.reverse()
    return result, witness


def optimize_ratio(options, initial, maximize, keep_witness=False):
    """Finite exact fractional optimization (Dinkelbach updates)."""
    ratio = (0, 1) if maximize else (1, 1)
    iterations = 0
    while True:
        pair, _ = optimize_linear(options, initial, ratio, maximize)
        iterations += 1
        assert pair[1] > 0, 'This check requires at least one unavoidable event.'
        residual = pair[0] * ratio[1] - pair[1] * ratio[0]
        if residual == 0:
            break
        ratio = pair
        assert iterations < 100
    witness = None
    if keep_witness:
        pair, witness = optimize_linear(options, initial, pair, maximize, traceback=True)
    return pair, iterations, witness


@lru_cache(maxsize=None)
def marginal_contribution(pattern, final, predecessor, deadline, strict):
    starts = (0, 1) if predecessor == -1 else (predecessor,)
    firsts = {t for s in starts for _, t in quarter_options(pattern, s)}
    late = lambda t: t > 0 and (t > deadline if strict else t >= deadline)
    has_late = any(late(t) for t in firsts)
    has_early = any(t > 0 and not late(t) for t in firsts)
    mandatory = 0 not in firsts and final == 0
    return (has_early, has_late, mandatory and has_early and not has_late,
            mandatory and has_late and not has_early)


def independent_marginal(patterns, finals, initial, deadline, strict):
    ep = lp = er = lr = 0
    for j, (pattern, final) in enumerate(zip(patterns, finals)):
        if final == 1:
            continue
        pre = initial if j == 0 else patterns[j - 1][-1]
        early, late, required_early, required_late = marginal_contribution(
            pattern, final, pre, deadline, strict)
        ep += early
        lp += late
        er += required_early
        lr += required_late
    return {'early_possible': ep, 'late_possible': lp,
            'early_required': er, 'late_required': lr,
            'lower_share': lr / (lr + ep) if lr + ep else np.nan,
            'upper_share': lp / (lp + er) if lp + er else np.nan}


def brute_force_dp_check():
    """Independently check global ratio optima on coupled short paths.

    Exhaustive assignment and state optimization share no transition helper.
    Cases with no mandatory transient are excluded from this optimizer's
    positive-denominator domain; one fixed early event is added to every case.
    """
    cases = 0
    assignments_checked = 0
    for pattern in itertools.product((-1, 0, 1), repeat=5):
        for finals in itertools.product((-1, 0, 1), repeat=2):
            for strict in (False, True):
                # An always-early transient quarter fixes positive denominator.
                options = [((0, 0, 0, 1), (1, 0, 0, 1))]
                quarter_patterns = (pattern[1:3], pattern[3:5])
                for signs, final in zip(quarter_patterns, finals):
                    options.append(contribution_options(signs, final, 2, strict))
                # First actual predecessor is independently assigned below;
                # the fixed event starts with the same sign as that predecessor.
                options[0] = tuple((s, s, 0, 1) for s in (0, 1))
                brute = []
                choices = [(0, 1) if s == -1 else (s,) for s in pattern]
                ys = [(0, 1) if y == -1 else (y,) for y in finals]
                for path in itertools.product(*choices):
                    for labels in itertools.product(*ys):
                        late, total = 0, 1
                        for segment, label in zip((path[:3], path[2:]), labels):
                            first = next((j for j in (1, 2)
                                          if segment[j - 1] == 0 and segment[j] == 1), 0)
                            if first and label == 0:
                                total += 1
                                late += int(first > 2 if strict else first >= 2)
                        brute.append(late / total)
                        assignments_checked += 1
                for maximize, expected in ((False, min(brute)), (True, max(brute))):
                    pair, _, _ = optimize_ratio(options, pattern[0], maximize)
                    assert pair[0] / pair[1] == expected, (pattern, finals, strict, pair, expected)
                cases += 1
    return dict(coupled_short_path_scenarios=cases,
                coherent_completions_checked=assignments_checked,
                exact_joint_ratio_optima_verified=True)


def replay_saved_witnesses(out, prices, final_price, valid, minute):
    """Validate exported certificates without using either DP or its states."""
    bounds = pd.read_csv(out / 'independent_coherent_bounds.csv', float_precision='round_trip')
    saved = pd.read_csv(out / 'coherent_witness_completions.csv.gz',
                        dtype={'completed_pattern': str, 'observed_pattern': str},
                        parse_dates=['quarter'])
    keys = ['lag', 'threshold', 'ordering', 'score_bin']
    lookup = bounds.set_index(keys)
    cases = 0
    for key, group in saved.groupby(keys + ['endpoint'], sort=False):
        lag, threshold, ordering, deadline, endpoint = key
        nbin = 14 - lag
        values = prices[:, :nbin]
        known = np.isfinite(values)
        sides = (values < 0 if threshold == 0 else values > threshold).astype(np.int8)
        sides[~known] = -1
        known_final = (final_price < 0 if threshold == 0 else final_price > threshold).astype(np.int8)
        completed_final = known_final.copy()
        completed_final[~valid] = -1
        rows = GRID.get_indexer(group.quarter)
        assert (rows >= 0).all() and len(set(rows)) == len(rows)
        for j, witness in zip(rows, group.itertuples(index=False)):
            filled = np.fromiter((int(s) for s in witness.completed_pattern), dtype=np.int8)
            assert len(filled) == nbin
            assert ((sides[j] == -1) | (sides[j] == filled)).all()
            assert completed_final[j] == -1 or completed_final[j] == witness.completed_final_side
            sides[j] = filled
            completed_final[j] = witness.completed_final_side
        assert (sides >= 0).all() and (completed_final >= 0).all()
        initial_price = minute.loc[GRID[0] - pd.Timedelta(minutes=15), nbin]
        initial = int(initial_price < 0 if threshold == 0 else initial_price > threshold)
        previous = np.concatenate(([initial], sides[:-1, -1]))
        assert np.array_equal(previous[rows], group.incoming)
        assert np.array_equal(sides[rows, -1], group.outgoing)
        first = np.zeros(len(GRID), dtype=int)
        for j in range(nbin):
            crossing = (previous == 0) & (sides[:, j] == 1) & (first == 0)
            first[crossing] = j + 1
            previous = sides[:, j]
        assert np.array_equal(first[rows], group.first_bin)
        transient = (first > 0) & (completed_final == 0)
        late = transient & (first >= deadline if ordering == 'score_first' else first > deadline)
        record = lookup.loc[key[:4]]
        assert int(transient.sum()) == record[f'coherent_{endpoint}_total']
        assert int(late.sum()) == record[f'coherent_{endpoint}_late']
        if endpoint == 'upper':
            assert int(late.sum()) == record.coherent_max_late_count
        cases += 1
    assert cases == 2 * len(bounds)
    return dict(exported_endpoint_witnesses_reconstructed=cases,
                exported_quarter_paths_replayed=cases * len(GRID),
                all_known_readings_and_outcomes_preserved=True,
                all_adjacent_endpoints_identical=True,
                all_exported_endpoint_counts_exact=True,
                every_maximum_late_count_attained_by_its_upper_witness=True)


def main(repo, out, all_deadlines):
    started = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    minute, panel, sources = load_inputs(repo)
    prices = minute.reindex(GRID).reindex(columns=range(1, 16)).to_numpy(float)
    valid = panel.final_status.eq('validated').to_numpy() & np.isfinite(panel.final_price)
    valid = np.asarray(valid)
    final_price = panel.final_price.to_numpy()
    prediction = {}
    for variant in ('default', 'round_trip'):
        prediction[variant] = pd.read_csv(
            repo / f'extensions/additional_comparators/product/{variant}_predictions.csv.gz',
            parse_dates=['quarter'], float_precision='round_trip').set_index('quarter')
    assert prediction['default'].index.equals(prediction['round_trip'].index)
    matched = GRID.isin(prediction['default'].index)
    cohorts, event_rows, gates, exclusions, bounds, witnesses = [], [], [], [], [], []
    for lag in (0, 1):
        last = 14 - lag
        values = prices[:, :last]
        initial_price = minute.loc[GRID[0] - pd.Timedelta(minutes=15), last]
        predecessors = np.concatenate(([initial_price], values[:-1, -1]))
        complete = np.isfinite(values).all(axis=1) & np.isfinite(predecessors)
        complete_old = complete.copy()
        complete_old[0] = False
        exclusions.append({'lag': lag, 'calendar': len(GRID),
                           'validated': int(valid.sum()),
                           'incomplete_validated': int((valid & ~complete).sum()),
                           'unknown_outcome': int((~valid).sum()),
                           'missing_required_prices': int((~np.isfinite(values)).sum()),
                           'missing_predecessors': int((~np.isfinite(predecessors)).sum())})
        for threshold in THRESHOLDS:
            final_side = final_price < 0 if threshold == 0 else final_price > threshold
            for name, mask in (
                ('matched', valid & complete_old & matched),
                ('full_validated', valid & complete_old),
                ('matched_predecessor', valid & complete & matched),
                ('full_validated_predecessor', valid & complete),
            ):
                ix = GRID[mask]
                first = observed_first(values[mask], predecessors[mask], threshold)
                active = first > 0
                persistent = active & final_side[mask]
                transient = active & ~final_side[mask]
                cohorts.append(dict(lag=lag, cohort=name, threshold=threshold,
                                    n=len(ix), events=int(active.sum()),
                                    transient=int(transient.sum()), persistent=int(persistent.sum()),
                                    transient_at10=int((transient & (first == 10)).sum()),
                                    transient_open_ge10=int((transient & (first >= 10)).sum()),
                                    transient_open_gt10=int((transient & (first > 10)).sum())))
                event_rows.append(pd.DataFrame(dict(quarter=ix[active], lag=lag,
                    cohort=name, threshold=threshold, first_bin=first[active],
                    persistent=persistent[active].astype(int))))
                if name == 'matched':
                    for ordering, late in (('score_first', first >= 10),
                                           ('event_first', first > 10)):
                        for variant, pred in prediction.items():
                            for arm in ('raw', 'price_only', 't8f0', 't8f10', 't8full',
                                        't10f0', 't10f10', 't10full'):
                                allowed = np.ones(len(ix), dtype=bool) if arm == 'raw' else pred.loc[ix, 'prior10_' + arm].to_numpy(bool)
                                blocked = active & late & ~allowed
                                bt = int((blocked & transient).sum())
                                bp = int((blocked & persistent).sum())
                                gates.append(dict(lag=lag, cohort=name, threshold=threshold,
                                    ordering=ordering, variant=variant, arm=arm, n=len(ix),
                                    events=int(active.sum()), transient=int(transient.sum()),
                                    blocked_transient=bt, blocked_persistent=bp,
                                    delivered_transient=int(transient.sum()) - bt,
                                    incremental_equal_weight_loss=bp - bt,
                                    break_even_F_over_M=bp / bt if bt else np.nan,
                                    loss_per1000=1000 * (int(transient.sum()) + bp - bt) / len(ix)))
            signs = np.where(np.isfinite(values),
                             (values < 0 if threshold == 0 else values > threshold).astype(int), -1)
            patterns = [tuple(row) for row in signs]
            finals = np.where(valid, final_side.astype(int), -1)
            initial = int(initial_price < 0 if threshold == 0 else initial_price > threshold)
            for strict in (False, True):
                for deadline in ((2, 5, 8, 10, 11, 14) if all_deadlines else (10,)):
                    marginal = independent_marginal(patterns, finals, initial, deadline, strict)
                    options = [contribution_options(pattern, y, deadline, strict)
                               for pattern, y in zip(patterns, finals)]
                    low, ni, lw = optimize_ratio(options, initial, False, True)
                    high, nj, hw = optimize_ratio(options, initial, True, True)
                    # A separate maximization of L gives a count ceiling, useful
                    # when a monetary cost is compared over the full calendar.
                    max_late, _ = optimize_linear(options, initial, (0, 1), True)
                    row = dict(lag=lag, threshold=threshold,
                        ordering='event_first' if strict else 'score_first',
                        score_bin=deadline, score_available_minute=deadline + lag,
                        calendar_n=len(GRID), **marginal,
                        coherent_lower_share=low[0] / low[1],
                        coherent_lower_late=low[0], coherent_lower_total=low[1],
                        coherent_upper_share=high[0] / high[1],
                        coherent_upper_late=high[0], coherent_upper_total=high[1],
                        coherent_max_late_count=max_late[0],
                        lower_iterations=ni, upper_iterations=nj)
                    assert marginal['lower_share'] <= row['coherent_lower_share'] + 1e-15
                    assert row['coherent_upper_share'] <= marginal['upper_share'] + 1e-15
                    bounds.append(row)
                    for endpoint, witness, expected in (('lower', lw, low), ('upper', hw, high)):
                        compressed = verify_and_compress_witness(
                            patterns, finals, initial, deadline, strict, witness, expected)
                        witnesses.extend(dict(lag=lag, threshold=threshold,
                            ordering=row['ordering'], score_bin=deadline,
                            endpoint=endpoint, **record) for record in compressed)
        print(f'Completed lag {lag}', flush=True)
    cohort_frame = pd.DataFrame(cohorts)
    events = pd.concat(event_rows, ignore_index=True)
    gate_frame = pd.DataFrame(gates)
    bound_frame = pd.DataFrame(bounds)
    reference = repo / 'extensions/decision_timing/reference'
    comparisons = []
    for name, actual, keys in (
        ('cohorts', cohort_frame, ['lag', 'cohort', 'threshold']),
        ('first_events', events, ['lag', 'cohort', 'threshold', 'quarter']),
        ('fixed_gates', gate_frame, ['lag', 'cohort', 'threshold', 'ordering', 'variant', 'arm']),
    ):
        suffix = '.csv.gz' if name == 'first_events' else '.csv'
        expected = pd.read_csv(reference / (name + suffix), float_precision='round_trip',
                               parse_dates=['quarter'] if name == 'first_events' else None)
        aa = actual[expected.columns].sort_values(keys).reset_index(drop=True)
        bb = expected.sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(aa, bb, check_dtype=False, rtol=1e-13, atol=1e-13)
        comparisons.append(dict(table=name, rows=len(actual), exact_counts=True))
    stored_bounds = pd.read_csv(reference / 'calendar_bounds.csv', float_precision='round_trip')
    if not all_deadlines:
        stored_bounds = stored_bounds.query('score_bin == 10')
    keys = ['lag', 'threshold', 'ordering', 'score_bin']
    pd.testing.assert_frame_equal(bound_frame[stored_bounds.columns].sort_values(keys).reset_index(drop=True),
                                  stored_bounds.sort_values(keys).reset_index(drop=True),
                                  check_dtype=False, rtol=1e-13, atol=1e-13)
    for name, frame in (('independent_cohorts', cohort_frame),
                        ('independent_fixed_gates', gate_frame),
                        ('independent_coherent_bounds', bound_frame),
                        ('independent_exclusions', pd.DataFrame(exclusions))):
        frame.to_csv(out / f'{name}.csv', index=False)
    pd.DataFrame(witnesses).to_csv(out / 'coherent_witness_completions.csv.gz', index=False,
                                   compression={'method': 'gzip', 'mtime': 0})
    saved_witness_check = replay_saved_witnesses(out, prices, final_price, valid, minute)
    short_check = brute_force_dp_check()
    receipt = dict(source='Independent implementation; no imports from delivered analysis code',
                   original_bodies_authenticated=sources,
                   outcome_cutoff='2026-10-31 23:45:00 UTC',
                   original_comparisons=comparisons,
                   calendar_bounds_rows_exact=len(stored_bounds),
                   all_calendar_bounds_contain_coherent_sharp_intervals=True,
                   all_marginal_endpoints_equal_coherent_optima=bool(
                       np.allclose(bound_frame.lower_share, bound_frame.coherent_lower_share,
                                   rtol=0, atol=1e-15) and
                       np.allclose(bound_frame.upper_share, bound_frame.coherent_upper_share,
                                   rtol=0, atol=1e-15)),
                   full_calendar_endpoint_witnesses_replayed=2 * len(bound_frame),
                   quarter_paths_in_witness_replays=2 * len(bound_frame) * len(GRID),
                   compressed_uncertain_quarter_witness_rows=len(witnesses),
                   coupled_dynamic_program_check=short_check,
                   exported_witness_validation=saved_witness_check,
                   interpretation='Coherent sharp bounds for each threshold, clock and deadline separately, conditional on the nominal continuous-observation completion model. No joint attainability across different thresholds is claimed.',
                   elapsed_seconds=round(time.monotonic() - started, 2))
    (out / 'independent_timing_verification.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(bound_frame.query('lag == 0 and threshold == 100 and score_bin == 10').to_string(index=False))
    print(json.dumps(short_check, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--all-deadlines', action='store_true')
    args = parser.parse_args()
    repository = args.repository.resolve()
    output = args.output_dir.resolve()
    if output.is_relative_to(repository) and (
        output == repository or output.relative_to(repository).parts[0] != 'outputs'
    ):
        parser.error('Outputs inside the repository must be below outputs/.')
    main(repository, output, args.all_deadlines)
