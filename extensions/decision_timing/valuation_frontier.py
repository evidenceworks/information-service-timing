"""Exact valuation frontiers for the previously evaluated, fixed alert gates.

No fitting or future observations. All original threshold, clock, ordering and
parser settings are retained. The frontier sets incremental costs to zero;
unequal costs enter the general comparison given in the accompanying notes.
"""
from pathlib import Path
from fractions import Fraction
import argparse
import hashlib
import json
import math
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
KEYS = ['lag', 'threshold', 'ordering', 'variant']


def winners(lines, ratio):
    values = {arm: a * ratio - b for arm, (a, b) in lines.items()}
    best = max(values.values())
    return tuple(arm for arm, value in values.items() if value == best), best


def exact_frontier(lines):
    cuts = {Fraction(0)}
    items = list(lines.items())
    for i, (_, (a, b)) in enumerate(items):
        for _, (c, d) in items[i + 1:]:
            if a != c:
                r = Fraction(b - d, a - c)
                if r > 0:
                    cuts.add(r)
    cuts = sorted(cuts)
    segments = []
    for i, low in enumerate(cuts):
        high = cuts[i + 1] if i + 1 < len(cuts) else None
        probe = (low + high) / 2 if high is not None else low + 1
        arms, _ = winners(lines, probe)
        if segments and segments[-1]['arms'] == arms:
            segments[-1]['high'] = high
        else:
            segments.append(dict(low=low, high=high, arms=arms))
    boundaries = []
    for point in [segments[0]['low']] + [s['high'] for s in segments[:-1]]:
        arms, gain = winners(lines, point)
        boundaries.append(dict(point=point, arms=arms, gain=gain))
    return segments, boundaries


def run(reference, output):
    output.mkdir(parents=True, exist_ok=True)
    gates = pd.read_csv(reference / 'fixed_gates.csv')
    cohorts = pd.read_csv(reference / 'cohorts.csv')
    events = pd.read_csv(reference / 'first_events.csv.gz')
    segments_out, boundaries_out, decomposition = [], [], []
    evaluations = 0
    context_count = 0
    for key, frame in gates.groupby(KEYS, sort=True):
        context = dict(zip(KEYS, key))
        lag, threshold, ordering, variant = key
        assert len(frame) == 8 and frame.arm.nunique() == 8
        assert frame.n.nunique() == frame.events.nunique() == frame.transient.nunique() == 1
        lines = {row.arm: (int(row.blocked_transient), int(row.blocked_persistent))
                 for row in frame.itertuples()}
        assert lines['raw'] == (0, 0)
        segments, boundaries = exact_frontier(lines)
        for number, segment in enumerate(segments, 1):
            low, high = segment['low'], segment['high']
            arm = segment['arms'][0]
            a, b = lines[arm]
            segments_out.append({**context, 'segment': number,
                'ratio_lower': float(low), 'ratio_upper': float(high) if high is not None else None,
                'lower_exact': str(low), 'upper_exact': str(high) if high is not None else 'infinity',
                'best_arms': ';'.join(segment['arms']), 'blocked_transient': a,
                'blocked_persistent': b, 'n': int(frame.iloc[0]['n']),
                'incremental_cost': 0, 'endpoint_rule': 'Open intervals; ties are in valuation_boundaries.csv'})
            # At both finite endpoints every reported maximizer must remain a
            # maximizer. For an infinite segment its slope must be maximal.
            assert all(x in winners(lines, low)[0] for x in segment['arms'])
            if high is not None:
                assert all(x in winners(lines, high)[0] for x in segment['arms'])
            else:
                assert a == max(x[0] for x in lines.values())
        for boundary in boundaries:
            boundaries_out.append({**context, 'ratio': float(boundary['point']),
                'ratio_exact': str(boundary['point']),
                'best_arms': ';'.join(boundary['arms']),
                'net_gain_in_persistent_penalty_units': float(boundary['gain']),
                'gain_exact': str(boundary['gain']), 'incremental_cost': 0})
        # Independent brute-force loss comparisons at a fixed rational grid
        # and immediately on either side of every retained boundary.
        probes = [Fraction(i, 10) for i in range(1001)]
        probes += [Fraction(1000), Fraction(1000000)]
        for boundary in boundaries:
            r = boundary['point']
            probes += [r, r + Fraction(1, 1000000)]
            if r > 0:
                probes.append(r - Fraction(1, 1000000))
        for r in probes:
            direct_losses = {arm: b - a * r for arm, (a, b) in lines.items()}
            minimum = min(direct_losses.values())
            actual = {arm for arm, value in direct_losses.items() if value == minimum}
            exact_boundary = [b for b in boundaries if b['point'] == r]
            if exact_boundary:
                predicted = set(exact_boundary[0]['arms'])
            else:
                active = next(s for s in segments if s['low'] < r and
                              (s['high'] is None or r < s['high']))
                predicted = set(active['arms'])
            assert predicted == actual, (context, r, predicted, actual)
            evaluations += 1
        matched = cohorts.query('lag == @lag and threshold == @threshold and cohort == "matched"').iloc[0]
        select = events.query('lag == @lag and threshold == @threshold and cohort == "matched"')
        open_events = select[select.first_bin.ge(10) if ordering == 'score_first' else select.first_bin.gt(10)]
        open_transient = int((open_events.persistent == 0).sum())
        open_persistent = int((open_events.persistent == 1).sum())
        total_transient = int(matched.transient)
        for row in frame.itertuples():
            bt, bp = int(row.blocked_transient), int(row.blocked_persistent)
            assert 0 <= bt <= open_transient and 0 <= bp <= open_persistent
            opportunity = open_transient / total_transient if total_transient else None
            conditional = bt / open_transient if open_transient else None
            overall = bt / total_transient if total_transient else None
            if conditional is not None:
                assert math.isclose(opportunity * conditional, overall, abs_tol=1e-15)
            decomposition.append({**context, 'arm': row.arm, 'n': int(row.n),
                'all_transient': total_transient, 'open_transient': open_transient,
                'open_persistent': open_persistent, 'blocked_transient': bt,
                'blocked_persistent': bp, 'opportunity_share': opportunity,
                'conditional_transient_suppression': conditional,
                'overall_transient_suppression': overall,
                'conditional_persistent_suppression': bp / open_persistent if open_persistent else None})
        context_count += 1
    frames = {
        'valuation_frontier.csv': pd.DataFrame(segments_out),
        'valuation_boundaries.csv': pd.DataFrame(boundaries_out),
        'opportunity_decomposition.csv': pd.DataFrame(decomposition),
    }
    for name, frame in frames.items():
        frame.to_csv(output / name, index=False)
    receipt = {
        'status': 'PASS', 'contexts': context_count, 'gates_per_context': 8,
        'rows': {name: len(frame) for name, frame in frames.items()},
        'brute_force_loss_comparisons': evaluations,
        'arithmetic': 'Exact rational line intersections; integer event counts',
        'scope': 'Historical fixed actions, all original clocks/thresholds/orderings/parsers; zero incremental costs for the frontier; no refitting or new outcomes',
        'input_sha256': {name: hashlib.sha256((reference / name).read_bytes()).hexdigest()
                         for name in ('fixed_gates.csv', 'cohorts.csv', 'first_events.csv.gz')},
    }
    (output / 'valuation_verification.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, default=ROOT / 'extensions/decision_timing/reference')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.reference.resolve(), args.output.resolve())
