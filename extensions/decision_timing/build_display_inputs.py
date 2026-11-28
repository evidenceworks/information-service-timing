"""Build publication tables and figure inputs from reproduced category and first-event results.

The master runner supplies freshly evaluated category and timing directories.
Standalone defaults are relative to the repository, independent of the working
directory. No models, thresholds, outcomes or policy definitions are changed.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LABELS = {
    'distance': 'Distance to category threshold',
    'price_only': 'Price only',
    't8f0': 'Older local information',
    't8f10': 'Older local information and short forecast',
    't8full': 'Older local information and full forecast',
    't10f0': 'Current local information',
    't10f10': 'Current local information and short forecast',
    't10full': 'Current local information and full forecast',
}


def build(timing_results, category_results, out):
    out.mkdir(parents=True, exist_ok=True)
    levels = pd.read_csv(category_results / 'action_levels.csv')
    categories = levels.query(
        'variant=="default" and learner=="boost" and cohort=="matched" '
        'and policy=="rank70_triggers"'
    ).copy()
    categories.insert(0, 'configuration', categories.arm.map(LABELS))
    categories['incorrect_category'] = categories.false + categories.wrong
    categories['incorrect_category_pct'] = (
        100 * categories.incorrect_category / categories.active
    )
    categories[[
        'configuration', 'arm', 'n', 'proposed', 'active',
        'incorrect_category', 'incorrect_category_pct', 'correct', 'miss',
        'false', 'wrong',
    ]].to_csv(out / 'Table_4_Category_Screening.csv', index=False)

    cohorts = pd.read_csv(timing_results / 'cohorts.csv')
    bounds = pd.read_csv(timing_results / 'calendar_bounds.csv')
    curve = pd.read_csv(timing_results / 'deadline_curve.csv')
    table = cohorts.query(
        'lag==0 and cohort=="full_validated_predecessor"'
    ).copy()
    table['optimistic_pct'] = 100 * table.transient_open_ge10 / table.transient
    table['strict_pct'] = 100 * table.transient_open_gt10 / table.transient
    for ordering, prefix in [('score_first', 'optimistic'), ('event_first', 'strict')]:
        part = bounds.query(
            'lag==0 and score_bin==10 and ordering==@ordering'
        ).set_index('threshold')
        table[f'calendar_{prefix}_lower_pct'] = table.threshold.map(part.lower_share) * 100
        table[f'calendar_{prefix}_upper_pct'] = table.threshold.map(part.upper_share) * 100
    table['calendar_n'] = 29184
    table.to_csv(out / 'Table_5_Alert_Opportunity.csv', index=False)

    curve.query(
        'threshold==100 and cohort=="full_validated_predecessor"'
    ).to_csv(out / 'Table_S45_Deadline_Curve.csv', index=False)
    bounds.query('score_bin==10').to_csv(
        out / 'Table_S46_Calendar_Bounds.csv', index=False
    )
    curve.query(
        'lag==0 and threshold==100 and cohort=="full_validated_predecessor" '
        'and score_bin<=15'
    ).to_csv(out / 'Figure_Timing_Curve.csv', index=False)

    fixed = pd.read_csv(timing_results / 'fixed_gates.csv')
    fixed.query('lag==0 and threshold==100 and variant=="default"').to_csv(
        out / 'Table_S47_Fixed_Gates.csv', index=False
    )
    rows = []
    for row in fixed.query(
        'lag==0 and threshold==100 and variant=="default" '
        'and arm in ["raw","t10f0","t8f10","t8full"]'
    ).itertuples(index=False):
        for ratio in np.linspace(0, 30, 301):
            rows.append(dict(
                ordering=row.ordering,
                arm=row.arm,
                c_T_over_c_P=ratio,
                blocked_transient=row.blocked_transient,
                blocked_persistent=row.blocked_persistent,
                net_gain_in_c_P_units=ratio * row.blocked_transient - row.blocked_persistent,
                incremental_implementation_cost=0,
                break_even_c_T_over_c_P=row.break_even_F_over_M,
            ))
    pd.DataFrame(rows).to_csv(out / 'Figure_Fixed_Gate_Frontier.csv', index=False)

    definitions = {
        'Table_4_Category_Screening.csv':
            'Default boosted comparison at an equal monthly capacity: 5,853 accepted '
            'proposals in every row. Counts compare proposed categories with the '
            'final-price benchmark; they do not measure device outcomes.',
        'Table_5_Alert_Opportunity.csv':
            'All seven thresholds under the nominal clock, using 29,003 complete '
            'histories with the December predecessor. Calendar bounds concern all '
            '29,184 quarters. Zero is a downward threshold; all others are upward.',
        'Table_S45_Deadline_Curve.csv':
            'All deadline bins, both orderings and both lags, for the broad cohort '
            'with the December predecessor: 29,003 quarters at lag zero and 29,001 '
            'at lag one. Shares and interval endpoints are fractions. The 95% '
            'intervals use 12,000 pointwise conditional calendar-block resamples.',
        'Table_S46_Calendar_Bounds.csv':
            'All seven thresholds, both orderings and both lags at score bin ten. '
            'Nominal availability is minute 10 + lag. These are identification ranges, '
            'separate from confidence intervals. The independently generated '
            'coherent bounds and witnesses establish that both marginal endpoints '
            'equal attainable calendar optima in every released setting.',
        'Figure_Timing_Curve.csv':
            'Figure 3A input: broad nominal curve through bin fifteen, with both '
            'orderings and a denominator of 1,558 transient events. Bin fifteen '
            'has zero remaining first events under the quarter-closing rule. '
            'Figure 3B uses the complete-history counts and independent_coherent_bounds.csv.',
        'Table_S47_Fixed_Gates.csv':
            'Original matched cohort of 28,163 quarters, retained for comparison '
            'with the earlier alert replay. Prior-calibrated price-risk gates '
            'transfer to the 100 EUR/MWh event task. Seven architectures, raw '
            'forwarding and both orderings are included. The gates were not '
            'optimized for persistence. The preserved break_even_F_over_M field '
            'denotes c_T/c_P in the manuscript.',
        'Figure_Fixed_Gate_Frontier.csv':
            'Additional scenario input from the fixed suppression counts, '
            'relative to forwarding: c_P = 1, incremental cost = 0 and '
            '0 <= c_T/c_P <= 30. Penalties are assumed, not observed costs. '
            'Positive gain favors the gate. The forwarding line is zero.',
    }
    (out / 'Definitions.json').write_text(json.dumps(definitions, indent=2) + '\n')
    receipt = {p.name: len(pd.read_csv(p)) for p in sorted(out.glob('*.csv'))}
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository', type=Path, default=ROOT)
    parser.add_argument('--timing-results', type=Path)
    parser.add_argument('--category-results', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    repo = args.repository.resolve()
    timing = (args.timing_results or repo / 'outputs/decision_timing').resolve()
    category = (args.category_results or repo / 'extensions/operational/evaluation').resolve()
    output = (args.output or repo / 'outputs/decision_timing_display').resolve()
    if output.is_relative_to(repo) and (
        output == repo or output.relative_to(repo).parts[0] != 'outputs'
    ):
        parser.error('Outputs inside the repository must be below outputs/.')
    build(timing, category, output)
