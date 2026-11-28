"""Common rendering for the six article and supplementary figures.

All numerical inputs are released CSVs. Rendering never estimates a model,
changes a reference table or retrieves data. Source CSVs are copied or filtered
into the output directory so every plotted value can be inspected.
"""
from pathlib import Path
import argparse
import json
import os
import tempfile

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'timing_figures'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.transforms import blended_transform_factory
import numpy as np
import pandas as pd
from PIL import Image
import fitz

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE = '#245780', '#A84A1F'
STEMS = {
    '1': 'Figure_1_Timing_Design', '2': 'Figure_2_Matched_Tasks',
    '3': 'Figure_3_Decision_Opportunity', '4': 'Figure_4_Service_Appraisal',
    'S1': 'Figure_S1_Paired_Gains', 'S2': 'Figure_S2_Historical_Interactions'
}


def style():
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['Liberation Serif', 'DejaVu Serif'], 'font.size': 10,
        'axes.titlesize': 11, 'axes.labelsize': 10, 'legend.fontsize': 9,
        'svg.fonttype': 'none', 'pdf.fonttype': 42, 'axes.spines.top': False,
        'axes.spines.right': False, 'axes.linewidth': .7,
        'xtick.major.width': .7, 'ytick.major.width': .7,
        'axes.unicode_minus': True, 'mathtext.fontset': 'stix', 'svg.hashsalt': 'information-service-timing'})


def export(fig, out, number):
    """Export vector PDF/SVG, a readable PNG and a high-resolution TIFF."""
    out.mkdir(parents=True, exist_ok=True)
    stem = out / STEMS[number]
    fig.savefig(stem.with_suffix('.pdf'), metadata={
        'Creator': None, 'Producer': None, 'CreationDate': None,
        'ModDate': None, 'Title': None, 'Author': None})
    fig.savefig(stem.with_suffix('.svg'), metadata={'Creator': None, 'Date': None})
    fig.savefig(stem.with_suffix('.png'), dpi=350, metadata={'Software': None})
    plt.close(fig)
    svg = stem.with_suffix('.svg')
    svg.write_text(svg.read_text().replace('matplotlib.axis_', 'axis_'))
    dpi = 1200 if number == '4' else 1000
    with fitz.open(stem.with_suffix('.pdf')) as doc:
        pix = doc[0].get_pixmap(dpi=dpi, alpha=False)
        Image.frombytes('RGB', (pix.width, pix.height), pix.samples).save(
            stem.with_suffix('.tiff'), compression='tiff_lzw', dpi=(dpi, dpi))
    return stem


def figure1(root, out):
    d = pd.read_csv(root / 'extensions/current_reference/reference/pooled_levels.csv')
    d = d.loc[d.policy.eq('rank')]
    assert len(d) == 12 and d.n.nunique() == d.retained.nunique() == 1
    n, retained = int(d.n.iloc[0]), int(d.retained.iloc[0])
    d.to_csv(out / 'Figure_1_Source.csv', index=False)
    fig = plt.figure(figsize=(7.5, 5.3))
    ax = fig.add_axes([.025, .025, .95, .95]); ax.set(xlim=(0, 100), ylim=(0, 100)); ax.axis('off')
    ax.text(0, 98, 'A   Timing within each quarter', fontsize=12, va='top')
    ax.plot([5, 75], [82, 82], color='#222222', lw=1)
    for minute in (0, 8, 10, 15):
        x = 5 + 70 * minute / 15
        ax.plot([x, x], [80.7, 83.3], color='#222222', lw=1)
        ax.text(x, 79.5, str(minute), va='top', ha='center')
    ax.text(40, 74, 'Minutes from quarter start', ha='center')
    ax.annotate('Earlier indication $p_{i,8}$', xy=(5 + 70*8/15, 83.5),
        xytext=(17, 88), fontsize=10, arrowprops={'arrowstyle': '-|>', 'color': BLUE}, color=BLUE)
    ax.annotate('Current indication $p_{i,10}$\nand nominal decision deadline',
        xy=(5+70*10/15, 83.5), xytext=(53, 88), fontsize=9.5,
        arrowprops={'arrowstyle': '-|>', 'color': '#333333'})
    ax.annotate('', xy=(81, 82), xytext=(75, 82),
        arrowprops={'arrowstyle': '-|>', 'linestyle': '--', 'color': '#777777'})
    ax.add_patch(Rectangle((81, 78), 18, 8, facecolor='white', edgecolor='#777777', lw=.8))
    ax.text(90, 82, 'Validated price $y_i$\nobserved later', ha='center', va='center', fontsize=9)
    ax.text(0, 67, 'B   Six information configurations for each price task', fontsize=12)
    ax.text(62, 61, 'Official forecast calculation cutoff', ha='center')
    xs = [36, 61, 86]
    for x, lab in zip(xs, ['Absent', 'Before minute 8', 'Before minute 10']):
        ax.text(x, 56, lab, ha='center', fontsize=9.5)
    for y, t in [(48, 8), (39, 10)]:
        ax.text(1, y, f'Local data through\nminute {t}', va='center', fontsize=9.5)
        for x, f in zip(xs, [0, 8, 10]):
            ax.add_patch(Rectangle((x-11.3, y-3.6), 22.6, 7.2, facecolor='white', edgecolor='#777777', lw=.8))
            ax.text(x, y, f't{t}f{f}', ha='center', va='center', color=BLUE, fontsize=11)
    ax.text(1, 31.5, 't: local-data cutoff; f: strict forecast cutoff; f0: no forecast', fontsize=9)
    ax.text(0, 25.5, 'C   Two matched price tasks', fontsize=12)
    for x, t, name in [(1, 8, 'Earlier-price task'), (51, 10, 'Current-price task')]:
        ax.add_patch(Rectangle((x, 13), 48, 8.5, facecolor='white', edgecolor='#777777', lw=.8))
        ax.text(x+24, 18.7, name + f'  $|p_{{i,{t}}}-y_i|$', ha='center', fontsize=10)
        ax.text(x+24, 15, f'Minute-{t} price inputs fixed across all six cells', ha='center', fontsize=8.8)
    ax.text(1, 9, f'{n:,} shared quarters; identical training, calibration and test rows', fontsize=9)
    ax.text(1, 5.3, 'Models fitted separately by task and information configuration', fontsize=9)
    ax.text(1, 1.6, f'Monthly 70% retention: {retained:,} indications per configuration', fontsize=9)
    return fig


def left_labels(fig, ax, labels, margin_pt=10, gap_pt=12):
    """Align labels to a common left margin; reserve only their measured width."""
    ax.set_yticks(range(len(labels)), [''] * len(labels))
    ax.tick_params(axis='y', length=0)
    width_pt = fig.get_figwidth() * 72
    transform = blended_transform_factory(fig.transFigure, ax.transData)
    texts = [ax.text(margin_pt / width_pt, i, label, ha='left', va='center',
                     fontsize=plt.rcParams['ytick.labelsize'], transform=transform,
                     clip_on=False, multialignment='left') for i, label in enumerate(labels)]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    max_width = max(t.get_window_extent(renderer).width for t in texts) * 72 / fig.dpi
    fig.subplots_adjust(left=(margin_pt + max_width + gap_pt) / width_pt)
    ax.spines['left'].set_visible(False)


def figure2(root, out):
    d = pd.read_csv(root / 'extensions/current_reference/reference/paired_contrasts.csv', dtype={'target': str})
    keys = ['refresh_vs_augmentation', 'refresh_alone', 'add_old', 'add_current', 'interaction']
    d = d.loc[d.target.isin(['8', '10']) & d.policy.eq('rank') & d.metric.eq('mae') & d.contrast.isin(keys)].copy()
    assert len(d) == 10 and d.draws.eq(12000).all() and d.block.eq(7).all()
    d.to_csv(out / 'Figure_2_Source.csv', index=False)
    fig, ax = plt.subplots(figsize=(7.2, 4.1)); fig.subplots_adjust(left=.35, right=.98, bottom=.16, top=.82)
    for target, dy, color, marker, label in [('10', -.13, ORANGE, 's', 'Current-price task (minute 10)'),
            ('8', .13, BLUE, 'o', 'Earlier-price task (minute 8)')]:
        z = d.loc[d.target.eq(target)].set_index('contrast').loc[keys]
        ax.errorbar(z.estimate, np.arange(5)+dy, xerr=np.vstack([z.estimate-z.lo, z.hi-z.estimate]),
            fmt=marker, ms=5.5, capsize=3, lw=1.5, color=color, label=label)
    left_labels(fig, ax, ['Refresh versus\naugmentation', 'Refresh local\nmeasurements alone',
        'Add forecast to\nolder measurements', 'Add forecast to\ncurrent measurements',
        'Difference between\naddition gains'])
    ax.tick_params(axis='y', length=0, pad=10)
    ax.set(xlim=(-.22, 1.08), ylim=(4.45, -.45), xlabel='Reduction in retained MAE (EUR/MWh)')
    ax.set_xticks(np.arange(-.2, 1.1, .2)); ax.grid(axis='x', color='#DDDDDD', lw=.6)
    ax.axvline(0, color='#666666', ls='--', lw=.8); ax.spines['left'].set_visible(False)
    ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(0, 1.03), handlelength=2)
    return fig


def figure3(root, out):
    inp = root / 'extensions/decision_timing/reference'
    d = pd.read_csv(inp / 'deadline_curve.csv').query('lag==0 and cohort=="full_validated_predecessor" and threshold==100')
    c = pd.read_csv(inp / 'cohorts.csv').query('lag==0 and cohort=="full_validated_predecessor"').set_index('threshold')
    b = pd.read_csv(root / 'extensions/decision_timing/reference_coherent/independent_coherent_bounds.csv').query('lag==0 and ordering=="score_first" and score_bin==10').set_index('threshold')
    d.to_csv(out / 'Figure_3A_Source.csv', index=False)
    fig, axs = plt.subplots(1, 2, figsize=(8.25, 3.6), gridspec_kw={'width_ratios': [1.15, 1]})
    fig.subplots_adjust(left=.078, right=.985, bottom=.18, top=.84, wspace=.40)
    ax = axs[0]
    for order, label, color, ls in [('score_first', 'Gate before same-time event', BLUE, '-'),
            ('event_first', 'Event before same-time gate', '#555555', '--')]:
        s = d.loc[d.ordering.eq(order)].sort_values('score_bin')
        ax.plot(s.score_bin, 100*s.remaining_share, label=label, color=color, lw=1.6, ls=ls)
        if order == 'score_first':
            ax.fill_between(s.score_bin, 100*s.lo_block7, 100*s.hi_block7, color=BLUE, alpha=.14, linewidth=0)
    v = d.query('ordering=="score_first" and score_bin==10').iloc[0]
    ax.scatter([10], [100*v.remaining_share], c=ORANGE, s=25, zorder=5)
    ax.annotate(f'{100*v.remaining_share:.2f}%', (10, 100*v.remaining_share), xytext=(9, 22),
        fontsize=10, color=ORANGE, arrowprops={'arrowstyle': '-', 'color': ORANGE, 'lw': .7})
    ax.set(xlim=(1, 15), ylim=(0, 102), xticks=[1, 2, 5, 8, 10, 12, 15], yticks=[0, 25, 50, 75, 100],
        xlabel='Nominal availability minute', ylabel='Transient alerts still open (%)')
    ax.set_title('A   Opportunity at 100 EUR/MWh', loc='left', pad=22)
    ax.text(0, 1.025, 'Shading: pointwise 95% interval for gate first', transform=ax.transAxes, fontsize=8.3)
    ax.grid(axis='y', color='#DDDDDD', lw=.55); ax.legend(frameon=False, loc='upper right', fontsize=8.1)
    ax = axs[1]; source = []
    for i, t in enumerate([0, 100, 150, 200, 300, 500, 1000]):
        color = ORANGE if t == 100 else '#6A6A6A'
        lo, hi = 100*b.loc[t, ['coherent_lower_share', 'coherent_upper_share']]
        point = 100*c.loc[t, 'transient_open_ge10']/c.loc[t, 'transient']
        ax.plot([lo, hi], [i, i], color=color, lw=2); ax.plot([lo, hi], [i, i], '|', color=color, ms=8)
        ax.scatter([point], [i], c=color, s=25, zorder=4)
        source.append(dict(threshold=t, complete_history_share_percent=point,
            calendar_lower_percent=lo, calendar_upper_percent=hi))
    pd.DataFrame(source).to_csv(out / 'Figure_3B_Source.csv', index=False)
    ax.set(yticks=range(7), yticklabels=['0 (down)', '100', '150', '200', '300', '500', '1,000'],
        xlim=(-1, 100), xticks=[0, 25, 50, 75, 100], xlabel='Transient alerts still open (%)',
        ylabel='Alert threshold (EUR/MWh)')
    ax.set_title('B   Minute-10 opportunity', loc='left', pad=22)
    ax.text(0, 1.025, 'Archived signs fixed; bounds are not confidence intervals', transform=ax.transAxes, fontsize=8.1)
    ax.invert_yaxis(); ax.grid(axis='x', color='#DDDDDD', lw=.55)
    ax.text(.98, .96, 'Dot: complete histories\nLine: full-calendar bounds', transform=ax.transAxes,
        ha='right', va='top', fontsize=8.7, color='#444444')
    return fig


def figure4(root, out):
    d = pd.read_csv(root / 'extensions/decision_timing/reference_threshold_calendar/threshold_calendar_bounds.csv')
    fig, axs = plt.subplots(2, 1, figsize=(7, 6.2), gridspec_kw={'height_ratios': [1, 1.15]})
    fig.subplots_adjust(left=.16, right=.97, top=.91, bottom=.13, hspace=.63)
    fig.text(.16, .975, 'Archived threshold signs fixed', fontsize=11, weight='bold', va='top')
    colors = {5: BLUE, 10: ORANGE}; r = np.linspace(1, 4, 121); source = []
    ax = axs[0]
    for deadline in (5, 10):
        for ordering, ls, label in [('score_first', '-', 'gate first'), ('event_first', '--', 'event first')]:
            z = d.query('threshold==100 and receipt_lag==0 and input_cutoff==@deadline and ordering==@ordering').iloc[0]
            values = z.maximum_persistent - r*z.minimum_early_transient
            ax.plot(r, values, color=colors[deadline], ls=ls, lw=1.5, label=f'Minute {deadline}, {label}')
            ax.plot(z.exclusion_ratio, 0, 'o' if deadline == 5 else 's', color=colors[deadline], ms=4)
            source.extend(dict(deadline=deadline, ordering=ordering, ratio=x, ceiling=y) for x, y in zip(r, values))
    pd.DataFrame(source).to_csv(out / 'Figure_4A_Source.csv', index=False)
    ax.axhline(0, color='#555555', lw=.9); ax.axhspan(-2500, 0, facecolor='#EEF1F3', zorder=-2)
    ax.set(xlim=(1, 4), ylim=(-2500, 2700), xlabel='Transient-to-persistent penalty ratio', ylabel='Maximum gain over withdrawal')
    ax.set_title('A   Full-calendar ceiling at 100 EUR/MWh', loc='left', pad=10)
    ax.legend(frameon=False, loc='upper right', handlelength=2.5, fontsize=8.5)
    ax.text(1.04, -2180, 'Negative values exclude every gate at that deadline', fontsize=8.5, color='#444444')
    ax = axs[1]; source = []
    for i, t in enumerate([0, 100, 150, 200, 300, 500, 1000]):
        for deadline, dy, marker in [(5, -.15, 'o'), (10, .15, 's')]:
            s = d.query('threshold==@t and input_cutoff==@deadline'); lo, hi = s.exclusion_ratio.min(), s.exclusion_ratio.max()
            y = i+dy; ax.plot([lo, hi], [y, y], color=colors[deadline], lw=1.8)
            ax.plot(lo, y, '|', color=colors[deadline], ms=5)
            ax.plot(hi, y, marker, color=colors[deadline], ms=4, label=f'Minute-{deadline} inputs' if i == 0 else None)
            ax.text(hi+.055, y, f'{hi:.3f}', va='center', ha='left', fontsize=8.5, color=colors[deadline])
            source.append(dict(threshold=t, input_cutoff=deadline, minimum_exclusion_ratio=lo, maximum_exclusion_ratio=hi))
    pd.DataFrame(source).to_csv(out / 'Figure_4B_Source.csv', index=False)
    ax.set_yticks(range(7), ['0 (down)', '100', '150', '200', '300', '500', '1,000']); ax.invert_yaxis()
    ax.set(xlim=(.45, 3.4), xticks=[.5, 1, 1.5, 2, 2.5, 3],
        xlabel='Exclusion boundary for the penalty ratio', ylabel='Alert threshold (EUR/MWh)')
    ax.axvline(1, color='#AAAAAA', lw=.8, ls=':', zorder=-1)
    ax.set_title('B   Exclusion boundaries across all seven thresholds', loc='left', pad=12)
    ax.legend(frameon=False, loc='lower right', fontsize=8.7)
    fig.text(.16, .047, 'Segments span two receipt clocks and two event orderings, not uncertainty intervals.', fontsize=8.4)
    quality = pd.read_csv(root / 'extensions/calendar_quality/reference/calendar_quality_maxima.csv')
    selected = quality.query('scenario=="DataIssue_unresolved" and input_cutoff==10')
    selected.to_csv(out / 'Figure_4_Quality_Source.csv', index=False)
    largest = selected.exclusion_ratio.max()
    fig.text(.16, .021, f'With DataIssue signs unresolved, the largest minute-10 boundary is {largest:.3f} (Table S22).', fontsize=8.4)
    return fig


def figure_s1(root, out):
    d = pd.read_csv(root / 'reference/Figure_2_Paired_Gains.csv').set_index('contrast')
    keys = ['add_stale', 'add_fresh', 'interaction', 'update_interaction', 'local_refresh_no_forecast', 'local_refresh_vs_forecast']
    d = d.loc[keys]; d.to_csv(out / 'Figure_S1_Source.csv')
    assert d.bootstrap_draws.eq(12000).all() and d.block.eq(7).all()
    fig, ax = plt.subplots(figsize=(7.1, 4.05)); fig.subplots_adjust(left=.36, right=.98, bottom=.16, top=.96)
    ax.errorbar(d.estimate, np.arange(6), xerr=np.vstack([d.estimate-d.CI95_lower, d.CI95_upper-d.estimate]),
        fmt='o', color=BLUE, capsize=3, lw=1.5, ms=5)
    left_labels(fig, ax, ['Add forecast: minute-8\nlocal data, $G_8$', 'Add forecast: minute-10\nlocal data, $G_{10}$',
        'Difference between\naddition gains, $I$', 'Difference between\nupdate gains, $U$',
        'Refresh local\nmeasurements alone', 'Refresh versus\naugmentation'])
    ax.tick_params(axis='y', length=0, pad=10); ax.spines['left'].set_visible(False)
    ax.set(xlim=(-.12, 1.04), ylim=(5.5, -.5), xlabel='Reduction in retained MAE (EUR/MWh)')
    ax.set_xticks([-.1, 0, .2, .4, .6, .8, 1]); ax.grid(axis='x', color='#DDDDDD', lw=.6)
    ax.axvline(0, color='#666666', ls='--', lw=.8)
    return fig


def figure_s2(root, out):
    d = pd.read_csv(root / 'reference/Figure_3_Historical_Interactions.csv').sort_values('year')
    assert d.metric.eq('rank70').all() and len(d) == 3
    d.to_csv(out / 'Figure_S2_Source.csv', index=False)
    fig, ax = plt.subplots(figsize=(7.1, 3.05)); fig.subplots_adjust(left=.30, right=.98, bottom=.19, top=.82)
    for lo, hi, dy, color, marker, label in [('lo_7', 'hi_7', -.12, BLUE, 'o', 'Seven-day blocks'),
            ('lo_month', 'hi_month', .12, ORANGE, 's', 'Whole months')]:
        ax.errorbar(d.interaction, np.arange(3)+dy,
            xerr=np.vstack([d.interaction-d[lo], d[hi]-d.interaction]), fmt=marker,
            markerfacecolor=color if marker == 'o' else 'white', color=color, capsize=3, lw=1.5, ms=5, label=label)
    labels = [f'{str(row.period).strip()}\n{row.months} months; {row.n:,} quarters' for row in d.itertuples()]
    left_labels(fig, ax, labels)
    ax.set(xlim=(-.07, 1.4), ylim=(2.45, -.45), xticks=[0, .3, .6, .9, 1.2],
        xlabel='Difference between addition gains, $I$ (EUR/MWh)')
    ax.grid(axis='x', color='#DDDDDD', lw=.6); ax.axvline(0, color='#666666', ls='--', lw=.8)
    ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(0, 1.04), ncol=2, handlelength=1.8)
    return fig


RENDERERS = {'1': figure1, '2': figure2, '3': figure3, '4': figure4, 'S1': figure_s1, 'S2': figure_s2}


def main(number=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository', type=Path, default=ROOT)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/figures')
    args = parser.parse_args(); root, out = args.repository.resolve(), args.output_dir.resolve()
    if out == root or (out.is_relative_to(root) and out.relative_to(root).parts[0] != 'outputs'):
        parser.error('Outputs inside the repository must be under outputs/')
    out.mkdir(parents=True, exist_ok=True); style()
    for key in [number] if number else RENDERERS:
        fig = RENDERERS[key](root, out); print(export(fig, out, key), flush=True)
    (out / 'figure_rendering.json').write_text(json.dumps({
        'figures': [number] if number else list(RENDERERS), 'models_fitted': 0,
        'outcome_end': '2026-10-31', 'vector_formats': ['PDF', 'SVG'],
        'tiff_dpi': {'4': 1200, 'other_figures': 1000}, 'png_dpi': 350,
        'environment': {'matplotlib': matplotlib.__version__, 'pandas': pd.__version__,
                        'numpy': np.__version__, 'PyMuPDF': fitz.__version__}}, indent=2)+'\n')
