"""Reproduce the article and supplementary numerical results from archived inputs."""
from pathlib import Path
import argparse
import json
import os
import platform
import sys
import time
import zipfile
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'code'))
import numpy as np
import pandas as pd
from integrity import digest, verify_release
from result_checks import calculator_events, compare_receipt, compare_tables
from execution import Analysis, enable_termination_cleanup, run_analyses
TIMING = ROOT / 'extensions/decision_timing'
QUALITY = ROOT / 'extensions/calendar_quality'
PERSISTENCE_INPUTS = {'persistence_predictions.csv.gz', 'persistence_fit_windows.csv', 'persistence_training_events.csv.gz'}
EARLY_INPUTS = {'early_predictions.csv.gz', 'early_fit_windows.csv', 'early_training_events.csv.gz'}

def reproduce(output, refit=False, rebuild_panel=False, workers=None):
    started = time.monotonic()
    scope = 'all' if rebuild_panel else 'evaluation'
    source_count = verify_release(ROOT, scope)
    source_digest = digest(ROOT / 'checksums.sha256')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Choose an empty output directory')
    output.mkdir(parents=True, exist_ok=True)
    logs = output / 'logs'
    logs.mkdir()
    comparisons = {}

    def compare(group, reference, excluded=()):
        comparisons[group] = compare_tables(output / group, reference, excluded)

    def receipt(group, name, reference, ignored=()):
        compare_receipt(output / group / name, reference / name, ignored)
    event_file = output / 'event_histories/event_histories_2025_2026.csv.gz'
    predictions = output / 'persistence' if refit else TIMING / 'reference_persistence'
    persistence_fitting = ['--fit'] if refit else ['--predictions-dir', predictions]
    early_fitting = ['--fit'] if refit else ['--predictions-dir', TIMING / 'reference_early_deadline']
    analyses = []

    def check_prices():
        with zipfile.ZipFile(output / 'prices.zip') as archive:
            if archive.testzip():
                raise ValueError('Price result archive is damaged')
            price = json.loads(archive.read('combined_summary.json'))
            archive.extractall(output / 'prices')
        (output / 'prices.zip').unlink()
        if (price['total_reference_tables'], price['total_reference_rows']) != (72, 16366):
            raise ValueError('Unexpected price-analysis coverage')
    analyses.append(Analysis('prices', 'Price screening', (ROOT / 'code/price_pipeline.py', '--output', output / 'prices.zip'), (), check_prices))

    def check_categories():
        comparisons['categories'] = compare_tables(output / 'operational/categories', ROOT / 'extensions/operational/evaluation')
        comparisons['matched_alerts'] = compare_tables(output / 'operational/scenes', ROOT / 'extensions/scene_timing/results')
        old = json.loads((ROOT / 'extensions/operational/evaluation/verification.json').read_text())
        new = json.loads((output / 'operational/categories/verification.json').read_text())
        for key in ('checks', 'fits', 'cohorts', 'bootstrap_draws', 'simultaneous_family', 'all_actions_rebuilt', 'completed_logit_action_checks'):
            if old[key] != new[key]:
                raise ValueError('Category evaluation differs: ' + key)
    analyses.append(Analysis('categories', 'Category decisions', (ROOT / 'code/operational_pipeline.py', output / 'operational'), (), check_categories))

    def check_alert_timing():
        compare('alert_timing', TIMING / 'reference')
        receipt('alert_timing', 'verification.json', TIMING / 'reference')
    analyses.append(Analysis('alert_timing', 'Alert timing', (TIMING / 'reproduce.py', '--repository', ROOT, '--output', output / 'alert_timing'), (), check_alert_timing))

    def check_missing_histories():
        compare_receipt(output / 'missing_history_check.json', TIMING / 'reference/missing_history_bound_check.json')
    analyses.append(Analysis('missing_histories', 'Missing-history bounds', (TIMING / 'check_missing_history_bounds.py', '--output', output / 'missing_history_check.json'), (), check_missing_histories))

    def check_display_tables():
        compare('display_tables', TIMING / 'reference_display')
        receipt('display_tables', 'Definitions.json', TIMING / 'reference_display')
    analyses.append(Analysis('display_tables', 'Article tables', (TIMING / 'build_display_inputs.py', '--repository', ROOT, '--timing-results', output / 'alert_timing', '--category-results', output / 'operational/categories', '--output', output / 'display_tables'), ('categories', 'alert_timing'), check_display_tables))

    def check_coherent_histories():
        compare('coherent_histories', TIMING / 'reference_coherent')
        receipt('coherent_histories', 'independent_timing_verification.json', TIMING / 'reference_coherent', ('elapsed_seconds',))
    analyses.append(Analysis('coherent_histories', 'Coherent-history bounds', (TIMING / 'verify_coherent_bounds.py', '--repository', ROOT, '--output-dir', output / 'coherent_histories', '--all-deadlines'), (), check_coherent_histories))

    def check_gate_values():
        compare('gate_values', TIMING / 'reference_valuation')
        receipt('gate_values', 'valuation_verification.json', TIMING / 'reference_valuation')
    analyses.append(Analysis('gate_values', 'Value of earlier information', (TIMING / 'valuation_frontier.py', '--reference', output / 'alert_timing', '--output', output / 'gate_values'), ('alert_timing',), check_gate_values))

    def check_event_histories():
        compare('event_histories', TIMING / 'event_histories')
        receipt('event_histories', 'event_history_verification.json', TIMING / 'event_histories')
        fit_record = json.loads((TIMING / 'reference_persistence/persistence_fit_receipt.json').read_text())
        for key, path in [('source_panel_sha256', ROOT / 'data/quarters.csv.gz'), ('event_histories_sha256', event_file), ('prediction_sha256', TIMING / 'reference_persistence/persistence_predictions.csv.gz')]:
            if fit_record[key] != digest(path):
                raise ValueError('Persistence input differs: ' + key)
        if fit_record['fits'] != 280 or fit_record['max_outcome'] != '2026-10-31':
            raise ValueError('Unexpected persistence fitting record')
    analyses.append(Analysis('event_histories', 'Event histories', (TIMING / 'build_event_histories.py', '--repository', ROOT, '--output', output / 'event_histories'), (), check_event_histories))

    def check_timing_rules():
        compare('timing_rules', TIMING / 'reference_timing_baseline')
        receipt('timing_rules', 'timing_baseline_verification.json', TIMING / 'reference_timing_baseline')
    analyses.append(Analysis('timing_rules', 'Timing rules', (TIMING / 'build_timing_baseline.py', '--repository', ROOT, '--output', output / 'timing_rules'), (), check_timing_rules))

    def check_timing_stability():
        compare('timing_stability', TIMING / 'reference_timing_stability')
        receipt('timing_stability', 'timing_stability_verification.json', TIMING / 'reference_timing_stability')
    analyses.append(Analysis('timing_stability', 'Timing stability', (TIMING / 'timing_baseline_stability.py', '--source', output / 'timing_rules', '--histories', output / 'event_histories', '--output', output / 'timing_stability'), ('timing_rules', 'event_histories'), check_timing_stability))

    def check_persistence():
        receipt('persistence', 'persistence_evaluation_receipt.json', TIMING / 'reference_persistence')
    analyses.append(Analysis('persistence', 'Persistence forecasts', (TIMING / 'persistence_check.py', '--repository', ROOT, '--events', event_file, '--output', output / 'persistence', *persistence_fitting), ('event_histories',), check_persistence))

    def check_persistence_comparisons():
        receipt('persistence', 'persistence_broad_verification.json', TIMING / 'reference_persistence')
        calculator_events(output / 'persistence', predictions)
        compare('persistence', TIMING / 'reference_persistence', () if refit else PERSISTENCE_INPUTS)
    analyses.append(Analysis('persistence_comparisons', 'Persistence comparisons', (TIMING / 'persistence_baseline_simultaneous.py', '--predictions', output / 'persistence', '--histories', event_file, '--output', output / 'persistence'), ('persistence',), check_persistence_comparisons))

    def check_opportunity_bound():
        compare_receipt(output / 'opportunity_checks.json', TIMING / 'reference_timing_baseline/timing_opportunity_theorem_checks.json')
    analyses.append(Analysis('opportunity_bound', 'Opportunity bounds', (TIMING / 'check_opportunity_theorem.py', '--output', output / 'opportunity_checks.json'), (), check_opportunity_bound))

    def check_early_gates():
        compare('early_gates', TIMING / 'reference_early_deadline', () if refit else EARLY_INPUTS)
        receipt('early_gates', 'early_evaluation_receipt.json', TIMING / 'reference_early_deadline', ('seconds', 'input_sha256') if refit else ('seconds',))
    analyses.append(Analysis('early_gates', 'Earlier deadlines', (TIMING / 'early_deadline.py', '--repository', ROOT, '--output-dir', output / 'early_gates', *early_fitting), (), check_early_gates))

    def check_early_calendar():
        compare('early_calendar', TIMING / 'reference_early_calendar')
        receipt('early_calendar', 'early_calendar_certificate_receipt.json', TIMING / 'reference_early_calendar')
    analyses.append(Analysis('early_calendar', 'Earlier-deadline calendar bounds', (TIMING / 'early_calendar_certificate.py', '--repository', ROOT, '--output-dir', output / 'early_calendar'), (), check_early_calendar))
    analyses.append(Analysis('deadline_bound', 'Deadline bounds', (TIMING / 'check_deadline_envelope.py', '--output', output / 'deadline_checks.json'), (), None))

    def check_service_choices():
        compare('service_choices', TIMING / 'reference_service_menu')
        receipt('service_choices', 'service_menu_receipt.json', TIMING / 'reference_service_menu', ('seconds',))
    analyses.append(Analysis('service_choices', 'Service choices', (TIMING / 'service_menu.py', '--repository', ROOT, '--output-dir', output / 'service_choices'), (), check_service_choices))

    def check_service_calendar():
        compare('service_calendar', TIMING / 'reference_service_calendar')
        receipt('service_calendar', 'service_calendar_receipt.json', TIMING / 'reference_service_calendar', ('seconds',))
    analyses.append(Analysis('service_calendar', 'Service calendar bounds', (TIMING / 'service_calendar.py', '--repository', ROOT, '--output-dir', output / 'service_calendar'), (), check_service_calendar))
    analyses.append(Analysis('service_comparison_checks', 'Service comparison checks', (TIMING / 'check_service_comparison.py', '--repository', ROOT, '--output-dir', output / 'independent_checks'), (), None))

    def check_threshold_calendar():
        compare('threshold_calendar', TIMING / 'reference_threshold_calendar')
        receipt('threshold_calendar', 'threshold_calendar_receipt.json', TIMING / 'reference_threshold_calendar', ('seconds',))
    analyses.append(Analysis('threshold_calendar', 'Threshold calendar bounds', (TIMING / 'threshold_calendar.py', '--repository', ROOT, '--output-dir', output / 'threshold_calendar'), (), check_threshold_calendar))
    analyses.append(Analysis('threshold_checks', 'Threshold certificate checks', (TIMING / 'check_threshold_calendar.py', '--repository', ROOT, '--reference', output / 'threshold_calendar', '--output-dir', output / 'independent_checks'), ('threshold_calendar',), None))
    analyses.append(Analysis('calendar_quality', 'Calendar quality', (QUALITY / 'calendar_quality.py', '--repository', ROOT, '--output-dir', output / 'calendar_quality'), (), None))
    analyses.append(Analysis('current_descriptive', 'Descriptive statistics', (QUALITY / 'current_descriptive.py', '--repository', ROOT, '--output', output / 'calendar_quality/current_descriptive.csv'), ('calendar_quality',), None))

    def check_quality_display():
        compare('calendar_quality', QUALITY / 'reference')
        for reference in (QUALITY / 'reference').iterdir():
            # Floating-point descriptive statistics use the unchanged numerical comparison above.
            if reference.name == 'current_descriptive.csv':
                continue
            if (output / 'calendar_quality' / reference.name).read_bytes() != reference.read_bytes():
                raise ValueError('Calendar quality output differs: ' + reference.name)
    analyses.append(Analysis('quality_display', 'Calendar-quality table', (QUALITY / 'calendar_quality_display.py', '--input', output / 'calendar_quality/calendar_quality_maxima.csv', '--output', output / 'calendar_quality/table_s63.csv'), ('calendar_quality', 'current_descriptive'), check_quality_display))
    if rebuild_panel:
        analyses.append(Analysis('source_reconstruction', 'Source reconstruction', (ROOT / 'extensions/source_access/reconstruct_from_snapshots.py', '--months', '2025-01:2026-10', '--output-dir', output / 'source_reconstruction')))
    steps, parallel_workers = run_analyses(analyses, logs, ROOT, workers)
    comparisons = dict(sorted(comparisons.items()))
    if refit:
        receipt('persistence', 'persistence_fit_receipt.json', TIMING / 'reference_persistence', ('seconds',))
        receipt('early_gates', 'early_fit_receipt.json', TIMING / 'reference_early_deadline', ('seconds', 'plan_sha256', 'input_sha256'))
    if verify_release(ROOT, scope) != source_count or digest(ROOT / 'checksums.sha256') != source_digest:
        raise ValueError('Scientific inputs changed during evaluation')
    counts = {group: {'files': len(tables), 'rows': sum((t['rows'] for t in tables.values()))} for group, tables in comparisons.items()}
    counts['prices'] = {'files': 72, 'rows': 16366}
    total_files = sum((x['files'] for x in counts.values()))
    total_rows = sum((x['rows'] for x in counts.values()))
    if not refit and (total_files, total_rows) != (171, 1839686):
        raise ValueError('Unexpected total coverage: ' + str((total_files, total_rows)))
    summary = {'status': 'PASS', 'reference_files': total_files, 'result_rows': total_rows, 'analyses': counts, 'calendar_quality_settings': 168, 'maximum_nonprice_table_difference': max((t['maximum_absolute_difference'] for group in comparisons.values() for t in group.values())), 'scientific_files_verified': source_count, 'inputs_unchanged': True, 'new_model_fits': 440 if refit else 0, 'source_panel_rebuilt': rebuild_panel, 'outcome_end': '2026-10-31', 'prospective_protocol_executed': False, 'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__}, 'seconds': round(time.monotonic() - started, 3), 'steps': steps, 'parallel_workers': parallel_workers}
    (output / 'table_comparisons.json').write_text(json.dumps(comparisons, indent=2) + '\n')
    (output / 'verification.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({k: summary[k] for k in ('status', 'reference_files', 'result_rows', 'seconds')}, indent=2))
    return summary
if __name__ == '__main__':
    enable_termination_cleanup()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/results')
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--all-sources', action='store_true', help='Also verify source archives used only for panel reconstruction')
    parser.add_argument('--rebuild-panel', action='store_true', help='Reconstruct the 2025–2026 panel from archived source bodies')
    parser.add_argument('--refit-persistence', action='store_true', help='Refit the 440 persistence models using requirements-refit.txt')
    parser.add_argument('--workers', type=int, help='Maximum concurrent analyses; also limited by available CPU and memory')
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.is_relative_to(ROOT) and (output == ROOT or output.relative_to(ROOT).parts[0] != 'outputs'):
        parser.error('Repository outputs must be under outputs/')
    if args.verify_only:
        print('Verified', verify_release(ROOT, 'all' if args.all_sources else 'evaluation'), 'scientific files')
    else:
        reproduce(output, args.refit_persistence, args.rebuild_panel, args.workers)
