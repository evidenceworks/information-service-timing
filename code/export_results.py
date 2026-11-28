"""Package the complete evaluation with readable paths and a study index."""
from pathlib import Path, PurePosixPath
import argparse
import csv
import hashlib
import io
import json
import os
import re
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[1]

# Computational filenames remain unchanged. These names apply only to the ZIP.
GROUPS = {
    'prices/original/results': ('prices/earlier_price', ''),
    'prices/current_reference': ('prices/matched_tasks', ''),
    'operational/categories': ('category_decisions', ''),
    'operational/scenes': ('alert_timing/price_screens', ''),
    'alert_timing': ('alert_timing/events', ''),
    'coherent_histories': ('calendar_bounds/coherent', ''),
    'gate_values': ('service_choices/gate_values', 'valuation_'),
    'event_histories': ('alert_timing/histories', 'event_history_'),
    'timing_rules': ('alert_timing/timing_rules', 'timing_baseline_'),
    'timing_stability': ('alert_timing/stability', 'timing_stability_'),
    'persistence': ('alert_timing/persistence', 'persistence_'),
    'early_gates': ('alert_timing/early_deadlines', 'early_'),
    'early_calendar': ('calendar_bounds/early_deadlines', 'early_calendar_'),
    'service_choices': ('service_choices', 'service_'),
    'service_calendar': ('calendar_bounds/services', 'service_calendar_'),
    'threshold_calendar': ('calendar_bounds/thresholds', 'threshold_calendar_'),
    'calendar_quality': ('calendar_bounds/data_quality', 'calendar_quality_'),
    'independent_checks': ('diagnostics/independent_checks', ''),
}

REFERENCE_GROUPS = {
    'operational/categories': 'extensions/operational/evaluation',
    'operational/scenes': 'extensions/scene_timing/results',
    'alert_timing': 'extensions/decision_timing/reference',
    'display_tables': 'extensions/decision_timing/reference_display',
    'coherent_histories': 'extensions/decision_timing/reference_coherent',
    'gate_values': 'extensions/decision_timing/reference_valuation',
    'event_histories': 'extensions/decision_timing/event_histories',
    'timing_rules': 'extensions/decision_timing/reference_timing_baseline',
    'timing_stability': 'extensions/decision_timing/reference_timing_stability',
    'persistence': 'extensions/decision_timing/reference_persistence',
    'early_gates': 'extensions/decision_timing/reference_early_deadline',
    'early_calendar': 'extensions/decision_timing/reference_early_calendar',
    'service_choices': 'extensions/decision_timing/reference_service_menu',
    'service_calendar': 'extensions/decision_timing/reference_service_calendar',
    'threshold_calendar': 'extensions/decision_timing/reference_threshold_calendar',
    'calendar_quality': 'extensions/calendar_quality/reference',
    'combined': 'extensions/calendar_quality/combined',
    'prices/current_reference': 'extensions/current_reference/reference',
    'prices/parser_sensitivity': 'extensions/parser_sensitivity/reference',
    'prices/retention_sensitivity': 'extensions/retention_sensitivity/reference',
    'prices/concentration_sensitivity': 'extensions/concentration_sensitivity/reference',
}

# Names used by the core evaluator for the corresponding reference tables.
CORE_REFERENCE_NAMES = {
    'policy_months': 'rich_policy_monthly', 'paired_new': 'rich_policy_contrasts',
    'availability': 'availability_monthly', 'fallback_outcomes': 'fallback_monthly',
    'age': 'forecast_age', 'mechanism': 'mechanism_levels',
    'mechanism_uncertainty': 'mechanism_intervals',
    'same_quarters_vintage': 'matched_forecast_vintages',
    'archive_frontier': 'historical_frontier',
    'archive_frontier_months': 'historical_frontier_monthly',
    'archive_influence': 'historical_frontier_influence',
    'joint_frontier_bands': 'historical_joint_bands',
    'acquisition_equal_budget': 'acquisition_comparisons',
    'acquisition_months': 'acquisition_monthly', 'physical_scores': 'physical_comparisons',
    'untrained_and_lookahead': 'historical_rules_and_later_vintage',
    'unused_may_timing': 'historical_projection',
}

CORE_DISPLAY_NAMES = {
    'Table_1_Populations.csv': 'populations.csv',
    'Table_2_Descriptive_Statistics.csv': 'descriptive_statistics.csv',
    'Table_3_Information_Configurations.csv': 'information_configurations.csv',
    'Table_4_Paired_Contrasts.csv': 'paired_contrasts.csv',
    'Table_5A_Prior_Threshold_Levels.csv': 'prior_threshold_levels.csv',
    'Table_5B_Prior_Threshold_Contrasts.csv': 'prior_threshold_contrasts.csv',
    'Figure_2_Paired_Gains.csv': 'Figure_S1_Paired_Gains.csv',
    'Figure_3_Historical_Interactions.csv': 'Figure_S2_Historical_Interactions.csv',
}

PATH_NAMES = {
    'display_tables/Table_4_Category_Screening.csv': 'category_decisions/Table_4_Category_Screening.csv',
    'display_tables/Table_5_Alert_Opportunity.csv': 'alert_timing/Table_5_Alert_Opportunity.csv',
    'display_tables/Table_S45_Deadline_Curve.csv': 'alert_timing/summaries/deadline_curve.csv',
    'display_tables/Table_S46_Calendar_Bounds.csv': 'calendar_bounds/summaries/calendar_bounds.csv',
    'display_tables/Table_S47_Fixed_Gates.csv': 'service_choices/gate_values/fixed_gates_summary.csv',
    'display_tables/Figure_Timing_Curve.csv': 'alert_timing/summaries/timing_curve.csv',
    'display_tables/Figure_Fixed_Gate_Frontier.csv': 'service_choices/gate_values/fixed_gate_frontier.csv',
    'display_tables/Definitions.json': 'diagnostics/display_tables/definitions.json',
    'coherent_histories/independent_coherent_bounds.csv': 'calendar_bounds/coherent/bounds.csv',
    'coherent_histories/independent_cohorts.csv': 'calendar_bounds/coherent/cohorts.csv',
    'coherent_histories/independent_exclusions.csv': 'calendar_bounds/coherent/exclusions.csv',
    'coherent_histories/independent_fixed_gates.csv': 'calendar_bounds/coherent/fixed_gates.csv',
    'coherent_histories/coherent_witness_completions.csv.gz': 'calendar_bounds/coherent/witness_completions.csv.gz',
    'coherent_histories/independent_timing_verification.json': 'calendar_bounds/coherent/verification.json',
    'early_calendar/early_calendar_certificate_receipt.json': 'calendar_bounds/early_deadlines/verification.json',
    'service_calendar/service_calendar_receipt.json': 'calendar_bounds/services/verification.json',
    'threshold_calendar/threshold_calendar_receipt.json': 'calendar_bounds/thresholds/verification.json',
    'calendar_quality/calendar_quality_receipt.json': 'calendar_bounds/data_quality/verification.json',
    'calendar_quality/calendar_quality_maxima.csv': 'calendar_bounds/data_quality/maximum_ratios.csv',
    'calendar_quality/table_s63.csv': 'calendar_bounds/data_quality/summary.csv',
    'calendar_quality/current_descriptive.csv': 'calendar_bounds/data_quality/descriptive_statistics.csv',
    'combined/combined_results.csv': 'calendar_bounds/data_quality/joint_sensitivity.csv',
    'event_histories/event_histories_2025_2026.csv.gz': 'alert_timing/histories/histories_2025_2026.csv.gz',
    'early_gates/Table_S57A_Deadline_Cohort.csv': 'alert_timing/early_deadlines/cohort_summary.csv',
    'early_gates/Table_S57B_Deadline_Training.csv': 'alert_timing/early_deadlines/training_summary.csv',
    'early_gates/Table_S58_Deadline_Policy_Gains.csv': 'alert_timing/early_deadlines/policy_gains.csv',
    'early_gates/Table_S59_Deadline_Contrasts_r20.csv': 'alert_timing/early_deadlines/contrasts_ratio20.csv',
    'service_choices/Table_S60_Service_Comparisons.csv': 'service_choices/comparison_summary.csv',
    'prices/parser_sensitivity/Table_S36_Parser_Sensitivity.csv': 'prices/parser_sensitivity/summary.csv',
}

FIGURES = {
    '1': 'Figure_1_Timing_Design', '2': 'Figure_2_Matched_Tasks',
    '3': 'Figure_3_Decision_Opportunity', '4': 'Figure_4_Service_Appraisal',
    'S1': 'Figure_S1_Paired_Gains', 'S2': 'Figure_S2_Historical_Interactions',
}
FIGURE_DATA = {
    '1': ['Figure_1_Source.csv'], '2': ['Figure_2_Source.csv'],
    '3A': ['Figure_3A_Source.csv'], '3B': ['Figure_3B_Source.csv'],
    '4A': ['Figure_4A_Source.csv'], '4B': ['Figure_4B_Source.csv'],
    '4': ['Figure_4_Quality_Source.csv'],
    'S1': ['Figure_S1_Source.csv'], 'S2': ['Figure_S2_Source.csv'],
}
FIT_METADATA = {'reference/prior_default_monthly.csv', 'reference/prior_roundtrip_monthly.csv'}
REPORT_NAMES = {'checks.csv', 'table_checks.csv', 'mask_checks.csv'}


def _safe_path(name):
    path = PurePosixPath(name)
    if (not name or path.is_absolute() or path.as_posix() != name or
            any(part in {'.', '..'} or part != part.strip() or part.endswith('.')
                or re.fullmatch(r'(?i)(con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?', part)
                for part in path.parts) or any(character in name for character in '\\:<>"|?*')
            or any(ord(character) < 32 for character in name)):
        raise ValueError('Unsafe output path: ' + name)
    return path


def _layout_path(name):
    """Return the readable archive path for an unchanged generated file."""
    path = _safe_path(name)
    if name in {'verification.json', 'source_revision.json'}:
        return name
    if name in PATH_NAMES:
        return PATH_NAMES[name]
    if path.suffix == '.log':
        relative = name.removeprefix('logs/').replace('prices/execution_logs/', 'prices/')
        return 'diagnostics/logs/' + relative
    group, basename = path.parent.as_posix(), path.name
    destination, prefix = GROUPS.get(group, (group, ''))
    if group == 'prices/original/results':
        basename = CORE_DISPLAY_NAMES.get(basename, CORE_REFERENCE_NAMES.get(path.stem, path.stem) + path.suffix)
    else:
        basename = basename.removeprefix(prefix) if prefix else basename
    mapped = (PurePosixPath(destination) / basename).as_posix()
    if path.suffix == '.json':
        if name in {'early_gates/early_calculator_metadata.json', 'early_gates/early_input_lineage.json'}:
            return mapped
        return mapped if mapped.startswith('diagnostics/') else 'diagnostics/' + mapped
    if path.name in REPORT_NAMES:
        return 'diagnostics/' + mapped
    return mapped


# Short display names for readers. The internal paths remain in results-index.csv.
SHORT_NAMES = {
    'alert_timing/Table_5_Alert_Opportunity.csv': 'alert_timing/Table-5.csv',
    'category_decisions/Table_4_Category_Screening.csv': 'category_decisions/Table-4.csv',
    'calendar_bounds/data_quality/descriptive_statistics.csv': 'prices/matched_tasks/descriptive-statistics.csv',
    'calendar_bounds/coherent/witness_completions.csv.gz': 'calendar_bounds/coherent/witnesses.csv.gz',
    'calendar_bounds/summaries/calendar_bounds.csv': 'calendar_bounds/summaries/bounds.csv',
    'diagnostics/independent_checks/independent_threshold_certificate_checks.csv': 'diagnostics/independent_checks/threshold-certificates.csv',
    'diagnostics/independent_checks/independent_threshold_checks.json': 'diagnostics/independent_checks/threshold-checks.json',
    'diagnostics/independent_checks/independent_service_checks.json': 'diagnostics/independent_checks/service-checks.json',
    'diagnostics/figures/figure_rendering.json': 'diagnostics/figures/rendering.json',
    'prices/earlier_price/Figure_S1_Paired_Gains.csv': 'prices/earlier_price/paired-gains.csv',
    'prices/earlier_price/Figure_S2_Historical_Interactions.csv': 'prices/earlier_price/historical-interactions.csv',
    'prices/earlier_price/historical_rules_and_later_vintage.csv': 'prices/earlier_price/rules-and-later-vintage.csv',
    'prices/earlier_price/current_price_common_cohort.csv': 'prices/earlier_price/current-price-cohort.csv',
    'prices/earlier_price/historical_frontier_influence.csv': 'prices/earlier_price/frontier-influence.csv',
    'prices/earlier_price/historical_frontier_monthly.csv': 'prices/earlier_price/frontier-monthly.csv',
    'prices/earlier_price/reference_substitution_context.csv': 'prices/earlier_price/substitution-context.csv',
    'prices/concentration_sensitivity/influential_day_exclusions.csv': 'prices/concentration_sensitivity/day-exclusions.csv',
    'prices/matched_tasks/extension_block_sensitivity.csv': 'prices/matched_tasks/block-sensitivity.csv',
    'prices/parser_sensitivity/parser_contrasts.csv': 'prices/parser_sensitivity/contrasts.csv',
    'prices/parser_sensitivity/parser_levels.csv': 'prices/parser_sensitivity/levels.csv',
    'prices/parser_sensitivity/parser_monthly_contrasts.csv': 'prices/parser_sensitivity/monthly-contrasts.csv',
    'prices/parser_sensitivity/parser_penalty_boundaries.csv': 'prices/parser_sensitivity/penalty-boundaries.csv',
    'prices/parser_sensitivity/parser_score_comparison.csv': 'prices/parser_sensitivity/score-comparison.csv',
    'prices/retention_sensitivity/budget_levels.csv': 'prices/retention_sensitivity/levels.csv',
    'prices/retention_sensitivity/budget_monthly.csv': 'prices/retention_sensitivity/monthly.csv',
    'diagnostics/logs/prices/target_specific_extension.log': 'diagnostics/logs/prices/matched-tasks.log',
    'diagnostics/logs/prices/extension_block_sensitivity.log': 'diagnostics/logs/prices/block-sensitivity.log',
    'diagnostics/logs/prices/core_result_contract.log': 'diagnostics/logs/prices/core-checks.log',
    'diagnostics/logs/prices/extension_result_contract.log': 'diagnostics/logs/prices/matched-task-checks.log',
    'alert_timing/early_deadlines/r20_logit_leave_month.csv': 'alert_timing/early_deadlines/logit-r20-month-omissions.csv',
    'alert_timing/early_deadlines/r20_logit_concentration.csv': 'alert_timing/early_deadlines/logit-r20-concentration.csv',
    'alert_timing/early_deadlines/r20_logit_monthly.csv': 'alert_timing/early_deadlines/logit-r20-monthly.csv',
}
SHORT_FOLDERS = {
    'additional_comparators': 'comparators',
    'concentration_sensitivity': 'concentration',
    'parser_sensitivity': 'parsing',
    'retention_sensitivity': 'retention',
}


def export_path(name):
    """Use concise names in the ZIP without renaming computational files."""
    mapped = _layout_path(name)
    if mapped.startswith('figures/'):
        for number, stem in FIGURES.items():
            if PurePosixPath(mapped).stem == stem:
                return 'figures/Figure-' + number + PurePosixPath(mapped).suffix
        if mapped == 'figures/Figure_4_Quality_Source.csv':
            return 'figures/Figure-4-quality.csv'
        match = re.fullmatch(r'figures/Figure_(S?\d+[AB]?)_Source\.csv', mapped)
        if match:
            return 'figures/Figure-' + match[1] + '-data.csv'
    mapped = SHORT_NAMES.get(mapped, mapped)
    mapped = '/'.join(SHORT_FOLDERS.get(part, part).replace('_', '-')
                      for part in PurePosixPath(mapped).parts)
    return _safe_path(mapped).as_posix()


def reference_path(name, repository):
    """Locate a generated file's reference, without copying reference data."""
    path = PurePosixPath(name)
    group, basename = path.parent.as_posix(), path.name
    if group == 'prices/original/results':
        candidate = 'reference/' + CORE_REFERENCE_NAMES.get(path.stem, path.stem) + path.suffix
    elif group == 'prices/additional_comparators':
        subgroup = 'status' if basename.startswith('status_') else 'product'
        candidate = 'extensions/additional_comparators/' + subgroup + '/' + basename
    elif group in REFERENCE_GROUPS:
        candidate = REFERENCE_GROUPS[group] + '/' + basename
    else:
        return ''
    return candidate if (repository / candidate).is_file() else ''


def _json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _csv(path):
    with path.open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source))


def _csv_bytes(rows, fields):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode('utf-8')


def _digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def _validate_full_run(repository, results):
    """Check full-run reports and output coverage before packaging."""
    summary = _json(results / 'verification.json')
    expected = {'status': 'PASS', 'reference_files': 171, 'result_rows': 1839686,
                'calendar_quality_settings': 168, 'inputs_unchanged': True,
                'new_model_fits': 0, 'prospective_protocol_executed': False}
    for key, value in expected.items():
        if summary.get(key) != value:
            raise ValueError('Complete evaluation required: ' + key)

    checked = {}
    comparisons = _json(results / 'table_comparisons.json')
    for group, tables in comparisons.items():
        actual_group = {'categories': 'operational/categories', 'matched_alerts': 'operational/scenes'}.get(group, group)
        for name, check in tables.items():
            if check['status'] != 'PASS':
                raise ValueError('Numerical comparison failed: ' + group + '/' + name)
            checked[actual_group + '/' + name] = int(check['rows'])
    if len(checked) != 99:
        raise ValueError('Incomplete nonprice comparisons')

    reverse = {reference: actual for actual, reference in CORE_REFERENCE_NAMES.items()}
    core = _csv(results / 'prices/original/results/table_checks.csv')
    if len(core) != 49 or any(row['status'] != 'PASS' for row in core):
        raise ValueError('Incomplete price comparisons')
    for row in core:
        stem = PurePosixPath(row['table']).stem
        checked['prices/original/results/' + reverse.get(stem, stem) + '.csv'] = int(row['rows'])
    for group, count in [('current_reference', 6), ('parser_sensitivity', 6),
                         ('retention_sensitivity', 2), ('concentration_sensitivity', 4),
                         ('additional_comparators', 5)]:
        receipt = _json(results / 'prices' / group / 'verification.json')
        tables = receipt.get('numeric_comparisons', receipt.get('comparisons', {}))
        if len(tables) != count:
            raise ValueError('Incomplete price comparisons: ' + group)
        for name, check in tables.items():
            filename = name if name.endswith('.csv') else name + '.csv'
            checked['prices/' + group + '/' + filename] = int(check['rows'])
    if len(checked) != 171 or sum(checked.values()) != 1839686:
        raise ValueError('Numerical coverage differs from the full evaluation')
    for name in checked:
        _safe_path(name)
        if not (results / name).is_file():
            raise ValueError('Verified result is missing: ' + name)

    # These reports contain assumptions, source hashes and independent checks.
    required_reports = [
        'coherent_histories/independent_timing_verification.json',
        'early_calendar/early_calendar_certificate_receipt.json',
        'service_calendar/service_calendar_receipt.json',
        'threshold_calendar/threshold_calendar_receipt.json',
        'calendar_quality/calendar_quality_receipt.json',
        'early_gates/early_input_lineage.json',
        'independent_checks/independent_service_checks.json',
        'independent_checks/independent_threshold_checks.json',
        'independent_checks/independent_threshold_certificate_checks.csv',
        'missing_history_check.json', 'opportunity_checks.json', 'deadline_checks.json',
    ]
    for name in required_reports:
        if not (results / name).is_file():
            raise ValueError('Verification evidence is missing: ' + name)
        if name.endswith('.json'):
            report = _json(results / name)
            if 'status' in report and report['status'] != 'PASS':
                raise ValueError('Verification report failed: ' + name)

    joint_path = results / 'combined/combined_results.csv'
    joint = _csv(joint_path)
    if len(joint) != 56 or any(row['joint'] != 'True' or row['same_as_quality_only'] != 'True' for row in joint):
        raise ValueError('Joint sensitivity is incomplete or failed')
    if _digest(joint_path) != _digest(repository / 'extensions/calendar_quality/combined/combined_results.csv'):
        raise ValueError('Joint sensitivity differs from its reference')

    rendering = _json(results / 'figures/figure_rendering.json')
    if set(rendering['figures']) != set(FIGURES) or rendering['models_fitted'] != 0:
        raise ValueError('All six figures are required')
    for stem in FIGURES.values():
        for extension in ('pdf', 'svg', 'png', 'tiff'):
            path = results / 'figures' / (stem + '.' + extension)
            if not path.is_file() or not path.stat().st_size:
                raise ValueError('Figure export is missing: ' + path.name)
    sources = [name for names in FIGURE_DATA.values() for name in names]
    if sum(len(_csv(results / 'figures' / name)) for name in sources) != 573:
        raise ValueError('Figure-source coverage differs')
    return checked


def _figure_paths(display, mapping):
    match = re.match(r'Figure (S?\d+)([AB])?', display)
    if not match:
        return [], []
    number, panel = match.groups()
    if number not in FIGURES:
        return [], []
    figures = [mapping['figures/' + FIGURES[number] + '.' + suffix]
               for suffix in ('pdf', 'svg', 'png', 'tiff')]
    key = number + (panel or '')
    source_names = FIGURE_DATA.get(key, [])
    if number in {'3', '4'} and not panel and ':' not in display:
        source_names = [name for key, names in FIGURE_DATA.items() if key.startswith(number) for name in names]
    return figures, [mapping['figures/' + name] for name in source_names]


def _study_index(repository, mapping, references):
    by_reference = {}
    for generated, reference in references.items():
        if reference:
            by_reference.setdefault(reference, []).append(mapping[generated])
    rows, citations = [], {name: {'Main': set(), 'Supplement': set(), 'Data S1': set()} for name in mapping.values()}
    sources = [(_csv(repository / 'documentation/article-index.csv'), False),
               (_csv(repository / 'documentation/supplement-index.csv'), True)]
    for records, supplement in sources:
        for source in records:
            document = 'Supplement' if supplement else source['document']
            display = source['display']
            section = source.get('section', '')
            source_files = [name.strip() for name in source['source_csv' if supplement else 'source_file'].split(';') if name.strip()]
            result_files, archived = [], []
            for name in source_files:
                _safe_path(name)
                result_files.extend(by_reference.get(name, []))
                # Colab downloads scientific inputs; prose and other repository-only
                # sources can be cited without adding them to the calculation inputs.
                if name not in by_reference or name in FIT_METADATA:
                    archived.append(name)
            figure_files, figure_data = _figure_paths(display, mapping)
            availability = ('generated results and repository sources' if archived and result_files else
                            'repository sources' if archived else 'generated results')
            notes = source.get('notes', '')
            if set(source_files) & FIT_METADATA:
                notes = (notes + ' Monthly evaluation files omit training metadata; those fields remain in the cited repository sources.').strip()
            label = display
            if supplement and re.fullmatch(r'S\d+[A-Z]?', label):
                label = 'Table ' + label
            if section:
                label = section + ('; ' + label if label and label != 'Supporting file' else '')
            for name in set(result_files + figure_files + figure_data):
                citations[name][document].add(label)
            rows.append({
                'document': document, 'section': section, 'display': display,
                'topic': source.get('topic', ''), 'availability': availability,
                'result_files': '; '.join(dict.fromkeys(result_files)),
                'figure_files': '; '.join(figure_files), 'figure_data_files': '; '.join(figure_data),
                'source_files': '; '.join(source_files), 'repository_only_sources': '; '.join(archived),
                'selection': source['source_filter' if supplement else 'selection'],
                'fields': source['metric' if supplement else 'fields'],
                'units': source.get('units', ''), 'population': source.get('population', ''),
                'result_status': source.get('result_status', ''), 'generator': source['generator'], 'notes': notes,
            })
    return rows, citations


def _kind(name, exported):
    path = PurePosixPath(name)
    if path.suffix == '.log':
        return 'log'
    if exported.startswith('figures/'):
        return 'figure data' if path.suffix == '.csv' else 'figure'
    if 'witness' in name or 'certificate' in name:
        return 'certificate'
    if path.name == 'source_revision.json' or 'lineage' in path.name:
        return 'provenance'
    if path.suffix == '.json' or path.name in REPORT_NAMES:
        return 'report'
    return 'numerical results'


ARCHIVE_README = """# Information-service timing: results

Open `study-index.csv` to find the article, supplementary and Data S1 results.
It lists the relevant files, selections and repository sources.

| Folder | Contents |
|---|---|
| `figures/` | Six figures and their numerical sources |
| `prices/` | Price screening and sensitivity results |
| `category-decisions/` | Category choices and comparisons |
| `alert-timing/` | Event histories, timing rules and persistence |
| `calendar-bounds/` | Bounds, witnesses and quality sensitivity |
| `service-choices/` | Service comparisons and cost frontiers |
| `diagnostics/` | Checks, logs and runtime information |

`verification.json` reports the numerical checks; `source-revision.json` identifies
the source revision. `results-index.csv` records each file's checksum and its
original computational path (`generated_file`).

Training records and historical results that are not regenerated remain in the
repository. The study index identifies these sources.
"""


def export_results(repository, results, output):
    """Write and verify a full results ZIP, then atomically replace its destination."""
    repository, results, output = (Path(path).resolve() for path in (repository, results, output))
    if output.is_relative_to(results):
        raise ValueError('Write the ZIP outside the results directory')
    paths = sorted(results.rglob('*'))
    if any(path.is_symlink() for path in paths):
        raise ValueError('Results must contain regular files, not symlinks')
    files = {path.relative_to(results).as_posix(): path for path in paths if path.is_file()}
    mapping = {name: export_path(name) for name in files}
    reserved = {'readme.md', 'results-index.csv', 'study-index.csv'}
    destinations = [name.casefold() for name in mapping.values()]
    if len(set(destinations)) != len(destinations) or reserved.intersection(destinations):
        raise ValueError('Archive paths collide, including case-insensitive names')
    for name in mapping.values():
        _safe_path(name)
    checked = _validate_full_run(repository, results)
    references = {name: reference_path(name, repository) for name in files}
    if any(not references[name] for name in checked):
        raise ValueError('A verified numerical result has no corresponding reference file')
    study, citations = _study_index(repository, mapping, references)
    inventory = []
    for name, path in files.items():
        exported, citation = mapping[name], citations[mapping[name]]
        inventory.append({'file': exported, 'kind': _kind(name, exported),
                          'article': '; '.join(sorted(citation['Main'])),
                          'supplement': '; '.join(sorted(citation['Supplement'])),
                          'data_s1': '; '.join(sorted(citation['Data S1'])),
                          'reference_file': references[name], 'generated_file': name,
                          'verified_numerical_rows': checked.get(name, ''),
                          'bytes': path.stat().st_size, 'sha256': _digest(path)})
    inventory.sort(key=lambda row: row['file'])
    additions = {
        'README.md': ARCHIVE_README.encode('utf-8'),
        'results-index.csv': _csv_bytes(inventory, list(inventory[0])),
        'study-index.csv': _csv_bytes(study, list(study[0])),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix='.' + output.name + '.', suffix='.tmp', dir=output.parent)
    os.close(descriptor)
    temporary = Path(temporary)
    try:
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for row in inventory:
                archive.write(files[row['generated_file']], row['file'])
            for name, content in additions.items():
                archive.writestr(name, content)
        with zipfile.ZipFile(temporary) as archive:
            if archive.testzip() is not None or len(archive.namelist()) != len(files) + len(additions):
                raise ValueError('Results archive is incomplete or damaged')
            for row in inventory:
                with archive.open(row['file']) as source:
                    if hashlib.file_digest(source, 'sha256').hexdigest() != row['sha256']:
                        raise ValueError('Archive content differs: ' + row['file'])
            for name, content in additions.items():
                if archive.read(name) != content:
                    raise ValueError('Archive index differs: ' + name)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return {'archive': str(output), 'generated_files': len(files),
            'archive_files': len(files) + len(additions), 'study_entries': len(study),
            'sha256': _digest(output)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository', type=Path, default=ROOT)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    arguments = parser.parse_args()
    result = export_results(arguments.repository, arguments.results, arguments.output)
    print('Results archive ready: ' + result['archive'], flush=True)
    print('Included ' + str(result['generated_files']) + ' generated files and ' +
          str(result['study_entries']) + ' study index entries.', flush=True)
