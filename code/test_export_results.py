"""Tests for readable result exports and lossless archive creation."""
from pathlib import Path
import csv
import hashlib
import io
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock
import zipfile

from export_results import export_path, export_results, _validate_full_run


ROOT = Path(__file__).resolve().parents[1]
RESULTS_FIXTURE = os.environ.get('TIMING_TEST_RESULTS')


def rows(archive, name):
    return list(csv.DictReader(io.StringIO(archive.read(name).decode('utf-8'))))


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.repository = self.directory / 'repository'
        self.results = self.directory / 'results'
        self.output = self.directory / 'information_service_results.zip'
        self.results.mkdir()
        self.repository.mkdir()
        files = {
            'prices/current_reference/paired_contrasts.csv': b'contrast,estimate\nrefresh,0.3270498454992188\n',
            'logs/prices.log': b'Price screening\nComplete\n',
            'source_revision.json': b'{"commit": "recorded commit"}\n',
            'notebook_run.json': b'{"seconds": 42.5}\n',
            'early_gates/early_input_lineage.json': b'{"historical_path": "unchanged"}\n',
        }
        for name, content in files.items():
            path = self.results / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        for name in ['extensions/current_reference/reference/paired_contrasts.csv',
                     'reference/historical_native_budget_levels.csv']:
            path = self.repository / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('value\n1\n', encoding='utf-8')
        documentation = self.repository / 'documentation'
        documentation.mkdir()
        (documentation / 'article-index.csv').write_text(
            'document,display,source_file,selection,fields,units,generator,notes\n'
            'Main,Table 3,extensions/current_reference/reference/paired_contrasts.csv,policy=rank,estimate,EUR/MWh,evaluator,\n',
            encoding='utf-8')
        (documentation / 'supplement-index.csv').write_text(
            'topic,section,display,source_csv,source_filter,population,metric,result_status,generator\n'
            'Historical levels,S8.4,,reference/historical_native_budget_levels.csv,all,28 455,MAE,archived,documented export\n'
            'Source rights,S9,Source licenses,third-party.md,all,sources,licenses,provenance,license notices\n',
            encoding='utf-8')

    def package_fixture(self):
        # These small fixtures test packaging, not the scientific evaluation.
        with mock.patch('export_results._validate_full_run', return_value={}):
            return export_results(self.repository, self.results, self.output)

    def test_bytes_and_citations_survive_reorganization(self):
        result = self.package_fixture()
        self.assertEqual(result['generated_files'], 5)
        with zipfile.ZipFile(self.output) as archive:
            self.assertIsNone(archive.testzip())
            inventory = rows(archive, 'results-index.csv')
            self.assertEqual(len(inventory), 5)
            for row in inventory:
                content = (self.results / row['generated_file']).read_bytes()
                self.assertEqual(archive.read(row['file']), content)
                self.assertEqual(row['sha256'], hashlib.sha256(content).hexdigest())
            indexed = {row['generated_file']: row for row in inventory}
            self.assertEqual(indexed['prices/current_reference/paired_contrasts.csv']['article'], 'Table 3')
            self.assertEqual(indexed['source_revision.json']['file'], 'source-revision.json')
            self.assertEqual(indexed['notebook_run.json']['file'], 'diagnostics/notebook-run.json')
            study = rows(archive, 'study-index.csv')
            self.assertEqual(study[0]['result_files'], 'prices/matched-tasks/paired-contrasts.csv')
            self.assertEqual(study[1]['availability'], 'repository sources')
            self.assertEqual(study[1]['result_files'], '')
            self.assertNotIn('reference/historical_native_budget_levels.csv', archive.namelist())
            self.assertEqual(study[2]['repository_only_sources'], 'third-party.md')
            self.assertFalse((self.repository / 'third-party.md').exists())

    def test_incomplete_evaluation_never_creates_archive(self):
        (self.results / 'verification.json').write_text(json.dumps({
            'status': 'PASS', 'reference_files': 170, 'result_rows': 1839686}), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Complete evaluation required'):
            export_results(self.repository, self.results, self.output)
        self.assertFalse(self.output.exists())

    def test_failed_write_is_atomic(self):
        self.output.write_bytes(b'previous archive')
        with mock.patch('export_results._validate_full_run', return_value={}), \
                mock.patch('export_results.zipfile.ZipFile.write', side_effect=OSError('disk full')):
            with self.assertRaisesRegex(OSError, 'disk full'):
                export_results(self.repository, self.results, self.output)
        self.assertEqual(self.output.read_bytes(), b'previous archive')
        self.assertFalse(list(self.directory.glob('.information_service_results.zip.*.tmp')))

    def test_case_collisions_and_symlinks_are_rejected(self):
        (self.results / 'Report.csv').write_text('value\n1\n', encoding='utf-8')
        (self.results / 'report.csv').write_text('value\n2\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'case-insensitive'):
            self.package_fixture()
        (self.results / 'report.csv').unlink()
        (self.results / 'link.csv').symlink_to('Report.csv')
        with self.assertRaisesRegex(ValueError, 'symlinks'):
            self.package_fixture()

    def test_current_and_earlier_display_numbers_stay_distinct(self):
        self.assertEqual(export_path('prices/original/results/Figure_2_Paired_Gains.csv'),
                         'prices/earlier-price/paired-gains.csv')
        self.assertEqual(export_path('prices/original/results/Figure_3_Historical_Interactions.csv'),
                         'prices/earlier-price/historical-interactions.csv')
        self.assertEqual(export_path('figures/Figure_2_Matched_Tasks.pdf'),
                         'figures/Figure-2.pdf')
        self.assertEqual(export_path('prices/original/results/Table_2_Descriptive_Statistics.csv'),
                         'prices/earlier-price/descriptive-statistics.csv')
        self.assertNotEqual(export_path('prices/original/results/Table_4_Paired_Contrasts.csv'),
                            export_path('display_tables/Table_4_Category_Screening.csv'))

    def test_short_names_preserve_distinct_result_types(self):
        expected = {
            'figures/Figure_4_Service_Appraisal.tiff': 'figures/Figure-4.tiff',
            'figures/Figure_4_Quality_Source.csv': 'figures/Figure-4-quality.csv',
            'figures/Figure_3A_Source.csv': 'figures/Figure-3A-data.csv',
            'independent_checks/independent_threshold_certificate_checks.csv':
                'diagnostics/independent-checks/threshold-certificates.csv',
            'calendar_quality/current_descriptive.csv': 'prices/matched-tasks/descriptive-statistics.csv',
            'combined/combined_results.csv': 'calendar-bounds/data-quality/joint-sensitivity.csv',
        }
        for source, output in expected.items():
            with self.subTest(source=source):
                self.assertEqual(export_path(source), output)
        self.assertEqual(len(set(expected.values())), len(expected))

    def test_normalized_name_collision_is_rejected(self):
        (self.results / 'a_b.csv').write_text('value\n1\n', encoding='utf-8')
        (self.results / 'a-b.csv').write_text('value\n2\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'case-insensitive'):
            self.package_fixture()

    def test_export_paths_work_on_windows_and_cannot_escape_archive(self):
        for name in ('../data.csv', '/data.csv', 'a/../b.csv', 'a\\b.csv',
                     'C:/data.csv', 'a//b.csv', 'folder/CON.txt', 'a/b.csv ', 'a/b.csv.'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                export_path(name)


@unittest.skipUnless(RESULTS_FIXTURE, 'Set TIMING_TEST_RESULTS to an existing complete run for archive integration tests')
class CompleteRunTests(unittest.TestCase):
    def test_full_output_inventory_and_study_links(self):
        source = Path(RESULTS_FIXTURE)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'information_service_results.zip'
            result = export_results(ROOT, source, output)
            originals = {path.relative_to(source).as_posix(): path for path in source.rglob('*') if path.is_file()}
            with zipfile.ZipFile(output) as archive:
                inventory = rows(archive, 'results-index.csv')
                self.assertEqual({row['generated_file'] for row in inventory}, set(originals))
                self.assertEqual(len(inventory), len(originals))
                self.assertTrue(all('_' not in row['file'] for row in inventory))
                self.assertTrue(all(len(Path(row['file']).name) <= 30 for row in inventory))
                self.assertEqual(result['archive_files'], len(originals) + 3)
                self.assertEqual(sum(bool(row['verified_numerical_rows']) for row in inventory), 171)
                self.assertEqual(sum(int(row['verified_numerical_rows'] or 0) for row in inventory), 1839686)
                for row in inventory:
                    self.assertEqual(archive.read(row['file']), originals[row['generated_file']].read_bytes())
                indexed = {row['generated_file']: row for row in inventory}
                self.assertIn('Table S12', indexed['prices/additional_comparators/status_contrasts.csv']['supplement'])
                self.assertIn('Figure S1', indexed['prices/original/results/Figure_2_Paired_Gains.csv']['supplement'])
                study = rows(archive, 'study-index.csv')
                self.assertEqual(len(study), 136)
                for row in study:
                    for column in ('result_files', 'figure_files', 'figure_data_files'):
                        for path in filter(None, row[column].split('; ')):
                            self.assertIn(path, archive.namelist())
                table2 = next(row for row in study if row['document'] == 'Main' and row['display'] == 'Table 2')
                self.assertEqual(table2['result_files'], 'prices/matched-tasks/descriptive-statistics.csv')
                training = [row for row in study if 'prior_default_monthly.csv' in row['source_files']]
                self.assertTrue(training)
                self.assertTrue(all(row['repository_only_sources'] for row in training))
                historical = next(row for row in study if 'historical_native_budget_levels.csv' in row['source_files'])
                self.assertIn('reference/historical_native_budget_levels.csv', historical['repository_only_sources'])

    def test_missing_table_or_certificate_blocks_export(self):
        with tempfile.TemporaryDirectory() as directory:
            results = Path(directory) / 'results'
            shutil.copytree(RESULTS_FIXTURE, results)
            for name in ['calendar_quality/current_descriptive.csv',
                         'coherent_histories/independent_timing_verification.json',
                         'figures/Figure_4_Service_Appraisal.tiff']:
                path = results / name
                content = path.read_bytes()
                path.unlink()
                with self.subTest(name=name), self.assertRaises((ValueError, FileNotFoundError)):
                    _validate_full_run(ROOT, results)
                path.write_bytes(content)


if __name__ == '__main__':
    unittest.main()
