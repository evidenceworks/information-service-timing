"""Ensure failed notebook runs cannot expose a previous or partial results ZIP."""
from contextlib import redirect_stdout
from pathlib import Path
import io
import json
import subprocess
import tempfile
import unittest
from unittest import mock
import zipfile

from notebook_runtime import run_notebook


class NotebookArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.repository = self.directory / 'repository'
        self.repository.mkdir()
        (self.repository / 'requirements-figures.txt').write_text('example==1.0\n', encoding='utf-8')
        (self.repository / 'checksums.sha256').write_text('fixture manifest\n', encoding='utf-8')
        self.workspace = self.directory / 'run'
        self.archive = self.directory / 'information_service_results.zip'
        self.archive.write_bytes(b'archive from an earlier run')
        self.messages = io.StringIO()
        self.stages = []
        self.failure_stage = None
        self.interruption_stage = None
        self.processes = []

    def process(self, command, **kwargs):
        # Expensive calculations and package installation are never run here.
        self.assertFalse(self.archive.exists(), 'The previous ZIP must be removed before any subprocess starts')
        if 'unittest' in command:
            stage = 'tests'
        else:
            stage = Path(command[2]).name
        self.stages.append(stage)
        if stage == 'reproduce.py':
            results = self.workspace / 'results'
            results.mkdir()
            (results / 'verification.json').write_text(
                json.dumps({'status': 'PASS', 'parallel_workers': 2}), encoding='utf-8')
        returncode = 1 if stage == self.failure_stage else 0
        process = mock.Mock(returncode=returncode)
        process.poll.return_value = returncode
        if stage == self.interruption_stage:
            process.poll.side_effect = KeyboardInterrupt
        if returncode and kwargs['stdout'] is not None:
            kwargs['stdout'].write('Example failure details\n')
            kwargs['stdout'].flush()
        self.processes.append(process)
        return process

    def run_fixture(self, exporter):
        with mock.patch('notebook_runtime.installed_version', return_value='1.0'), \
                mock.patch('notebook_runtime.subprocess.Popen', side_effect=self.process), \
                mock.patch('notebook_runtime.terminate_process') as terminate, \
                mock.patch('notebook_runtime.export_results', side_effect=exporter) as export, \
                redirect_stdout(self.messages):
            self.terminate = terminate
            self.export = export
            return run_notebook(self.repository, self.workspace, self.archive,
                                'evidenceworks/information-service-timing', 'a' * 40,
                                download_seconds=1.25)

    def assert_no_success(self):
        self.assertFalse(self.archive.exists())
        self.assertNotIn('Verified: 171 numerical files', self.messages.getvalue())
        self.assertNotIn('Results archive:', self.messages.getvalue())

    def test_failed_tests_remove_previous_archive(self):
        self.failure_stage = 'tests'
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_fixture(mock.Mock())
        self.assert_no_success()
        self.assertEqual(self.stages, ['tests'])
        self.assertIn('Example failure details', self.messages.getvalue())
        self.export.assert_not_called()
        self.terminate.assert_called_once_with(self.processes[-1], timeout=15)

    def test_failed_science_stops_before_export(self):
        self.failure_stage = 'reproduce.py'
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_fixture(mock.Mock())
        self.assert_no_success()
        self.assertEqual(self.stages, ['tests', 'reproduce.py'])
        self.export.assert_not_called()
        self.terminate.assert_called_once_with(self.processes[-1], timeout=15)

    def test_interruption_removes_archive_and_stops_process_group(self):
        self.interruption_stage = 'reproduce.py'
        with self.assertRaises(KeyboardInterrupt):
            self.run_fixture(mock.Mock())
        self.assert_no_success()
        self.export.assert_not_called()
        self.terminate.assert_called_once_with(self.processes[-1], timeout=15)

    def test_packaging_failure_removes_partial_archive(self):
        def failed_export(repository, results, archive):
            self.assertFalse(archive.exists())
            self.assertNotIn('Verified: 171 numerical files', self.messages.getvalue())
            archive.write_bytes(b'incomplete archive')
            raise OSError('Example export failure')

        with self.assertRaisesRegex(OSError, 'Example export failure'):
            self.run_fixture(failed_export)
        self.assert_no_success()
        self.assertEqual(self.stages, ['tests', 'reproduce.py', 'combined_check.py', 'generate_figures.py'])
        self.export.assert_called_once()

    def test_success_is_announced_only_after_export(self):
        def successful_export(repository, results, archive):
            self.assertFalse(archive.exists())
            self.assertNotIn('Verified: 171 numerical files', self.messages.getvalue())
            self.assertEqual(self.stages, ['tests', 'reproduce.py', 'combined_check.py', 'generate_figures.py'])
            timing = json.loads((results / 'notebook_run.json').read_text())
            self.assertEqual(timing['source_download_seconds'], 1.25)
            self.assertEqual(timing['parallel_workers'], 2)
            self.assertEqual(len(timing['stages']), 4)
            source = json.loads((results / 'source_revision.json').read_text())
            self.assertEqual(source['commit'], 'a' * 40)
            self.assertEqual(len(source['scientific_manifest_sha256']), 64)
            self.assertEqual(len(list((results / 'notebook_logs').glob('*.log'))), 3)
            with zipfile.ZipFile(archive, 'w') as output:
                output.writestr('verification.json', '{"status":"PASS"}\n')
            return {'archive': str(archive), 'status': 'PASS'}

        result = self.run_fixture(successful_export)
        self.assertEqual(result['archive'], str(self.archive))
        self.assertTrue(self.archive.is_file())
        with zipfile.ZipFile(self.archive) as archive:
            self.assertIsNone(archive.testzip())
        self.assertIn('Verified: 171 numerical files', self.messages.getvalue())
        self.assertIn('Results archive: ' + str(self.archive), self.messages.getvalue())
        self.export.assert_called_once()
        self.terminate.assert_not_called()

    def test_reused_workspace_cannot_leave_a_previous_download(self):
        results = self.workspace / 'results'
        results.mkdir(parents=True)
        (results / 'old.csv').write_text('old result\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'fresh workspace'):
            self.run_fixture(mock.Mock())
        self.assert_no_success()
        self.assertEqual(self.stages, [])
        self.export.assert_not_called()


if __name__ == '__main__':
    unittest.main()
