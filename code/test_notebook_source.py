"""Test notebook source selection and downloads without accessing the network."""
import ast
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
from urllib.parse import parse_qs, urlparse


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'notebooks/reproduce.ipynb'
OWNER = 'evidenceworks/information-service-timing'
HEAD, HISTORICAL = 'a' * 40, 'b' * 40


def source_functions():
    notebook = json.loads(NOTEBOOK.read_text(encoding='utf-8'))
    source = next(''.join(cell['source']) for cell in notebook['cells']
                  if cell['cell_type'] == 'code' and 'def resolve_source(' in ''.join(cell['source']))
    module = ast.parse(source)
    safe = ast.Module(body=[node for node in module.body
                           if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef))], type_ignores=[])
    namespace = {'__name__': 'notebook_source_functions'}
    exec(compile(safe, 'notebooks/reproduce.ipynb:source functions', 'exec'), namespace)
    return namespace


def manifest(entries):
    return ''.join(hashlib.sha256(content).hexdigest() + '  ' + name + '\n'
                   for name, content in entries.items()).encode('utf-8')


@unittest.skipUnless(NOTEBOOK.is_file(), 'Notebook source checks require a complete checkout')
class NotebookSourceTests(unittest.TestCase):
    def setUp(self):
        self.namespace = source_functions()
        self.body = manifest({'data/sample.csv': b'value\n1\n'})
        self.expected = hashlib.sha256(self.body).hexdigest()
        self.messages = io.StringIO()

    def resolve(self, reader, revision=None):
        resolver = mock.Mock(return_value=HEAD)
        with mock.patch.dict(self.namespace, {'read_url': reader, 'resolve_commit': resolver}), \
                redirect_stdout(self.messages):
            result = self.namespace['resolve_source'](OWNER, self.expected, revision)
        return result, resolver

    def test_matching_main_uses_one_manifest_and_no_history(self):
        reader = mock.Mock(return_value=self.body)
        result, resolver = self.resolve(reader)
        self.assertEqual(result, (HEAD, self.body))
        resolver.assert_called_once_with(OWNER)
        reader.assert_called_once_with(f'https://raw.githubusercontent.com/{OWNER}/{HEAD}/checksums.sha256')

    def test_later_main_finds_the_historical_scientific_version(self):
        urls = []

        def read(url):
            urls.append(url)
            if url.startswith('https://api.github.com/'):
                query = parse_qs(urlparse(url).query)
                self.assertEqual(query['sha'], [HEAD])
                self.assertEqual(query['path'], ['checksums.sha256'])
                return json.dumps([{'sha': HEAD}, {'sha': HISTORICAL}]).encode()
            return self.body if HISTORICAL in url else b'later scientific manifest\n'

        result, _ = self.resolve(read)
        self.assertEqual(result, (HISTORICAL, self.body))
        self.assertEqual(sum(HEAD + '/checksums.sha256' in url for url in urls), 1)
        self.assertEqual(len(urls), 3)

    def test_explicit_mismatch_never_falls_back_to_main_or_history(self):
        reader = mock.Mock(return_value=b'different scientific manifest\n')
        resolver = mock.Mock(side_effect=AssertionError('An explicit revision must not resolve main'))
        with mock.patch.dict(self.namespace, {'read_url': reader, 'resolve_commit': resolver}), \
                self.assertRaisesRegex(ValueError, 'requested commit differs'):
            self.namespace['resolve_source'](OWNER, self.expected, HISTORICAL)
        resolver.assert_not_called()
        reader.assert_called_once_with(f'https://raw.githubusercontent.com/{OWNER}/{HISTORICAL}/checksums.sha256')

    def test_matching_explicit_revision_does_not_resolve_main(self):
        reader = mock.Mock(return_value=self.body)
        result, resolver = self.resolve(reader, HISTORICAL)
        self.assertEqual(result, (HISTORICAL, self.body))
        resolver.assert_not_called()

    def test_missing_historical_version_fails(self):
        def read(url):
            if url.startswith('https://api.github.com/'):
                return json.dumps([{'sha': HEAD}, {'sha': HISTORICAL}]).encode()
            return b'a different manifest\n'

        with self.assertRaisesRegex(ValueError, 'was not found'):
            self.resolve(read)

    def test_history_pagination_keeps_the_same_resolved_ancestry(self):
        pages = []

        def read(url):
            if url.startswith('https://api.github.com/'):
                query = parse_qs(urlparse(url).query)
                self.assertEqual(query['sha'], [HEAD])
                page = int(query['page'][0])
                pages.append(page)
                records = [{'sha': f'{number:040x}'} for number in range(1, 101)] if page == 1 else [{'sha': HISTORICAL}]
                return json.dumps(records).encode()
            return self.body if HISTORICAL in url else b'other manifest\n'

        result, resolver = self.resolve(read)
        self.assertEqual(result, (HISTORICAL, self.body))
        self.assertEqual(pages, [1, 2])
        resolver.assert_called_once()

    def test_unsafe_and_duplicate_manifest_paths_are_rejected(self):
        parse = self.namespace['required_entries']
        for name in ('../data.csv', '/data.csv', './data.csv', 'a//b.csv', 'a/../b.csv',
                     'a\\b.csv', 'C:/data.csv', '.git/config', 'a/.git/config', 'data.csv ', ' data.csv'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                parse(manifest({name: b'1'}))
        line = manifest({'data.csv': b'1'})
        for invalid in (line + line, line.replace(b'\n', b'\r\n'), line.rstrip(b'\n'),
                        b'z' * 64 + b'  data.csv\n', b''):
            with self.subTest(invalid=invalid[:70]), self.assertRaises(ValueError):
                parse(invalid)

    def test_download_filter_retains_exact_evaluation_periods(self):
        names = ['code/evaluator.py', 'data/quarters.csv.gz',
                 'source_snapshots/ods133_2024-11.json.xz',
                 'source_snapshots/ods133_2024-12.json.xz',
                 'source_snapshots/ods133_2026-10.json.xz',
                 'source_snapshots/ods133_2026-11.json.xz',
                 'source_snapshots/ods134_2025-12.json.xz',
                 'source_snapshots/ods134_2026-01.json.xz',
                 'source_snapshots/ods134_2026-10.json.xz',
                 'source_snapshots/ods134_2026-11.json.xz',
                 'source_snapshots/ods136_2026-01.json.xz']
        kept = [name for _, name in self.namespace['required_entries'](manifest({name: b'1' for name in names}))]
        self.assertEqual(kept, [names[index] for index in (0, 1, 3, 4, 7, 8)])

    def prepare_fixture(self, directory, entries, corrupt=None):
        body = manifest(entries)
        digest = hashlib.sha256(body).hexdigest()
        urls = []

        def read(url):
            urls.append(url)
            name = url.split(HISTORICAL + '/', 1)[1]
            if name.startswith('source_snapshots/ods136_'):
                raise AssertionError('An out-of-scope source was downloaded')
            return b'tampered bytes' if name == corrupt else entries[name]

        with mock.patch.dict(self.namespace, {'read_url': read,
                                             'resolve_source': lambda *args: (HISTORICAL, body)}), \
                redirect_stdout(self.messages):
            result = self.namespace['prepare_source'](OWNER, digest, directory)
        return result, urls

    def test_downloads_are_checked_and_use_only_the_resolved_commit(self):
        entries = {'code/evaluator.py': b'print("evaluation")\n', 'data/sample.csv': b'value\n1\n',
                   'source_snapshots/ods136_2026-01.json.xz': b'not required'}
        with tempfile.TemporaryDirectory() as directory:
            (root, commit), urls = self.prepare_fixture(Path(directory), entries)
            self.assertEqual(commit, HISTORICAL)
            self.assertEqual(len(urls), 2)
            self.assertTrue(all('/' + HISTORICAL + '/' in url for url in urls))
            self.assertEqual((root / 'code/evaluator.py').read_bytes(), entries['code/evaluator.py'])
            self.assertEqual((root / 'data/sample.csv').read_bytes(), entries['data/sample.csv'])
            self.assertEqual((root / 'checksums.sha256').read_bytes(), manifest(entries))
            self.assertFalse((root / 'source_snapshots').exists())

    def test_tampered_download_is_not_written_or_accepted(self):
        entries = {'code/evaluator.py': b'print("evaluation")\n', 'data/sample.csv': b'value\n1\n'}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with self.assertRaisesRegex(ValueError, 'Source verification failed: data/sample.csv'):
                self.prepare_fixture(path, entries, corrupt='data/sample.csv')
            self.assertFalse((path / 'source/data/sample.csv').exists())

    def test_local_manifest_mismatch_fails_without_network(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'checksums.sha256').write_bytes(b'different manifest\n')
            reader = mock.Mock(side_effect=AssertionError('Local mode must not use the network'))
            with mock.patch.dict(self.namespace, {'read_url': reader}), \
                    self.assertRaisesRegex(ValueError, 'local files differ'):
                self.namespace['prepare_source'](OWNER, self.expected, root, local_root=root)
            reader.assert_not_called()


if __name__ == '__main__':
    unittest.main()
