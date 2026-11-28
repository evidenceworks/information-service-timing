"""Regression tests for scientific manifests and the local publication gate."""
from pathlib import Path
import hashlib
import shutil
import subprocess
import tempfile
import unittest

from integrity import parse_manifest, manifest_entries, verify_release, verify_commit


def entry(name='data/value.csv', body=b'value\n1\n'):
    return hashlib.sha256(body).hexdigest() + '  ' + name + '\n'


class ManifestTests(unittest.TestCase):
    def test_canonical_manifest(self):
        self.assertEqual(parse_manifest(entry().encode())[0][1], 'data/value.csv')

    def test_invalid_hash_and_line_endings(self):
        for text in ('z' * 64 + '  data.csv\n', entry().replace('\n', '\r\n'),
                     entry().rstrip('\n'), '', '\ufeff' + entry()):
            with self.subTest(text=text[:15]), self.assertRaises(ValueError):
                parse_manifest(text.encode())

    def test_unsafe_duplicate_and_aliased_paths(self):
        for name in ('../data.csv', '/data.csv', './data.csv', 'a//b.csv',
                     'a/../b.csv', 'a\\b.csv', 'C:/data.csv', '.git/config',
                     'data.csv ', ' data.csv', 'a\tb.csv'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                parse_manifest(entry(name).encode())
        with self.assertRaises(ValueError):
            parse_manifest((entry() + entry()).encode())

    def test_working_bytes_and_scope(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'data').mkdir()
            path = root / 'data/value.csv'
            path.write_bytes(b'value\n1\n')
            (root / 'checksums.sha256').write_text(entry())
            self.assertEqual(verify_release(root, 'all'), 1)
            with self.assertRaises(ValueError):
                list(manifest_entries(root, 'typo'))
            path.write_bytes(b'value\n2\n')
            with self.assertRaises(ValueError):
                verify_release(root)

    def test_symlink_is_not_a_scientific_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'real.csv').write_bytes(b'value\n1\n')
            (root / 'data.csv').symlink_to('real.csv')
            (root / 'checksums.sha256').write_text(entry('data.csv'))
            with self.assertRaises(ValueError):
                verify_release(root)

    def test_evaluation_scope_retains_required_months(self):
        names = ['source_snapshots/ods133_2024-11.json.xz',
                 'source_snapshots/ods133_2024-12.json.xz',
                 'source_snapshots/ods134_2026-01.json.xz',
                 'source_snapshots/ods136_2026-01.json.xz']
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'checksums.sha256').write_text(''.join(entry(name) for name in names))
            self.assertEqual([x[1] for x in manifest_entries(root)], names[1:3])
            self.assertEqual(len(list(manifest_entries(root, 'all'))), 4)


@unittest.skipUnless(shutil.which('git'), 'Git is needed only for commit-gate tests')
class CommitTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.git('init', '-q')
        self.git('config', 'user.name', 'Local integrity test')
        self.git('config', 'user.email', 'local-test@example.invalid')
        self.git('config', 'core.autocrlf', 'false')
        (self.root / 'data').mkdir()
        (self.root / 'data/value.csv').write_bytes(b'value\n1\n')
        (self.root / 'checksums.sha256').write_text(entry())

    def git(self, *args):
        return subprocess.run(['git', '-C', str(self.root), *args], check=True,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout.decode().strip()

    def commit(self, *names):
        self.git('add', *names)
        self.git('commit', '-qm', 'Scientific fixture')
        return self.git('rev-parse', 'HEAD')

    def test_every_committed_blob_matches(self):
        commit = self.commit('--all')
        self.assertEqual(verify_commit(self.root, commit), 1)

    def test_manifest_alone_does_not_certify_untracked_input(self):
        commit = self.commit('checksums.sha256')
        self.assertEqual(verify_release(self.root, 'all'), 1)
        with self.assertRaisesRegex(ValueError, 'missing from source commit'):
            verify_commit(self.root, commit)

    def test_committed_corruption_and_lfs_pointer_fail(self):
        for body in (b'value\n2\n', b'version https://git-lfs.github.com/spec/v1\noid sha256:000\n'):
            (self.root / 'data/value.csv').write_bytes(body)
            commit = self.commit('--all')
            (self.root / 'data/value.csv').write_bytes(b'value\n1\n')
            self.assertEqual(verify_release(self.root, 'all'), 1)
            with self.assertRaisesRegex(ValueError, 'blob differs'):
                verify_commit(self.root, commit)

    def test_manifest_mismatch_and_symbolic_revision_fail(self):
        commit = self.commit('--all')
        with self.assertRaises(ValueError):
            verify_commit(self.root, 'HEAD')
        (self.root / 'checksums.sha256').write_text(entry('data/other.csv'))
        with self.assertRaisesRegex(ValueError, 'manifests differ'):
            verify_commit(self.root, commit)

    def test_committed_symlink_fails(self):
        (self.root / 'data/value.csv').unlink()
        (self.root / 'data/value.csv').symlink_to('../checksums.sha256')
        commit = self.commit('--all')
        with self.assertRaisesRegex(ValueError, 'not a regular Git blob'):
            verify_commit(self.root, commit)


if __name__ == '__main__':
    unittest.main()
