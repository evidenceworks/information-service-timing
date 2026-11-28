"""Verify scientific bytes in a working tree or an existing local Git commit."""
from pathlib import Path, PurePosixPath
import argparse
import hashlib
import re
import subprocess


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def evaluation_file(name):
    """Files needed for the released evaluation of stored predictions."""
    path = PurePosixPath(name)
    if path.parent.as_posix() != 'source_snapshots' or not name.endswith('.json.xz'):
        return True
    stem = path.name.removesuffix('.json.xz')
    dataset, month = stem.split('_', 1)
    return (dataset == 'ods133' and '2024-12' <= month <= '2026-10') or (
        dataset == 'ods134' and '2026-01' <= month <= '2026-10')


def parse_manifest(body):
    """Read canonical, unique POSIX paths and lowercase SHA-256 digests."""
    text = body.decode('utf-8')
    if not text or not text.endswith('\n') or '\r' in text:
        raise ValueError('Scientific manifest must be nonempty UTF-8 with LF line endings')
    entries, seen = [], set()
    for line in text.splitlines():
        match = re.fullmatch(r'([0-9a-f]{64})  ([^\x00-\x1f\x7f]+)', line)
        if match is None:
            raise ValueError('Malformed scientific manifest entry')
        expected, name = match.groups()
        path = PurePosixPath(name)
        if (path.is_absolute() or '\\' in name or ':' in name or
                any(part in {'', '.', '..', '.git'} for part in name.split('/')) or
                path.as_posix() != name or name != name.strip() or name in seen):
            raise ValueError('Invalid or duplicate scientific manifest path: ' + name)
        seen.add(name)
        entries.append((expected, name))
    return entries


def manifest_entries(root, scope='evaluation'):
    if scope not in {'evaluation', 'all'}:
        raise ValueError('Unknown scientific verification scope: ' + str(scope))
    root = Path(root).resolve()
    for expected, name in parse_manifest((root / 'checksums.sha256').read_bytes()):
        relative = PurePosixPath(name)
        path = root.joinpath(*relative.parts)
        if (not path.resolve().is_relative_to(root) or
                any(root.joinpath(*relative.parts[:i]).is_symlink()
                    for i in range(1, len(relative.parts) + 1))):
            raise ValueError('Scientific path escapes the repository or uses a symlink: ' + name)
        if scope == 'all' or evaluation_file(name):
            yield expected, name, path


def verify_release(root, scope='evaluation'):
    count = 0
    for expected, name, path in manifest_entries(root, scope):
        if not path.is_file() or digest(path) != expected:
            raise ValueError('Scientific input differs: ' + name)
        count += 1
    return count


def _git(root, *args):
    return subprocess.run(['git', '-C', str(root), *args], check=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout


def verify_commit(root, commit):
    """Hash every scientific blob in commit A, not just its manifest.

    This is a read-only local check. A complete manifest in the working tree
    does not establish that ignored files or their exact bytes reached Git.
    """
    root = Path(root).resolve()
    if not re.fullmatch(r'[0-9a-f]{40}', str(commit)):
        raise ValueError('Use a complete, lowercase, 40-character Git commit identifier')
    if Path(_git(root, 'rev-parse', '--show-toplevel').decode().strip()).resolve() != root:
        raise ValueError('The scientific root must be the Git repository root')
    if _git(root, 'cat-file', '-t', commit).strip() != b'commit':
        raise ValueError('The source identifier must name a commit')
    tree = {}
    for item in _git(root, 'ls-tree', '-r', '-z', commit).split(b'\0'):
        if not item:
            continue
        header, name = item.split(b'\t', 1)
        mode, kind, oid = header.split()
        tree[name.decode('utf-8')] = (mode, kind, oid)
    manifest_name = 'checksums.sha256'
    if tree.get(manifest_name, (None,))[0] not in {b'100644', b'100755'}:
        raise ValueError('Source commit has no regular scientific manifest')
    committed = _git(root, 'show', commit + ':' + manifest_name)
    if committed != (root / manifest_name).read_bytes():
        raise ValueError('Source commit and local scientific manifests differ')
    entries = parse_manifest(committed)
    for _, name in entries:
        if name not in tree:
            raise ValueError('Scientific input is missing from source commit: ' + name)
        mode, kind, _ = tree[name]
        if kind != b'blob' or mode not in {b'100644', b'100755'}:
            raise ValueError('Scientific input is not a regular Git blob: ' + name)
    process = subprocess.Popen(['git', '-C', str(root), 'cat-file', '--batch'],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE)
    try:
        for expected, name in entries:
            oid = tree[name][2]
            process.stdin.write(oid + b'\n')
            process.stdin.flush()
            header = process.stdout.readline().rstrip(b'\n').split()
            if len(header) != 3 or header[:2] != [oid, b'blob']:
                raise ValueError('Cannot read scientific Git blob: ' + name)
            remaining = int(header[2])
            checksum = hashlib.sha256()
            while remaining:
                chunk = process.stdout.read(min(remaining, 1024 * 1024))
                if not chunk:
                    raise ValueError('Truncated scientific Git blob: ' + name)
                checksum.update(chunk)
                remaining -= len(chunk)
            if process.stdout.read(1) != b'\n' or checksum.hexdigest() != expected:
                raise ValueError('Scientific blob differs in source commit: ' + name)
        process.stdin.close()
        if process.wait(timeout=30) != 0:
            raise ValueError('Git could not finish scientific blob verification')
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        for stream in (process.stdin, process.stdout, process.stderr):
            if not stream.closed:
                stream.close()
    return len(entries)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--all', action='store_true', help='Include optional raw source bodies')
    parser.add_argument('--commit', help='Also verify every scientific blob in this local commit')
    args = parser.parse_args()
    print('Verified working-tree files:', verify_release(args.root, 'all' if args.all else 'evaluation'))
    if args.commit:
        print('Verified committed scientific blobs:', verify_commit(args.root, args.commit))
