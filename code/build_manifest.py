"""Build or check the scientific-input manifest without locking general prose."""
from pathlib import Path
import argparse
import hashlib

ROOT = Path(__file__).resolve().parents[1]


def scientific_files(root):
    for path in sorted(root.rglob('*')):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if any(part in {'.git', '__pycache__', 'outputs', 'notebooks', 'licenses'} for part in relative.parts):
            continue
        if path.name in {'checksums.sha256', '.gitignore', '.gitattributes', 'LICENSE', 'NOTICE.txt'}:
            continue
        if path.suffix == '.md' and relative.parts[0] != 'specifications':
            continue
        if path.suffix in {'.pyc', '.log'}:
            continue
        yield path


def manifest_text(root):
    return ''.join(hashlib.sha256(path.read_bytes()).hexdigest() + '  ' +
                   path.relative_to(root).as_posix() + '\n' for path in scientific_files(root))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository', type=Path, default=ROOT)
    parser.add_argument('--write', action='store_true', help='Write after intentional scientific changes')
    args = parser.parse_args(); root = args.repository.resolve()
    expected = manifest_text(root); path = root / 'checksums.sha256'
    if args.write:
        path.write_text(expected)
        print('Wrote', len(expected.splitlines()), 'scientific entries')
    elif path.read_text() != expected:
        raise SystemExit('Manifest inventory or digest differs; inspect changes before using --write')
    else:
        print('Scientific manifest and inventory match')
