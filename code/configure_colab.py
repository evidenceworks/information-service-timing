"""Configure local notebook files using actual, independently committed sources.

This command performs no publication, submission or network request. Git objects
must already exist locally. Commit A contains scientific inputs; commit B later
contains the configured notebook that downloads A. This avoids self-pinning a
notebook to a commit that cannot yet exist.
"""
from pathlib import Path
import argparse
import hashlib
import json
import re
import subprocess

from integrity import verify_release, verify_commit

ROOT = Path(__file__).resolve().parents[1]
START = '<!-- COLAB_CONFIGURATION_START -->'
END = '<!-- COLAB_CONFIGURATION_END -->'


def committed(root, commit, name):
    if not re.fullmatch(r'[0-9a-f]{40}', commit):
        raise ValueError('Use a complete, lowercase, 40-character Git commit identifier')
    result = subprocess.run(['git', '-C', str(root), 'show', f'{commit}:{name}'],
                            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return result.stdout


def configured_notebook(body, repository, source_commit, manifest_digest):
    notebook = json.loads(body)
    source = ''.join(notebook['cells'][1]['source'])
    for variable, value in [('repository', repository), ('revision', source_commit), ('manifest_sha256', manifest_digest)]:
        source, n = re.subn(r'^' + variable + r' = .*$', variable + ' = ' + json.dumps(value), source, count=1, flags=re.M)
        if n != 1:
            raise ValueError('Notebook configuration variable is missing: ' + variable)
    notebook['cells'][1]['source'] = source.splitlines(keepends=True)
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            cell['execution_count'] = None
            cell['outputs'] = []
    return (json.dumps(notebook, indent=1, ensure_ascii=False) + '\n').encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository', required=True, help='Actual public GitHub owner/repository')
    parser.add_argument('--source-commit', required=True, help='Existing scientific-input commit A')
    parser.add_argument('--notebook-commit', help='Existing configured-notebook commit B; then also write the Colab link')
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args(); root = args.root.resolve()
    if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', args.repository):
        parser.error('Expected an actual owner/repository, without a URL or .git suffix')
    verify_release(root, 'all')
    count = verify_commit(root, args.source_commit)
    print('Verified scientific blobs in source commit:', count)
    manifest = (root / 'checksums.sha256').read_bytes()
    if committed(root, args.source_commit, 'checksums.sha256') != manifest:
        parser.error('The scientific commit does not contain the local scientific manifest')
    digest = hashlib.sha256(manifest).hexdigest()
    path = root / 'notebooks/reproduce.ipynb'
    configured = configured_notebook(path.read_bytes(), args.repository, args.source_commit, digest)
    if args.notebook_commit:
        existing = committed(root, args.notebook_commit, 'notebooks/reproduce.ipynb')
        existing_configured = configured_notebook(existing, args.repository, args.source_commit, digest)
        if json.loads(existing) != json.loads(existing_configured):
            parser.error('Notebook commit B is not configured for this repository, source commit and manifest')
        link = (f'https://colab.research.google.com/github/{args.repository}/blob/'
                f'{args.notebook_commit}/notebooks/reproduce.ipynb')
        block = f'{START}\n[Open the pinned notebook in Google Colab]({link})\n{END}'
        readme = root / 'README.md'; text = readme.read_text()
        if START not in text or END not in text:
            parser.error('README configuration markers are missing')
        text = text[:text.index(START)] + block + text[text.index(END)+len(END):]
        readme.write_text(text)
        print('Configured Colab link:', link)
    path.write_bytes(configured)
    print('Notebook source commit:', args.source_commit)
    print('Scientific manifest SHA-256:', digest)
    print('Only local notebook/README files were edited; no publication was performed.')


if __name__ == '__main__':
    main()
