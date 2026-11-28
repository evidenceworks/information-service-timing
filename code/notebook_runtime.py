"""Run the complete notebook workflow and publish only a verified results ZIP."""
from importlib import metadata
from pathlib import Path
import argparse
import json
import os
import platform
import subprocess
import sys
import time

from execution import duration, enable_termination_cleanup, terminate_process
from export_results import export_results
from integrity import digest


def pinned_requirements(path):
    requirements = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('-r '):
            requirements.update(pinned_requirements(path.parent / line[3:].strip()))
        else:
            name, version = line.split('==', 1)
            requirements[name] = version
    return requirements


def installed_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def run_notebook(repository, workspace, archive, source_repository=None,
                 source_commit=None, started=None, download_seconds=0):
    repository, workspace, archive = (Path(path).resolve() for path in (repository, workspace, archive))
    started = time.monotonic() if started is None else started
    archive.unlink(missing_ok=True)
    results = workspace / 'results'
    if results.exists() and any(results.iterdir()):
        raise ValueError('Choose a fresh workspace for this notebook run')
    notebook_logs = workspace / 'notebook_logs'
    notebook_logs.mkdir(parents=True, exist_ok=True)
    stages = []

    def step(name, label, command, stream=False):
        began = time.monotonic()
        print(label, flush=True)
        log_path = notebook_logs / (name + '.log')
        env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1')
        for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
            env[variable] = '1'
        with log_path.open('w', encoding='utf-8') as log:
            process = subprocess.Popen(command, cwd=repository, env=env,
                stdout=None if stream else log, stderr=subprocess.STDOUT,
                start_new_session=(os.name == 'posix'))
            try:
                last_update = began
                while process.poll() is None:
                    if not stream and time.monotonic() - last_update >= 30:
                        print(f'{label}: {duration(time.monotonic() - began)} elapsed', flush=True)
                        last_update = time.monotonic()
                    time.sleep(0.2)
                if process.returncode:
                    if not stream:
                        print(log_path.read_text(encoding='utf-8', errors='replace'), flush=True)
                    raise subprocess.CalledProcessError(process.returncode, command)
            except BaseException:
                terminate_process(process, timeout=15)
                raise
        stages.append({'stage': name, 'seconds': round(time.monotonic() - began, 3)})
        print(f'{label}: complete ({duration(stages[-1]["seconds"])})', flush=True)
        if stream:
            log_path.unlink()

    try:
        requirements_file = repository / 'requirements-figures.txt'
        requirements = pinned_requirements(requirements_file)
        if {name: installed_version(name) for name in requirements} != requirements:
            step('dependencies', 'Installing dependencies',
                 [sys.executable, '-m', 'pip', 'install', '--quiet', '--disable-pip-version-check',
                  '-r', str(requirements_file)])
        else:
            print('Dependencies ready', flush=True)
        for name, version in requirements.items():
            if installed_version(name) != version:
                raise ValueError('Dependency version differs: ' + name)

        step('tests', 'Checking the code', [sys.executable, '-B', '-m', 'unittest', 'discover',
             '-s', str(repository / 'code'), '-p', 'test_*.py', '-v'])
        step('numerical_results', 'Reproducing numerical results',
             [sys.executable, '-B', str(repository / 'reproduce.py'), '--output-dir', str(results)], stream=True)
        step('joint_sensitivity', 'Joint sensitivity: 56 settings', [sys.executable, '-B',
             str(repository / 'extensions/calendar_quality/combined/combined_check.py'),
             '--repository', str(repository), '--output-dir', str(results / 'combined')])
        step('figures', 'Generating six figures', [sys.executable, '-B', str(repository / 'code/generate_figures.py'),
             '--repository', str(repository), '--output-dir', str(results / 'figures')])
        summary = json.loads((results / 'verification.json').read_text())
        (results / 'dependency_versions.json').write_text(
            json.dumps({name: installed_version(name) for name in requirements}, indent=2) + '\n')
        source = {'repository': source_repository, 'commit': source_commit,
                  'scientific_manifest_sha256': digest(repository / 'checksums.sha256'),
                  'source': 'GitHub' if source_commit else 'local files'}
        (results / 'source_revision.json').write_text(json.dumps(source, indent=2) + '\n')
        timing = {'status': 'PASS', 'source_download_seconds': round(download_seconds, 3),
                  'seconds_before_export': round(time.monotonic() - started, 3),
                  'stages': stages, 'parallel_workers': summary['parallel_workers'],
                  'threads_per_analysis': 1, 'python': platform.python_version()}
        (results / 'notebook_run.json').write_text(json.dumps(timing, indent=2) + '\n')
        (results / 'notebook_logs').mkdir()
        for path in notebook_logs.glob('*.log'):
            path.replace(results / 'notebook_logs' / path.name)
        print('Checking and packaging all results', flush=True)
        export = export_results(repository, results, archive)
    except BaseException:
        archive.unlink(missing_ok=True)
        raise
    print('Verified: 171 numerical files, 56 joint-sensitivity settings and six figures.', flush=True)
    print('Total time: ' + duration(time.monotonic() - started), flush=True)
    print('Results archive: ' + str(archive), flush=True)
    return export


if __name__ == '__main__':
    enable_termination_cleanup()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository', type=Path, required=True)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--source-repository')
    parser.add_argument('--source-commit')
    parser.add_argument('--started', type=float)
    parser.add_argument('--download-seconds', type=float, default=0)
    arguments = parser.parse_args()
    run_notebook(arguments.repository, arguments.workspace, arguments.archive,
                 arguments.source_repository, arguments.source_commit,
                 arguments.started, arguments.download_seconds)
