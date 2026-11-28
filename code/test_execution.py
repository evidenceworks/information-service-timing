"""Check scheduling, resource limits and cancellation without running analyses."""
from pathlib import Path
import os
import signal
import subprocess
import sys
import tempfile
import textwrap
import unittest
from unittest.mock import patch

import execution


class ExecutionTests(unittest.TestCase):
    def run_case(self, body, timeout=6):
        """Guard cancellation regressions against a blocked stdout reader."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            preamble = f"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch
sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})
from execution import Analysis, run_analyses
root = Path(sys.argv[1])
os.chdir(root)

def task(name, source, depends=(), validate=None):
    script = root / (name + '.py')
    tracking = "import os\\nfrom pathlib import Path\\n"
    tracking += "if os.name == 'posix': Path(" + repr(name + '.pgid') + ").write_text(str(os.getpgrp()))\\n"
    script.write_text(tracking + source)
    return Analysis(name, name, (script,), depends, validate)

def run(items, workers=2):
    with patch('execution.worker_limit', return_value=workers):
        return run_analyses(items, root / 'logs', root, workers=workers, heartbeat=.1)
"""
            script = root / 'case.py'
            script.write_text(textwrap.dedent(preamble) + '\n' + textwrap.dedent(body))
            try:
                result = subprocess.run(
                    [sys.executable, '-B', str(script), str(root)],
                    capture_output=True, text=True, timeout=timeout)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            finally:
                if os.name == 'posix':
                    for path in root.glob('*.pgid'):
                        try:
                            os.killpg(int(path.read_text()), signal.SIGKILL)
                        except ProcessLookupError:
                            pass

    def test_dependents_wait_for_validation(self):
        self.run_case("""
from concurrent.futures import ThreadPoolExecutor
import threading
entered = threading.Event()
release = threading.Event()

def validate():
    entered.set()
    if not release.wait(2):
        raise RuntimeError('Validation was not released')
    (root / 'validated').touch()

def check_pending():
    try:
        assert entered.wait(2)
        time.sleep(.15)
        assert not (root / 'downstream').exists()
    finally:
        release.set()

upstream = task('upstream', "Path('computed').touch()\\n", validate=validate)
downstream = task('downstream', "assert Path('validated').exists()\\nPath('downstream').touch()\\n",
                  ('upstream',))
with ThreadPoolExecutor(max_workers=1) as checks:
    pending = checks.submit(check_pending)
    records, workers = run([downstream, upstream])
    pending.result(timeout=3)
assert (root / 'computed').exists() and (root / 'downstream').exists()
assert [r['analysis'] for r in records] == ['downstream', 'upstream']
""")

    def test_concurrency_is_bounded_and_every_task_runs_once(self):
        self.run_case("""
checked = []
items = []
variables = ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')
for number in range(5):
    name = 'task_' + str(number)
    source = ("import json, time\\n"
              "begin = time.monotonic()\\n"
              "time.sleep(.2)\\n"
              "data = {'begin': begin, 'end': time.monotonic(), "
              "'threads': [os.environ.get(v) for v in " + repr(variables) + "]}\\n"
              "Path(" + repr(name + '.json') + ").write_text(json.dumps(data))\\n")
    items.append(task(name, source, validate=lambda name=name: checked.append(name)))
records, workers = run(items)
assert workers == 2
assert [r['analysis'] for r in records] == [a.name for a in items]
assert sorted(checked) == [a.name for a in items]
events = []
for item in items:
    data = json.loads((root / (item.name + '.json')).read_text())
    assert data['threads'] == ['1'] * len(variables)
    events.extend([(data['begin'], 1), (data['end'], -1)])
active = peak = 0
for _, change in sorted(events):
    active += change
    peak = max(peak, active)
assert active == 0 and peak == 2
""")

    def test_validation_failure_cancels_children_and_blocks_dependents(self):
        self.run_case("""
def invalid():
    deadline = time.monotonic() + 2
    while not (root / 'slow.started').exists() and time.monotonic() < deadline:
        time.sleep(.01)
    assert (root / 'slow.started').exists()
    raise ValueError('Invalid computed output')

slow = task('slow', "import time\\nPath('slow.started').touch()\\ntime.sleep(30)\\n")
bad = task('bad', "Path('computed').touch()\\n", validate=invalid)
downstream = task('downstream', "Path('downstream').touch()\\n", ('bad',))
began = time.monotonic()
try:
    run([slow, bad, downstream])
except ValueError as error:
    assert str(error) == 'Invalid computed output'
else:
    raise AssertionError('Invalid output was accepted')
assert time.monotonic() - began < 3
assert not (root / 'downstream').exists()
""")

    @unittest.skipUnless(os.name == 'posix', 'Process groups require POSIX')
    def test_failure_cancels_descendants_after_parent_exit(self):
        for ignore_term in (False, True):
            with self.subTest(ignore_term=ignore_term):
                self.run_case("""
child_source = "from pathlib import Path\\nimport signal,time\\n"
if IGNORE_TERM:
    child_source += "signal.signal(signal.SIGTERM, signal.SIG_IGN)\\n"
child_source += "Path('grandchild.ready').touch()\\ntime.sleep(30)\\n"
parent_source = ("import subprocess,sys,time\\n"
                 "subprocess.Popen([sys.executable, '-c', " + repr(child_source) + "])\\n"
                 "while not Path('grandchild.ready').exists(): time.sleep(.01)\\n"
                 "Path('parent.done').touch()\\n")
failure_source = ("import time\\n"
                  "while not Path('parent.done').exists(): time.sleep(.01)\\n"
                  "time.sleep(.15)\\nraise SystemExit(1)\\n")
began = time.monotonic()
try:
    run([task('parent', parent_source), task('failure', failure_source)])
except RuntimeError as error:
    assert 'failure failed' in str(error)
else:
    raise AssertionError('Failed analysis was accepted')
assert time.monotonic() - began < 2
""".replace('IGNORE_TERM', repr(ignore_term)))

    def test_invalid_graphs_fail_before_starting_children(self):
        a = execution.Analysis
        graphs = [
            [a('same', 'same', ()), a('same', 'same', ())],
            [a('missing', 'missing', (), ('absent',))],
            [a('a', 'a', (), ('b',)), a('b', 'b', (), ('a',))]
        ]
        with patch('execution.subprocess.Popen') as start:
            for graph in graphs:
                with self.assertRaises(ValueError):
                    execution.run_analyses(graph, Path('unused'), Path('.'))
            start.assert_not_called()

    def test_cpu_memory_and_requested_limits(self):
        gib = 1024**3

        def check(quota, available, limit, current, requested, expected):
            contents = {
                '/sys/fs/cgroup/cpu.max': quota,
                '/proc/meminfo': f'MemAvailable: {available * gib // 1024} kB',
                '/sys/fs/cgroup/memory.max': str(limit * gib) if limit is not None else 'max',
                '/sys/fs/cgroup/memory.current': str(current * gib)
            }
            with patch('execution.os.sched_getaffinity', return_value=set(range(8)), create=True), \
                 patch.object(Path, 'read_text', autospec=True,
                              side_effect=lambda path: contents[str(path)]):
                self.assertEqual(execution.worker_limit(requested), expected)

        check('150000 100000', 64, 16, 2, None, 1)
        check('max 100000', 64, 10, 1, None, 2)
        check('max 100000', 7, None, 0, None, 2)
        check('max 100000', 64, None, 0, None, 4)
        check('max 100000', 64, None, 0, 1, 1)
        with self.assertRaises(ValueError):
            execution.worker_limit(0)


if __name__ == '__main__':
    unittest.main()
