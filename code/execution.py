"""Run independent analyses with bounded resources and visible progress."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
import math
import os
import signal
import subprocess
import sys
import threading
import time


def duration(seconds):
    seconds = max(0, int(round(seconds)))
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f'{hours}h {minutes:02d}m {seconds:02d}s'
    return f'{minutes}m {seconds:02d}s' if minutes else f'{seconds}s'


def worker_limit(requested=None):
    """Respect CPU affinity, container quotas and available memory."""
    if requested is not None and requested < 1:
        raise ValueError('The worker limit must be at least one')
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
    try:
        quota, period = Path('/sys/fs/cgroup/cpu.max').read_text().split()
        if quota != 'max':
            cpus = min(cpus, max(1, math.floor(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    memory = None
    try:
        fields = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
        memory = int(fields['MemAvailable'].split()[0]) * 1024
    except (OSError, KeyError, ValueError):
        pass
    try:
        limit = Path('/sys/fs/cgroup/memory.max').read_text().strip()
        if limit != 'max':
            remaining = max(0, int(limit) - int(Path('/sys/fs/cgroup/memory.current').read_text()))
            memory = min(memory, remaining) if memory is not None else remaining
    except (OSError, ValueError):
        pass
    # Reserve room for the notebook and allow 3 GiB per active analysis.
    memory_workers = max(1, int((memory - 1024**3) // (3 * 1024**3))) if memory is not None else 1
    return max(1, min(cpus, memory_workers, requested or 4, 4))


def terminate_process(process, timeout=3):
    """Stop an analysis and its descendants, including an exited group leader.

    POSIX children must be started with start_new_session=True. A descendant
    can keep stdout open after its parent exits, so cleanup targets the group
    even when the direct child's return code is already available.
    """
    if os.name == 'posix':
        def signal_group(sig):
            try:
                os.killpg(process.pid, sig)
            except ProcessLookupError:
                pass

        signal_group(signal.SIGTERM)
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            pass
        # The leader may exit while a descendant ignores SIGTERM. Stop any
        # remaining members before waiting for readers to finish draining.
        signal_group(signal.SIGKILL)
        process.wait()
    elif process.poll() is None:
        try:
            process.terminate()
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def enable_termination_cleanup():
    """Let command-line runners release child processes when interrupted."""
    def interrupt(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise KeyboardInterrupt('Run interrupted')
    signal.signal(signal.SIGTERM, interrupt)


@dataclass
class Analysis:
    name: str
    label: str
    arguments: tuple
    depends: tuple = ()
    validate: object = field(default=None, repr=False)


def run_analyses(analyses, logs, repository, workers=None, heartbeat=30):
    """Run a dependency graph; a completed analysis has also passed its checks."""
    analyses = list(analyses)
    by_name = {item.name: item for item in analyses}
    if len(by_name) != len(analyses):
        raise ValueError('Analysis names must be unique')
    resolved = set()
    while len(resolved) < len(analyses):
        ready = {a.name for a in analyses if a.name not in resolved and set(a.depends) <= resolved}
        if not ready:
            raise ValueError('Analysis dependencies are missing or cyclic')
        resolved.update(ready)
    workers = worker_limit(workers)
    logs = Path(logs)
    logs.mkdir(parents=True, exist_ok=True)
    lock = threading.RLock()
    cancelled = threading.Event()
    processes, active, records = {}, {}, {}
    started = time.monotonic()
    total = len(analyses)

    def announce(message):
        with lock:
            print(message, flush=True)

    def execute(item):
        began = time.monotonic()
        log_path = logs / (item.name + '.log')
        with lock:
            active[item.name] = (item.label, began)
        announce('Started: ' + item.label)
        env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1')
        for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
            env[variable] = '1'
        process = None
        try:
            with log_path.open('w', encoding='utf-8') as log:
                with lock:
                    if cancelled.is_set():
                        raise RuntimeError('Analysis cancelled: ' + item.label)
                    process = subprocess.Popen(
                        [sys.executable, '-B', *map(str, item.arguments)], cwd=repository,
                        env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                        text=True, encoding='utf-8', errors='replace', bufsize=1,
                        start_new_session=(os.name == 'posix'))
                    processes[item.name] = process
                try:
                    for line in process.stdout:
                        log.write(line)
                        if line.startswith('Progress: '):
                            announce('  ' + item.label + ': ' + line[len('Progress: '):].strip())
                    returncode = process.wait()
                finally:
                    process.stdout.close()
            if returncode:
                details = '\n'.join(log_path.read_text(encoding='utf-8').splitlines()[-50:])
                announce(details)
                raise RuntimeError(item.label + ' failed; see ' + str(log_path))
            if cancelled.is_set():
                raise RuntimeError('Analysis cancelled: ' + item.label)
            computed = time.monotonic()
            if item.validate is not None:
                item.validate()
            record = {'analysis': item.name, 'seconds': round(computed - began, 3),
                      'check_seconds': round(time.monotonic() - computed, 3)}
            with lock:
                records[item.name] = record
                completed = len(records)
            announce(f'Completed {completed}/{total}: {item.label} ({duration(time.monotonic() - began)})')
            return item.name
        finally:
            if process is not None and process.poll() is None:
                terminate_process(process)
            with lock:
                active.pop(item.name, None)
                processes.pop(item.name, None)

    announce(f'{total} analyses; up to {workers} running at a time.')
    pending = list(analyses)
    completed, futures = set(), {}
    executor = ThreadPoolExecutor(max_workers=workers)
    last_update = time.monotonic()
    try:
        while pending or futures:
            for item in list(pending):
                if len(futures) >= workers:
                    break
                if set(item.depends) <= completed:
                    future = executor.submit(execute, item)
                    futures[future] = item.name
                    pending.remove(item)
            done, _ = wait(futures, timeout=min(1, heartbeat), return_when=FIRST_COMPLETED)
            for future in done:
                completed.add(future.result())
                del futures[future]
            if time.monotonic() - last_update >= heartbeat:
                with lock:
                    running = '; '.join(f'{label} ({duration(time.monotonic() - began)})'
                                        for label, began in active.values())
                if running:
                    announce(f'Elapsed {duration(time.monotonic() - started)}. Working: {running}')
                last_update = time.monotonic()
    except BaseException:
        cancelled.set()
        with lock:
            running = list(processes.values())
        for process in running:
            terminate_process(process)
        for future in futures:
            future.cancel()
        raise
    finally:
        executor.shutdown(wait=True, cancel_futures=True)
    return [records[item.name] for item in analyses], workers
