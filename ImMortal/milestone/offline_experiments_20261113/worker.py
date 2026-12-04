import sys, pathlib, json, time, traceback, os
from process_support import lock, atomic
O = pathlib.Path(__file__).resolve().parent

def main():
    job = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding='utf8'))
    with lock(O / 'worker.lock'):
        from queue_runtime import verify_sources, signals, awake, completed, stopping
        verify_sources()
        signals()
        awake()
        if completed(job):
            return 0
        if stopping():
            return 75
        if job['kind'] == 'train':
            from train import train as run
        elif job['kind'] == 'validate':
            from evaluate import validation as run
        elif job['kind'] == 'arena':
            from evaluate import arena as run
        elif job['kind'] == 'analyze':
            from analyze import main as run
        else:
            raise ValueError(job)
        return run(job)
if __name__ == '__main__':
    try:
        code = main()
    except RuntimeError as e:
        if 'still holds this lock' in str(e):
            sys.exit(73)
        atomic(O / 'failures' / f'worker_{time.time_ns()}.json', {'error': repr(e), 'traceback': traceback.format_exc(), 'job_file': sys.argv[1]})
        raise
    except BaseException as e:
        atomic(O / 'failures' / f'worker_{time.time_ns()}.json', {'error': repr(e), 'traceback': traceback.format_exc(), 'job_file': sys.argv[1]})
        raise
    sys.exit(code)
