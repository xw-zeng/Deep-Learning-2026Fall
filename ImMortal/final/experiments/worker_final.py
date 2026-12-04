import sys
from env import *
from queue_runtime import verify_sources, completed, task_done, signals, awake

def run(job):
    assert O.name == job['cohort']
    signals()
    awake()
    verify_sources()
    if O.name.startswith('history_'):
        from history import install
        install(O.name.removeprefix('history_'))
    if completed(job):
        return 0
    if job['kind'] == 'train':
        from preflight import certify
        certify(job['arm'])
        from train import train
        return train(job)
    from evaluate import validation, arena
    return (validation if job['kind'] == 'validate' else arena)(job)
if __name__ == '__main__':
    job = json.loads(sys.argv[1])
    from specialists import boundary, run_seed
    if boundary(job):
        run_seed(job['seed'])
    if job['cohort'] == 'history_ordered' and job == read(OUT / 'history_jobs.json')[0]:
        import subprocess
        dest = OUT / 'goal_switch_diagnostic'
        if not (dest / 'complete.json').exists() and (not (dest / 'failure.json').exists()):
            with lock(dest / 'boundary.lock'), (OUT / 'logs' / 'goal_followup_boundary.log').open('ab') as log:
                attempt = subprocess.run([sys.executable, '-B', '-u', str(HERE / 'goal_followup.py'), '--before-history'], cwd=HERE, stdout=log, stderr=log)
                if attempt.returncode and (not (dest / 'failure.json').exists()):
                    atomic(dest / 'failure.json', {'exit_code': attempt.returncode, 'log': 'logs/goal_followup_boundary.log'})
    with lock(OUT / 'gpu.lock'):
        sys.exit(run(job))
