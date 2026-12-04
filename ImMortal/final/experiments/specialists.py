"""Matched, exploratory F/L comparisons on the expanded training data."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from followthrough import HERE, OUT, atomic, lock, read
from goal_followup import interval, paired, records
ROOT = OUT / 'specialists'
BASE = OUT / 'expanded'
QUEUE = ROOT / 'jobs.json'
GOALS = {'F': 1, 'L': 2}

def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()

def freeze(path, value):
    if path.exists():
        assert read(path) == value, f'Frozen specialist input changed: {path}'
    else:
        atomic(path, value)

def boundary(job):
    return (job['cohort'], job['kind'], job['arm'], job['budget'], job['goal']) == ('expanded', 'arena', 'W', 4, 1)

def prepare():
    with lock(ROOT / 'prepare.lock'):
        base = read(BASE / 'plan.json')
        jobs = []
        for seed in base['seeds']:
            for arm, goal in GOALS.items():
                for kind, budget in [('train', 1), ('train', 2), ('train', 4), ('validate', 4), ('arena', 4)]:
                    jobs.append(dict(cohort='specialists', kind=kind, arm=arm, budget=budget, seed=seed, goal=goal, id=f'{kind}_{arm}{goal}_b{budget}_s{seed}'))
        core = read(OUT / 'jobs.json')
        assert [j['seed'] for j in core if boundary(j)] == base['seeds']
        for index, job in enumerate(core):
            if boundary(job):
                assert all((any((j['cohort'] == 'expanded' and j['kind'] == 'arena' and (j['budget'] == 4) and (j['seed'] == job['seed']) and ((j['arm'], j['goal']) == control) for j in core[:index])) for control in [('C', 1), ('C', 2), ('A', 0)]))
        expected = read(OUT / 'data_ready.json')['datasets']
        for name in ('dataset.json', 'rewards.npz', 'weight_stats.json'):
            target = ROOT / name
            if not target.exists():
                tmp = target.with_suffix('.pending')
                shutil.copyfile(BASE / name, tmp)
                assert digest(tmp) == expected[str(BASE / name)]
                tmp.replace(target)
            assert digest(target) == digest(BASE / name) == expected[str(BASE / name)]
        base['arms'] = {arm: dict(goals=[goal], conditioned=True, weight_beta=0) for arm, goal in GOALS.items()}
        base['specialist_scope'] = 'Separate full networks. F first rate vs C-first and A; L last rate vs C-avoid-last and A. Three paired seeds at 2097152 presentations. Descriptive paired-deal 95% intervals. No sealed test use.'
        freeze(ROOT / 'plan.json', base)
        sources = read(BASE / 'execution_sources.json')
        for name in ('specialists.py', 'worker_final.py', 'preflight.py', 'goal_followup.py'):
            sources['local'][name] = digest(HERE / name)
        freeze(ROOT / 'execution_sources.json', sources)
        freeze(QUEUE, jobs)

def compare(seeds):
    result = {}
    for arm, goal in GOALS.items():
        metric = 'first' if arm == 'F' else 'last'
        for control, mode in [('C', goal), ('A', 0)]:
            differences = []
            for seed in seeds:
                candidate = records('specialists', arm, 4, seed, goal)
                reference = records('expanded', control, 4, seed, mode)
                for cohort, model, entry in [(ROOT, arm, candidate), (BASE, control, reference)]:
                    train = read(cohort / 'runs' / f'{model}_b4_s{seed}' / 'results.json')
                    assert train['checkpoint_sha256'] == entry[0]['checkpoint_sha256']
                    assert train['policy_games'] == 3200 and train['samples'] == 2097152
                    if cohort == ROOT:
                        order = train['chain']
                    else:
                        assert train['chain'] == order
                differences.append(paired(candidate, reference, metric))
            result[f'{arm}_minus_{control}_{metric}_rate'] = interval(differences)
    return result

def run_seed(seed):
    with lock(ROOT / 'queue.lock'):
        try:
            prepare()
            queue = read(QUEUE)
            jobs = [job for job in queue if job['seed'] == seed]
            assert len(jobs) == 10
            env = {**os.environ, 'IMMORTAL_COHORT': 'specialists'}
            for job in jobs:
                atomic(ROOT / 'status.json', dict(state='running', job=job, unix=time.time()))
                with (OUT / 'logs' / ('specialists_' + job['id'] + '.log')).open('ab') as log:
                    subprocess.run([sys.executable, '-B', '-u', str(HERE / 'worker_final.py'), json.dumps(job)], cwd=HERE, env=env, stdout=log, stderr=log, check=True)
            freeze(ROOT / f'paired_{seed}.json', compare([seed]))
            failure = ROOT / 'failure.json'
            if failure.exists() and read(failure)['seed'] == seed:
                failure.replace(ROOT / 'failures' / f'resolved_{time.time_ns()}.json')
            seeds = read(ROOT / 'plan.json')['seeds']
            if all(((ROOT / f'paired_{s}.json').exists() for s in seeds)):
                atomic(ROOT / 'complete.json', dict(passed=True, jobs=len(queue), seeds=seeds, new_games=6 * 256, contrasts=compare(seeds), queue_sha256=digest(QUEUE)))
            atomic(ROOT / 'status.json', dict(state='seed_complete', seed=seed, unix=time.time()))
        except Exception:
            error = dict(seed=seed, traceback=traceback.format_exc(), unix=time.time())
            atomic(ROOT / 'failures' / f'{time.time_ns()}.json', error)
            atomic(ROOT / 'failure.json', error)
            raise
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int)
    args = parser.parse_args()
    if args.seed is None:
        prepare()
    else:
        run_seed(args.seed)
