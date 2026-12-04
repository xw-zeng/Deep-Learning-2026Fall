"""Setup and run one isolated supplementary job using the original small-cohort data."""
import os
import shutil
import sys
os.environ['IMMORTAL_COHORT'] = 'separate_heads'
from env import HERE, O, OUT, atomic, json, lock, read, sha
SEED = 202611126

def freeze(path, value):
    if path.exists():
        assert read(path) == value, f'Frozen pilot input changed: {path}'
    else:
        atomic(path, value)

def prepare():
    small = OUT / 'small'
    O.mkdir(exist_ok=True)
    with lock(O / 'prepare.lock'):
        for name in ('dataset.json', 'rewards.npz', 'weight_stats.json'):
            target = O / name
            if not target.exists():
                tmp = O / (name + '.pending')
                shutil.copyfile(small / name, tmp)
                assert sha(tmp) == sha(small / name)
                tmp.replace(target)
            assert sha(target) == sha(small / name)
        base = read(small / 'plan.json')
        base['arms']['H'] = dict(goals=[0, 1, 2], conditioned=True, weight_beta=0)
        base['arena'] = dict(deal_start=202642601, key=2026112607, deals=32)
        base['pilot_seed'] = SEED
        base['pilot_scope'] = 'Exploratory on 800 matches; H and C at 2097152 identical presentations.'
        freeze(O / 'plan.json', base)
        sources = read(small / 'execution_sources.json')
        for name in ('separate_heads.py', 'head_pilot.py', 'preflight.py', 'goal_switch_diagnostic.py'):
            sources['local'][name] = sha(HERE / name)
        freeze(O / 'execution_sources.json', sources)

def run(job):
    import paths
    from queue_runtime import completed, verify_sources
    verify_sources()
    if completed(job):
        return
    assert job['seed'] == SEED and job['cohort'] == O.name
    arm = job['arm']
    if arm == 'H':
        from separate_heads import install
        install()
    else:
        assert arm == 'C' and job['kind'] == 'arena'

        def control_paths(arm, budget, seed):
            assert (arm, budget, seed) == ('C', 4, SEED)
            root = OUT / 'small' / 'runs' / f'C_b4_s{seed}'
            return (root / 'final.pth', root / 'results.json')
        paths.checkpoint_paths = control_paths
    if job['kind'] == 'train':
        from preflight import certify
        from train import train
        certify(arm)
        assert train(job) == 0
    elif job['kind'] == 'validate':
        from evaluate import validation
        assert validation(job) == 0
    else:
        from evaluate import arena
        assert job['kind'] == 'arena' and arena(job) == 0
    assert completed(job)
if __name__ == '__main__':
    if sys.argv[1] == 'prepare':
        prepare()
    else:
        with lock(OUT / 'gpu.lock'):
            run(json.loads(sys.argv[1]))
