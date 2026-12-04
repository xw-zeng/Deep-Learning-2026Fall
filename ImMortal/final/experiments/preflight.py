"""Exercise the new cohort cursor, objective, checkpoint, and interrupted trace."""
import os
import subprocess
import sys
from env import *

def trial(arm, fault, trial_id):
    if O.name == 'separate_heads':
        from separate_heads import install
        install()
    if O.name.startswith('history_'):
        from history import install
        install(O.name.removeprefix('history_'))
    from train import train
    job = {'id': trial_id, 'arm': arm, 'budget': 1, 'seed': 202611126, 'selftest': True, 'selftest_fault': fault}
    return train(job)

def certify(arm):
    marker = O / 'certificates' / (arm + '.json')
    if marker.exists():
        r = read(marker)
        assert r['passed'] and r['source'] == sha(O / 'execution_sources.json') and (r['dataset'] == sha(O / 'dataset.json'))
        return
    tag = f'cert_{arm}_{time.time_ns()}'
    results = []
    for mode in ('clean', 'fault'):
        trial_id = tag + '_' + mode
        args = [sys.executable, '-B', str(HERE / 'preflight.py'), arm, mode, trial_id]
        code = subprocess.run(args).returncode
        if mode == 'fault':
            assert code == 86
            code = subprocess.run(args).returncode
        assert code == 0
        root = O / 'selftest/training' / trial_id
        result = read(root / 'results.json')
        if mode == 'fault':
            assert result['overlap_steps_verified_this_resume'] == 1
        results.append((root, result))

    def equal(a, b):
        if isinstance(a, torch.Tensor):
            return torch.equal(a, b)
        if isinstance(a, dict):
            return a.keys() == b.keys() and all((equal(v, b[k]) for k, v in a.items()))
        if isinstance(a, (list, tuple)):
            return len(a) == len(b) and all((equal(x, y) for x, y in zip(a, b)))
        return a == b
    states = [torch.load(p / 'final.pth', map_location='cpu', weights_only=True) for p, r in results]
    keys = ['mortal', 'current_dqn', 'aux_net', 'optimizer', 'scaler', 'rng', 'stream', 'chain', 'samples']
    if arm != 'A':
        keys += ['conditioner']
    if O.name.startswith('history_'):
        keys += ['history']
    assert all((equal(states[0][k], states[1][k]) for k in keys))
    assert results[0][1]['final_digests'] == results[1][1]['final_digests']
    atomic(marker, {'passed': True, 'arm': arm, 'verified_fields': keys, 'source': sha(O / 'execution_sources.json'), 'dataset': sha(O / 'dataset.json'), 'trials': [str(p) for p, _ in results]})
if __name__ == '__main__':
    sys.exit(trial(sys.argv[1], sys.argv[2] == 'fault', sys.argv[3]))
