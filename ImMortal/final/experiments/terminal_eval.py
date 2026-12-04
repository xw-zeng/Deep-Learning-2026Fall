"""One prespecified offline accuracy evaluation of the nine frozen primary policies."""
from project import DATA_ROOT, read_json, input_path, test_ids
import collections
import datetime
import hashlib
import json
import pathlib
import sys
import time
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / 'final/runs'
sys.path.insert(0, str(ROOT / 'proposal/foundation/immortal_train'))
import common as c
from model import Brain, DQN
sys.path.insert(0, str(ROOT / 'milestone/offline_experiments_20261113'))
from process_support import atomic, lock
torch, np = (c.torch, c.np)

def read(p):
    return read_json(p)

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def predict(row, brain, dqn, affine):
    corrects = collections.Counter()
    totals = collections.Counter()
    for game in c.loader().load_gz_log_files([str(row['normalized_file'])])[0]:
        p, obs, lab = c.extract(game)
        for start in range(0, len(obs), 128):
            sl = slice(start, start + 128)
            x = torch.from_numpy(np.stack(obs[sl])).cuda()
            masks = torch.from_numpy(lab['masks'][sl]).cuda()
            phi = brain(x)
            if affine is not None:
                gamma, beta = affine[:, 0].chunk(2)
                phi = (1 + gamma) * phi + beta
            decision = dqn(phi, masks).argmax(-1).cpu().numpy()
            correct = decision == lab['actions'][sl]
            features = lab['grp_feature'][lab['at_kyoku'][sl]]
            scores = np.rint(features[:, 3:] * 10000).astype(int)
            gap = scores.max(1) - scores[:, p]
            periods = np.where(features[:, 0] < 4, 'east', 'south_or_later')
            gaps = np.where(gap == 0, 'leader_or_tied', np.where(gap <= 8000, 'behind_up_to_8000', 'behind_over_8000'))
            buckets = {'all': np.ones(len(gap), dtype=bool), 'multiple_legal': lab['masks'][sl].sum(1) > 1}
            for j in ('east', 'south_or_later'):
                buckets[j] = periods == j
            for j in ('leader_or_tied', 'behind_up_to_8000', 'behind_over_8000'):
                buckets[j] = gaps == j
            for k, mask in buckets.items():
                corrects[k] += int(correct[mask].sum())
                totals[k] += int(mask.sum())
    return {k: {'correct': corrects[k], 'n': v} for k, v in totals.items()}

def main():
    assert read(OUT / 'status.json')['state'] == 'core_complete'
    assert read(OUT / 'history_status.json')['state'] == 'history_complete'
    plan = read(OUT / 'expanded/plan.json')
    seal = test_ids()
    rows = [dict(r, normalized_file=input_path(r['normalized_file'])) for r in read(DATA_ROOT / 'manifest.json')['matches'] if r['split'] == 'test']
    assert len(seal) == len(rows) == 100 and {r['match_id'] for r in rows} == seal
    dev = read(OUT / 'expanded/dataset.json')['confirmation_validation'][0]
    out = OUT / 'terminal_test'
    out.mkdir(exist_ok=True)
    models = []
    for arm in ('A', 'C', 'W'):
        for seed in plan['seeds']:
            root = OUT / 'expanded/runs' / f'{arm}_b4_s{seed}'
            result = read(root / 'results.json')
            cp = root / 'final.pth'
            assert sha(cp) == result['checkpoint_sha256']
            models.append((arm, seed, root, cp, result))
    freeze = {'policies': {f'{arm}_{s}': r['checkpoint_sha256'] for arm, s, _, _, r in models}, 'analysis_source': sha(pathlib.Path(__file__)), 'scope': 'Standard mode only, match-macro action accuracy; categories by round-start position and stage; no selection.'}
    if (out / 'freeze.json').exists():
        assert read(out / 'freeze.json') == freeze
    else:
        atomic(out / 'freeze.json', freeze)
    assert all((sha(r['normalized_file']) == r['normalized_sha256'] for r in rows))
    summary = []
    with torch.inference_mode():
        for arm, s, root, cp, r in models:
            state = torch.load(cp, map_location='cpu', weights_only=True)
            brain = Brain(version=3, conv_channels=192, num_blocks=40).cuda().eval()
            brain.load_state_dict(state['mortal'])
            dqn = DQN(version=3).cuda().eval()
            dqn.load_state_dict(state['current_dqn'])
            assert c.digest(brain) == r['final_digests']['mortal'] and c.digest(dqn) == r['final_digests']['current_dqn']
            affine = None if arm == 'A' else state['conditioner']['affine.weight'].cuda()
            check = predict(dev, brain, dqn, affine)['all']
            known = next((j for j in read(root / 'validation.json')['per_match'] if j['match_id'] == dev['match_id'] and j['goal'] == 'standard'))
            assert abs(check['correct'] / check['n'] - known['action_accuracy']) < 1e-06
            per = []
            for row in rows:
                dest = out / f'{arm}_{s}' / (row['match_id'] + '.json')
                if not dest.exists():
                    atomic(dest, {'match_id': row['match_id'], 'checkpoint_sha256': r['checkpoint_sha256'], 'groups': predict(row, brain, dqn, affine)})
                rec = read(dest)
                assert rec['checkpoint_sha256'] == r['checkpoint_sha256']
                per.append(rec)
            for group in per[0]['groups']:
                values = [j['groups'][group] for j in per if j['groups'][group]['n']]
                summary.append({'arm': arm, 'seed': s, 'group': group, 'matches': len(values), 'decisions': sum((v['n'] for v in values)), 'match_macro_accuracy': float(np.mean([v['correct'] / v['n'] for v in values]))})
            atomic(out / 'summary.json', summary)
    atomic(out / 'complete.json', {'passed': True, 'policies': len(models), 'matches': len(rows), 'summary_sha256': sha(out / 'summary.json')})
    import subprocess
    subprocess.run([sys.executable, '-B', str(HERE / 'verify_results.py')], check=True)
if __name__ == '__main__':
    with lock(OUT / 'gpu.lock'):
        main()
