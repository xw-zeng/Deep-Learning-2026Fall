"""Select the nested cohort before training, verify records, and form causal GRP deltas."""
from project import input_path, weight_path
from env import *
import collections
import shutil
OLD = ARCHIVE / 'data_preparation'
SMALL = OUT / 'small'
LARGE = OUT / 'expanded'

def select():
    ds = read(LEGACY / 'dataset.json')
    all_rows = read(OLD / 'manifest.json')['matches']
    original = {r['match_id'] for r in ds['train']}
    dev = ds['screen_validation'] + ds['confirmation_validation']
    excluded = original | TEST | {r['match_id'] for r in dev}
    buckets = collections.defaultdict(list)
    for row in all_rows:
        if row['split'] == 'train' and row['match_id'] not in excluded:
            buckets[row['match_id'][:6]].append(row)
    rng = np.random.default_rng(2026112101)
    assert len(buckets) == 12 and len(original) == 800
    extra = []
    for month in sorted(buckets):
        candidates = sorted(buckets[month], key=lambda r: r['match_id'])
        extra.extend((candidates[i] for i in sorted(rng.choice(len(candidates), 200, replace=False))))
    rows = ds['train'] + extra
    assert len({r['canonical_sha256'] for r in rows + dev}) == 3300
    assert not {r['match_id'] for r in rows} & excluded.difference(original)
    return (ds, extra)

def prepare():
    ds, extra = select()
    SMALL.mkdir(exist_ok=True)
    LARGE.mkdir(exist_ok=True)
    for n in ('dataset.json', 'rewards.npz', 'weight_stats.json'):
        shutil.copyfile(LEGACY / n, SMALL / n)
    ids = [r['match_id'] for r in extra]
    atomic(OUT / 'selection.json', {'new_ids': ids, 'seed': 2026112101, 'extra_per_month': 200})
    audit.DATA = OUT / 'audit'
    records = []
    for i, row in enumerate(extra):
        mid = row['match_id']
        path = input_path(row['normalized_file'])
        assert sha(path) == row['normalized_sha256']
        record = {**row, 'normalized_file': str(path)}
        dest = OUT / 'audit' / 'records' / (mid + '.json')
        if not dest.exists():
            result = audit.audit_match(record, privacy=True)
            if i % 400 == 0:
                result['visible_prefix'] = audit.causal_audit(record)
            atomic(dest, result)
        result = read(dest)
        label = input_path(result['label_file'])
        assert result['match_id'] == mid and result['privacy_rows'] == result['counts']['rows'] and (sha(label) == result['label_file_sha256'])
        records.append({**record, 'audit_rows': result['counts']['rows'], 'label_file': str(label)})
        if (i + 1) % 25 == 0:
            atomic(OUT / 'preparation_progress.json', {'audited_new_matches': i + 1, 'target': len(extra), 'unix': time.time()})
    train = ds['train'] + records
    ds = {**ds, 'train': train}
    atomic(LARGE / 'dataset.json', ds)
    checkpoint = weight_path('grp')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    training = set(state['training_ids'])
    assert {r['match_id'] for r in train} <= training
    assert not training & (TEST | {r['match_id'] for r in ds['screen_validation'] + ds['confirmation_validation']})
    grp = c.GRP()
    grp.load_state_dict(state['model'])
    grp.eval()
    utility = np.array([[3, 1.5, 0, -4.5], [1, 0, 0, 0], [0, 0, 0, -1]], dtype=np.float64).T
    scales = np.array(read(LEGACY / 'configs/plan.json')['label_scales'])
    with np.load(LEGACY / 'rewards.npz') as bank:
        rewards = {k: bank[k] for k in bank.files}
    with torch.inference_mode():
        for start in range(0, len(records), 16):
            xs = []
            spans = []
            for row in records[start:start + 16]:
                with np.load(row['label_file']) as z:
                    features = z['p0_grp_feature']
                    ranks = z['p0_rank_by_player']
                spans.append((row['match_id'], len(xs), len(features), ranks))
                xs.extend((torch.from_numpy(features[:j + 1].copy()) for j in range(len(features))))
            matrices = grp.calc_matrix(grp(xs)).numpy()
            assert np.allclose(matrices.sum(-1), 1) and np.allclose(matrices.sum(-2), 1)
            for mid, offset, n, ranks in spans:
                phi = matrices[offset:offset + n] @ utility
                delta = np.diff(np.concatenate([phi, utility[ranks][None]]), axis=0)
                assert np.allclose(delta.sum(0), utility[ranks] - phi[0])
                rewards[mid] = delta * scales
    with (LARGE / 'pending.npz').open('wb') as f:
        np.savez_compressed(f, **rewards)
    os.replace(LARGE / 'pending.npz', LARGE / 'rewards.npz')
    shutil.copyfile(LEGACY / 'weight_stats.json', LARGE / 'weight_stats.json')
    atomic(OUT / 'data_ready.json', {'matches': len(train), 'actions': sum((r['audit_rows'] for r in train)), 'test_ids_excluded': len(TEST), 'grp_sha256': sha(checkpoint), 'datasets': {str(p): sha(p) for d in (LARGE, SMALL) for p in (d / 'dataset.json', d / 'rewards.npz', d / 'weight_stats.json')}})
if __name__ == '__main__':
    with lock(OUT / 'prepare.lock'):
        if not (OUT / 'data_ready.json').exists():
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(2147483649)
            prepare()
