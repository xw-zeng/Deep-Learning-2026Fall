"""Verify comparison identities and export training and development evidence."""
from project import DATA_ROOT
import sys
from env import *
from summarize import table

def screen():
    ds = read(LEGACY / 'dataset.json')
    original = read(DATA_ROOT / 'manifest.json')['matches']
    sealed = [r for r in original if r['split'] == 'test']
    ids = set(read(OUT / 'selection.json')['new_ids'])
    expanded = read(ARCHIVE / 'data_preparation/manifest.json')['matches']
    new = [r for r in expanded if r['match_id'] in ids]
    allowed = ds['train'] + new
    held = ds['confirmation_validation'] + ds['screen_validation'] + sealed
    assert len(allowed) == 3200 and len(held) == 200
    for key in ('match_id', 'canonical_sha256', 'raw_sha256'):
        if all((key in r for r in allowed + held)):
            a = {r[key] for r in allowed}
            b = {r[key] for r in held}
            assert len(a) == len(allowed) and len(b) == len(held) and (not a & b)
    assert len({r['canonical_sha256'] for r in allowed + held}) == 3400
    atomic(OUT / 'split_identity_check.json', {'training': 3200, 'development': 100, 'sealed_test': 100, 'unique_canonical_match_hashes': 3400, 'test_access': 'manifest identities only'})

def main():
    from collections import defaultdict
    from paths import checkpoint_paths
    tracks = defaultdict(set)
    logs = []
    for cohort in ('small', 'expanded', 'history_ordered', 'history_shuffled', 'history_bag'):
        root = OUT / cohort
        if not root.is_dir():
            continue
        for marker in sorted((root / 'completed').glob('train*.json')):
            entry = read(marker)
            j = entry['job']
            if j.get('selftest'):
                continue
            if entry.get('reused'):
                paths = [pathlib.Path(p) for p in entry['artifacts']]
                report = next((p for p in paths if p.suffix == '.json'))
            else:
                report = root / 'runs' / f"{j['arm']}_b{j['budget']}_s{j['seed']}" / 'results.json'
            result = read(report)
            assert result['passed'] and result['samples'] == 524288 * j['budget']
            group = 'expanded' if cohort == 'expanded' else 'small'
            for k in ('chain', 'sample_order_sha256'):
                if k in result:
                    tracks[group, j['budget'], k].add(result[k])
            logs.append(dict(cohort=cohort, arm=j['arm'], seed=j['seed'], budget=j['budget'], presentations=result['samples'], phase_training_seconds=result['training_seconds'], checkpoint_seconds=result.get('checkpoint_seconds'), peak_allocated_mib=result.get('peak_allocated_mib'), order_digest=result.get('chain', result.get('sample_order_sha256')), reused=entry.get('reused', False), record=str(report)))
    assert all((len(v) == 1 for v in tracks.values())), 'Mismatched example stream for methods/seeds within cohort and budget'
    table('training_by_stage.csv', logs)
    atomic(OUT / 'training_audit.json', {'stages_verified': len(logs), 'identical_available_order_digests_within_cohort_budget': True, 'order_digests': {'/'.join(map(str, k)): next(iter(v)) for k, v in tracks.items()}})
if __name__ == '__main__':
    screen()
    main()
