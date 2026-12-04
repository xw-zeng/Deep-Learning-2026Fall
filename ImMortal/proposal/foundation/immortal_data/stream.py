"""Streaming datasets over a frozen manifest, without training or fake rewards.
Policy batches expose the metadata required to attach a future train-only GRP.
GRP examples contain public score-history prefixes and final rank labels.
"""
from project import DATA_ROOT, input_path
import json, hashlib
from runtime import ROOT, np, loader, extract

def records_for(split, manifest_path=None):
    if split not in ('train', 'validation', 'test'):
        raise ValueError(split)
    manifest_path = manifest_path or DATA_ROOT / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    return [r for r in manifest['matches'] if r['split'] == split]

def iter_batches(split='train', batch_size=128, manifest_path=None):
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    keys = ('actions', 'next_rank', 'final_rank', 'steps_to_done', 'at_kyoku', 'dones', 'apply_gamma')
    xs = []
    ms = []
    labels = {k: [] for k in keys}
    identities = []

    def batch():
        return dict(obs=np.stack(xs), mask=np.stack(ms), **{k: np.asarray(v) for k, v in labels.items()}, sample_ids=identities)
    for rec in records_for(split, manifest_path):
        path = input_path(rec['normalized_file'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != rec['normalized_sha256']:
            raise ValueError('file hash mismatch')
        for game in loader().load_gz_log_files([str(path)])[0]:
            p, obs, lab = extract(game)
            for i, x in enumerate(obs):
                xs.append(x)
                ms.append(lab['masks'][i])
                for k in keys:
                    labels[k].append(lab[k][i])
                identities.append((rec['match_id'], p, i))
                if len(xs) == batch_size:
                    yield batch()
                    xs = []
                    ms = []
                    labels = {k: [] for k in keys}
                    identities = []
    if xs:
        yield batch()

def iter_grp_examples(split='train'):
    index = json.loads((DATA_ROOT / 'artifact_index.json').read_text(encoding='utf8'))
    for rec in records_for(split):
        artifact = index[rec['match_id']]
        path = input_path(artifact['label_file'])
        if hashlib.sha256(path.read_bytes()).hexdigest() != artifact['label_file_sha256']:
            raise ValueError('label artifact hash mismatch')
        with np.load(path, allow_pickle=False) as z:
            features = z['p0_grp_feature']
            ranks = z['p0_rank_by_player']
        for i in range(len(features)):
            yield dict(match_id=rec['match_id'], boundary=i, features=features[:i + 1].copy(), rank_by_player=ranks.copy())
