from project import DATA_ROOT, input_path, weight_path
from env import *
from concurrent.futures import ThreadPoolExecutor

def prepare():
    if (O / 'data_ready.json').exists():
        return
    manifest = read(DATA_ROOT / 'manifest.json')
    ix = read(DATA_ROOT / 'artifact_index.json')
    rows = []
    audits = {r['match_id']: r for r in read(DATA_ROOT / 'audit_results.json')['matches']}
    for r in manifest['matches']:
        if r['split'] == 'test':
            continue
        mid = r['match_id']
        r = {**r, 'normalized_file': str(input_path(r['normalized_file'])), 'label_file': str(input_path(ix[mid]['label_file']))}
        assert sha(r['normalized_file']) == r['normalized_sha256'] and sha(r['label_file']) == ix[mid]['label_file_sha256']
        r['audit_rows'] = audits[mid]['counts']['rows']
        rows.append(r)
    train = [r for r in rows if r['split'] == 'train']
    val = sorted([r for r in rows if r['split'] == 'validation'], key=lambda r: hashlib.sha256(('efficiency-val:' + r['match_id']).encode()).hexdigest())
    assert len(train) == 800 and len(val) == 100
    state = torch.load(weight_path('grp'), map_location='cpu', weights_only=True)
    assert {r['match_id'] for r in train} <= set(state['training_ids']) and (not {r['match_id'] for r in val} & set(state['training_ids']))
    grp = c.GRP()
    grp.load_state_dict(state['model'])
    grp.eval()
    xs = []
    spans = []
    for r in rows:
        with np.load(r['label_file'], allow_pickle=False) as z:
            f = z['p0_grp_feature']
            rank = z['p0_rank_by_player']
        start = len(xs)
        xs.extend((torch.from_numpy(f[:k + 1].copy()) for k in range(len(f))))
        spans.append((r['match_id'], len(f), rank, start))
    with torch.inference_mode():
        ev = np.concatenate([grp.calc_matrix(grp(xs[i:i + 256])).numpy() @ PTS for i in range(0, len(xs), 256)])
    rewards = {}
    for mid, n, rank, start in spans:
        phi = ev[start:start + n]
        reward = np.diff(np.r_[phi, PTS[rank][None]], axis=0)
        assert np.allclose(reward.sum(0), PTS[rank] - phi[0]) and np.allclose(reward.sum(1), 0)
        rewards[mid] = reward
    np.savez_compressed(O / 'rewards.npz', **rewards)
    save('dataset.json', {'train': train, 'screen_validation': val[:50], 'confirmation_validation': val[50:], 'screen16_ids': [r['match_id'] for r in val[:16]]})
    checks = []
    for r in (train[0], train[-1], val[0]):
        row = audits[r['match_id']]
        with np.load(r['label_file'], allow_pickle=False) as saved:
            for g in c.loader().load_gz_log_files([r['normalized_file']])[0]:
                p, obs, lab = c.extract(g)
                assert audit.tensors_digest(obs) == row['obs_sha256_by_player'][str(p)]
                assert all((np.array_equal(lab[k], saved[f'p{p}_{k}']) for k in ('actions', 'masks', 'at_kyoku', 'next_rank')))
        checks.append(r['match_id'])
    save('data_ready.json', {'passed': True, 'policy_training_matches': 800, 'train_action_rows': sum((r['audit_rows'] for r in train)), 'development_validation_matches': 100, 'screen_confirmation_split': [50, 50], 'shared_reward_grp_training_matches': 16000, 'grp_seed': 20261027, 'grp_hash': sha(weight_path('grp')), 'reward_hash': sha(O / 'rewards.npz'), 'dataset_hash': sha(O / 'dataset.json'), 'native_feature_regression_matches': checks, 'historical_test_untouched': True, 'note': '800 policy-training games, not an 800-game end-to-end system: all arms share the already trained 16k GRP, whose training excludes these 100 validation games.'})
    log({'data_prepared': True, 'train_rows': sum((r['audit_rows'] for r in train))})

class Stream:

    def __init__(self):
        self.records = read(O / 'dataset.json')['train']
        self.rewards = dict(np.load(O / 'rewards.npz', allow_pickle=False))
        self.epoch = 0
        self.pos = 0
        self.offset = 0
        self.cache = None
        self.consumed = 0
        self.seen = set()
        self.order = None

    def load(self):
        if self.pos == len(self.records):
            self.epoch += 1
            self.pos = 0
            self.offset = 0
            self.order = None
        if self.order is None:
            self.order = np.random.default_rng(np.random.SeedSequence([DATA_SEED, self.epoch])).permutation(len(self.records))
        index = int(self.order[self.pos])
        r = self.records[index]
        mid = r['match_id']
        self.seen.add(mid)
        assert sha(r['normalized_file']) == r['normalized_sha256']
        parts = {k: [] for k in ('obs', 'mask', 'actions', 'target', 'next_rank', 'ids')}
        for g in c.loader().load_gz_log_files([r['normalized_file']])[0]:
            p, obs, lab = c.extract(g)
            n = len(obs)
            parts['obs'].append(np.stack(obs))
            parts['mask'].append(lab['masks'])
            parts['actions'].append(lab['actions'])
            parts['next_rank'].append(lab['next_rank'])
            parts['target'].append(self.rewards[mid][lab['at_kyoku'], p].astype(np.float32))
            parts['ids'].append(np.c_[np.full(n, self.epoch), np.full(n, index), np.full(n, p), np.arange(n)].astype(np.int64))
        self.cache = {k: np.concatenate(v) for k, v in parts.items()}
        n = len(self.cache['actions'])
        assert n == r['audit_rows']
        self.perm = np.random.default_rng(np.random.SeedSequence([DATA_SEED, self.epoch, self.pos, 1])).permutation(n)

    def next(self, bs):
        parts = {k: [] for k in ('obs', 'mask', 'actions', 'target', 'next_rank', 'ids')}
        count = 0
        while count < bs:
            check()
            if self.cache is None:
                self.load()
            n = min(bs - count, len(self.perm) - self.offset)
            ii = self.perm[self.offset:self.offset + n]
            for k, v in self.cache.items():
                parts[k].append(v[ii])
            count += n
            self.offset += n
            if self.offset == len(self.perm):
                self.pos += 1
                self.offset = 0
                self.cache = None
        self.consumed += bs
        batch = {k: v[0] if len(v) == 1 else np.concatenate(v) for k, v in parts.items()}
        batch['cursor'] = {'epoch': self.epoch, 'file_position': self.pos, 'row_offset': self.offset, 'consumed': self.consumed, 'distinct_matches': len(self.seen)}
        return batch

class Feed:

    def __init__(self, bs, method):
        self.stream = Stream()
        self.bs = bs
        self.method = method
        self.pool = ThreadPoolExecutor(max_workers=1) if method != 'native' else None
        self.future = None
        if self.pool:
            self.future = self.pool.submit(self.produce)

    def produce(self):
        b = self.stream.next(self.bs)
        if self.method == 'prefetch_pinned':
            for k in ('obs', 'mask', 'actions', 'target', 'next_rank'):
                b[k] = torch.from_numpy(b[k]).pin_memory()
        return b

    def next(self):
        if not self.pool:
            return self.produce()
        b = self.future.result()
        self.future = self.pool.submit(self.produce)
        return b

    def close(self):
        if self.pool:
            self.pool.shutdown(wait=True, cancel_futures=True)
if __name__ == '__main__':
    prepare()
