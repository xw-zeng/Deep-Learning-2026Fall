from env import *
from concurrent.futures import ThreadPoolExecutor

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

def stream_state(feed):
    s = feed.stream
    return {'epoch': s.epoch, 'pos': s.pos, 'offset': s.offset, 'consumed': s.consumed, 'seen': sorted(s.seen)}

def restore_stream(feed, state):
    assert feed.method == 'native'
    s = feed.stream
    for name in ('epoch', 'pos', 'offset', 'consumed'):
        setattr(s, name, int(state[name]))
    s.seen = set(state['seen'])
    s.cache = None
    s.order = None
    assert 0 <= s.pos <= len(s.records) and s.offset >= 0
    assert s.pos < len(s.records) or s.offset == 0
