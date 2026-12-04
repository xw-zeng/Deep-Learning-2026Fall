"""Shared deterministic training and checkpoint helpers."""
from project import ROOT as PROJECT_ROOT, input_path
import os, sys, pathlib, json, time, random, hashlib
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['OMP_NUM_THREADS'] = '4'
os.environ['OPENBLAS_NUM_THREADS'] = '4'
os.environ['RAYON_NUM_THREADS'] = '4'
ROOT = PROJECT_ROOT
sys.path.insert(0, str(ROOT / 'proposal/foundation/immortal_data'))
from runtime import np, libriichi, loader, extract, UPSTREAM
from stream import records_for, iter_batches, iter_grp_examples
import torch
from model import Brain, DQN, AuxNet, GRP
from lr_scheduler import LinearWarmUpCosineAnnealingLR
torch.set_num_threads(4)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.use_deterministic_algorithms(True)

def save_torch(path, obj):
    path = pathlib.Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, path)

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def rng_state():
    ns = np.random.get_state()
    return {'python': random.getstate(), 'numpy': {'name': ns[0], 'keys': ns[1].tolist(), 'pos': ns[2], 'gauss': ns[3], 'cached': ns[4]}, 'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all()}

def restore_rng(s):
    random.setstate(s['python'])
    n = s['numpy']
    np.random.set_state((n['name'], np.asarray(n['keys'], dtype=np.uint32), n['pos'], n['gauss'], n['cached']))
    torch.set_rng_state(s['torch'].cpu())
    torch.cuda.set_rng_state_all([x.cpu() for x in s['cuda']])

def digest(module):
    h = hashlib.sha256()
    for key, x in module.state_dict().items():
        h.update(key.encode())
        h.update(x.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

class TrainingStream:
    """One decoded match in memory, deterministic local shuffles and exact cursor."""

    def __init__(self, state=None):
        self.records = records_for('train')
        self.rewards = dict(np.load(OUT / 'rewards.npz', allow_pickle=False))
        self.seed = CFG['seeds']['data']
        self.state = state.copy() if state else {'epoch': 0, 'file_position': 0, 'row_offset': 0, 'consumed': 0, 'chain': '0' * 64}
        self.cache_key = None
        self.cache = None

    def load_current(self):
        s = self.state
        if s['file_position'] == len(self.records):
            s['epoch'] += 1
            s['file_position'] = 0
            s['row_offset'] = 0
        key = (s['epoch'], s['file_position'])
        if key == self.cache_key:
            return
        order = np.random.default_rng(np.random.SeedSequence([self.seed, s['epoch']])).permutation(len(self.records))
        rec = self.records[int(order[s['file_position']])]
        path = input_path(rec['normalized_file'])
        assert sha(path) == rec['normalized_sha256']
        xs = []
        masks = []
        acts = []
        targets = []
        nr = []
        ids = []
        for game in loader().load_gz_log_files([str(path)])[0]:
            p, obs, lab = extract(game)
            xs.extend(obs)
            masks.extend(lab['masks'])
            acts.extend(lab['actions'])
            nr.extend(lab['next_rank'])
            targets.extend(CFG['policy']['gamma'] ** lab['steps_to_done'] * self.rewards[rec['match_id']][lab['at_kyoku'], p])
            ids.extend(((rec['match_id'], p, i) for i in range(len(obs))))
        perm = np.random.default_rng(np.random.SeedSequence([self.seed, s['epoch'], s['file_position'], 1])).permutation(len(xs))
        self.cache = (xs, np.asarray(masks), np.asarray(acts), np.asarray(targets, dtype=np.float32), np.asarray(nr), ids, perm)
        self.cache_key = key

    def next(self, batch_size):
        xs = []
        m = []
        a = []
        y = []
        r = []
        ids = []
        while len(xs) < batch_size:
            self.load_current()
            obs, mask, action, target, rank, identity, perm = self.cache
            s = self.state
            count = min(batch_size - len(xs), len(perm) - s['row_offset'])
            ix = perm[s['row_offset']:s['row_offset'] + count]
            xs.extend((obs[int(i)] for i in ix))
            m.extend(mask[ix])
            a.extend(action[ix])
            y.extend(target[ix])
            r.extend(rank[ix])
            ids.extend(((s['epoch'], *identity[int(i)]) for i in ix))
            s['row_offset'] += count
            if s['row_offset'] == len(perm):
                s['file_position'] += 1
                s['row_offset'] = 0
                self.cache_key = None
                self.cache = None
        ident = hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()
        self.state['consumed'] += len(xs)
        self.state['chain'] = hashlib.sha256((self.state['chain'] + ident).encode()).hexdigest()
        return {'obs': np.stack(xs), 'mask': np.stack(m), 'actions': np.asarray(a, dtype=np.int64), 'target': np.asarray(y, dtype=np.float32), 'next_rank': np.asarray(r, dtype=np.int64), 'ids_sha256': ident, 'first_id': ids[0], 'last_id': ids[-1]}
