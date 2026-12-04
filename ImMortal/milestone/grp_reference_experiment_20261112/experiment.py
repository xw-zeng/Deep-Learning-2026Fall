"""GRP data scaling; project inputs are read-only and sealed tests are never read."""
from project import ROOT as PROJECT_ROOT, DATA_ROOT, read_json, input_path, excluded_matches
import os, sys, pathlib, json, hashlib, time, gzip, math, itertools, traceback
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
R = PROJECT_ROOT
O = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(R / 'proposal/foundation/immortal_data'))
from runtime import np, Grp
import audit
import zstandard, torch
from model import GRP
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)
P = np.array(list(itertools.permutations(range(4))))
OH = np.eye(4)[P]
PTS = np.array([3, 1.5, 0, -4.5])
START = time.time()

def sha(b):
    return hashlib.sha256(b).hexdigest()

def save(name, x):
    p = O / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2), encoding='utf8')

def read(p):
    return read_json(p)

def log(x):
    print(json.dumps(x, ensure_ascii=False), flush=True)

def cap():
    assert time.time() - START < 5400, '90 minute runtime cap'
M = read(DATA_ROOT / 'manifest.json')
OLD = excluded_matches()
TEST = {r['match_id'] for r in M['matches'] if r['split'] == 'test'}

def access_guard(event, args):
    if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
        p = pathlib.Path(os.fsdecode(args[0]))
        if any((p.name.startswith(mid) for mid in TEST)):
            raise PermissionError('sealed test file')
sys.addaudithook(access_guard)

def load_old(split):
    ix = read(DATA_ROOT / 'artifact_index.json')
    out = []
    for r in M['matches']:
        if r['split'] != split:
            continue
        mid = r['match_id']
        p = input_path(ix[mid]['label_file'])
        assert sha(p.read_bytes()) == ix[mid]['label_file_sha256']
        with np.load(p, allow_pickle=False) as z:
            f = z['p0_grp_feature'].copy()
            rank = z['p0_rank_by_player'].copy()
        out.append((mid, f, rank))
    return out

def prepare():
    if (O / 'data.npz').exists():
        return
    save('protocol.json', cfg)
    rows = read(DATA_ROOT / 'source_index.json')['index']
    excluded = {r['match_id'] for r in M['matches'] + OLD}
    candidates = sorted([r for r in rows if r['match_id'] not in excluded], key=lambda r: sha(f"20261112:{r['match_id']}".encode()))
    chosen = candidates[:16200]
    assert len(chosen) == 16200
    for i, r in enumerate(chosen):
        r['split'] = 'tuning' if i < 500 else 'fresh_eval' if i < 1000 else 'train_add'
    save('selection.json', chosen)
    source = input_path(M['source']['archive'])
    h = hashlib.sha256()
    with source.open('rb') as stream:
        for chunk in iter(lambda: stream.read(2 ** 22), b''):
            h.update(chunk)
    assert h.hexdigest() == M['source']['sha256']
    original = load_old('train')
    oldval = load_old('validation')
    group = {'train': original.copy(), 'tuning': [], 'fresh_eval': [], 'old_eval': oldval}
    seen = {r['canonical_sha256'] for r in M['matches'] + OLD}
    checks = []
    decomp = zstandard.ZstdDecompressor()
    with source.open('rb') as stream:
        for i, r in enumerate(chosen):
            cap()
            assert r['match_id'] not in TEST
            stream.seek(r['offset'])
            raw = decomp.decompress(stream.read(r['size']), max_output_size=10000000)
            events = [json.loads(l) for l in raw.splitlines() if l.strip()]
            assert events[0]['type'] == 'start_game' and events[-1]['type'] == 'end_game' and (len(events[0]['names']) == 4)
            fp = audit.fingerprint(events)
            assert fp not in seen, ('duplicate canonical match; stop without replacement', r['match_id'])
            seen.add(fp)
            g = Grp.load_log(raw.decode())
            f = g.take_feature().copy()
            rank = np.array(list(g.take_rank_by_player()), dtype=np.int64)
            final = np.array(g.take_final_scores())
            starts = [j for j, e in enumerate(events) if e['type'] == 'start_kyoku']
            expected = []
            for j in starts:
                e = events[j]
                assert e['bakaze'] in ('E', 'S', 'W')
                expected.append([{'E': 0, 'S': 4, 'W': 8}[e['bakaze']] + e['kyoku'] - 1, e['honba'], e['kyotaku'], *[s / 10000 for s in e['scores']]])
            assert np.array_equal(f, np.array(expected)) and np.isfinite(f).all()
            last = starts[-1]
            score = np.array(events[last]['scores'], dtype=np.int64)
            for e in events[last + 1:]:
                if e['type'] == 'reach_accepted':
                    score[e['actor']] -= 1000
                elif e['type'] in ('hora', 'ryukyoku'):
                    score += np.array(e['deltas'], dtype=np.int64)
            independent = np.argsort(np.argsort(-score, kind='stable'), kind='stable')
            assert np.array_equal(rank, independent)
            score[np.argmin(independent)] += 100000 - int(score.sum())
            assert np.array_equal(score, final)
            row = (r['match_id'], f, rank)
            group['train' if r['split'] == 'train_add' else r['split']].append(row)
            checks.append({'id': r['match_id'], 'canonical_sha256': fp, 'raw_sha256': sha(raw), 'rounds': len(f), 'split': r['split']})
            if (i + 1) % 1000 == 0:
                log({'prepared': i + 1, 'seconds': round(time.time() - START, 1)})
    store = {}
    for split, rs in group.items():
        store[split + '_features'] = np.concatenate([r[1] for r in rs])
        store[split + '_lengths'] = np.array([len(r[1]) for r in rs])
        store[split + '_ranks'] = np.stack([r[2] for r in rs])
        store[split + '_ids'] = np.array([r[0] for r in rs])
    np.savez_compressed(O / 'data.npz', **store)
    save('data_audit.json', {'passed': True, 'new_matches': len(checks), 'checks': checks, 'counts': {k: len(v) for k, v in group.items()}, 'test_files_read': False, 'test_archive_members_extracted': False, 'audit_scope': 'GRP public round-start features and terminal rank/score; not full policy action audit', 'source_sha256': h.hexdigest(), 'data_sha256': sha((O / 'data.npz').read_bytes()), 'seconds': time.time() - START})
    log({'prepared_all': {k: len(v) for k, v in group.items()}})

def dataset(split, n=None):
    with np.load(O / 'data.npz', allow_pickle=False) as z:
        lengths = z[split + '_lengths'][:n]
        ranks = z[split + '_ranks'][:n]
        ids = z[split + '_ids'][:n]
        f = z[split + '_features'][:int(lengths.sum())]
    xs = []
    ys = []
    mi = []
    current = []
    at = 0
    for j, (length, rank) in enumerate(zip(lengths, ranks)):
        a = f[at:at + length]
        at += length
        y = np.flatnonzero((P == rank).all(1)).item()
        for i in range(length):
            xs.append(torch.from_numpy(a[:i + 1].copy()))
            ys.append(y)
            mi.append(j)
            current.append(a[i])
    mi = np.array(mi)
    return {'xs': xs, 'y': torch.tensor(ys), 'mi': mi, 'ids': ids, 'x': np.stack(current), 'ranks': ranks}

def predict(model, d):
    rows = []
    model.eval()
    with torch.inference_mode():
        for i in range(0, len(d['xs']), 256):
            rows.append(model(d['xs'][i:i + 256]).numpy())
    return np.concatenate(rows)

def metric(logits, d):
    z = logits - logits.max(1, keepdims=True)
    lp = z - np.log(np.exp(z).sum(1, keepdims=True))
    p = np.exp(lp)
    y = d['y'].numpy()
    mi = d['mi']
    rank = np.einsum('nc,cpr->npr', p, OH)
    true = OH[y]
    assert np.isfinite(lp).all() and np.allclose(p.sum(1), 1)
    v = {'ce': -lp[np.arange(len(y)), y], 'accuracy': (p.argmax(1) == y).astype(float), 'rank_brier': ((rank - true) ** 2).sum(2).mean(1), 'points_mse': ((rank @ PTS - PTS[P[y]]) ** 2).mean(1)}
    pm = {k: np.bincount(mi, weights=a) / np.bincount(mi) for k, a in v.items()}
    out = {'matches': len(d['ids']), 'prefixes': len(y), 'match_mean_ce': float(pm['ce'].mean()), 'prefix_ce': float(v['ce'].mean()), 'prefix_accuracy': float(v['accuracy'].mean()), 'match_accuracy': float(pm['accuracy'].mean()), 'rank_brier': float(pm['rank_brier'].mean()), 'points_mse': float(pm['points_mse'].mean()), 'per_match': {k: a.tolist() for k, a in pm.items()}}
    out['stage_ce'] = {name: float(v['ce'][mask].mean()) for name, mask in [('E1', d['x'][:, 0] == 0), ('E2_E4', (d['x'][:, 0] > 0) & (d['x'][:, 0] < 4)), ('S_plus', d['x'][:, 0] >= 4)]}
    return out

def train(n, seed):
    name = f'n{n}_seed{seed}'
    if (O / (name + '_summary.json')).exists():
        return
    cap()
    started = time.time()
    d = dataset('train', n)
    tune = dataset('tuning')
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = GRP()
    opt = torch.optim.AdamW(m.parameters(), lr=0.001, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.2, patience=2, threshold=0.001, threshold_mode='abs', min_lr=1e-05)
    best = math.inf
    stopbest = math.inf
    stale = 0
    trace = []
    beststep = None
    for step in range(1, 6001):
        cap()
        m.train()
        ix = rng.integers(0, len(d['xs']), 128)
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(m([d['xs'][int(i)] for i in ix]), d['y'][ix])
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 10, error_if_nonfinite=True)
        opt.step()
        if step % 250:
            continue
        met = metric(predict(m, tune), tune)
        ce = met['match_mean_ce']
        schedule.step(ce)
        if ce < best:
            best = ce
            beststep = step
            torch.save({'model': m.state_dict(), 'n': n, 'seed': seed, 'step': step, 'tuning_ce': ce, 'training_ids': d['ids'].tolist(), 'protocol_sha256': sha((O / 'protocol.json').read_bytes())}, O / (name + '.pth'))
        if ce < stopbest - 0.001:
            stopbest = ce
            stale = 0
        else:
            stale += 1
        row = {'n': n, 'seed': seed, 'step': step, 'batch_loss': float(loss.detach()), 'tuning_ce': ce, 'best_tuning_ce': best, 'lr': opt.param_groups[0]['lr'], 'seconds': round(time.time() - started, 1)}
        trace.append(row)
        save(name + '_progress.json', trace)
        log(row)
        if step >= 1500 and stale >= 8:
            break
    save(name + '_summary.json', {'n': n, 'seed': seed, 'steps': step, 'best_step': beststep, 'best_tuning_ce': best, 'sample_presentations': step * 128, 'train_prefixes': len(d['xs']), 'seconds': time.time() - started, 'trace': trace})

def evaluate_all():
    cfg = read(O / 'protocol.json')
    result = {}
    preds = {}
    for split in ('fresh_eval',):
        d = dataset(split)
        result[split] = {}
        preds[split] = {}
        paths = {f'n{n}_seed{s}': O / f'n{n}_seed{s}.pth' for n in cfg['training_sizes'] for s in cfg['training_seeds']}
        for name, p in paths.items():
            state = torch.load(p, map_location='cpu', weights_only=True)
            m = GRP()
            m.load_state_dict(state.get('model', state), strict=True)
            logits = predict(m, d)
            result[split][name] = metric(logits, d)
            preds[split][name] = logits
        result[split]['uniform'] = metric(np.zeros((len(d['y']), 24)), d)
        np.savez_compressed(O / (split + '_predictions.npz'), **preds[split], labels=d['y'].numpy(), match_index=d['mi'], match_ids=d['ids'])
        log({'evaluated': split})
    save('metrics.json', result)
    assert sha((DATA_ROOT / 'manifest.json').read_bytes()) == cfg['initial_project_manifest_sha256']
    save('completion.json', {'completed': True, 'test_files_opened': False, 'policy_training': False, 'seconds_this_process': time.time() - START})
if __name__ == '__main__':
    try:
        mode = sys.argv[1]
        if mode == 'prepare':
            prepare()
        elif mode == 'train':
            train(int(sys.argv[2]), int(sys.argv[3]))
        elif mode == 'evaluate':
            evaluate_all()
        elif mode == 'all':
            prepare()
            for n in (800, 4000, 16000):
                for seed in (20261027, 20261028, 20261029):
                    train(n, seed)
            evaluate_all()
    except BaseException as e:
        save('failure_' + sys.argv[1] + '.json', {'error': repr(e), 'traceback': traceback.format_exc()})
        raise
