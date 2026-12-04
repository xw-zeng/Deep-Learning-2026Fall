"""Steps 0/1 only: deterministic manifest, native dataset, independent audits.
No torch model, backpropagation, optimizer, or training is executed.
"""
from project import ROOT as PROJECT_ROOT, DATA_ROOT, input_path
import argparse, collections, copy, gzip, hashlib, json, os, pathlib, re, sys, time, traceback
from runtime import ROOT, UPSTREAM, COMMIT, np, libriichi, loader, extract, Grp
OUT = PROJECT_ROOT / 'proposal/runs/normalized'
DATA = PROJECT_ROOT / 'proposal/runs/normalized'
SEED = 20261019

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf8')

def serialized(events):
    return '\n'.join((json.dumps(e, ensure_ascii=False, separators=(',', ':'), sort_keys=True) for e in events)) + '\n'

def fingerprint(events):
    canonical = [{k: v for k, v in e.items() if k not in ('names', 'id', 'seed', 'log_id')} if e['type'] == 'start_game' else e for e in events]
    return sha(serialized(canonical).encode())

def ranks(scores):
    return np.argsort(np.argsort(-np.asarray(scores), kind='stable'), kind='stable').tolist()

def inspect_scores(events):
    scores = None
    pot = 0
    features = []
    rounds = 0
    in_round = False
    settled = False
    boundaries = 0
    ties = 0
    assert events[0]['type'] == 'start_game' and events[-1]['type'] == 'end_game'
    assert len(events[0]['names']) == 4 and len(set(events[0]['names'])) == 4
    assert events[0].get('kyoku_first', 0) == 0 and events[0].get('aka_flag', True)
    for e in events:
        t = e['type']
        if t == 'start_kyoku':
            assert not in_round
            if scores is not None:
                assert scores == e['scores'] and pot == e['kyotaku'], ('round ledger', scores, e)
            else:
                assert e['bakaze'] == 'E' and e['kyoku'] == 1 and (e['oya'] == 0) and (e['scores'] == [25000] * 4)
            assert len(e['tehais']) == 4 and all((len(h) == 13 for h in e['tehais']))
            scores = e['scores'].copy()
            pot = e['kyotaku']
            rounds += 1
            in_round = True
            settled = False
            grand = {'E': 0, 'S': 4, 'W': 8, 'N': 12}[e['bakaze']] + e['kyoku'] - 1
            assert e['oya'] == (e['kyoku'] - 1) % 4
            features.append([grand, e['honba'], pot, *[x / 10000 for x in scores]])
            ties += len(set(scores)) < 4
        elif t == 'reach_accepted':
            assert in_round
            scores[e['actor']] -= 1000
            pot += 1
        elif t in ('hora', 'ryukyoku'):
            assert in_round and 'deltas' in e and (len(e['deltas']) == 4)
            delta = e['deltas']
            awarded = sum(delta)
            assert awarded >= 0 and awarded % 1000 == 0
            pot -= awarded // 1000
            assert pot >= 0
            scores = [a + b for a, b in zip(scores, delta)]
            settled = True
        elif t == 'end_kyoku':
            assert in_round and settled
            in_round = False
            boundaries += 1
        elif t == 'end_game':
            assert not in_round
        if scores is not None:
            assert sum(scores) + 1000 * pot == 100000
    assert rounds == boundaries and rounds > 0
    final_rank = ranks(scores)
    final = scores.copy()
    final[final_rank.index(0)] += pot * 1000
    assert min(scores) < 0 or (features[-1][0] >= 7 and max(scores) >= 30000) or features[-1][0] >= 11, ('premature end', features[-1], scores)
    return dict(features=np.asarray(features, dtype=np.float64), final_scores=final, rank_by_player=final_rank, rounds=rounds, tied_boundaries=ties, remaining_riichi_sticks=pot)

def prepare():
    source = json.loads((DATA_ROOT / 'sample_manifest.json').read_text(encoding='utf8'))
    source = [r for r in source if r['source'] == 'tenhou-houou-2025']
    assert len(source) == 100
    records = []
    seen_id = {}
    seen_fp = {}
    duplicates = []
    for s in source:
        path = DATA_ROOT / s['file']
        raw = path.read_bytes()
        assert sha(raw) == s['sha256']
        events = [json.loads(l) for l in raw.splitlines() if l.strip()]
        ident = pathlib.PurePosixPath(s['member']).name.split('.mjai')[0]
        assert re.fullmatch('\\d{10}gm-[0-9a-f]{4}-\\d{4}-[0-9a-f]+', ident)
        game_type = int(ident.split('gm-')[1].split('-')[0], 16)
        assert game_type & 8 and (not game_type & 16), ('expected four-player hanchan', ident)
        fp = fingerprint(events)
        if ident in seen_id or fp in seen_fp:
            if ident in seen_id:
                assert seen_id[ident] == fp, 'same ID but conflicting content'
            duplicates.append({'match_id': ident, 'canonical_sha256': fp})
            continue
        seen_id[ident] = fp
        seen_fp[fp] = ident
        normalized = serialized(events).encode()
        dest = DATA / 'logs' / (ident + '.json.gz')
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open('wb') as f:
            with gzip.GzipFile(filename='', mode='wb', fileobj=f, mtime=0) as z:
                z.write(normalized)
        records.append(dict(match_id=ident, source_file=str(path), source_member=s['member'], source_url=s['url'], raw_sha256=sha(raw), canonical_sha256=fp, normalized_file=str(dest.relative_to(ROOT)), normalized_sha256=sha(dest.read_bytes())))
    assert len(records) == 100, '100 unique matches required; do not silently reduce or resample'
    ordered = sorted(records, key=lambda r: sha(f"{SEED}:{r['match_id']}".encode()))
    for i, r in enumerate(ordered):
        r['split'] = 'train' if i < 80 else 'validation' if i < 90 else 'test'
    records.sort(key=lambda r: r['match_id'])
    for field in ('match_id', 'canonical_sha256'):
        sets = {s: {r[field] for r in records if r['split'] == s} for s in ('train', 'validation', 'test')}
        assert not sets['train'] & sets['validation'] and (not sets['train'] & sets['test']) and (not sets['validation'] & sets['test'])
    manifest = dict(seed=SEED, split_policy='sort SHA256(seed:match_id), first 80/next 10/last 10; frozen cohort only', scope='100 archive-prefix Tenhou engineering games; not representative research split', dedup_policy='match identity OR canonical events ignoring start metadata/names', duplicates=duplicates, matches=records)
    dump(DATA / 'manifest.json', manifest)
    for s in ('train', 'validation', 'test'):
        dump(DATA / 'splits' / (s + '.json'), [r['match_id'] for r in records if r['split'] == s])
    e = [json.loads(l) for l in input_path(records[0]['source_file']).read_text(encoding='utf8').splitlines()]
    renamed = copy.deepcopy(e)
    renamed[0]['names'] = ['a', 'b', 'c', 'd']
    renamed[0]['id'] = 'different-export-id'
    assert fingerprint(e) == fingerprint(renamed)
    changed = copy.deepcopy(e)
    next((x for x in changed if x['type'] == 'start_kyoku'))['honba'] += 1
    assert fingerprint(e) != fingerprint(changed)
    return manifest

def redact(events, p):
    red = []
    for e in events:
        if e['type'] == 'start_kyoku':
            e = dict(e, tehais=[h if q == p else ['?'] * 13 for q, h in enumerate(e['tehais'])])
        elif e['type'] == 'tsumo' and e['actor'] != p:
            e = dict(e, pai='?')
        red.append(e)
    return red

def tensors_digest(obs):
    h = hashlib.sha256()
    for x in obs:
        h.update(x.tobytes())
    return h.hexdigest()

def audit_match(rec, privacy=True):
    ts = time.perf_counter()
    path = input_path(rec['normalized_file'])
    raw = gzip.decompress(path.read_bytes()).decode()
    events = [json.loads(l) for l in raw.splitlines()]
    expected = inspect_scores(events)
    native_t = time.perf_counter()
    games = loader().load_gz_log_files([str(path)])[0]
    decode_s = time.perf_counter() - native_t
    assert len(games) == 4
    payload = {}
    counts = collections.Counter()
    obs_hashes = {}
    privacy_rows = 0
    label_hash = hashlib.sha256()
    sample_hash = hashlib.sha256()
    first_obs = None
    for game in games:
        p, obs, lab = extract(game)
        n = len(obs)
        assert n > 0
        if first_obs is None:
            first_obs = obs[0].copy()
        assert all((x.shape == (934, 34) and x.dtype == np.float32 and np.isfinite(x).all() for x in obs))
        assert lab['masks'].shape == (n, 46) and lab['masks'][np.arange(n), lab['actions']].all()
        assert all((len(lab[k]) == n for k in ('actions', 'at_kyoku', 'dones', 'apply_gamma', 'next_rank', 'final_rank', 'steps_to_done')))
        assert np.array_equal(lab['grp_feature'], expected['features'])
        assert lab['final_scores'].tolist() == expected['final_scores'] and lab['rank_by_player'].tolist() == expected['rank_by_player']
        assert np.all(np.diff(lab['at_kyoku']) >= 0) and lab['at_kyoku'].max() < expected['rounds']
        assert np.array_equal(lab['dones'], np.r_[np.diff(lab['at_kyoku']) > 0, True])
        assert (lab['steps_to_done'][lab['dones']] == 0).all()
        assert np.array_equal(lab['apply_gamma'], lab['actions'] <= 37)
        assert ((lab['next_rank'] >= 0) & (lab['next_rank'] < 4)).all()
        obs_hashes[str(p)] = tensors_digest(obs)
        for k, a in lab.items():
            payload[f'p{p}_{k}'] = a
            label_hash.update(f'{p}:{k}'.encode())
            label_hash.update(a.tobytes())
        for i in range(n):
            sample_hash.update(f"{rec['match_id']}:{p}:{i}\n".encode())
        counts.update({'rows': n, 'players': 1, 'terminal_rows': int(lab['dones'].sum())})
        counts.update({f'action_{a}': int(c) for a, c in zip(*np.unique(lab['actions'], return_counts=True))})
        if privacy:
            hidden = loader([events[0]['names'][p]]).load_log(serialized(redact(events, p)))
            assert len(hidden) == 1
            pp, oo, ll = extract(hidden[0])
            assert pp == p and len(oo) == n
            assert tensors_digest(oo) == obs_hashes[str(p)]
            assert all((np.array_equal(ll[k], lab[k]) for k in lab))
            privacy_rows += n
            del hidden, oo, ll
        del obs, lab
    dest = DATA / 'labels' / (rec['match_id'] + '.npz')
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, **payload)
    with np.load(dest, allow_pickle=False) as z:
        assert set(z.files) == set(payload) and all((np.array_equal(z[k], v) for k, v in payload.items()))
    return dict(match_id=rec['match_id'], split=rec['split'], counts=dict(counts), rounds=expected['rounds'], final_scores=expected['final_scores'], rank_by_player=expected['rank_by_player'], tied_boundaries=expected['tied_boundaries'], remaining_riichi_sticks=expected['remaining_riichi_sticks'], obs_sha256_by_player=obs_hashes, label_arrays_sha256=label_hash.hexdigest(), sample_id_sha256=sample_hash.hexdigest(), privacy_rows=privacy_rows, native_decode_seconds=decode_s, elapsed_seconds=time.perf_counter() - ts, label_file=str(dest.relative_to(ROOT)), label_file_sha256=sha(dest.read_bytes()))

def causal_audit(rec):
    raw = gzip.decompress(input_path(rec['normalized_file']).read_bytes()).decode()
    events = [json.loads(l) for l in raw.splitlines()]
    rows = 0
    all_ids = []
    for g in loader().load_log(raw):
        p, obs, lab = extract(g)
        state = libriichi.state.PlayerState(p)
        i = 0
        prefixes = redact(events, p)
        for event_index, e in enumerate(prefixes):
            c = state.update(json.dumps(e, separators=(',', ':')))
            if not c.can_act or i >= len(obs):
                continue
            f, m = state.encode_obs(3, False)
            if np.array_equal(f, obs[i]) and np.array_equal(m, lab['masks'][i]):
                all_ids.append((p, i, event_index, False))
                i += 1
                rows += 1
                if c.can_kan and i < len(obs):
                    kf, km = state.encode_obs(3, True)
                    if np.array_equal(kf, obs[i]) and np.array_equal(km, lab['masks'][i]):
                        all_ids.append((p, i, event_index, True))
                        i += 1
                        rows += 1
        assert i == len(obs), ('causal prefix mismatch', rec['match_id'], p, i, len(obs))
    return dict(match_id=rec['match_id'], rows=rows, prefix_alignment_sha256=sha(json.dumps(all_ids).encode()))

def rank_fixtures(rec):
    es = [json.loads(l) for l in gzip.decompress(input_path(rec['normalized_file']).read_bytes()).decode().splitlines()]
    start = next((e for e in es if e['type'] == 'start_kyoku'))
    out = []
    for scores, pot in [([25000] * 4, 0), ([18000, 32000, 32000, 18000], 0), ([24000, 25000, 25000, 25000], 1)]:
        fixture = [es[0], dict(start, scores=scores, kyotaku=pot), {'type': 'ryukyoku', 'deltas': [0] * 4}, {'type': 'end_kyoku'}, {'type': 'end_game'}]
        grp = Grp.load_log(serialized(fixture))
        want = ranks(scores)
        final = scores.copy()
        final[want.index(0)] += 1000 * pot
        assert list(grp.take_rank_by_player()) == want and grp.take_final_scores() == final
        out.append(dict(scores=scores, remaining_sticks=pot, ranks=want, final_scores=final))
    return out

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=100)
    args = parser.parse_args()
    assert args.limit in (1, 100)
    started = time.perf_counter()
    manifest = prepare()
    config = dict(stage='0_and_1_only', training_performed=False, source_commit=COMMIT, version=3, oracle=False, trust_seed=False, always_include_kan_select=True, augmentation=False, seed=SEED, split_counts={'train': 80, 'validation': 10, 'test': 10}, gamma=1, placement_points=[3, 1.5, 0, -4.5], grp_reward_status='pending train-only GRP; no fake/released GRP rewards used', dense_cache=False, file_batch_size=1, native_threads=4, limit=args.limit, cap_seconds=900)
    dump(OUT / 'config.json', config)
    result = dict(status='running', training_performed=False, matches=[], errors=[])
    result_path = OUT / ('pilot_results.json' if args.limit == 1 else 'results.json')
    try:
        result['rank_fixtures'] = rank_fixtures(manifest['matches'][0])
        for i, r in enumerate(manifest['matches'][:args.limit]):
            if time.perf_counter() - started > 900:
                raise TimeoutError('15 minute pipeline cap')
            row = audit_match(r)
            result['matches'].append(row)
            dump(result_path, result)
            if (i + 1) % 10 == 0 or args.limit == 1:
                print(json.dumps({'done': i + 1, 'rows': sum((x['counts']['rows'] for x in result['matches'])), 'seconds': round(time.perf_counter() - started, 2)}), flush=True)
        result['causal_prefix_checks'] = [causal_audit(manifest['matches'][i]) for i in ([0] if args.limit == 1 else [0, 9, 49, 79, 89, 99])]
        from stream import iter_batches
        batches = {}
        for split in ('train', 'validation', 'test'):
            b = next(iter_batches(split, batch_size=128, manifest_path=DATA / 'manifest.json'))
            assert b['obs'].shape == (128, 934, 34) and b['mask'][np.arange(128), b['actions']].all()
            batches[split] = {'shape': list(b['obs'].shape), 'first_sample': b['sample_ids'][0], 'last_sample': b['sample_ids'][-1]}
        result['stream_first_batches'] = batches
        totals = collections.Counter()
        splits = collections.defaultdict(lambda: collections.Counter())
        for r in result['matches']:
            totals.update(r['counts'])
            splits[r['split']].update(r['counts'])
        result.update(status='passed', totals=dict(totals), splits={s: dict(v) for s, v in splits.items()}, privacy_rows=sum((r['privacy_rows'] for r in result['matches'])), manifest_sha256=sha((DATA / 'manifest.json').read_bytes()), normalized_bytes=sum((input_path(r['normalized_file']).stat().st_size for r in manifest['matches'])), label_bytes=sum((input_path(r['label_file']).stat().st_size for r in result['matches'])), native_decode_seconds=sum((r['native_decode_seconds'] for r in result['matches'])))
    except BaseException as e:
        result['status'] = 'failed'
        result['errors'].append({'type': type(e).__name__, 'message': str(e), 'traceback': traceback.format_exc()})
        raise
    finally:
        result['elapsed_seconds'] = time.perf_counter() - started
        try:
            import psutil
            mem = psutil.Process().memory_info()
            result['process_memory_bytes'] = mem._asdict()
        except ImportError:
            pass
        dump(result_path, result)
    print(json.dumps({k: v for k, v in result.items() if k not in ('matches',)}, ensure_ascii=False), flush=True)
if __name__ == '__main__':
    main()
