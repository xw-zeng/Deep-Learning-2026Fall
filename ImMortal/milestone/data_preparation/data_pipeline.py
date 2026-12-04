from project import DATA_ROOT, input_path
from base import *
import gzip, copy, collections, traceback
import zstandard
audit.ROOT = O
audit.DATA = O / 'data'

def repair(events):
    """Only repair documented fourth-riichi abort when next boundary proves deposit."""
    fixed = copy.deepcopy(events)
    changes = []
    for i in range(len(events) - 3, 1, -1):
        e = events[i]
        if e['type'] != 'ryukyoku' or e.get('deltas') != [0, 0, 0, 0]:
            continue
        if events[i - 1]['type'] != 'dahai' or events[i - 2]['type'] != 'reach':
            continue
        actor = events[i - 2]['actor']
        if events[i - 1]['actor'] != actor:
            continue
        j = max((j for j in range(i) if events[j]['type'] == 'start_kyoku'))
        seg = events[j:i]
        accepted = [x['actor'] for x in seg if x['type'] == 'reach_accepted']
        declared = [x['actor'] for x in seg if x['type'] == 'reach']
        if len(accepted) != 3 or set(accepted) != set(range(4)) - {actor} or set(declared) != set(range(4)):
            continue
        if any((x['type'] == 'hora' for x in seg)):
            continue
        if events[i + 1]['type'] != 'end_kyoku' or events[i + 2]['type'] != 'start_kyoku':
            continue
        prev = events[j]
        nxt = events[i + 2]
        want = [s - 1000 for s in prev['scores']]
        if not (nxt['scores'] == want and nxt['kyotaku'] == prev['kyotaku'] + 4 and (nxt['bakaze'] == prev['bakaze']) and (nxt['kyoku'] == prev['kyoku']) and (nxt['honba'] == prev['honba'] + 1)):
            continue
        fixed.insert(i, {'type': 'reach_accepted', 'actor': actor})
        changes.append({'event_index': i, 'actor': actor, 'evidence': 'four declarations, three acceptances; next boundary confirms fourth deposit'})
    if changes:
        a = libriichi.dataset.Grp.load_log(audit.serialized(events))
        b = libriichi.dataset.Grp.load_log(audit.serialized(fixed))
        assert np.array_equal(a.take_feature(), b.take_feature()) and list(a.take_rank_by_player()) == list(b.take_rank_by_player()) and (a.take_final_scores() == b.take_final_scores())
    audit.inspect_scores(fixed)
    return (fixed, changes)

def prepare():
    if (O / 'manifest.json').exists():
        return
    m = read(DATA_ROOT / 'manifest.json')
    ix = read(DATA_ROOT / 'artifact_index.json')
    rows = []
    for r in m['matches']:
        if r['split'] != 'train':
            continue
        rows.append({**r, 'normalized_file': str(input_path(r['normalized_file'])), 'label_file': str(input_path(ix[r['match_id']]['label_file'])), 'label_file_sha256': ix[r['match_id']]['label_file_sha256'], 'reused_audit': True})
    new = [r for r in read(G / 'selection.json') if r['split'] in ('train_add', 'tuning')]
    with np.load(G / 'data.npz', allow_pickle=False) as z:
        trainids = z['train_ids'].tolist()
        valids = z['tuning_ids'].tolist()
    expected = {x['id']: x for x in read(G / 'data_audit.json')['checks']}
    archive = input_path(m['source']['archive'])
    assert sha(archive) == m['source']['sha256']
    (O / 'data/logs').mkdir(parents=True, exist_ok=True)
    repairs = []
    started = time.time()
    with archive.open('rb') as f:
        for i, r in enumerate(new):
            deadline()
            mid = r['match_id']
            assert mid not in TEST
            f.seek(r['offset'])
            raw = zstandard.ZstdDecompressor().decompress(f.read(r['size']), max_output_size=10000000)
            assert hashlib.sha256(raw).hexdigest() == expected[mid]['raw_sha256']
            es = [json.loads(l) for l in raw.splitlines() if l.strip()]
            assert audit.fingerprint(es) == expected[mid]['canonical_sha256']
            es, changes = repair(es)
            dest = O / 'data/logs' / f'{mid}.json.gz'
            dest.write_bytes(gzip.compress(audit.serialized(es).encode(), mtime=0))
            if changes:
                backup = O / 'data/original_logs' / f'{mid}.json.gz'
                backup.parent.mkdir(exist_ok=True)
                backup.write_bytes(gzip.compress(raw, mtime=0))
                repairs.append({'match_id': mid, 'changes': changes, 'grp_inputs_and_outcomes_unchanged': True})
            rows.append({**r, 'split': 'train' if r['split'] == 'train_add' else 'validation', 'normalized_file': str(dest), 'normalized_sha256': sha(dest), 'reused_audit': False, 'canonical_sha256': expected[mid]['canonical_sha256']})
            if (i + 1) % 1000 == 0:
                save(O / 'prepare_progress.json', {'completed': i + 1, 'total': len(new), 'seconds': time.time() - started})
                log({'prepared': i + 1, 'repairs': len(repairs)})
    byid = {r['match_id']: r for r in rows}
    assert len(byid) == 16500
    rows = [byid[mid] for mid in trainids + valids]
    assert [r['match_id'] for r in rows if r['split'] == 'train'] == trainids
    assert len({r['canonical_sha256'] for r in rows}) == len(rows)
    save(O / 'manifest.json', {'matches': rows, 'train_matches': 16000, 'validation_matches': 500, 'source_sha256': m['source']['sha256'], 'grp_dataset_sha256': sha(G / 'data.npz'), 'test_read': False})
    save(O / 'normalization_repairs.json', repairs)
    log({'preparation_complete': True, 'matches': len(rows), 'repairs': len(repairs)})

def run_audit(limit=None):
    rows = read(O / 'manifest.json')['matches']
    out = O / 'audit_rows'
    out.mkdir(exist_ok=True)
    previous = {r['match_id']: r for r in read(DATA_ROOT / 'audit_results.json')['matches']}
    total = 0
    reused = 0
    started = time.time()
    new_count = 0
    for r in rows:
        deadline()
        mid = r['match_id']
        dest = out / (mid + '.json')
        if dest.exists():
            result = read(dest)
            assert sha(r['normalized_file']) == r['normalized_sha256'] and sha(result['label_file']) == result['label_file_sha256']
        elif r['reused_audit']:
            assert sha(r['normalized_file']) == r['normalized_sha256'] and sha(r['label_file']) == r['label_file_sha256']
            result = {**previous[mid], 'label_file': r['label_file'], 'reused_previous_verified_audit': True}
            save(dest, result)
        else:
            result = audit.audit_match(r, privacy=True)
            result['label_file'] = str(O / result['label_file'])
            save(dest, result)
            new_count += 1
        if 'normalized_canonical_sha256' not in result:
            events = [json.loads(l) for l in gzip.decompress(pathlib.Path(r['normalized_file']).read_bytes()).splitlines() if l.strip()]
            events_count = collections.Counter((e['type'] for e in events))
            h = {int(k[7:]): v for k, v in result['counts'].items() if k.startswith('action_')}
            kan = sum((events_count[x] for x in ('ankan', 'kakan', 'daiminkan')))
            align = {'discard_and_kan_select': (sum((h.get(i, 0) for i in range(37))), events_count['dahai'] + kan), 'riichi': (h.get(37, 0), events_count['reach']), 'chi': (sum((h.get(i, 0) for i in (38, 39, 40))), events_count['chi']), 'pon': (h.get(41, 0), events_count['pon']), 'kan': (h.get(42, 0), kan), 'wins': (h.get(43, 0), events_count['hora'])}
            assert all((a == b for a, b in align.values())), (mid, align)
            result['normalized_canonical_sha256'] = audit.fingerprint(events)
            result['action_event_alignment'] = align
            save(dest, result)
        total += 1
        reused += int(r['reused_audit'])
        if total % 25 == 0:
            save(O / 'audit_progress.json', {'completed': total, 'total': len(rows), 'reused': reused, 'new_audited_this_process': new_count, 'seconds_this_process': time.time() - started})
            log({'audit': total, 'total': len(rows), 'seconds': round(time.time() - started, 1)})
        if limit and total >= limit:
            return
    causal = []
    for j in np.linspace(800, len(rows) - 1, 12, dtype=int):
        causal.append(audit.causal_audit(rows[int(j)]))
    totals = collections.Counter()
    splits = collections.defaultdict(collections.Counter)
    index = {}
    canonical = set()
    for r in rows:
        row = read(out / (r['match_id'] + '.json'))
        totals.update(row['counts'])
        splits[r['split']].update(row['counts'])
        index[r['match_id']] = {'label_file': row['label_file'], 'label_file_sha256': row['label_file_sha256']}
        assert row['normalized_canonical_sha256'] not in canonical, 'Duplicate after normalization'
        canonical.add(row['normalized_canonical_sha256'])
    save(O / 'artifact_index.json', index)
    save(O / 'audit_complete.json', {'passed': True, 'matches': len(rows), 'reused_matches': 800, 'new_privacy_audited_matches': 15700, 'totals': dict(totals), 'splits': {k: dict(v) for k, v in splits.items()}, 'causal_checks': causal, 'manifest_sha256': sha(O / 'manifest.json'), 'seconds_this_process': time.time() - started, 'test_read': False})
    log({'audit_complete': True, 'rows': totals['rows']})
if __name__ == '__main__':
    try:
        if sys.argv[1] == 'prepare':
            prepare()
        else:
            run_audit(int(sys.argv[2]) if len(sys.argv) > 2 else None)
    except BaseException as ex:
        save(O / ('failure_' + sys.argv[1] + '.json'), {'error': repr(ex), 'traceback': traceback.format_exc()})
        raise
