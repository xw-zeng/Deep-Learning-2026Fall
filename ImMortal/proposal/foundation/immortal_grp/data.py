"""Month-stratified source indexing and auditing; sealed test has raw integrity only."""
from project import ROOT as PROJECT_ROOT, DATA_ROOT, read_json, input_path, excluded_matches
import sys, pathlib, json, hashlib, time, tarfile, re, gzip, collections, math, traceback
ROOT = PROJECT_ROOT
OUT = PROJECT_ROOT / 'proposal/runs/grp_data'
DATA = PROJECT_ROOT / 'proposal/runs/grp_data'
sys.path[:0] = [str(ROOT / 'proposal/foundation/immortal_data')]
import audit
from runtime import np, COMMIT
import zstandard
CFG = read_json(DATA_ROOT / 'grp_protocol.json')
audit.DATA = DATA

def sha(b):
    return hashlib.sha256(b).hexdigest()

def save(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf8')

def check():
    if 'IMMORTAL_DEADLINE' in audit.os.environ:
        assert time.time() < float(audit.os.environ['IMMORTAL_DEADLINE']), 'runtime deadline'

def allocation(counts, n):
    total = sum(counts.values())
    a = {k: math.floor(v * n / total) for k, v in counts.items()}
    for k in sorted(counts, key=lambda k: (-(counts[k] * n / total - a[k]), k))[:n - sum(a.values())]:
        a[k] += 1
    assert sum(a.values()) == n
    return a

def prepare():
    started = time.time()
    source = read_json(DATA_ROOT / 'source.json')
    archive = input_path(source['archive'])
    old = excluded_matches()
    old_ids = {r['match_id'] for r in old}
    old_fp = {r['canonical_sha256'] for r in old}
    bins = collections.defaultdict(list)
    identities = set()
    skipped = collections.Counter()
    index = []
    with tarfile.open(archive, 'r:') as tar:
        for member in tar:
            if not member.isfile():
                continue
            name = pathlib.PurePosixPath(member.name).name
            match = re.fullmatch('(\\d{10}gm-([0-9a-f]{4})-\\d{4}-[0-9a-f]+)\\.mjai\\.json\\.zst', name)
            if not match:
                skipped['unrecognized_name'] += 1
                continue
            mid, typ = (match[1], int(match[2], 16))
            if not typ & 8 or typ & 16:
                skipped['not_four_player_hanchan'] += 1
                continue
            assert mid not in identities, ('duplicate source ID', mid)
            identities.add(mid)
            row = {'match_id': mid, 'month': mid[:6], 'member': member.name, 'offset': member.offset_data, 'size': member.size}
            index.append(row)
            if mid in old_ids:
                skipped['old_development_id'] += 1
                continue
            bins[mid[:6]].append(row)
            if len(index) % 20000 == 0:
                check()
                print(json.dumps({'indexed': len(index)}), flush=True)
    assert len(bins) > 1
    counts = {k: len(v) for k, v in sorted(bins.items())}
    quota = allocation(counts, 1000)
    records = []
    seen_fp = set()
    duplicate_rejections = []
    save(DATA / 'source_index.json', {'source_sha256': source['sha256'], 'eligible_before_old_exclusion': len(index), 'index': index})
    with archive.open('rb') as f:
        for month in sorted(bins):
            selected = 0
            for r in sorted(bins[month], key=lambda r: sha(f"{CFG['sampling_seed']}:{r['match_id']}".encode())):
                if selected == quota[month]:
                    break
                check()
                f.seek(r['offset'])
                compressed = f.read(r['size'])
                raw = zstandard.ZstdDecompressor().decompress(compressed, max_output_size=10000000)
                events = [json.loads(l) for l in raw.splitlines() if l.strip()]
                assert events[0]['type'] == 'start_game' and events[-1]['type'] == 'end_game' and (len(events[0]['names']) == 4)
                fp = audit.fingerprint(events)
                if fp in old_fp or fp in seen_fp:
                    duplicate_rejections.append({'match_id': r['match_id'], 'fingerprint': fp})
                    continue
                seen_fp.add(fp)
                normalized = audit.serialized(events).encode()
                dest = DATA / 'logs' / (r['match_id'] + '.json.gz')
                dest.parent.mkdir(exist_ok=True)
                dest.write_bytes(gzip.compress(normalized, mtime=0))
                records.append({**r, 'source_url': source['url'], 'compressed_sha256': sha(compressed), 'raw_sha256': sha(raw), 'canonical_sha256': fp, 'normalized_file': str(dest.relative_to(ROOT)), 'normalized_sha256': sha(dest.read_bytes())})
                selected += 1
            assert selected == quota[month]
    valq = allocation(quota, 100)
    testq = allocation({k: quota[k] - valq[k] for k in quota}, 100)
    for month in quota:
        rows = sorted([r for r in records if r['month'] == month], key=lambda r: sha(f"{CFG['split_seed']}:{r['match_id']}".encode()))
        for i, r in enumerate(rows):
            r['split'] = 'validation' if i < valq[month] else 'test' if i < valq[month] + testq[month] else 'train'
    records.sort(key=lambda r: r['match_id'])
    assert collections.Counter((r['split'] for r in records)) == CFG['split_counts']
    assert not {r['match_id'] for r in records} & old_ids and (not {r['canonical_sha256'] for r in records} & old_fp)
    manifest = {'matches': records, 'source': source, 'sampling_seed': CFG['sampling_seed'], 'split_seed': CFG['split_seed'], 'population_by_month': counts, 'selected_by_month': quota, 'validation_by_month': valq, 'test_by_month': testq, 'source_skips': dict(skipped), 'canonical_duplicates_rejected': duplicate_rejections, 'scope': '2025 archive only; proportional month-stratified random sample, not all years/rooms', 'test_sealed': True}
    save(DATA / 'manifest.json', manifest)
    for split in CFG['split_counts']:
        save(DATA / 'splits' / (split + '.json'), [r['match_id'] for r in records if r['split'] == split])
    sealed = [r for r in records if r['split'] == 'test']
    save(OUT / 'test_seal.json', {'policy': CFG['test_policy'], 'test_ids': [r['match_id'] for r in sealed], 'file_hashes': {r['normalized_file']: r['normalized_sha256'] for r in sealed}, 'labels_created': False, 'model_evaluated': False})
    save(OUT / 'selection.json', {k: v for k, v in manifest.items() if k != 'matches'} | {'matches': len(records), 'split_counts': CFG['split_counts'], 'old_id_overlap': 0, 'old_event_overlap': 0, 'date_first': records[0]['match_id'][:8], 'date_last': records[-1]['match_id'][:8], 'elapsed_seconds': time.time() - started})
    print(json.dumps({'selected': len(records), 'months': quota, 'seconds': time.time() - started}), flush=True)

def run_audit():
    started = time.time()
    manifest = json.loads((DATA / 'manifest.json').read_text())
    records = [r for r in manifest['matches'] if r['split'] != 'test']
    results = []
    totals = collections.Counter()
    events_count = collections.Counter()
    assert len(records) == 900
    for i, r in enumerate(records):
        check()
        row = audit.audit_match(r, privacy=True)
        results.append(row)
        totals.update(row['counts'])
        for l in gzip.decompress(input_path(r['normalized_file']).read_bytes()).splitlines():
            events_count[json.loads(l)['type']] += 1
        if (i + 1) % 25 == 0:
            save(OUT / 'audit_progress.json', {'completed': i + 1, 'rows': totals['rows'], 'seconds': time.time() - started})
            print(json.dumps({'audited': i + 1, 'rows': totals['rows'], 'seconds': round(time.time() - started, 1)}), flush=True)
    causal = [audit.causal_audit(records[i]) for i in np.linspace(0, len(records) - 1, 6, dtype=int)]
    h = {int(k[7:]): v for k, v in totals.items() if k.startswith('action_')}
    kan = sum((events_count[x] for x in ('ankan', 'kakan', 'daiminkan')))
    align = {'discard_and_kan_select': (sum((h.get(i, 0) for i in range(37))), events_count['dahai'] + kan), 'riichi': (h.get(37, 0), events_count['reach']), 'chi': (sum((h.get(i, 0) for i in (38, 39, 40))), events_count['chi']), 'pon': (h.get(41, 0), events_count['pon']), 'kan': (h.get(42, 0), kan), 'wins': (h.get(43, 0), events_count['hora'])}
    assert all((a == b for a, b in align.values()))
    seal = json.loads((OUT / 'test_seal.json').read_text())
    assert all((sha((ROOT / p).read_bytes()) == s for p, s in seal['file_hashes'].items()))
    assert all((not (DATA / 'labels' / (m + '.npz')).exists() for m in seal['test_ids']))
    save(DATA / 'artifact_index.json', {r['match_id']: {'label_file': r['label_file'], 'label_file_sha256': r['label_file_sha256']} for r in results})
    save(OUT / 'audit_results.json', {'passed': True, 'train_validation_matches': 900, 'sealed_test_raw_integrity_matches': 100, 'test_labels_or_observations_created': False, 'matches': results, 'totals': dict(totals), 'privacy_rows': sum((r['privacy_rows'] for r in results)), 'causal_checks': causal, 'action_alignment': align, 'manifest_sha256': sha((DATA / 'manifest.json').read_bytes()), 'elapsed_seconds': time.time() - started})
    print(json.dumps({'audit_passed': True, 'rows': totals['rows'], 'seconds': time.time() - started}), flush=True)
if __name__ == '__main__':
    try:
        if sys.argv[1] == 'prepare':
            prepare()
        elif sys.argv[1] == 'audit':
            run_audit()
    except BaseException as e:
        save(OUT / f'failure_data_{sys.argv[1]}.json', {'error': repr(e), 'traceback': traceback.format_exc()})
        raise
