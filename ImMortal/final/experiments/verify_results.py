"""Independently verify the completed experiment matrix and raw simulator logs."""
from project import weight_path
from env import *
import collections
import gzip

def verify(*, partial=False):
    jobs = read(OUT / 'jobs.json') + read(OUT / 'history_jobs.json')
    import specialists
    jobs += read(specialists.QUEUE)
    opponents = set()
    nt = 0
    ng = 0
    completed_jobs = 0
    plan = read(OUT / 'expanded/plan.json')
    ap = plan['arena']
    expected = {(d, s) for d in range(ap['deal_start'], ap['deal_start'] + ap['deals']) for s in range(4)}
    seen_hash = {}

    def verified(path, digest):
        if path not in seen_hash:
            seen_hash[path] = sha(path)
        assert seen_hash[path] == digest
    for j in jobs:
        root = OUT / j['cohort']
        marker = root / 'completed' / (j['id'] + '.json')
        if partial and (not marker.exists()):
            continue
        r = read(marker)
        assert r['passed'] and r['job'] == j and (r['plan_sha256'] == sha(root / 'plan.json'))
        assert r['sources_sha256'] == sha(root / 'execution_sources.json')
        for path, h in r.get('artifacts', {}).items():
            verified(path, h)
        completed_jobs += 1
        if j['kind'] != 'arena':
            continue
        a = read(root / 'arena' / j['id'] / 'results.json')
        assert a['passed'] and a['job'] == j and (len(a['records']) == len(expected))
        assert {(r['deal'], r['seat']) for r in a['records']} == expected
        opponents.add(a['identity']['opponent_sha256'])
        assert a['identity']['plan_sha256'] == sha(root / 'plan.json')
        for row in a['records']:
            path = pathlib.Path(row['log_path'])
            verified(str(path), row['sha256'])
            es = [json.loads(line) for line in gzip.decompress(path.read_bytes()).splitlines()]
            assert es[0]['seed'] == [row['deal'], ap['key']] and es[0]['names'][row['seat']] == 'challenger' and (es[-1]['type'] == 'end_game')
            es[0] = {**es[0], 'names': [f'seat_{i}' for i in range(4)]}
            ledger = audit.inspect_scores(es)
            rank = ledger['rank_by_player'][row['seat']]
            assert row['rank'] == rank + 1 and row['points'] == PTS[rank] and (ledger['final_scores'] == row['final_scores'])
            ng += 1
        nt += 1
    reference = sha(weight_path('opponent'))
    assert opponents <= {reference}
    if not partial:
        done = read(specialists.ROOT / 'complete.json')
        assert done['passed'] and done['queue_sha256'] == sha(specialists.QUEUE)
        assert done['contrasts'] == specialists.compare(plan['seeds'])
        assert opponents == {reference} and read(OUT / 'summary_status.json')['complete_primary_contrasts'] == 2
    destination = 'completed_evidence_check.json' if partial else 'final_evidence_check.json'
    atomic(OUT / destination, {'passed': True, 'scope': 'completed markers' if partial else 'full matrix', 'jobs': completed_jobs, 'planned_jobs': len(jobs), 'arena_cells': nt, 'games_score_ledger_and_digest_checked': ng, 'frozen_opponent_sha256': reference, 'artifacts_verified': len(seen_hash), 'unix': time.time()})
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partial', action='store_true', help='Audit completed jobs while the queue is running.')
    verify(partial=parser.parse_args().partial)
