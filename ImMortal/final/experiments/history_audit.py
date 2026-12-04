"""Verify decoded opponent discards against independent redacted public event prefixes."""
from project import MORTAL_SOURCE
from env import *
from history import slots, arrange, HistoryBranch
import gzip

def tile_id(s):
    honors = ['E', 'S', 'W', 'N', 'P', 'F', 'C']
    if s in honors:
        return 27 + honors.index(s)
    return 'mps'.index(s[1]) * 9 + int(s[0]) - 1

def main():
    ds = read(LEGACY / 'dataset.json')
    inspected = []
    for i in (0, 83, 179, 407, 671, 799):
        r = ds['train'][i]
        es = [json.loads(x) for x in gzip.decompress(pathlib.Path(r['normalized_file']).read_bytes()).splitlines()]
        counts = 0
        for p in range(4):
            state = c.libriichi.state.PlayerState(p)
            for e in audit.redact(es, p):
                if e['type'] == 'start_kyoku':
                    discards = [[] for _ in range(4)]
                if e['type'] == 'dahai':
                    discards[e['actor']].append(tile_id(e['pai']))
                cans = state.update(json.dumps(e))
                if not cans.can_act:
                    continue
                ob, _ = state.encode_obs(3, False)
                x = torch.from_numpy(ob[None])
                rv = slots(x)[0]
                for op in range(3):
                    discard = rv[op, :, 3]
                    valid = discard.sum(-1) > 0
                    assert torch.all(discard[valid].sum(-1) == 1)
                    actual = discard[valid].argmax(-1).tolist()
                    expected = discards[(p + op + 1) % 4]
                    assert (not actual or expected[-len(actual):] == actual) and (not expected or actual), (r['match_id'], p, op, e, actual, expected)
                if counts % 40 == 0:
                    seq, lens = arrange(x, 'ordered')
                    shuf, ln = arrange(x, 'shuffled')
                    assert torch.equal(lens, ln)
                    for j in range(3):
                        assert sorted(map(tuple, seq[0, j].tolist())) == sorted(map(tuple, shuf[0, j].tolist()))
                counts += 1
        inspected.append({'match_id': r['match_id'], 'legal_prefixes': counts})
    from history import nn
    branches = {k: HistoryBranch(k) for k in ('ordered', 'shuffled', 'bag')}
    params = {k: sum((x.numel() for x in b.parameters())) for k, b in branches.items()}
    assert params['ordered'] == params['shuffled'] and abs(params['ordered'] - params['bag']) / params['ordered'] < 0.01
    atomic(OUT / 'history_input_audit.json', {'passed': True, 'prefixes': inspected, 'params': params, 'native_obs_source': sha(MORTAL_SOURCE / 'libriichi/src/state/obs_repr.rs'), 'history_source': sha(HERE / 'history.py'), 'scope': 'within-opponent visible discard order, up to 18 aligned river slots with associated call and flag features; excludes concealed draws and future actions'})
if __name__ == '__main__':
    main()
