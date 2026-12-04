"""Four-pass development replay and gated paired arenas on unused deals."""
import json
import os
import sys
import time
import traceback
from pathlib import Path
from followthrough import HERE, OUT, atomic, lock, read
from goal_followup import SEEDS, interval, paired, records
from specialists import digest, freeze
ROOT = OUT / 'four_pass_switch'
BASE = OUT / 'expanded'
OLD = OUT / 'goal_switch_diagnostic'
RULE = dict(min_matches=5, min_seeds=2, compare='strict increase over one pass in late_near_either')
ARENA = dict(deal_start=202662801, key=2026112801, deals=32)

def archived(arm, budget, seed):
    folder = BASE / 'runs' / f'{arm}_b{budget}_s{seed}'
    return (folder / 'final.pth', folder / 'results.json')

def replay(arm, seed, rows):
    from env import c, np, torch
    from evaluate import load_model
    from goal_switch_diagnostic import groups
    from objectives import policy_q
    import paths
    paths.checkpoint_paths = archived
    models, cp = load_model(arm, 16, seed)
    val = cp.parent / 'validation.json'
    ledger = read(val)
    old = OLD / f'{arm}_{seed}'
    prior = read(old / 'summary.json')
    old_cp, _ = archived(arm, 4, seed)
    assert digest(old_cp) == prior['identity']['checkpoint']
    assert prior['identity']['validation'] == digest(old_cp.parent / 'validation.json')
    assert ledger['passed'] and ledger['checkpoint_sha256'] == digest(cp)
    known = {v['match_id']: v for v in ledger['goal_switching']}
    assert len(rows) == len(known) == 50 and set(known) == {r['match_id'] for r in rows}
    folder = ROOT / f'{arm}_{seed}'
    identity = dict(checkpoint=ledger['checkpoint_sha256'], validation=digest(val), source=digest(Path(__file__)))
    totals = [0, 0, 0]
    with torch.inference_mode():
        for row in rows:
            mid = row['match_id']
            source = Path(row['normalized_file'])
            assert digest(source) == row['normalized_sha256']
            baseline = read(old / 'matches' / (mid + '.json'))
            assert baseline['identity'] == prior['identity'] and baseline['match_id'] == mid
            target = folder / 'matches' / (mid + '.json')
            if not target.exists():
                multi = changes = late = 0
                switches = []
                for game in c.loader().load_gz_log_files([str(source)])[0]:
                    seat, obs, lab = c.extract(game)
                    eligible = lab['masks'].sum(axis=1) > 1
                    features = lab['grp_feature'][lab['at_kyoku']]
                    close = groups(features, seat)['late_near_either'] & eligible
                    multi += int(eligible.sum())
                    late += int(close.sum())
                    for start in range(0, len(obs), 256):
                        sl = slice(start, start + 256)
                        phi = models['mortal'](torch.from_numpy(np.stack(obs[sl])).cuda())
                        mask = torch.from_numpy(lab['masks'][sl]).cuda()
                        first, avoid = [policy_q(models, phi, mask, g).argmax(1).cpu().numpy() for g in (1, 2)]
                        diff = (first != avoid) & eligible[sl]
                        changes += int(diff.sum())
                        for i in np.flatnonzero(diff & close[sl]):
                            switches.append([int(seat), int(start + i), int(first[i]), int(avoid[i])])
                atomic(target, dict(identity=identity, match_id=mid, multi=multi, changes=changes, late=late, switches=switches))
            rec = read(target)
            assert rec['identity'] == identity and rec['match_id'] == mid
            assert rec['multi'] == known[mid]['multi_legal_actions'] == baseline['groups']['all'][0]
            assert rec['changes'] == known[mid]['different_actions']['first__avoid_last']
            assert rec['late'] == baseline['groups'].get('late_near_either', [0, 0])[0]
            n = len(rec['switches'])
            totals[0] += rec['late']
            totals[1] += n
            totals[2] += int(n > 0)
    low = prior['groups']['late_near_either']
    assert totals[0] == low['decisions'] == 3427
    result = dict(decisions=totals[0], one_switches=low['switches'], one_matches=low['affected_matches'], four_switches=totals[1], four_matches=totals[2], qualifies=totals[1] > low['switches'] and totals[2] >= RULE['min_matches'])
    atomic(folder / 'summary.json', result)
    return result

def execute():
    plan = read(BASE / 'plan.json')
    plan.update(arena=ARENA, four_pass_gate=RULE)
    freeze(ROOT / 'plan.json', plan)
    freeze(ROOT / 'execution_sources.json', read(BASE / 'execution_sources.json'))
    os.environ['IMMORTAL_COHORT'] = ROOT.name
    from env import TEST
    from queue_runtime import awake, completed, verify_sources
    from evaluate import arena, game
    import paths
    paths.checkpoint_paths = archived
    verify_sources()
    awake()
    rows = read(BASE / 'dataset.json')['confirmation_validation']
    assert not TEST.intersection((r['match_id'] for r in rows))
    summaries = {}
    eligible = []
    for arm in ('C', 'W'):
        summaries[arm] = {}
        for seed in SEEDS:
            atomic(ROOT / 'status.json', dict(stage='replay', arm=arm, seed=seed))
            summaries[arm][str(seed)] = replay(arm, seed, rows)
        if sum((x['qualifies'] for x in summaries[arm].values())) >= RULE['min_seeds']:
            eligible.append(arm)
    freeze(ROOT / 'decision.json', dict(rule=RULE, results=summaries, eligible=eligible))
    effects = {}
    for arm in eligible:
        first, last = ([], [])
        for seed in SEEDS:
            cells = []
            for goal in (0, 1, 2):
                tag = f'arena_{arm}{goal}_b16_s{seed}'
                job = dict(id=tag, kind='arena', goal=goal, cohort=ROOT.name, arm=arm, budget=16, seed=seed)
                atomic(ROOT / 'status.json', dict(stage='arena', job=job))
                if not completed(job):
                    assert arena(job) == 0 and completed(job)
                ident, games = records(ROOT.name, arm, 16, seed, goal)
                assert ident['checkpoint_sha256'] == digest(archived(arm, 16, seed)[0])
                for (deal, seat), row in games.items():
                    assert game(Path(row['log_path']), deal, ARENA['key'], seat) == row
                cells.append((ident, games))
            first.append(paired(cells[1], cells[0], 'first'))
            last.append(paired(cells[2], cells[0], 'last'))
        effects[arm] = dict(first=interval(first), last=interval(last))
    atomic(ROOT / 'complete.json', dict(passed=True, results=summaries, eligible=eligible, effects=effects, verified_games=len(eligible) * 1152, plan_sha256=digest(ROOT / 'plan.json')))
    atomic(ROOT / 'status.json', dict(stage='complete'))
if __name__ == '__main__':
    with lock(ROOT / 'observer.lock'):
        if not (ROOT / 'complete.json').exists():
            try:
                with lock(OUT / 'gpu.lock'):
                    execute()
            except Exception:
                atomic(ROOT / 'failures' / f'{time.time_ns()}.json', dict(traceback=traceback.format_exc()))
                raise
