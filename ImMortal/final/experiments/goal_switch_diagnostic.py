"""Locate goal-dependent actions in the existing 50-match development split."""
import argparse
from collections import Counter
from pathlib import Path
from env import Brain, DQN, OUT, TEST, atomic, c, lock, np, read, sha, torch

def groups(features, player):
    rounds = features[:, 0].astype(int)
    scores = np.rint(features[:, 3:] * 10000).astype(int)
    opponents = np.delete(scores, player, axis=1)
    leader_gap = np.abs(scores[:, player] - opponents.max(axis=1))
    last_gap = np.abs(scores[:, player] - opponents.min(axis=1))
    late = rounds >= 6
    top_close = leader_gap <= 8000
    bottom_close = last_gap <= 8000
    return {'all': rounds >= 0, 'east': rounds < 4, 'south_1_2': (rounds >= 4) & ~late, 'south_3_onward': late, 'near_first': top_close, 'far_first': ~top_close, 'near_last': bottom_close, 'far_last': ~bottom_close, 'late_near_first': late & top_close, 'late_near_last': late & bottom_close, 'late_near_either': late & (top_close | bottom_close)}

def evaluate_match(row, known, brain, predict):
    path = Path(row['normalized_file'])
    assert row['match_id'] not in TEST and sha(path) == row['normalized_sha256']
    totals, changes, examples = (Counter(), Counter(), [])
    for game in c.loader().load_gz_log_files([str(path)])[0]:
        player, obs, lab = c.extract(game)
        eligible = np.flatnonzero(lab['masks'].sum(axis=1) > 1)
        features = lab['grp_feature'][lab['at_kyoku'][eligible]]
        buckets = groups(features, player)
        totals.update({key: int(mask.sum()) for key, mask in buckets.items()})
        if not known['different_actions']['first__avoid_last']:
            continue
        for start in range(0, len(eligible), 64):
            indices = eligible[start:start + 64]
            masks = torch.from_numpy(lab['masks'][indices])
            phi = brain(torch.from_numpy(np.stack([obs[i] for i in indices])))
            preds = [predict(phi, masks, goal).argmax(1).numpy() for goal in (1, 2)]
            different = preds[0] != preds[1]
            for key, mask in buckets.items():
                changes[key] += int((mask[start:start + len(indices)] & different).sum())
            for i in np.flatnonzero(different):
                f = features[start + i]
                examples.append(dict(player=int(player), decision=int(indices[i]), round_index=int(f[0]), honba=int(f[1]), round_start_scores=np.rint(f[3:] * 10000).astype(int).tolist(), first_action=int(preds[0][i]), avoid_last_action=int(preds[1][i])))
    assert totals['all'] == known['multi_legal_actions']
    assert changes['all'] == known['different_actions']['first__avoid_last'], (row['match_id'], changes, known)
    return dict(groups={k: [n, changes[k]] for k, n in totals.items()}, switches=examples)

def run(seed, arm, cohort='expanded'):
    root = OUT / cohort / 'runs' / f'{arm}_b4_s{seed}'
    cp = root / 'final.pth'
    val = root / 'validation.json'
    digest = sha(cp)
    assert read(root / 'results.json')['checkpoint_sha256'] == digest == read(val)['checkpoint_sha256']
    ident = dict(checkpoint=digest, validation=sha(val), analysis=sha(Path(__file__)))
    folder = f'{arm}_{seed}' if cohort == 'expanded' else f'{cohort}_{arm}_{seed}'
    dest = OUT / 'goal_switch_diagnostic' / folder
    state = torch.load(cp, map_location='cpu', weights_only=True)
    brain = Brain(version=3, conv_channels=192, num_blocks=40).eval()
    dqn = DQN(version=3).eval()
    brain.load_state_dict(state['mortal'])
    dqn.load_state_dict(state['current_dqn'])
    if arm == 'H':
        heads = torch.nn.ModuleList([DQN(version=3), DQN(version=3)]).eval()
        heads.load_state_dict(state['conditioner'])

        def predict(phi, masks, goal):
            return heads[goal - 1](phi, masks)
    else:
        affine = state['conditioner']['affine.weight']

        def predict(phi, masks, goal):
            gamma, beta = affine[:, goal].chunk(2)
            return dqn(phi * (1 + gamma) + beta, masks)
    del state
    known = {r['match_id']: r for r in read(val)['goal_switching']}
    rows = read(OUT / cohort / 'dataset.json')['confirmation_validation']
    assert len(rows) == len(known) == 50 and {r['match_id'] for r in rows} == set(known)
    totals, changes, affected = (Counter(), Counter(), Counter())
    with lock(dest / 'run.lock'), torch.inference_mode():
        for row in rows:
            mid = row['match_id']
            target = dest / 'matches' / (mid + '.json')
            rec = read(target) if target.exists() else {}
            if rec.get('identity') != ident:
                rec = evaluate_match(row, known[mid], brain, predict)
                rec.update(identity=ident, match_id=mid)
                atomic(target, rec)
            assert rec['match_id'] == mid
            for key, (n, v) in rec['groups'].items():
                totals[key] += n
                changes[key] += v
                affected[key] += int(v > 0)
        assert totals['east'] + totals['south_1_2'] + totals['south_3_onward'] == totals['all']
        summary = {k: dict(decisions=n, switches=changes[k], affected_matches=affected[k], percent=100 * changes[k] / n if n else None) for k, n in totals.items()}
        atomic(dest / 'summary.json', dict(identity=ident, seed=seed, arm=arm, cohort=cohort, matches=len(rows), comparison='first vs avoid_last, multiple legal actions only', close='absolute gap to highest/lowest OTHER player at round start <= 8000', late='South 3 onward, including extensions', groups=summary))
        print(arm, seed, summary, flush=True)
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--arm', choices=['C', 'W', 'H'], nargs='+', default=['C', 'W'])
    parser.add_argument('--cohort', choices=['small', 'expanded', 'separate_heads'], default='expanded')
    args = parser.parse_args()
    torch.set_num_threads(3)
    for arm in args.arm:
        run(args.seed, arm, args.cohort)
