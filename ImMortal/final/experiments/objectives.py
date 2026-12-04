from env import *
from experiment import context, transfer
ARM = 'A'
GOALS = ('standard', 'first', 'avoid_last')
PLAN = read(O / 'plan.json')
WEIGHTS = None

def configure(arm):
    global ARM, WEIGHTS
    assert arm in PLAN['arms']
    ARM = arm
    if (O / 'weight_stats.json').exists():
        WEIGHTS = read(O / 'weight_stats.json')

def active_goals():
    return tuple(PLAN['arms'][ARM]['goals'])

def requested_goal(g):
    return 0 if ARM in ('P', 'PW') else g

def policy_q(models, phi, mask, g):
    x = models['conditioner'](phi, requested_goal(g)) if 'conditioner' in models else phi
    return models['current_dqn'](x, mask)

def action_weights(target, g):
    beta = PLAN['arms'][ARM]['weight_beta']
    if not beta:
        return torch.ones_like(target)
    assert WEIGHTS is not None
    z = ((target - WEIGHTS['mean'][g]) / WEIGHTS['std'][g]).clamp(-2, 2)
    return torch.exp(beta * z) / WEIGHTS['normalizer'][g]

def loss(models, b, precision):
    goals = active_goals()
    with context(precision):
        phi = models['mortal'](b['obs'])
        ms = []
        cs = []
        qs = []
        for g in goals:
            q = policy_q(models, phi, b['mask'], g)
            chosen = q.gather(1, b['actions'][:, None]).squeeze(1).float()
            ms.append(0.5 * (chosen - b['target'][:, g]).square().mean())
            cs.append((action_weights(b['target'][:, g], g) * (q.float().logsumexp(-1) - chosen)).mean())
            qs.append(q)
        logits, = models['aux_net'](phi)
        ce = torch.nn.functional.cross_entropy(logits.float(), b['next_rank'])
        mse = torch.stack(ms).mean()
        cql = torch.stack(cs).mean()
        return (mse + 5 * cql + 0.2 * ce, torch.stack([mse, cql, ce, *ms, *cs]), qs)

def validate(models, split='screen', limit=50, records=None):
    ds = read(O / 'dataset.json')
    rows = records if records is not None else ds['screen_validation' if split == 'screen' else 'confirmation_validation'][:limit]
    targets = dict(np.load(O / 'rewards.npz', allow_pickle=False))
    started = time.perf_counter()
    out = []
    disagreements = []
    goals = active_goals()
    for m in models.values():
        m.eval()
    before = {k: c.digest(m) for k, m in models.items()}
    with torch.inference_mode():
        for r in rows:
            check()
            n = 0
            sums = {g: np.zeros(6) for g in goals}
            pairs = {(a, b): 0 for a in goals for b in goals if a < b}
            multi_n = 0
            for game in c.loader().load_gz_log_files([r['normalized_file']])[0]:
                player, obs, lab = c.extract(game)
                for i in range(0, len(obs), 256):
                    sl = slice(i, i + 256)
                    nn = len(obs[sl])
                    batch = transfer({'obs': np.stack(obs[sl]), 'mask': lab['masks'][sl], 'actions': lab['actions'][sl], 'target': targets[r['match_id']][lab['at_kyoku'][sl], player].astype(np.float32), 'next_rank': lab['next_rank'][sl]})
                    phi = models['mortal'](batch['obs'])
                    logits, = models['aux_net'](phi)
                    ce = torch.nn.functional.cross_entropy(logits, batch['next_rank'])
                    preds = {}
                    multi = batch['mask'].sum(1) > 1
                    multi_n += int(multi.sum())
                    for g in goals:
                        q = policy_q(models, phi, batch['mask'], g)
                        chosen = q.gather(1, batch['actions'][:, None]).squeeze(1)
                        preds[g] = q.argmax(1)
                        terms = torch.stack([0.5 * (chosen - batch['target'][:, g]).square().mean(), q.logsumexp(-1).mean() - chosen.mean(), ce, (preds[g] == batch['actions']).float().mean(), 0.5 * (chosen - batch['target'][:, 0]).square().mean(), chosen.square().mean()])
                        assert torch.isfinite(terms).all()
                        sums[g] += terms.cpu().numpy() * nn
                    for a, b in pairs:
                        pairs[a, b] += int(((preds[a] != preds[b]) & multi).sum())
                    n += nn
            for g in goals:
                x = sums[g] / n
                out.append({'match_id': r['match_id'], 'goal': GOALS[g], 'actions': n, 'mse_half': float(x[0]), 'cql': float(x[1]), 'next_rank_ce': float(x[2]), 'action_accuracy': float(x[3]), 'mse_half_A_diagnostic': float(x[4]), 'chosen_q_rms': float(np.sqrt(x[5]))})
            disagreements.append({'match_id': r['match_id'], 'multi_legal_actions': multi_n, 'different_actions': {f'{GOALS[a]}__{GOALS[b]}': count for (a, b), count in pairs.items()}})
    assert before == {k: c.digest(m) for k, m in models.items()}
    if ARM in ('P', 'PW'):
        assert all((v == 0 for row in disagreements for v in row['different_actions'].values()))
    bygoal = {GOALS[g]: {k: float(np.mean([x[k] for x in out if x['goal'] == GOALS[g]])) for k in ('mse_half', 'cql', 'next_rank_ce', 'action_accuracy', 'mse_half_A_diagnostic', 'chosen_q_rms')} for g in goals}
    for m in models.values():
        m.train()
    return {'split': split, 'matches': len(rows), 'mean': {k: float(np.mean([v[k] for v in bygoal.values()])) for k in next(iter(bygoal.values()))}, 'by_goal': bygoal, 'per_match': out, 'goal_switching': disagreements, 'seconds': time.perf_counter() - started, 'weights_and_buffers_unchanged': True, 'inference_precision': 'FP32', 'interpretation': 'Goal-specific errors compare within goal only. Action agreement is descriptive; no strength claim. A diagnostic uses standard targets, not each goal objective.'}
