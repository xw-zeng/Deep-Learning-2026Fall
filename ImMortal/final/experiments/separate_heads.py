"""Development pilot: A trains normally; two DQNs read detached A features."""
from copy import deepcopy
from env import O, read, torch
from experiment import context
from base_architectures import build as build_baseline

def select(dqn, heads, goal):
    return dqn if goal == 0 else heads[goal - 1]

def policy(models, phi, mask, goal):
    head = select(models['current_dqn'], models['conditioner'], goal)
    return head(phi if goal == 0 else phi.detach(), mask)

def loss(models, batch, precision):
    with context(precision):
        phi = models['mortal'](batch['obs'])
        ms, cs, qs = ([], [], [])
        for goal in (0, 1, 2):
            q = policy(models, phi, batch['mask'], goal)
            chosen = q.gather(1, batch['actions'][:, None]).squeeze(1).float()
            ms.append(0.5 * (chosen - batch['target'][:, goal]).square().mean())
            cs.append((q.float().logsumexp(-1) - chosen).mean())
            qs.append(q)
        logits, = models['aux_net'](phi)
        ce = torch.nn.functional.cross_entropy(logits.float(), batch['next_rank'])
        baseline = ms[0] + 5 * cs[0] + 0.2 * ce
        other_heads = (ms[1] + ms[2] + 5 * (cs[1] + cs[2])) / 2
        terms = torch.stack([torch.stack(ms).mean(), torch.stack(cs).mean(), ce, *ms, *cs])
        return (baseline + other_heads, terms, qs)

def install():
    """Wire the pilot only in its own worker process and output directory."""
    import train
    import evaluate
    import objectives
    assert O.name == 'separate_heads'

    def build(arm, seed):
        assert arm == 'H'
        models = build_baseline(read(O / 'plan.json')['config'], seed)
        models['conditioner'] = torch.nn.ModuleList([deepcopy(models['current_dqn']) for _ in range(2)])
        return models
    train.build = evaluate.build = build
    train.loss = loss
    objectives.policy_q = policy
    evaluate.GoalHead = select
