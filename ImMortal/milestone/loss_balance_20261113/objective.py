from env import *
from experiment import context, validate as mse_validate
ARM = 'M1'

def configure(arm):
    global ARM
    assert arm in ('M1', 'H1')
    ARM = arm

def loss(models, b, precision):
    assert b['mask'][torch.arange(len(b['actions']), device='cuda'), b['actions']].all()
    with context(precision):
        phi = models['mortal'](b['obs'])
        q = models['current_dqn'](phi, b['mask'])
        chosen = q.gather(1, b['actions'][:, None]).squeeze(1).float()
        mse = 0.5 * torch.nn.functional.mse_loss(chosen, b['target'])
        huber = torch.nn.functional.huber_loss(chosen, b['target'], delta=1.0)
        cql = q.float().logsumexp(-1).mean() - chosen.mean()
        logits, = models['aux_net'](phi)
        ce = torch.nn.functional.cross_entropy(logits.float(), b['next_rank'])
        tail = ((chosen - b['target']).abs() > 1).float().mean()
        total = (huber if ARM == 'H1' else mse) + cql + 0.2 * ce
    return (total, torch.stack((mse, cql, ce, huber, tail)), q)

def validate(models, split='screen', limit=50):
    r = mse_validate(models, split, limit)
    r['mean']['mse_reference_total'] = r['mean'].pop('total_loss')
    for row in r['per_match']:
        row['mse_reference_total'] = row.pop('total_loss')
    r['interpretation'] = 'Common original-MSE diagnostics on identical A targets; reference total is not Huber training objective.'
    return r

def verify_formula():
    errors = torch.tensor([0.0, 0.25, -0.75, 1.0, -2.0, 4.0], requires_grad=True)
    zero = torch.zeros_like(errors)
    values = torch.nn.functional.huber_loss(errors, zero, delta=1.0, reduction='none')
    expected = torch.where(errors.abs() <= 1, 0.5 * errors.square(), errors.abs() - 0.5)
    assert torch.equal(values, expected)
    values.mean().backward()
    assert torch.equal(errors.grad, errors.detach().clamp(-1, 1) / len(errors))
    assert torch.equal(values[:4], 0.5 * errors.detach()[:4].square())
