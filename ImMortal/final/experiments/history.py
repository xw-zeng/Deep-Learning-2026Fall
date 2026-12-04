"""A visible per-opponent sequence from Mortal v3's latest 18 river slots."""
from env import *
from torch import nn
WINDOW = 18
RECENT = 69 + 24 * 4 + 1 + 6 * 8
STRIDE = 24 * 8 + 3

def slots(obs):
    banks = [obs[:, RECENT + p * STRIDE:RECENT + p * STRIDE + WINDOW * 8].reshape(-1, WINDOW, 8, 34) for p in range(3)]
    return torch.stack(banks, dim=1).flip(2)

def arrange(obs, mode):
    river = slots(obs)
    x = torch.cat([river[:, :, :, :4].flatten(3), river[:, :, :, 4:, 0]], dim=-1)
    valid = river[:, :, :, 3].amax(-1) > 0
    pos = torch.arange(WINDOW, device=x.device).view(1, 1, -1)
    if mode == 'shuffled':
        hand = obs[:, :4].sum(1).to(torch.int64)
        primes = torch.arange(1, 35, device=x.device, dtype=torch.int64)
        salt = (hand * (primes ** 3 + 17 * primes)).sum(-1)[:, None, None]
        salt = salt + torch.floor(obs[:, 7, 0] * 100000).long()[:, None, None]
        who = torch.arange(3, device=x.device).view(1, 3, 1)
        h = salt + who * 104729 + (pos + 1) * 2654435761 & 4294967295
        h = (h ^ h >> 16) * 2246822519 & 4294967295
        h = (h ^ h >> 13) * 3266489917 & 4294967295
        keys = (h ^ h >> 16) + (~valid).long() * 4294967296
    else:
        keys = pos + (~valid).long() * WINDOW
    indices = keys.argsort(-1)
    return (x.gather(2, indices.unsqueeze(-1).expand_as(x)), valid.sum(-1))

class HistoryBranch(nn.Module):

    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.project = nn.Linear(140, 32)
        if mode == 'bag':
            self.encode = nn.Sequential(nn.Linear(32, 96), nn.ReLU(), nn.Linear(96, 32))
        else:
            self.encode = nn.GRU(32, 32, batch_first=True)
        self.fuse = nn.Linear(3 * 32, 1024, bias=False)
        nn.init.zeros_(self.fuse.weight)

    def forward(self, obs):
        seq, n = arrange(obs, self.mode)
        y = torch.relu(self.project(seq.flatten(0, 1)))
        n = n.flatten()
        if self.mode == 'bag':
            keep = torch.arange(WINDOW, device=y.device)[None, :] < n[:, None]
            features = (self.encode(y) * keep.unsqueeze(-1)).sum(1) / n.clamp_min(1)[:, None]
        else:
            seq, _ = self.encode(y)
            features = seq[torch.arange(len(y), device=y.device), (n - 1).clamp_min(0)] * (n > 0)[:, None]
        return self.fuse(features.reshape(-1, 3 * 32))

def install(mode):
    import train
    from base_architectures import build

    def build_with_history(arm, seed):
        assert arm == 'A'
        models = build(read(O / 'plan.json')['config'], seed)
        rng = c.rng_state()
        c.seed_all(seed + 71)
        branch = HistoryBranch(mode).cuda()
        models['mortal'].register_forward_hook(lambda module, args, result: result + branch(args[0]))
        models['history'] = branch
        c.restore_rng(rng)
        return models
    train.build = build_with_history
    import evaluate
    evaluate.build = build_with_history
