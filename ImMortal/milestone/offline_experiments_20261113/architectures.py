from env import *
from base_architectures import build as base_build, optimizer
from torch import nn

class GoalFiLM(nn.Module):

    def __init__(self):
        super().__init__()
        self.affine = nn.Linear(3, 2048, bias=False)
        nn.init.zeros_(self.affine.weight)

    def forward(self, phi, goal):
        assert goal in (0, 1, 2)
        onehot = torch.nn.functional.one_hot(torch.tensor(goal, device=phi.device), 3).to(phi.dtype)
        gamma, beta = self.affine(onehot).chunk(2, -1)
        return phi * (1 + gamma) + beta

def build(cfg, seed):
    m = base_build(cfg, seed)
    rng = c.rng_state()
    m['conditioner'] = GoalFiLM().cuda()
    c.restore_rng(rng)
    return m

class GoalHead(nn.Module):

    def __init__(self, dqn, conditioner, goal):
        super().__init__()
        self.dqn = dqn
        self.conditioner = conditioner
        self.goal = int(goal)

    def forward(self, phi, mask):
        return self.dqn(self.conditioner(phi, self.goal), mask)
