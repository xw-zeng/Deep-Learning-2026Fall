from env import *
from torch import nn

class Bottleneck(nn.Module):

    def __init__(self, ch, inner):
        super().__init__()
        bn = lambda n: nn.BatchNorm1d(n, eps=0.001, momentum=0.01)
        self.res_unit = nn.Sequential(bn(ch), nn.Mish(inplace=True), nn.Conv1d(ch, inner, 1, bias=False), bn(inner), nn.Mish(inplace=True), nn.Conv1d(inner, inner, 3, padding=1, bias=False), bn(inner), nn.Mish(inplace=True), nn.Conv1d(inner, ch, 1, bias=False))
        self.ca = ChannelAttention(ch, actv_builder=lambda: nn.Mish(inplace=True))

    def forward(self, x):
        return x + self.ca(self.res_unit(x))

class StochasticBlock(nn.Module):

    def __init__(self, block, p):
        super().__init__()
        self.block = block
        self.p = p

    def forward(self, x):
        if self.training and torch.rand(()).item() > self.p:
            return x
        y = self.block(x)
        return y if self.training else x + self.p * (y - x)

def build(cfg, seed):
    c.seed_all(seed)
    ch = cfg.get('channels', 192)
    depth = cfg.get('depth', 40)
    brain = Brain(version=3, conv_channels=ch, num_blocks=depth)
    blocks = [(i, m) for i, m in enumerate(brain.encoder.net) if isinstance(m, ResBlock)]
    for n, (i, block) in enumerate(blocks):
        if cfg.get('block') == 'bottleneck':
            brain.encoder.net[i] = Bottleneck(ch, 96)
        elif cfg.get('block') == 'depthwise':
            for j, m in enumerate(block.res_unit):
                if isinstance(m, nn.Conv1d):
                    block.res_unit[j] = nn.Sequential(nn.Conv1d(ch, ch, 3, padding=1, groups=ch, bias=False), nn.Conv1d(ch, ch, 1, bias=False))
        if cfg.get('attention_every', 1) > 1 and (n + 1) % cfg['attention_every']:
            block.ca = nn.Identity()
        if cfg.get('stochastic_depth'):
            brain.encoder.net[i] = StochasticBlock(block, 1 - 0.5 * (n + 1) / depth)
    torch.manual_seed(seed + 1)
    dqn = DQN(version=3)
    aux = AuxNet((4,))
    models = {'mortal': brain, 'current_dqn': dqn, 'aux_net': aux}
    if cfg.get('initialization') == 'kaiming_normal':
        torch.manual_seed(seed + 2)
        for model in models.values():
            for m in model.modules():
                if isinstance(m, (nn.Conv1d, nn.Linear)):
                    nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
    elif cfg.get('initialization') == 'zero_last_conv':
        for block in brain.encoder.net:
            if isinstance(block, StochasticBlock):
                block = block.block
            if isinstance(block, (ResBlock, Bottleneck)):
                nn.init.zeros_([m for m in block.res_unit.modules() if isinstance(m, nn.Conv1d)][-1].weight)
    if cfg.get('bn_samplewise'):
        for m in brain.modules():
            if isinstance(m, nn.BatchNorm1d):
                m.momentum = 1 - (1 - 0.01) ** (cfg['batch'] / 128)
    return {k: m.cuda() for k, m in models.items()}

def optimizer(models, cfg, max_steps):
    decay = []
    other = []
    for model in models.values():
        names = {}
        ds = set()
        for mn, m in model.named_modules():
            for n, p in m.named_parameters(prefix=mn, recurse=False):
                names[n] = p
                if isinstance(m, (nn.Linear, nn.Conv1d)) and n.endswith('weight'):
                    ds.add(n)
        decay.extend((names[n] for n in sorted(ds)))
        other.extend((names[n] for n in sorted(names.keys() - ds)))
    groups = [{'params': decay, 'weight_decay': cfg.get('weight_decay', 0.1)}, {'params': other, 'weight_decay': 0.0}]
    if cfg.get('optimizer') == 'sgd':
        opt = torch.optim.SGD(groups, lr=cfg['lr'], momentum=0.9, nesterov=True)
    else:
        opt = torch.optim.AdamW(groups, lr=cfg['lr'], betas=(0.9, 0.999), eps=1e-08, fused=True if cfg.get('optimizer') == 'fused_adamw' else None)
    scaler = torch.amp.GradScaler('cuda', enabled=cfg['precision'] == 'fp16', init_scale=128, growth_interval=max_steps + 1)
    return (opt, scaler)
