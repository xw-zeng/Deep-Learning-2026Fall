from env import *

def context(precision):
    return torch.autocast('cuda', dtype=torch.bfloat16 if precision == 'bf16' else torch.float16, enabled=precision != 'fp32')

def transfer(batch, nonblocking=False):
    return {k: (v if isinstance(v, torch.Tensor) else torch.from_numpy(v)).to('cuda', non_blocking=nonblocking) for k, v in batch.items() if k in ('obs', 'mask', 'actions', 'target', 'next_rank')}
