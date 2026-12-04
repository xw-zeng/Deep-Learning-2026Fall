from env import *
from data import Feed
from architectures import build, optimizer
import math, traceback, contextlib
BASE = {'batch': 128, 'loader': 'native', 'optimizer': 'adamw', 'precision': 'fp16', 'initialization': 'default', 'depth': 40, 'channels': 192, 'lr': 0.0001, 'weight_decay': 0.1, 'family': 'implementation'}

def configurations():
    out = {'baseline': dict(BASE)}

    def add(name, **kw):
        out[name] = {**BASE, 'batch': 256, **kw}
    for b in (64, 256, 512, 1024):
        add(f'batch{b}', batch=b)
    add('batch512_linear_lr', batch=512, lr=0.0004)
    add('prefetch', loader='prefetch')
    add('prefetch_pinned', loader='prefetch_pinned')
    add('fused_adamw', optimizer='fused_adamw')
    add('adamw_lr3e4', lr=0.0003)
    add('sgd_lr003', optimizer='sgd', lr=0.003, weight_decay=0.0001)
    add('sgd_lr01', optimizer='sgd', lr=0.01, weight_decay=0.0001)
    add('kaiming_normal', initialization='kaiming_normal')
    add('zero_last_conv', initialization='zero_last_conv')
    add('fp32', precision='fp32')
    add('bf16', precision='bf16')
    add('depth20', depth=20, family='architecture')
    add('depth10', depth=10, family='architecture')
    add('width128', channels=128, family='architecture')
    add('wide20x256', depth=20, channels=256, family='architecture')
    add('bottleneck96', block='bottleneck', family='architecture')
    add('depthwise', block='depthwise', family='architecture')
    add('stochastic_depth', stochastic_depth=True, family='architecture')
    add('attention_every4', attention_every=4, family='architecture')
    return out

def context(precision):
    return torch.autocast('cuda', dtype=torch.bfloat16 if precision == 'bf16' else torch.float16, enabled=precision != 'fp32')

def transfer(batch, nonblocking=False):
    return {k: (v if isinstance(v, torch.Tensor) else torch.from_numpy(v)).to('cuda', non_blocking=nonblocking) for k, v in batch.items() if k in ('obs', 'mask', 'actions', 'target', 'next_rank')}

def loss(models, b, precision):
    assert b['mask'][torch.arange(len(b['actions']), device='cuda'), b['actions']].all()
    with context(precision):
        phi = models['mortal'](b['obs'])
        q = models['current_dqn'](phi, b['mask'])
        chosen = q.gather(1, b['actions'][:, None]).squeeze(1).float()
        mse = 0.5 * torch.nn.functional.mse_loss(chosen, b['target'])
        cql = q.float().logsumexp(-1).mean() - chosen.mean()
        logits, = models['aux_net'](phi)
        ce = torch.nn.functional.cross_entropy(logits.float(), b['next_rank'])
        total = mse + 5 * cql + 0.2 * ce
    return (total, torch.stack((mse, cql, ce)), q)

def validate(models, split='screen', limit=16):
    ds = read(O / 'dataset.json')
    rows = ds['screen_validation' if split == 'screen' else 'confirmation_validation'][:limit]
    rewards = dict(np.load(O / 'rewards.npz', allow_pickle=False))
    out = []
    started = time.perf_counter()
    for m in models.values():
        m.eval()
    with torch.inference_mode():
        for r in rows:
            check()
            n = correct = 0
            sums = np.zeros(3)
            for g in c.loader().load_gz_log_files([r['normalized_file']])[0]:
                p, obs, lab = c.extract(g)
                for i in range(0, len(obs), 256):
                    sl = slice(i, i + 256)
                    nn = len(obs[sl])
                    b = transfer({'obs': np.stack(obs[sl]), 'mask': lab['masks'][sl], 'actions': lab['actions'][sl], 'next_rank': lab['next_rank'][sl], 'target': rewards[r['match_id']][lab['at_kyoku'][sl], p].astype(np.float32)})
                    _, terms, q = loss(models, b, 'fp32')
                    assert torch.isfinite(terms).all()
                    sums += terms.cpu().numpy() * nn
                    correct += int((q.argmax(1) == b['actions']).sum())
                    n += nn
            vals = sums / n
            out.append({'match_id': r['match_id'], 'rows': n, 'mse_half': float(vals[0]), 'cql': float(vals[1]), 'next_rank_ce': float(vals[2]), 'total_loss': float(vals @ [1, 5, 0.2]), 'action_accuracy': correct / n})
    for m in models.values():
        m.train()
    return {'split': split, 'matches': len(rows), 'mean': {k: float(np.mean([r[k] for r in out])) for k in ('mse_half', 'cql', 'next_rank_ce', 'total_loss', 'action_accuracy')}, 'per_match': out, 'seconds': time.perf_counter() - started, 'inference_precision': 'fp32 for every configuration', 'interpretation': 'development prediction metrics, not playing-strength certification'}

def run(name, phase='screen', seed=202611122):
    protocol = read(O / 'protocol.json')
    configs = dict(protocol['configurations'])
    for extra in ('followup_configurations.json', 'derived_configurations.json'):
        if (O / extra).exists():
            configs.update(read(O / extra)['configurations'])
    cfg = configs[name]
    samples = protocol['phase_samples'][phase]
    bs = cfg['batch']
    assert samples % bs == 0
    tag = f'{phase}_{name}_s{seed}'
    dest = O / (tag + '_results.json')
    if dest.exists() and read(dest).get('passed'):
        return
    started = time.perf_counter()
    models = build(cfg, seed)
    steps = samples // bs
    opt, scaler = optimizer(models, cfg, steps)
    initial = {k: c.digest(m) for k, m in models.items()}
    params = [p for m in models.values() for p in m.parameters()]
    nparams = sum((p.numel() for p in params))
    feed = Feed(bs, cfg['loader'])
    identity = hashlib.sha256()
    data_wait = update_s = 0.0
    vals = []
    torch.cuda.reset_peak_memory_stats()
    train_start = time.perf_counter()
    validation_s = 0.0
    checkpoint_s = 0.0
    warmup = min(32768, samples // 8)
    milestones = {samples} if phase == 'screen' else {samples // 4, samples // 2, 3 * samples // 4, samples}
    try:
        with (O / (tag + '_trace.jsonl')).open('w', encoding='utf8') as trace:
            for step in range(1, steps + 1):
                check()
                t = time.perf_counter()
                batch = feed.next()
                data_wait += time.perf_counter() - t
                identity.update(batch['ids'].tobytes())
                consumed = step * bs
                progress = (consumed - warmup) / max(1, samples - warmup)
                lr = cfg['lr'] * consumed / warmup if consumed <= warmup else cfg['lr'] * (0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2)
                for group in opt.param_groups:
                    group['lr'] = lr
                t = time.perf_counter()
                b = transfer(batch, cfg['loader'] == 'prefetch_pinned')
                opt.zero_grad(set_to_none=True)
                total, terms, q = loss(models, b, cfg['precision'])
                assert torch.isfinite(total)
                scaler.scale(total).backward()
                scaler.unscale_(opt)
                norm = torch.nn.utils.clip_grad_norm_(params, float('inf'))
                assert torch.isfinite(norm)
                scale = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                assert scaler.get_scale() >= scale, 'AMP skipped update'
                torch.cuda.synchronize()
                update_s += time.perf_counter() - t
                numbers = terms.detach().cpu().tolist()
                elapsed = time.perf_counter() - train_start - validation_s - checkpoint_s
                trace.write(json.dumps({'samples': consumed, 'step': step, 'lr': lr, 'total_loss': float(total.detach()), 'mse_half': numbers[0], 'cql': numbers[1], 'next_rank_ce': numbers[2], 'gradient_norm': float(norm), 'training_seconds': elapsed}) + '\n')
                if consumed % 16384 == 0:
                    trace.flush()
                    status = {'run': tag, 'samples': consumed, 'total_samples': samples, 'seconds_training': elapsed, 'samples_per_second': consumed / elapsed}
                    save('progress.json', status)
                    log(status)
                if consumed in milestones:
                    vm = validate(models, limit=16 if phase == 'screen' else 50)
                    validation_s += vm['seconds']
                    vals.append({'samples': consumed, 'training_seconds': elapsed, **vm})
                    save(tag + '_validation.json', vals)
                    t = time.perf_counter()
                    c.save_torch(O / f'{tag}_n{consumed}.pth', {**{k: m.state_dict() for k, m in models.items()}, 'config': cfg, 'seed': seed, 'samples': consumed, 'sample_hash': identity.hexdigest(), 'data_cursor': batch['cursor'], 'optimizer': opt.state_dict(), 'scaler': scaler.state_dict(), 'rng': c.rng_state(), 'protocol_sha256': sha(O / 'protocol.json')})
                    checkpoint_s += time.perf_counter() - t
        training_s = time.perf_counter() - train_start - validation_s - checkpoint_s
        result = {'passed': True, 'name': name, 'tag': tag, 'phase': phase, 'seed': seed, 'config': cfg, 'samples': samples, 'optimizer_updates': steps, 'sample_order_sha256': identity.hexdigest(), 'data_cursor': batch['cursor'], 'initial_digests': initial, 'final_digests': {k: c.digest(m) for k, m in models.items()}, 'parameters': nparams, 'training_seconds': training_s, 'data_wait_seconds': data_wait, 'transfer_compute_update_seconds': update_s, 'validation_seconds': validation_s, 'checkpoint_seconds': checkpoint_s, 'process_seconds': time.perf_counter() - started, 'samples_per_second': samples / training_s, 'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2 ** 20, 'peak_reserved_mib': torch.cuda.max_memory_reserved() / 2 ** 20, 'amp_skips': 0, 'validation': vals}
        result['runtime_source_hashes'] = {n: sha(O / n) for n in ('env.py', 'data.py', 'architectures.py', 'experiment.py')}
        save(dest.name, result)
        log({'completed': tag, 'samples_per_second': result['samples_per_second'], 'validation': vals[-1]['mean']})
    finally:
        feed.close()
if __name__ == '__main__':
    name = sys.argv[1]
    phase = sys.argv[2] if len(sys.argv) > 2 else 'screen'
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 202611122
    try:
        run(name, phase, seed)
    except BaseException as ex:
        save(f'{phase}_{name}_s{seed}_failure.json', {'error': repr(ex), 'traceback': traceback.format_exc()})
        raise
