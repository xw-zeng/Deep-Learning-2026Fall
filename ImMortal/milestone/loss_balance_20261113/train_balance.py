from env import *
from data import Feed
from architectures import build, optimizer
from experiment import transfer
from objective import loss, validate
import math, traceback, shutil

def update(models, opt, scaler, cfg, batch, step, total):
    consumed = step * cfg['batch']
    warmup = min(32768, total // 8)
    progress = (consumed - warmup) / max(1, total - warmup)
    lr = cfg['lr'] * consumed / warmup if consumed <= warmup else cfg['lr'] * (0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2)
    for group in opt.param_groups:
        group['lr'] = lr
    b = transfer(batch)
    opt.zero_grad(set_to_none=True)
    value, terms, q = loss(models, b, cfg['precision'])
    assert torch.isfinite(value)
    scaler.scale(value).backward()
    scaler.unscale_(opt)
    params = [p for m in models.values() for p in m.parameters()]
    norm = torch.nn.utils.clip_grad_norm_(params, float('inf'))
    assert torch.isfinite(norm)
    scale = scaler.get_scale()
    scaler.step(opt)
    scaler.update()
    assert scaler.get_scale() >= scale, 'AMP skipped update'
    torch.cuda.synchronize()
    numbers = terms.detach().cpu().tolist()
    return {'samples': consumed, 'step': step, 'lr': lr, 'total_loss': float(value.detach()), 'mse_half': numbers[0], 'cql': numbers[1], 'next_rank_ce': numbers[2], 'gradient_norm': float(norm), 'huber_loss': numbers[3], 'huber_tail_fraction': numbers[4]}

def train(seed, arm):
    from objective import configure
    configure(arm)
    p = read(O / 'protocol.json')
    cfg = p['configurations'][arm]
    total = p['phase_samples']['confirm']
    bs = cfg['batch']
    steps = total // bs
    tag = f'confirm_{arm}_s{seed}'
    dest = O / (tag + '_results.json')
    if dest.exists():
        assert read(dest)['passed']
        return
    assert read(O / f'preflight_{arm}.json')['passed']
    for n, h in read(O / 'execution_sources.json')['sha256'].items():
        assert sha(O / n) == h
    started = time.perf_counter()
    models = build(cfg, seed)
    initial = {k: c.digest(m) for k, m in models.items()}
    anchor = read(O.parent / 'training_efficiency_20261112' / f'confirm_combined_impl_s{seed}_results.json')
    assert initial == anchor['initial_digests'] and cfg == anchor['config']
    opt, scaler = optimizer(models, cfg, steps)
    feed = Feed(bs, 'native')
    identity = hashlib.sha256()
    vals = []
    n0 = 0
    prefix = 0.0
    replay = 0.0
    old_by = {}
    verified = 0
    tracepath = O / (tag + '_trace.jsonl')
    resume_info = None
    checkpoints = list(O.glob(tag + '_n*.pth'))
    if checkpoints:
        cp = max(checkpoints, key=lambda x: int(x.stem.rsplit('_n', 1)[1]))
        state = torch.load(cp, map_location='cpu', weights_only=True)
        n0 = state['samples']
        assert state['protocol_sha256'] == sha(O / 'protocol.json') and state['source_sha256'] == sha(O / 'train_balance.py') and (state['config'] == cfg) and (state['seed'] == seed) and (state['arm'] == arm)
        snapshot = O / 'interruption_snapshots'
        snapshot.mkdir(exist_ok=True)
        if tracepath.exists():
            shutil.copy2(tracepath, snapshot / (tracepath.stem + f'_{time.time_ns()}.jsonl'))
            lines = tracepath.read_text(encoding='utf8').splitlines()
            old = []
            for i, line in enumerate(lines):
                try:
                    old.append(json.loads(line))
                except json.JSONDecodeError:
                    assert i == len(lines) - 1
            old_by = {r['step']: r for r in old if r['samples'] > n0}
            retained = [r for r in old if r['samples'] <= n0]
            assert len(retained) == n0 // bs
            tracepath.write_text(''.join((json.dumps(r) + '\n' for r in retained)), encoding='utf8')
        else:
            raise AssertionError('Checkpoint without trace; inspect before proceeding')
        for k, m in models.items():
            m.load_state_dict(state[k])
            m.train()
        opt.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        vals = state['metadata']['validation']
        prefix = state['metadata']['training_seconds']
        t = time.perf_counter()
        for j in range(n0 // bs):
            batch = feed.next()
            identity.update(batch['ids'].tobytes())
            if j % 128 == 0:
                save('progress.json', {'stage': 'cursor_replay_no_training', 'run': tag, 'samples': (j + 1) * bs, 'checkpoint_samples': n0})
        assert batch['cursor'] == state['data_cursor'] and identity.hexdigest() == state['sample_hash']
        c.restore_rng(state['rng'])
        replay = time.perf_counter() - t
        resume_info = {'checkpoint': cp.name, 'samples': n0, 'checkpoint_sha256': sha(cp), 'data_replay_seconds': replay, 'cursor_hash_verified': True}
        del state
    else:
        assert not tracepath.exists(), 'Partial trace without checkpoint; preserve and inspect'
    val_s = cp_s = data_s = compute_s = 0.0
    torch.cuda.reset_peak_memory_stats()
    train_start = time.perf_counter()
    milestones = {total // 4, total // 2, 3 * total // 4, total}
    try:
        with tracepath.open('a', encoding='utf8') as trace:
            for step in range(n0 // bs + 1, steps + 1):
                check()
                t = time.perf_counter()
                batch = feed.next()
                data_s += time.perf_counter() - t
                identity.update(batch['ids'].tobytes())
                t = time.perf_counter()
                row = update(models, opt, scaler, cfg, batch, step, total)
                compute_s += time.perf_counter() - t
                if step in old_by:
                    assert all((row[k] == old_by[step][k] for k in row)), 'Resumed trajectory mismatch'
                    verified += 1
                consumed = step * bs
                elapsed = prefix + time.perf_counter() - train_start - val_s - cp_s
                row['training_seconds'] = elapsed
                trace.write(json.dumps(row) + '\n')
                if consumed % 16384 == 0:
                    trace.flush()
                    save('progress.json', {'stage': 'training', 'run': tag, 'samples': consumed, 'total_samples': total, 'training_seconds': elapsed, 'resumed_from': n0})
                    log({'run': tag, 'samples': consumed})
                if consumed in milestones:
                    vm = validate(models, limit=50)
                    val_s += vm['seconds']
                    vals.append({'samples': consumed, 'training_seconds': elapsed, **vm})
                    save(tag + '_validation.json', vals)
                if consumed % p['checkpoint_every'] == 0:
                    trace.flush()
                    t = time.perf_counter()
                    cp = O / f'{tag}_n{consumed}.pth'
                    if cp.exists():
                        snap = O / 'interruption_snapshots'
                        snap.mkdir(exist_ok=True)
                        shutil.copy2(cp, snap / (cp.stem + f'_{time.time_ns()}.pth'))
                    c.save_torch(cp, {**{k: m.state_dict() for k, m in models.items()}, 'config': cfg, 'seed': seed, 'arm': arm, 'samples': consumed, 'sample_hash': identity.hexdigest(), 'data_cursor': batch['cursor'], 'optimizer': opt.state_dict(), 'scaler': scaler.state_dict(), 'rng': c.rng_state(), 'protocol_sha256': sha(O / 'protocol.json'), 'source_sha256': sha(O / 'train_balance.py'), 'metadata': {'training_seconds': elapsed, 'validation': vals}})
                    cp_s += time.perf_counter() - t
                    save(tag + '_checkpoint_status.json', {'samples': consumed, 'path': cp.name, 'saved': True})
        train_s = prefix + time.perf_counter() - train_start - val_s - cp_s
        assert identity.hexdigest() == anchor['sample_order_sha256'] and len(vals) == 4
        r = {'passed': True, 'name': arm, 'objective': p['arms'][arm], 'tag': tag, 'phase': 'confirm', 'seed': seed, 'config': cfg, 'samples': total, 'optimizer_updates': steps, 'sample_order_sha256': identity.hexdigest(), 'data_cursor': batch['cursor'], 'initial_digests': initial, 'final_digests': {k: c.digest(m) for k, m in models.items()}, 'parameters': sum((x.numel() for m in models.values() for x in m.parameters())), 'training_seconds': train_s, 'data_wait_seconds': data_s if not n0 else None, 'transfer_compute_update_seconds': compute_s if not n0 else None, 'validation_seconds': sum((v['seconds'] for v in vals)), 'checkpoint_seconds': cp_s if not n0 else None, 'process_seconds': time.perf_counter() - started, 'amp_skips': 0, 'validation': vals, 'samples_per_second': total / train_s, 'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2 ** 20, 'peak_reserved_mib': torch.cuda.max_memory_reserved() / 2 ** 20, 'resume': resume_info, 'resumed_overlap_steps_verified': verified, 'timing_note': 'Useful training only; validation/checkpoints excluded. If resumed, replay/discarded work/downtime excluded and peak memory covers current process.', 'runtime_source_hashes': {n: sha(O / n) for n in ('env.py', 'data.py', 'architectures.py', 'experiment.py', 'objective.py', 'train_balance.py')}}
        save(dest, r)
        log({'completed': tag, 'training_seconds': train_s, 'validation': vals[-1]['mean']})
    finally:
        feed.close()
if __name__ == '__main__':
    arm = sys.argv[1]
    seed = int(sys.argv[2])
    os.environ['EFFICIENCY_DEADLINE'] = str(time.time() + 3600)
    try:
        train(seed, arm)
    except BaseException as ex:
        save(f'train_{arm}_s{seed}_failure.json', {'error': repr(ex), 'traceback': traceback.format_exc()})
        raise
