"""Verified continuation of the interrupted second B run; never retrain prefix."""
from env import *
from data import Feed
from architectures import build, optimizer
from experiment import transfer, loss, validate
import math, shutil, traceback

def read_trace(path):
    rows = []
    for i, line in enumerate(path.read_text(encoding='utf8').splitlines()):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            assert i == len(path.read_text(encoding='utf8').splitlines()) - 1, 'Corruption before final partial line'
    return rows

def main():
    os.environ['EFFICIENCY_DEADLINE'] = str(time.time() + 3600)
    seed = 202611125
    tag = f'confirm_terminal_B_s{seed}'
    dest = O / (tag + '_results.json')
    if dest.exists():
        assert read(dest)['passed']
        return
    started = time.perf_counter()
    p = read(O / 'protocol.json')
    cfg = p['configurations']['terminal_B']
    total = p['phase_samples']['confirm']
    bs = cfg['batch']
    steps = total // bs
    snapshot = O / 'interruption_snapshot_20261113'
    snapshot.mkdir(exist_ok=True)
    for name in (tag + '_trace.jsonl', tag + '_validation.json', tag + '_stdout.log', tag + '_stderr.log', 'progress.json', 'quality_status.json', 'recovery_status_20261113.json'):
        if (O / name).exists() and (not (snapshot / name).exists()):
            shutil.copy2(O / name, snapshot / name)
    old_trace = read_trace(snapshot / (tag + '_trace.jsonl'))
    old_by_step = {r['step']: r for r in old_trace}
    paths = list(O.glob(tag + '_n*.pth'))
    checkpoint = max(paths, key=lambda f: int(f.stem.rsplit('_n', 1)[1]))
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    n0 = state['samples']
    assert state['protocol_sha256'] == sha(O / 'protocol.json') and state['config'] == cfg and (n0 <= total)
    prior_meta = state.get('resume_meta')
    if prior_meta:
        trace_path = O / prior_meta['trace_file']
        trace_rows = [r for r in read_trace(trace_path) if r['samples'] <= n0]
        vals = prior_meta['validation']
        prefix_seconds = prior_meta['training_seconds']
        verified = prior_meta['verified_original_steps']
    else:
        assert n0 == 393216
        trace_rows = [r for r in old_trace if r['samples'] <= n0]
        vals = [r for r in read(snapshot / (tag + '_validation.json')) if r['samples'] <= n0]
        prefix_seconds = trace_rows[-1]['training_seconds']
        verified = 0
    assert len(trace_rows) == n0 // bs and trace_rows[-1]['samples'] == n0
    models = build(cfg, seed)
    initial = {k: c.digest(m) for k, m in models.items()}
    anchor = read(O.parent / 'training_efficiency_20261112' / f'confirm_combined_impl_s{seed}_results.json')
    assert initial == anchor['initial_digests']
    opt, scaler = optimizer(models, cfg, steps)
    for k, m in models.items():
        m.load_state_dict(state[k])
        m.train()
    opt.load_state_dict(state['optimizer'])
    scaler.load_state_dict(state['scaler'])
    params = [q for m in models.values() for q in m.parameters()]
    feed = Feed(bs, cfg['loader'])
    identity = hashlib.sha256()
    replay_start = time.perf_counter()
    for step in range(1, n0 // bs + 1):
        check()
        batch = feed.next()
        identity.update(batch['ids'].tobytes())
        if step % 128 == 0:
            save('recovery_progress.json', {'stage': 'reconstructing_data_cursor_without_training', 'samples': step * bs, 'checkpoint_samples': n0})
    assert batch['cursor'] == state['data_cursor'] and identity.hexdigest() == state['sample_hash']
    replay_seconds = time.perf_counter() - replay_start
    c.restore_rng(state['rng'])
    source_checkpoint_sha = sha(checkpoint)
    del state
    save('resume_cursor_check.json', {'passed': True, 'checkpoint': checkpoint.name, 'checkpoint_sha256': source_checkpoint_sha, 'samples': n0, 'sample_order_sha256': identity.hexdigest(), 'cursor_matches': True, 'initial_weights_match_A': True, 'optimizer_scaler_rng_restored': True, 'replay_seconds_no_training': replay_seconds})
    log({'resume_ready': True, 'checkpoint_samples': n0, 'remaining_presentations': total - n0})
    trace_name = tag + '_resumed_trace.jsonl'
    trace_path = O / trace_name
    if trace_path.exists():
        shutil.copy2(trace_path, snapshot / (trace_path.stem + f'_before_{time.time_ns()}.jsonl'))
    with trace_path.open('w', encoding='utf8') as f:
        for r in trace_rows:
            f.write(json.dumps(r) + '\n')
    torch.cuda.reset_peak_memory_stats()
    train_started = time.perf_counter()
    validation_s = 0.0
    checkpoint_s = 0.0
    data_s = 0.0
    compute_s = 0.0
    warmup = min(32768, total // 8)
    milestones = {total // 4, total // 2, 3 * total // 4, total}
    save_every = 32768
    try:
        with trace_path.open('a', encoding='utf8') as trace:
            for step in range(n0 // bs + 1, steps + 1):
                check()
                t = time.perf_counter()
                batch = feed.next()
                data_s += time.perf_counter() - t
                identity.update(batch['ids'].tobytes())
                consumed = step * bs
                progress = (consumed - warmup) / max(1, total - warmup)
                lr = cfg['lr'] * consumed / warmup if consumed <= warmup else cfg['lr'] * (0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2)
                for group in opt.param_groups:
                    group['lr'] = lr
                t = time.perf_counter()
                b = transfer(batch, cfg['loader'] == 'prefetch_pinned')
                opt.zero_grad(set_to_none=True)
                loss_total, terms, q = loss(models, b, cfg['precision'])
                assert torch.isfinite(loss_total)
                scaler.scale(loss_total).backward()
                scaler.unscale_(opt)
                norm = torch.nn.utils.clip_grad_norm_(params, float('inf'))
                assert torch.isfinite(norm)
                scale = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                assert scaler.get_scale() >= scale
                torch.cuda.synchronize()
                compute_s += time.perf_counter() - t
                numbers = terms.detach().cpu().tolist()
                elapsed = prefix_seconds + time.perf_counter() - train_started - validation_s - checkpoint_s
                row = {'samples': consumed, 'step': step, 'lr': lr, 'total_loss': float(loss_total.detach()), 'mse_half': numbers[0], 'cql': numbers[1], 'next_rank_ce': numbers[2], 'gradient_norm': float(norm), 'training_seconds': elapsed}
                if step in old_by_step:
                    expected = old_by_step[step]
                    assert all((row[k] == expected[k] for k in ('samples', 'step', 'lr', 'total_loss', 'mse_half', 'cql', 'next_rank_ce', 'gradient_norm'))), f'Restored numerical trajectory mismatch at step{step}'
                    verified += 1
                trace.write(json.dumps(row) + '\n')
                if consumed % 16384 == 0:
                    trace.flush()
                    save('progress.json', {'run': tag, 'samples': consumed, 'total_samples': total, 'seconds_training': elapsed, 'resumed_from': n0, 'original_post_checkpoint_steps_reproduced_exactly': verified})
                    log({'samples': consumed, 'verified_steps': verified})
                if consumed in milestones:
                    vm = validate(models, limit=50)
                    validation_s += vm['seconds']
                    vals.append({'samples': consumed, 'training_seconds': elapsed, **vm})
                    save(tag + '_resumed_validation.json', vals)
                if consumed % save_every == 0 or consumed == total:
                    trace.flush()
                    t = time.perf_counter()
                    meta = {'trace_file': trace_name, 'training_seconds': elapsed, 'validation': vals, 'verified_original_steps': verified, 'measurement_note': 'prefix trace training time + resumed suffix time; recovery decoding, repeated lost work, and downtime excluded; incomplete prefix sub-timers unavailable'}
                    c.save_torch(O / f'{tag}_n{consumed}.pth', {**{k: m.state_dict() for k, m in models.items()}, 'config': cfg, 'seed': seed, 'samples': consumed, 'sample_hash': identity.hexdigest(), 'data_cursor': batch['cursor'], 'optimizer': opt.state_dict(), 'scaler': scaler.state_dict(), 'rng': c.rng_state(), 'protocol_sha256': sha(O / 'protocol.json'), 'resume_meta': meta})
                    checkpoint_s += time.perf_counter() - t
                    save('recovery_progress.json', {'stage': 'training_checkpoint_saved', 'samples': consumed, 'checkpoint': f'{tag}_n{consumed}.pth', 'verified_original_steps': verified})
        training_s = prefix_seconds + time.perf_counter() - train_started - validation_s - checkpoint_s
        result = {'passed': True, 'name': 'terminal_B', 'tag': tag, 'phase': 'confirm', 'seed': seed, 'config': cfg, 'samples': total, 'optimizer_updates': steps, 'sample_order_sha256': identity.hexdigest(), 'data_cursor': batch['cursor'], 'initial_digests': initial, 'final_digests': {k: c.digest(m) for k, m in models.items()}, 'parameters': sum((q.numel() for q in params)), 'training_seconds': training_s, 'data_wait_seconds': None, 'transfer_compute_update_seconds': None, 'validation_seconds': sum((v['seconds'] for v in vals)), 'checkpoint_seconds': None, 'process_seconds': time.perf_counter() - started, 'samples_per_second': total / training_s, 'peak_allocated_mib': torch.cuda.max_memory_allocated() / 2 ** 20, 'peak_reserved_mib': torch.cuda.max_memory_reserved() / 2 ** 20, 'amp_skips': 0, 'validation': vals, 'runtime_source_hashes': {n: sha(O / n) for n in ('env.py', 'data.py', 'architectures.py', 'experiment.py', 'resume_training.py')}, 'recovery': {'checkpoint_samples': n0, 'source_checkpoint_sha256': source_checkpoint_sha, 'original_post_checkpoint_steps_exactly_reproduced': verified, 'data_replay_seconds': replay_seconds, 'resumed_data_wait_seconds': data_s, 'resumed_compute_seconds': compute_s, 'resumed_checkpoint_seconds': checkpoint_s, 'peak_memory_scope': 'recovery process only', 'timing_note': 'useful trajectory training time is spliced across execution segments; missing prefix sub-timers are null, not estimated; recovery, discarded extra work and downtime are not in this speed metric', 'original_trace_preserved': str(snapshot / (tag + '_trace.jsonl')), 'complete_trace': trace_name}}
        assert result['sample_order_sha256'] == anchor['sample_order_sha256'] and len(vals) == 4 and (verified > 0)
        save(dest, result)
        save('resume_validation.json', {'passed': True, 'samples': total, 'original_post_checkpoint_steps_reproduced_exactly': verified, 'same_final_sample_order_as_A': True, 'no_skipped_updates': True, 'completed_checkpoint_sha256': sha(O / f'{tag}_n{total}.pth')})
        log({'resumed_training_completed': True, 'training_seconds': training_s, 'verified_original_steps': verified})
    finally:
        feed.close()
if __name__ == '__main__':
    try:
        main()
    except BaseException as ex:
        save('resume_failure.json', {'error': repr(ex), 'traceback': traceback.format_exc()})
        raise
