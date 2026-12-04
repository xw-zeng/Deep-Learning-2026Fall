from env import *
from evaluate_balance import trained
from experiment import transfer
from data import Feed

def main():
    if (O / 'gradient_diagnostic.json').exists():
        assert read(O / 'gradient_diagnostic.json')['passed']
        return
    rows = []
    feed = Feed(512, 'native')
    batches = [feed.next(), feed.next()]
    feed.close()
    for arm in ('A', 'H'):
        for seed in read(O / 'protocol.json')['confirmation_seeds']:
            models, path = trained(arm, seed)
            before = {k: c.digest(m) for k, m in models.items()}
            buffers = {k: {n: b.detach().clone() for n, b in m.named_buffers()} for k, m in models.items()}
            rng = c.rng_state()
            params = list(models['mortal'].parameters())
            for j, batch in enumerate(batches):
                for m in models.values():
                    m.train()
                b = transfer(batch)
                phi = models['mortal'](b['obs'])
                q = models['current_dqn'](phi, b['mask'])
                chosen = q.gather(1, b['actions'][:, None]).squeeze(1)
                logits, = models['aux_net'](phi)
                losses = {'mse_half': 0.5 * (chosen - b['target']).square().mean(), 'huber': torch.nn.functional.huber_loss(chosen, b['target'], delta=1.0), 'cql': q.logsumexp(-1).mean() - chosen.mean(), 'aux_ce': torch.nn.functional.cross_entropy(logits, b['next_rank'])}
                grads = {}
                for key, value in losses.items():
                    gg = torch.autograd.grad(value, params, retain_graph=True, allow_unused=False)
                    grads[key] = torch.cat([x.detach().flatten() for x in gg])
                    assert torch.isfinite(grads[key]).all()
                norms = {k: float(g.norm()) for k, g in grads.items()}
                cos = {f'{a}__{b}': float(torch.dot(grads[a], grads[b]) / (grads[a].norm() * grads[b].norm()).clamp_min(1e-20)) for a, b in [('mse_half', 'cql'), ('huber', 'cql'), ('mse_half', 'huber'), ('cql', 'aux_ce')]}
                rows.append({'arm': arm, 'seed': seed, 'batch': j, 'sample_ids_sha256': hashlib.sha256(batch['ids'].tobytes()).hexdigest(), 'checkpoint_sha256': sha(path), 'losses': {k: float(v.detach()) for k, v in losses.items()}, 'trunk_gradient_norms_unweighted': norms, 'weighted_cql_to_regression_norm_ratios': {f'{reg}_weight{w}': w * norms['cql'] / norms[reg] for reg in ('mse_half', 'huber') for w in (1, 5)}, 'gradient_cosines': cos})
                save('gradient_diagnostic_progress.json', {'records': rows, 'completed': False})
                with torch.no_grad():
                    for k, m in models.items():
                        for n, buf in m.named_buffers():
                            buf.copy_(buffers[k][n])
                del grads, gg, losses, phi, q, chosen, logits
            c.restore_rng(rng)
            assert before == {k: c.digest(m) for k, m in models.items()}
            del models, params, buffers
            torch.cuda.empty_cache()
    save('gradient_diagnostic.json', {'passed': True, 'records': rows, 'optimizer_updates': 0, 'precision': 'FP32', 'mode': 'train with buffers restored after each batch', 'parameters_and_buffers_unchanged': True, 'rng_restored': True, 'limitations': '2 fixed batches at cached trained checkpoints; descriptive shared-trunk gradients; not full optimizer update or causal proof.'})
    log({'gradient_diagnostic_passed': True, 'records': len(rows)})
if __name__ == '__main__':
    main()
