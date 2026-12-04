"""Bounded serial GPU pipeline: only two new arms, old outcomes read-only."""
from env import *
from quality import jobs
import subprocess, traceback

def preflight():
    from architectures import build
    s = read(O / 'confirmation_selection.json')
    cfgs = read(O / 'derived_configurations.json')['configurations']
    old = O.parent / 'training_efficiency_20261112'
    out = []
    assert s['names'] == ['attention_every2', 'attention_every3']
    for name, cfg in cfgs.items():
        m = build(cfg, s['seeds'][0])
        brain = m['mortal']
        k = cfg['attention_every']
        blocks = [b for b in brain.encoder.net if isinstance(b, ResBlock)]
        retained = [i + 1 for i, b in enumerate(blocks) if isinstance(b.ca, ChannelAttention)]
        assert retained == list(range(k, 41, k)) and len(blocks) == 40
        base = read(old / f"confirm_baseline_s{s['seeds'][0]}_results.json")
        assert all((c.digest(m[n]) == base['initial_digests'][n] for n in ('current_dqn', 'aux_net')))
        out.append({'name': name, 'attention_blocks': retained, 'count': len(retained), 'parameters': sum((p.numel() for mm in m.values() for p in mm.parameters())), 'head_initialization_matches_baseline': True})
        del m, brain, blocks
        torch.cuda.empty_cache()
    save('preflight.json', {'passed': True, 'models': out})
    log({'preflight_passed': out})

def main():
    os.environ['EFFICIENCY_DEADLINE'] = str(time.time() + 2 * 3600)
    preflight()
    s = read(O / 'confirmation_selection.json')
    for i, z in enumerate(s['seeds']):
        jobs(s['names'] if i == 0 else list(reversed(s['names'])), 'confirm', z)
    save('quality_status.json', {'status': 'training_complete_starting_evaluation', 'new_training_runs': 4})
    for stage in ('heldout', 'arena'):
        check()
        subprocess.run([sys.executable, '-B', 'evaluation.py', stage], cwd=O, check=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    save('quality_status.json', {'status': 'completed', 'new_training_runs': 4, 'new_arena_games': 128, 'prior_runs_repeated': 0})
if __name__ == '__main__':
    try:
        main()
    except BaseException as ex:
        save('followup_failure.json', {'error': repr(ex), 'traceback': traceback.format_exc()})
        raise
