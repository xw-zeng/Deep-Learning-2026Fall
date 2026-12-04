"""Run an experiment with explicit data, weights, and an isolated output directory."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
STAGES = ('proposal', 'milestone', 'final')


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('script', help='Repository-relative Python script.')
    result.add_argument('--data', type=Path, required=True, help='Prepared data directory; see REPRODUCING.md.')
    result.add_argument('--output', type=Path, required=True, help='Run directory outside the code and input directories.')
    result.add_argument('--weights', type=Path, help='Directory containing grp.pth, opponent.pth, and optional policies/.')
    result.add_argument('--grp', type=Path, help='Override the GRP checkpoint.')
    result.add_argument('--opponent', type=Path, help='Override the frozen opponent checkpoint.')
    result.add_argument('--mortal-source', type=Path, help='Pinned Mortal checkout with mortal/ and libriichi/.')
    result.add_argument('--config', type=Path, help='Protocol or plan to copy beside the selected script.')
    result.add_argument('--cohort', default='expanded')
    result.add_argument('--prepare-only', action='store_true', help='Prepare the run without importing training dependencies.')
    return result


def write_once(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f'Existing run differs: {path}. Choose a new --output directory.')
    else:
        path.write_bytes(data)


def prepare(args):
    relative = Path(args.script)
    source = (REPO / relative).resolve()
    if relative.is_absolute() or not source.is_relative_to(REPO) or source.suffix != '.py' or not source.is_file():
        raise ValueError('The script must be an existing Python file inside this repository.')
    if relative.parts[0] not in STAGES or relative == Path('final/reproduce_tables.py'):
        raise ValueError('Select a proposal, milestone, or final experiment script; run reproduce_tables.py directly.')
    data, output = args.data.resolve(), args.output.resolve()
    if not data.is_dir():
        raise FileNotFoundError(data)
    if output == REPO or REPO.is_relative_to(output) or output.is_relative_to(REPO) or output == data or data.is_relative_to(output) or output.is_relative_to(data):
        raise ValueError('--output must not overlap the repository or --data.')
    if output.exists() and any(output.iterdir()) and not (output / 'run_inputs.json').is_file():
        raise ValueError('--output must be empty or an existing run prepared by this launcher.')
    options = {'data': str(data)}
    for name in ('weights', 'grp', 'opponent', 'mortal_source'):
        value = getattr(args, name)
        if value is not None:
            value = value.resolve()
            if not value.exists():
                raise FileNotFoundError(value)
            if name in ('grp', 'opponent') and not value.is_file():
                raise ValueError(f'--{name} must be a checkpoint file.')
            if name in ('weights', 'mortal_source') and not value.is_dir():
                raise ValueError(f'--{name.replace("_", "-")} must be a directory.')
            if value == output or value.is_relative_to(output) or (value.is_dir() and output.is_relative_to(value)):
                raise ValueError(f'--output must not overlap --{name.replace("_", "-")}.')
            options[name] = str(value)
    if args.config is not None and (not args.config.is_file() or args.config.name not in ('protocol.json', 'plan.json')):
        raise ValueError('--config must be a protocol.json or plan.json file.')
    if args.cohort not in ('small', 'expanded', 'history_ordered', 'history_shuffled', 'history_bag', 'specialists', 'separate_heads', 'adjacent_rank', 'four_pass_switch'):
        raise ValueError('Unknown --cohort.')
    config_path = output / 'run_inputs.json'
    write_once(config_path, (json.dumps(options, indent=2) + '\n').encode())
    for stage in STAGES:
        for path in sorted((REPO / stage).rglob('*.py')):
            write_once(output / path.relative_to(REPO), path.read_bytes())
        for path in sorted((REPO / stage).rglob('*.json')):
            if 'configs' not in path.relative_to(REPO).parts:
                continue
            write_once(output / path.relative_to(REPO), path.read_bytes())
    write_once(output / 'project.py', (REPO / 'project.py').read_bytes())
    for prepared, extensions in ((data / 'experiments', {'.json', '.jsonl', '.npz'}),
                                 (Path(options['weights']) / 'experiments' if 'weights' in options else None, {'.pth', '.pt', '.json'})):
        if prepared is not None and prepared.is_dir():
            for path in sorted(prepared.rglob('*')):
                if not path.is_file() or path.suffix not in extensions:
                    continue
                rel = path.relative_to(prepared)
                if rel.parts[0] not in STAGES or 'configs' in rel.parts or path.name == 'execution_sources.json':
                    raise ValueError(f'Unsupported prepared artifact location: {rel}')
                destination = output / rel
                if not destination.exists():
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, destination)
    if args.config is not None:
        write_once(output / relative.parent / args.config.name, args.config.read_bytes())
    for folder in [output / 'milestone' / p.name for p in (REPO / 'milestone').iterdir() if p.is_dir()]:
        files = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.glob('*.py')}
        if files:
            marker = {'local': files, 'external': {}, 'sha256': files}
            write_once(folder / 'execution_sources.json', (json.dumps(marker, indent=2) + '\n').encode())
    (output / 'final/runs/logs').mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, IMMORTAL_RUN_CONFIG=str(config_path), IMMORTAL_COHORT=args.cohort,
               PYTHONDONTWRITEBYTECODE='1', PYTHONPATH=str(output))
    return output / relative, env


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    split = argv.index('--') if '--' in argv else len(argv)
    args = parser().parse_args(argv[:split])
    script_args = argv[split + 1:]
    script, env = prepare(args)
    if args.prepare_only:
        print(f'Prepared {script}; no training or simulation started.')
        return 0
    return subprocess.call([sys.executable, '-B', str(script), *script_args], cwd=script.parent, env=env)


if __name__ == '__main__':
    raise SystemExit(main())
