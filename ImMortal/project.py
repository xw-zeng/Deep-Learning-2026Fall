"""Paths and inputs for a portable experiment run."""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
_config = os.environ.get('IMMORTAL_RUN_CONFIG')
OPTIONS = json.loads(Path(_config).read_text(encoding='utf-8')) if _config else {}
DATA_ROOT = Path(OPTIONS.get('data', ROOT / 'data')).resolve()
MORTAL_SOURCE = Path(OPTIONS['mortal_source']) if OPTIONS.get('mortal_source') else None


def input_path(value):
    path = Path(value)
    if path.is_absolute():
        return path
    generated = ROOT / path
    return generated if generated.exists() else DATA_ROOT / path


def read_json(path):
    def resolve(value):
        if isinstance(value, list):
            return [resolve(item) for item in value]
        if isinstance(value, dict):
            return {key: str(input_path(item)) if key in {
                'normalized_file', 'label_file', 'original_file', 'source_file', 'archive'
            } and isinstance(item, str) else resolve(item) for key, item in value.items()}
        return value
    return resolve(json.loads(Path(path).read_text(encoding='utf-8')))


def weight_path(kind):
    value = OPTIONS.get(kind)
    if value:
        path = Path(value)
    elif OPTIONS.get('weights'):
        path = Path(OPTIONS['weights']) / (kind + '.pth')
    else:
        raise ValueError(f'Provide --{kind} PATH or --weights DIR to run this experiment.')
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def policy_path(cohort, arm, budget, seed):
    relative = Path(cohort) / 'runs' / f'{arm}_b{budget}_s{seed}' / 'final.pth'
    generated = ROOT / 'final/runs' / relative
    if generated.is_file() or not OPTIONS.get('weights'):
        return generated
    return Path(OPTIONS['weights']) / 'policies' / relative


def test_ids():
    manifest = read_json(DATA_ROOT / 'manifest.json')
    return {row['match_id'] for row in manifest['matches'] if row['split'] == 'test'}


def excluded_matches():
    path = DATA_ROOT / 'excluded_matches.json'
    return read_json(path)['matches'] if path.exists() else []
