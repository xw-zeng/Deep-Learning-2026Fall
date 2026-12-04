"""Pinned Mortal data environment; no model or optimizer is constructed here."""
from project import ROOT as PROJECT_ROOT, MORTAL_SOURCE
import os, sys
from pathlib import Path
ROOT = PROJECT_ROOT
COMMIT = '0cff2b52982be5b1163aa9a62fb01f03ce91e0d2'
UPSTREAM = MORTAL_SOURCE
if UPSTREAM is None or not (UPSTREAM / 'mortal').is_dir():
    raise ValueError('Pass --mortal-source pointing to the pinned Mortal checkout.')
os.environ.setdefault('RAYON_NUM_THREADS', '4')
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')
sys.path[:0] = [str(UPSTREAM / 'mortal')]
import numpy as np
import libriichi
from libriichi.dataset import GameplayLoader, Grp

def loader(player_names=None):
    return GameplayLoader(version=3, oracle=False, player_names=player_names, trust_seed=False, always_include_kan_select=True, augmented=False)

def extract(game):
    p = game.take_player_id()
    obs = game.take_obs()
    masks = np.asarray(game.take_masks(), dtype=np.bool_)
    actions = np.asarray(game.take_actions(), dtype=np.int64)
    kyoku = np.asarray(list(game.take_at_kyoku()), dtype=np.int64)
    dones = np.asarray(game.take_dones(), dtype=np.bool_)
    gamma = np.asarray(game.take_apply_gamma(), dtype=np.bool_)
    grp = game.take_grp()
    feature = grp.take_feature()
    final = np.asarray(grp.take_final_scores(), dtype=np.int64)
    ranks = np.asarray(list(grp.take_rank_by_player()), dtype=np.int64)
    seq = np.concatenate((np.rint(feature[:, 3:] * 10000).astype(np.int64), final[None]))
    rank_seq = np.argsort(np.argsort(-seq, axis=1, kind='stable'), axis=1, kind='stable')
    steps = np.zeros(len(actions), dtype=np.int64)
    for i in range(len(actions) - 2, -1, -1):
        if not dones[i]:
            steps[i] = steps[i + 1] + int(gamma[i])
    labels = dict(actions=actions, masks=masks, at_kyoku=kyoku, dones=dones, apply_gamma=gamma, steps_to_done=steps, next_rank=rank_seq[kyoku + 1, p], final_rank=np.full(len(actions), ranks[p], dtype=np.int64), grp_feature=feature, final_scores=final, rank_by_player=ranks)
    return (p, obs, labels)
