from env import *
from data import Feed, stream_state
from queue_runtime import initial_chain, next_chain

def main():
    p = O / 'weight_stats.json'
    if p.exists():
        assert read(p)['reward_sha256'] == sha(O / 'rewards.npz')
        print('Existing weights reused')
        return
    ds = read(O / 'dataset.json')
    rewards = dict(np.load(O / 'rewards.npz', allow_pickle=False))
    parts = []
    for r in ds['train']:
        with np.load(r['label_file'], allow_pickle=False) as z:
            parts.extend((rewards[r['match_id']][z[f'p{k}_at_kyoku'], k].astype(np.float32) for k in range(4)))
    y = np.concatenate(parts).astype(np.float64)
    assert y.shape == (524069, 3)
    mean = y.mean(0)
    std = y.std(0)
    w = np.exp(0.5 * np.clip((y - mean) / std, -2, 2))
    norm = w.mean(0)
    ess = w.sum(0) ** 2 / (w * w).sum(0)
    feed = Feed(512, 'native')
    chain = initial_chain()
    old = hashlib.sha256()
    for step in range(1024):
        b = feed.next()
        old.update(b['ids'].tobytes())
        chain = next_chain(chain, b['ids'])
        if step % 128 == 0:
            print('Verifying original sample order:', step, flush=True)
    assert old.hexdigest() == 'f4b6c6ab4961d22a28450f7997b573b67fe6d35b341a653b16ad772e9425c090'
    save(p, {'passed': True, 'mean': mean.tolist(), 'std': std.tolist(), 'normalizer': norm.tolist(), 'beta': 0.5, 'clip_z': [-2, 2], 'effective_sample_size': ess.tolist(), 'training_rows': len(y), 'fit_only_training': True, 'reward_sha256': sha(O / 'rewards.npz'), 'dataset_sha256': sha(O / 'dataset.json'), 'unit_order_chain': chain, 'original_order_sha256': old.hexdigest(), 'stream_at_unit': stream_state(feed), 'legacy_cursor_at_unit': b['cursor']})
    feed.close()
    print('Training-only weights and legacy sample order saved')
if __name__ == '__main__':
    main()
