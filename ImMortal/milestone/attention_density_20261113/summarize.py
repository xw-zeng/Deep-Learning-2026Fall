"""Combine cached old outcomes with only the two new attention variants."""
from project import read_json
import csv, hashlib, json, pathlib, time
import numpy as np
O = pathlib.Path(__file__).resolve().parent
OLD = O.parent / 'training_efficiency_20261112'
NAMES = ['baseline', 'combined_impl', 'attention_every2', 'attention_every3', 'combined_arch']
NEW = {'attention_every2', 'attention_every3'}
LABELS = {'baseline': '原始基线', 'combined_impl': '训练优化版：每块保留', 'attention_every2': '每 2 块保留一次（新增）', 'attention_every3': '每 3 块保留一次（新增）', 'combined_arch': '每 4 块保留一次'}

def root(n):
    return O if n in NEW else OLD

def read(p):
    return read_json(p)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(n, x):
    (O / n).write_text(json.dumps(x, ensure_ascii=False, indent=2), encoding='utf8')

def main():
    s = read(O / 'confirmation_selection.json')
    seeds = s['seeds']
    assert read(O / 'quality_status.json')['status'] == 'completed'
    assert not list(O.glob('confirm_baseline*')) and (not list(O.glob('confirm_combined_*')))
    rr = {(n, z): read(root(n) / f'confirm_{n}_s{z}_results.json') for n in NAMES for z in seeds}
    hh = {(n, z): read(root(n) / f'confirm_{n}_s{z}_heldout.json') for n in NAMES for z in seeds}
    assert all((r['passed'] and r['samples'] == 524288 and (r['data_cursor']['distinct_matches'] == 800) and (r['amp_skips'] == 0) for r in rr.values()))
    hashes = {r['sample_order_sha256'] for r in rr.values()}
    assert len(hashes) == 1
    assert read(O / 'preflight.json')['passed']
    cfgs = read(O / 'protocol.json')['configurations']
    for n in NEW:
        for z in seeds:
            h = hh[n, z]
            r = rr[n, z]
            b = rr['baseline', z]
            assert r['config'] == cfgs[n]
            assert all((sha(O / f) == value for f, value in r['runtime_source_hashes'].items()))
            assert h['weights_and_buffers_unchanged'] and h['validation']['matches'] == 50
            assert sha(O / f'confirm_{n}_s{z}_n524288.pth') == h['checkpoint_sha256']
            assert all((r['initial_digests'][k] == b['initial_digests'][k] for k in ('current_dqn', 'aux_net')))
    ar_old = read(OLD / 'arena_results.json')
    ar_new = read(O / 'arena_results.json')
    assert ar_old['completed'] and ar_new['completed'] and (ar_old['opponent_sha256'] == ar_new['opponent_sha256'])
    ar = ar_old['records'] + ar_new['records']
    assert len(ar_new['records']) == 128 and len(ar) == 320
    deals = sorted({r['deal'] for r in ar})
    assert len(deals) == 8
    ix = {(r['name'], r['training_seed'], r['deal'], r['seat']): r for r in ar}
    assert len(ix) == 320 and set(ix) == {(n, z, d, k) for n in NAMES for z in seeds for d in deals for k in range(4)}
    key = read(O / 'protocol.json')['arena_plan']['deal_key']
    for r in ar_new['records']:
        f = O / 'arena_games_batched' / f"{r['name']}_s{r['training_seed']}" / f"{r['deal']}_{key}_{'abcd'[r['seat']]}.json.gz"
        assert sha(f) == r['sha256'] and r['points'] == [3, 1.5, 0, -4.5][r['rank'] - 1]
    ids = [r['match_id'] for r in hh['baseline', seeds[0]]['validation']['per_match']]
    assert len(ids) == 50 and all(([r['match_id'] for r in h['validation']['per_match']] == ids for h in hh.values()))
    rng = np.random.default_rng(202611126)
    boots = rng.integers(0, 50, (20000, 50))
    bb = rng.integers(0, 8, (20000, 8))

    def pred(n, metric):
        return np.array([[r[metric] for r in hh[n, z]['validation']['per_match']] for z in seeds])

    def points(n):
        return np.array([[[ix[n, z, d, k]['points'] for k in range(4)] for d in deals] for z in seeds])
    table = []
    details = {}
    per_seed = []
    for n in NAMES:
        diffs = {}
        for m in ('action_accuracy', 'cql', 'mse_half', 'next_rank_ce'):
            a, b = (pred(n, m), pred('baseline', m))
            delta = (a - b).mean(0)
            diffs[m] = {'mean': float(a.mean()), 'baseline_mean': float(b.mean()), 'difference': float(delta.mean()), 'paired_match_95ci': np.quantile(delta[boots].mean(1), [0.025, 0.975]).tolist()}
        excess = (pred(n, 'mse_half') - 1.05 * pred('baseline', 'mse_half')).mean(0)
        mse_upper = float(np.quantile(excess[boots].mean(1), 0.975))
        pred_pass = mse_upper <= 0 and diffs['cql']['paired_match_95ci'][1] <= 0.05 and (diffs['action_accuracy']['paired_match_95ci'][0] >= -0.01)
        delta = (points(n) - points('baseline')).mean((0, 2))
        ci = np.quantile(delta[bb].mean(1), [0.025, 0.975])
        ranks = [r['rank'] for r in ar if r['name'] == n]
        decision = 'reference' if n == 'baseline' else 'supported_in_this_pilot' if ci[0] >= -0.15 else 'inferior_beyond_margin_in_this_pilot' if ci[1] < -0.15 else 'inconclusive'
        times = np.array([rr[n, z]['training_seconds'] for z in seeds])
        bt = np.array([rr['baseline', z]['training_seconds'] for z in seeds])
        impl = np.array([rr['combined_impl', z]['training_seconds'] for z in seeds])
        wall = [read(root(n) / f'confirm_{n}_s{z}_wall_time.json')['seconds_including_process_startup_validation_checkpoint_and_cleanup'] for z in seeds]
        cfg = rr[n, seeds[0]]['config']
        every = cfg.get('attention_every', 1)
        row = {'name': n, 'label': LABELS[n], 'source': 'new' if n in NEW else 'cached', 'attention_every': every, 'attention_modules': 40 // every, 'batch': cfg['batch'], 'peak_lr': cfg['lr'], 'bn_momentum': 1 - 0.99 ** (cfg['batch'] / 128) if cfg.get('bn_samplewise') else 0.01, 'parameters': rr[n, seeds[0]]['parameters'], 'training_minutes_mean': float(times.mean() / 60), 'training_minutes_min': float(times.min() / 60), 'training_minutes_max': float(times.max() / 60), 'wall_minutes_mean': float(np.mean(wall) / 60), 'speedup_ratio_of_means': float(bt.mean() / times.mean()), 'speedup_over_same_batch_implementation': float(impl.mean() / times.mean()), 'time_saved_percent': float((1 - times.mean() / bt.mean()) * 100), 'action_accuracy_percent': diffs['action_accuracy']['mean'] * 100, 'accuracy_difference_pp': diffs['action_accuracy']['difference'] * 100, 'cql': diffs['cql']['mean'], 'mse_half': diffs['mse_half']['mean'], 'prediction_marginal_cis_within_tolerances': pred_pass, 'arena_games': 64, 'arena_mean_rank': float(np.mean(ranks)), 'arena_mean_points': float(points(n).mean()), 'paired_arena_points_difference': float(delta.mean()), 'arena_ci_lower': float(ci[0]), 'arena_ci_upper': float(ci[1]), 'arena_decision': decision}
        row['next_rank_ce'] = diffs['next_rank_ce']['mean']
        table.append(row)
        ps = [{'seed': z, 'training_seconds': rr[n, z]['training_seconds'], 'heldout': hh[n, z]['validation']['mean'], 'arena_mean_points': float(points(n)[i].mean())} for i, z in enumerate(seeds)]
        details[n] = {'prediction_differences': diffs, 'mse_relative_tolerance_excess_upper95': mse_upper, 'per_seed': ps, 'rank_counts': [ranks.count(k) for k in range(1, 5)]}
        for r in ps:
            per_seed.append({'name': n, 'seed': r['seed'], 'training_seconds': r['training_seconds'], **r['heldout'], 'arena_mean_points': r['arena_mean_points']})
    previous = read(OLD / 'confirmation_analysis.json')
    for row in table:
        n = row['name']
        if n in NEW:
            continue
        old = previous['arena'][n]
        assert np.allclose([row['arena_ci_lower'], row['arena_ci_upper']], old['paired_deal_cluster_95ci'])
        assert np.isclose(row['action_accuracy_percent'] / 100, previous['prediction_comparisons'][n]['validation_differences']['action_accuracy']['candidate_mean'])
    save('comparison.json', {'completed': True, 'rows': table, 'details': details, 'seeds': seeds, 'sample_order_sha256': hashes.pop(), 'new_training_runs': 4, 'cached_training_runs': 6, 'new_arena_games': 128, 'cached_arena_games': 192, 'warning': 'Adaptive follow-up after prior confirmation50 and arena outcomes; reused validation/deals, marginal intervals conditional on two fixed seeds and one opponent. Not fresh confirmatory evidence. Cached timing comparisons may reflect machine load/temperature drift.'})
    for filename, rows in (('comparison.csv', table), ('per_seed.csv', per_seed)):
        with (O / filename).open('w', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    decision_labels = {'reference': '参照', 'supported_in_this_pilot': '达到本次阈值', 'inconclusive': '证据不足', 'inferior_beyond_margin_in_this_pilot': '超出退化容差'}
    lines = ['# 通道注意力频率：五个版本对比', '', '按要求，仅新增每 2、3 个残差块保留一次注意力的两个版本，各训练两个种子。原始基线、训练优化版和每 4 块版本的训练与评估结果全部复用，没有重跑。新增 4 次训练、128 场对局。', '', '| 版本 | 注意力模块数 | 平均训练时间/分钟 | 相对原始基线加速 | 节省时间 | 验证动作准确率 | 平均名次 |', '|---|---:|---:|---:|---:|---:|---:|']
    for r in table:
        lines.append(f"| {r['label']} | {r['attention_modules']} | {r['training_minutes_mean']:.2f} | {r['speedup_ratio_of_means']:.2f}× | {r['time_saved_percent']:.1f}% | {r['action_accuracy_percent']:.2f}% | {r['arena_mean_rank']:.3f} |")
    lines += ['', '每项为两个种子的平均。相同 800 场 policy 数据、相同顺序、524,288 次动作展示；共享先前用 16,000 场训练的 GRP。训练时间包含加载、传输与前后向更新，排除验证/存档；完整进程时间见 comparison.csv。跨批次复用历史耗时可能受温度、负载影响，不能把很小的时间差认定为稳定优势。', '', '所有结构版及训练优化版均为 batch512、峰值学习率0.0004、BN momentum0.03940399。原始基线为 batch128、0.0001、BN momentum0.01。均保留40个残差块、192通道，使用AdamW、FP16、相同初始化规则和原生加载。每3块版本保留第3、6、…、39块的注意力，共13个；不额外保留第40块。', '', '| 版本 | CQL | half-MSE | 辅助排名CE | 准确率差/百分点 | 相对基线顺位点差 | 配对95%区间 | 对局非劣阈值 |', '|---|---:|---:|---:|---:|---:|---|---|']
    for r in table:
        lines.append(f"| {r['label']} | {r['cql']:.4f} | {r['mse_half']:.4f} | {r['next_rank_ce']:.4f} | {r['accuracy_difference_pp']:+.3f} | {r['paired_arena_points_difference']:+.3f} | [{r['arena_ci_lower']:+.3f}, {r['arena_ci_upper']:+.3f}] | {decision_labels[r['arena_decision']]} |")
    lines += ['', '验证指标沿用原来50场 confirmation 子集，先逐场计算再平均；它对本次追加实验已不是全新独立确认集。三个预测容差仍为：half-MSE相对增加≤5%、CQL增加≤0.05、准确率下降≤1个百分点。', '', '对局沿用8个发牌种子、4座位轮换、两个训练种子和同一个固定对手，每版本64场；独立发牌簇只有8个。顺位点[3,1.5,0,-4.5]；原定非劣阈值是配对95%区间下限≥-0.15。每次bootstrap保留同一发牌簇内所有座位与两个训练种子的配对。', '', '**统计解释：**本轮是在看过原来结果后追加的比较。区间是条件于两个固定训练种子和一个对手的逐项区间，未针对五个版本的选择进行多重比较校正；“达到本次阈值”是探索性结果，不是新的独立实力证明。动作准确率也不是对局胜率。封存测试集保持未使用。', '', '复现文件：protocol.json、confirmation_selection.json、preflight.json、comparison.json、per_seed.csv、原始checkpoint/训练trace/逐场评估和对局日志。prior_artifact_hashes.json和final_audit.json验证此前结果未改变。', '']
    (O / 'COMPARISON_zh.md').write_text('\n'.join(lines), encoding='utf8')
    save('final_audit.json', {'completed': True, 'new_training_runs': 4, 'old_training_runs_repeated': 0, 'old_evaluations_repeated': 0, 'new_arena_games_verified': 128, 'all_10_training_runs_identical_sample_order': True, 'old_metrics_reproduced_from_cached_files': True, 'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
    save('arena_progress.json', {'status': 'completed', 'games_completed': 128, 'total_games': 128})
    print(json.dumps(table, indent=2))
if __name__ == '__main__':
    main()
