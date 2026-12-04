"""Prospective primary paired-deal analysis and a durable experiment record."""
from project import read_json
import pathlib, json, csv, hashlib, time
import numpy as np
O = pathlib.Path(__file__).resolve().parent
OLD = O.parent / 'training_efficiency_20261112'

def read(p):
    return read_json(p)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(n, x):
    (O / n).write_text(json.dumps(x, indent=2, ensure_ascii=False), encoding='utf8')

def train(arm, z):
    return read((OLD if arm == 'A' else O) / f"confirm_{('combined_impl' if arm == 'A' else 'terminal_B')}_s{z}_results.json")

def main():
    p = read(O / 'protocol.json')
    seeds = p['confirmation_seeds']
    ap = p['arena_plan']
    ar = read(O / 'arena_results.json')
    v = read(O / 'validation_results.json')
    assert ar['completed'] and v['completed'] and read(O / 'preflight.json')['passed']
    for name, h in read(O / 'execution_sources.json')['sha256'].items():
        assert sha(O / name) == h
    assert ar['protocol_sha256'] == sha(O / 'protocol.json') and ar['source_sha256'] == sha(O / 'evaluate_ab.py')
    tr = {(a, z): train(a, z) for a in ('A', 'B') for z in seeds}
    assert len({r['sample_order_sha256'] for r in tr.values()}) == 1
    for z in seeds:
        a, b = (tr['A', z], tr['B', z])
        assert a['initial_digests'] == b['initial_digests'] and a['config'] == b['config']
        assert b['samples'] == a['samples'] == 524288 and b['amp_skips'] == 0 and (b['data_cursor']['distinct_matches'] == 800)
    vv = {(r['arm'], r['seed']): r for r in v['records']}
    assert len(vv) == 4
    for (a, z), r in vv.items():
        root, name = (OLD, 'combined_impl') if a == 'A' else (O, 'terminal_B')
        assert r['weights_and_buffers_unchanged'] and sha(root / f'confirm_{name}_s{z}_n524288.pth') == r['checkpoint_sha256']
        if a == 'A':
            cached = read(OLD / f'confirm_combined_impl_s{z}_heldout.json')['validation']['mean']
            assert abs(r['mean']['action_accuracy'] - cached['action_accuracy']) < 1e-12
            assert abs(r['mean']['cql'] - cached['cql']) < 1e-06
    rows = ar['records']
    deals = list(range(ap['deal_start'], ap['deal_start'] + 32))
    ix = {(r['arm'], r['training_seed'], r['deal'], r['seat']): r for r in rows}
    assert len(rows) == len(ix) == 512 and set(ix) == {(a, z, d, k) for a in ('A', 'B') for z in seeds for d in deals for k in range(4)}
    old_deals = {r['deal'] for r in read(OLD / 'arena_results.json')['records']}
    assert not set(deals) & old_deals
    for r in rows:
        batch_start = ap['deal_start'] + (r['deal'] - ap['deal_start']) // ap['deal_batch_size'] * ap['deal_batch_size']
        log = O / 'games' / f"{r['arm']}_s{r['training_seed']}_d{batch_start}" / f"{r['deal']}_{ap['deal_key']}_{'abcd'[r['seat']]}.json.gz"
        assert sha(log) == r['sha256'] and r['points'] == [3, 1.5, 0, -4.5][r['rank'] - 1]
    rng = np.random.default_rng(202611133)
    boots = rng.integers(0, 32, (20000, 32))
    vrng = np.random.default_rng(202611134)
    vb = vrng.integers(0, 50, (20000, 50))

    def gamearray(a, key):
        return np.array([[[ix[a, z, d, k][key] for k in range(4)] for d in deals] for z in seeds])
    pa, pb = (gamearray('A', 'points'), gamearray('B', 'points'))
    delta = (pb - pa).mean((0, 2))
    ci = np.quantile(delta[boots].mean(1), [0.025, 0.975])
    perseed = (pb - pa).mean((1, 2))
    comparisons = {}
    for metric in ('action_accuracy', 'cql', 'next_rank_ce', 'mse_half_A', 'mse_half_B', 'chosen_q_mean', 'chosen_q_rms'):
        aa = np.array([[r[metric] for r in vv['A', z]['per_match']] for z in seeds])
        bb = np.array([[r[metric] for r in vv['B', z]['per_match']] for z in seeds])
        diff = (bb - aa).mean(0)
        comparisons[metric] = {'A': float(aa.mean()), 'B': float(bb.mean()), 'B_minus_A': float(diff.mean()), 'paired_match_95ci': np.quantile(diff[vb].mean(1), [0.025, 0.975]).tolist()}
    ids = [r['match_id'] for r in vv['A', seeds[0]]['per_match']]
    assert all(([r['match_id'] for r in r0['per_match']] == ids for r0 in vv.values()))
    secondary = {}
    for label, f in (('first_place', lambda r: r == 1), ('last_place', lambda r: r == 4), ('rank', lambda r: r)):
        da = (f(gamearray('B', 'rank')).astype(float) - f(gamearray('A', 'rank')).astype(float)).mean((0, 2))
        secondary[label] = {'B_minus_A': float(da.mean()), 'paired_deal_95ci': np.quantile(da[boots].mean(1), [0.025, 0.975]).tolist()}
    gate = bool(ci[0] > 0 and np.all(perseed > 0) and (comparisons['action_accuracy']['B_minus_A'] >= -0.01))
    decision = 'clear_benefit_gate_passed' if gate else 'noninferior_in_this_evaluation' if ci[0] >= -0.15 else 'inferior_beyond_margin' if ci[1] < -0.15 else 'inconclusive'
    table = []
    per_seed = []
    for arm in ('A', 'B'):
        ranks = gamearray(arm, 'rank')
        t = [tr[arm, z]['training_seconds'] for z in seeds]
        row = {'arm': arm, 'label': 'GRP round delta' if arm == 'A' else 'Terminal placement points', 'training_source': 'cached' if arm == 'A' else 'new', 'training_minutes_mean': float(np.mean(t) / 60), 'action_accuracy_percent': comparisons['action_accuracy'][arm] * 100, 'cql': comparisons['cql'][arm], 'next_rank_ce': comparisons['next_rank_ce'][arm], 'mse_half_A': comparisons['mse_half_A'][arm], 'mse_half_B': comparisons['mse_half_B'][arm], 'games': 256, 'mean_rank': float(ranks.mean()), 'mean_points': float(gamearray(arm, 'points').mean()), 'first_rate_percent': float((ranks == 1).mean() * 100), 'last_rate_percent': float((ranks == 4).mean() * 100)}
        table.append(row)
        for i, z in enumerate(seeds):
            per_seed.append({'arm': arm, 'seed': z, 'training_seconds': t[i], 'action_accuracy': vv[arm, z]['mean']['action_accuracy'], 'cql': vv[arm, z]['mean']['cql'], 'mean_points': float(gamearray(arm, 'points')[i].mean()), 'mean_rank': float(ranks[i].mean())})
    out = {'completed': True, 'table': table, 'validation_comparisons': comparisons, 'primary_points_difference': float(delta.mean()), 'primary_paired_deal_95ci': ci.tolist(), 'primary_per_training_seed_difference': [{'seed': z, 'B_minus_A': float(perseed[i])} for i, z in enumerate(seeds)], 'secondary': secondary, 'decision': decision, 'expansion_gate_passed': gate, 'independent_deal_clusters': 32, 'training_seeds': seeds, 'per_seed': per_seed, 'inference_limits': 'Fresh deals, fixed selected training recipe, two fixed initializations and one opponent; bootstrap does not estimate training-seed population variance. Development validation previously viewed. Secondary intervals are marginal, not simultaneous.'}
    save('analysis.json', out)
    for filename, rs in (('comparison.csv', table), ('per_seed.csv', per_seed)):
        with (O / filename).open('w', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)
    with (O / 'learning_curves.csv').open('w', encoding='utf8', newline='') as f:
        rs = []
        for (arm, z), r in tr.items():
            for x in r['validation']:
                rs.append({'arm': arm, 'seed': z, 'samples': x['samples'], 'training_seconds': x['training_seconds'], 'action_accuracy': x['mean']['action_accuracy'], 'cql': x['mean']['cql'], 'own_target_half_mse': x['mean']['mse_half'], 'next_rank_ce': x['mean']['next_rank_ce']})
        w = csv.DictWriter(f, fieldnames=list(rs[0]))
        w.writeheader()
        w.writerows(rs)
    stats = read(O / 'label_audit.json')['action_weighted_training_target_statistics']
    ad = table[0]
    bd = table[1]
    lines = ['# 标签 A/B：小数据、固定训练配置实验记录', '', 'Stage 1 已锁定：Mortal v3，40残差块、192通道、每块通道注意力；batch512，峰值LR0.0004，BN momentum0.03940399，AdamW、FP16、默认初始化、原生加载。配置见 locked_recipe.json。', '', 'A：当前小局前后GRP预期顺位分之差。B：整场最终顺位分[3,1.5,0,-4.5]，分配给该玩家全部记录动作。保持gamma1、辅助next-rank标签和损失系数不变。不是把最终分逐步累加，也不把未来结果作为输入。', '', f"训练集动作加权标签标准差：A={stats['A']['std']:.4f}，B={stats['B']['std']:.4f}。本轮不额外缩放；改变了目标跨度、方差和数值尺度，不能只归因于某一个机制。", '', '每臂两个配对种子；同一800场policy数据、524,288次动作展示、相同顺序和精确相同初始权重。A复用已完成的加速版权重；只新增两次B训练。A依赖已有16k GRP，B的监督目标直接来自终局排名。', '', '| 方法 | 平均训练时间/分钟 | 验证动作准确率 | CQL | 辅助排名CE |', '|---|---:|---:|---:|---:|']
    for r in table:
        lines.append(f"| {r['arm']}：{r['label']} | {r['training_minutes_mean']:.2f} | {r['action_accuracy_percent']:.2f}% | {r['cql']:.4f} | {r['next_rank_ce']:.4f} |")
    lines += ['', '时间不含验证/存档。验证为此前使用过的50场development牌谱，逐场计算再平均；不属于新的独立测试。两臂自身目标MSE不能直接比较为策略优劣，comparison.csv另列对A/B两种共同目标的诊断MSE。', '', '| 方法 | 新对局场数 | 平均名次↓ | 平均顺位点↑ | 一位率 | 四位率 |', '|---|---:|---:|---:|---:|---:|']
    for r in table:
        lines.append(f"| {r['arm']} | {r['games']} | {r['mean_rank']:.3f} | {r['mean_points']:+.3f} | {r['first_rate_percent']:.2f}% | {r['last_rate_percent']:.2f}% |")
    lines += ['', f"主要指标B−A顺位点差={out['primary_points_difference']:+.4f}，按32个发牌簇配对bootstrap的95%区间=[{ci[0]:+.4f}, {ci[1]:+.4f}]。每个簇保留四个座位和两个训练种子的配对；不能把256场/臂当成256个独立样本。", '', f'两个训练种子的B−A点差分别为{perseed[0]:+.4f}、{perseed[1]:+.4f}。预设扩数据条件：总体点差区间下限>0、两个种子点估计均>0，且动作准确率下降不超过1个百分点。条件通过：{gate}；判定：{decision}。', '', '这些是预先固定的新发牌种子，旧八个发牌种子的结果没有混入主分析。对手仍是同一个已冻结的随机初始化训练基线；结论条件于两个训练种子和这个对手，不能直接推广到full-data收敛实力。', '', '## 按顺序完成与后续决策', '', '- 固定训练配置：已完成并保存锁定文件。', '- 小数据标签A/B：已完成，旧A训练未重跑。', '- 学习曲线与512场新配对对局：已完成，原始日志和逐场结果已保存。', '- 扩数据：' + ('满足预设进入下一轮的条件；下一轮应使用嵌套1600场并同步训练A/B，单独记录新协议。' if gate else '本轮未满足明确收益条件，保持800场规模，不自动扩大。下一步应先分析标签尺度/方差与收敛曲线，再设计单因素后续实验。'), '', '原始证据：protocol.json、LABEL_DEFINITION.md、label_audit.json、preflight.json、逐步trace和每阶段checkpoint、validation_results.json、arena_results.json、analysis.json、per_seed.csv。旧实验与旧取消记录保留不动。', '']
    (O / 'RESULTS_zh.md').write_text('\n'.join(lines), encoding='utf8')
    audit = {'completed': True, 'fresh_games_verified': 512, 'new_B_training_runs': 2, 'A_training_runs_reused': 2, 'same_order_and_initial_states': True, 'raw_label_rank_checks': 900, 'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    save('final_audit.json', audit)
    save('decision.json', {'stage4_expand_policy_data': gate, 'basis': out['decision'], 'primary_95ci': ci.tolist(), 'predeclared_protocol_sha256': sha(O / 'protocol.json'), 'no_extra_games_added_after_seeing_results': True})
    save('arena_progress.json', {'status': 'completed', 'games_completed': 512, 'total_games': 512})
    print(json.dumps({'table': table, 'primary_delta': out['primary_points_difference'], 'ci': ci.tolist(), 'per_seed_delta': perseed.tolist(), 'decision': decision, 'expand': gate}, indent=2))
if __name__ == '__main__':
    main()
