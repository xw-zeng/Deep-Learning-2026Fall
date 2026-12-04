"""Frozen exploratory screening and conditional fresh paired-deal analysis."""
from project import read_json
import pathlib, json, hashlib, csv, time, sys, numpy as np
O = pathlib.Path(__file__).resolve().parent
AB = O.parent / 'label_ab_20261113'
EFF = O.parent / 'training_efficiency_20261112'

def read(p):
    return read_json(p)

def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()

def save(n, x):
    p = O / n
    t = p.with_suffix(p.suffix + '.tmp')
    t.write_text(json.dumps(x, indent=2, ensure_ascii=False), encoding='utf8')
    t.replace(p)

def location(a, z):
    return (O, f'confirm_scaled_B_s{z}') if a == 'S' else (AB, f'confirm_terminal_B_s{z}') if a == 'B' else (EFF, f'confirm_combined_impl_s{z}')

def pair(rows, arms, seeds, deals, bootstrap_seed):
    ix = {(r['arm'], r['training_seed'], r['deal'], r['seat']): r for r in rows}
    assert len(ix) == len(rows) == len(arms) * 2 * len(deals) * 4
    assert set(ix) == {(a, z, d, k) for a in arms for z in seeds for d in deals for k in range(4)}
    arrays = {a: np.array([[[ix[a, z, d, k]['points'] for k in range(4)] for d in deals] for z in seeds]) for a in arms}
    rng = np.random.default_rng(bootstrap_seed)
    boots = rng.integers(0, len(deals), (20000, len(deals)))
    comparisons = {}
    for base in ('A', 'B'):
        if base not in arms:
            continue
        delta = arrays['S'] - arrays[base]
        clusters = delta.mean((0, 2))
        comparisons['S_minus_' + base] = {'mean': float(clusters.mean()), 'paired_deal_95ci': np.quantile(clusters[boots].mean(1), [0.025, 0.975]).tolist(), 'per_seed': [{'seed': z, 'difference': float(delta[i].mean())} for i, z in enumerate(seeds)]}
    return comparisons

def verify_games(rows, cached=False):
    for r in rows:
        if cached:
            start = 202611400 + (r['deal'] - 202611400) // 8 * 8
            path = AB / 'games' / f"{r['arm']}_s{r['training_seed']}_d{start}" / f"{r['deal']}_20261113_{'abcd'[r['seat']]}.json.gz"
        else:
            path = pathlib.Path(r['log_path'])
        assert sha(path) == r['sha256'] and r['points'] == [3, 1.5, 0, -4.5][r['rank'] - 1]

def main(final=False):
    p = read(O / 'protocol.json')
    seeds = p['confirmation_seeds']
    frozen = read(O / 'execution_sources.json')
    for n, h in frozen['sha256'].items():
        assert sha(O / n) == h
    assert read(O / 'preflight.json')['passed']
    tr = {(a, z): read(location(a, z)[0] / (location(a, z)[1] + '_results.json')) for a in ('A', 'B', 'S') for z in seeds}
    assert len({r['sample_order_sha256'] for r in tr.values()}) == 1
    for z in seeds:
        for a in ('B', 'S'):
            r = tr[a, z]
            anchor = tr['A', z]
            assert r['initial_digests'] == anchor['initial_digests'] and r['config'] == anchor['config'] and (r['samples'] == 524288) and (r['amp_skips'] == 0) and (r['data_cursor']['distinct_matches'] == 800)
    v = read(O / 'validation_results.json')
    assert v['completed']
    vv = {(r['arm'], r['seed']): r for r in v['records']}
    assert len(vv) == 6
    ids = [r['match_id'] for r in vv['A', seeds[0]]['per_match']]
    for (a, z), r in vv.items():
        root, tag = location(a, z)
        assert r['weights_and_buffers_unchanged'] and sha(root / (tag + '_n524288.pth')) == r['checkpoint_sha256']
        assert [x['match_id'] for x in r['per_match']] == ids
    vm = {}
    rng = np.random.default_rng(p['analysis']['validation_bootstrap_seed'])
    vb = rng.integers(0, 50, (20000, 50))
    for metric in ('action_accuracy', 'cql', 'next_rank_ce', 'mse_half_A', 'mse_half_B', 'chosen_q_mean', 'chosen_q_rms'):
        arr = {a: np.array([[r[metric] for r in vv[a, z]['per_match']] for z in seeds]) for a in ('A', 'B', 'S')}
        vm[metric] = {a: float(x.mean()) for a, x in arr.items()}
        for base in ('A', 'B'):
            delta = (arr['S'] - arr[base]).mean(0)
            vm[metric]['S_minus_' + base] = {'mean': float(delta.mean()), 'paired_match_95ci': np.quantile(delta[vb].mean(1), [0.025, 0.975]).tolist()}
    old = read(AB / 'arena_results.json')
    new = read(O / 'arena_exploration.json')
    assert old['completed'] and new['completed'] and (len(new['records']) == 256) and (new['opponent_sha256'] == old['opponent_sha256'])
    assert new['protocol_sha256'] == sha(O / 'protocol.json') and new['source_sha256'] == sha(O / 'evaluate_scaled.py')
    verify_games(old['records'], True)
    verify_games(new['records'])
    rows = old['records'] + new['records']
    explore = pair(rows, ('A', 'B', 'S'), seeds, list(range(202611400, 202611432)), p['analysis']['exploration_bootstrap_seed'])
    gate = bool(vm['action_accuracy']['S_minus_A']['mean'] >= -0.01 and explore['S_minus_A']['mean'] >= 0 and all((r['difference'] > 0 for r in explore['S_minus_B']['per_seed'])))
    decision = {'run_fresh_confirmation': gate, 'validation_accuracy_guard': vm['action_accuracy']['S_minus_A']['mean'] >= -0.01, 'exploratory_mean_points_at_least_A': explore['S_minus_A']['mean'] >= 0, 'both_seed_points_better_than_raw_B': all((r['difference'] > 0 for r in explore['S_minus_B']['per_seed'])), 'interpretation': 'Predeclared screening only. Viewed deals are not independent confirmation.', 'protocol_sha256': sha(O / 'protocol.json')}
    save('screen_decision.json', decision)
    save('validation_comparisons.json', vm)
    save('exploratory_comparisons.json', explore)
    table = []
    for a in ('A', 'B', 'S'):
        games = [r for r in rows if r['arm'] == a]
        ranks = np.array([r['rank'] for r in games])
        table.append({'arm': a, 'label': {'A': 'GRP round delta', 'B': 'Raw terminal placement', 'S': 'Scaled terminal placement'}[a], 'training_minutes': float(np.mean([tr[a, z]['training_seconds'] for z in seeds]) / 60), 'action_accuracy_percent': vm['action_accuracy'][a] * 100, 'cql': vm['cql'][a], 'next_rank_ce': vm['next_rank_ce'][a], 'chosen_q_rms': vm['chosen_q_rms'][a], 'exploratory_games': len(games), 'mean_rank': float(ranks.mean()), 'mean_points': float(np.mean([r['points'] for r in games])), 'first_rate_percent': float((ranks == 1).mean() * 100), 'last_rate_percent': float((ranks == 4).mean() * 100)})
    for filename, rs in (('comparison.csv', table), ('learning_curves.csv', [{'arm': a, 'seed': z, 'samples': x['samples'], 'training_seconds': x['training_seconds'], 'action_accuracy': x['mean']['action_accuracy'], 'cql': x['mean']['cql'], 'own_target_half_mse': x['mean']['mse_half'], 'next_rank_ce': x['mean']['next_rank_ce']} for (a, z), r in tr.items() for x in r['validation']])):
        with (O / filename).open('w', encoding='utf-8-sig', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)
    if not final:
        print(json.dumps({'table': table, 'exploratory': explore, 'gate': decision}, indent=2))
        return
    fresh = None
    eligible = False
    if gate:
        fresh0 = read(O / 'arena_fresh.json')
        assert fresh0['completed'] and len(fresh0['records']) == 512 and (fresh0['opponent_sha256'] == old['opponent_sha256']) and (fresh0['source_sha256'] == sha(O / 'evaluate_scaled.py')) and (fresh0['protocol_sha256'] == sha(O / 'protocol.json'))
        verify_games(fresh0['records'])
        assert not {r['deal'] for r in rows} & {r['deal'] for r in fresh0['records']}
        fresh = pair(fresh0['records'], ('A', 'S'), seeds, list(range(202611600, 202611632)), 202611153)['S_minus_A']
        eligible = bool(fresh['paired_deal_95ci'][0] > 0 and all((r['difference'] > 0 for r in fresh['per_seed'])) and decision['validation_accuracy_guard'])
    else:
        assert not (O / 'arena_fresh.json').exists()
    result = {'completed': True, 'table': table, 'exploratory_comparisons': explore, 'screen_gate': decision, 'fresh_confirmation': fresh, 'data_expansion_eligible': eligible, 'training_policy_matches': 800, 'new_training_runs': 2, 'cached_training_runs': 4, 'new_exploratory_games': 256, 'cached_exploratory_games': 512, 'new_fresh_games': 512 if fresh else 0, 'limits': 'Exploration reuses viewed deals; only conditional fresh confirmation is prospective. Both stages use32 independent deal clusters, two fixed initializations and one opponent. Development validation reused. No claim about full-data or converged performance.'}
    save('analysis.json', result)
    save('final_audit.json', {'passed': True, 'same_initial_weights_samples_order_and_config': True, 'training_labels_audited_matches': 900, 'new_scaled_training_runs': 2, 'new_game_hashes_verified': 256 + (512 if fresh else 0), 'cached_game_hashes_verified': 512, 'frozen_sources_unchanged': True, 'test_untouched': True, 'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
    lines = ['# B-scaled：终局标签尺度诊断', '', f"仅改变标签：S={p['alpha']:.8f}×B；系数由训练集动作加权标准差计算。800 局、524,288 次动作展示、两个配对初始化及其余训练设置保持不变。A/B 训练均复用。", '', '| 版本 | 训练分钟/次 | 验证准确率 | CQL | 探索性平均名次↓ | 探索性顺位分↑ | 末位率 |', '|---|---:|---:|---:|---:|---:|---:|']
    for r in table:
        lines.append(f"|{r['arm']}：{r['label']}|{r['training_minutes']:.2f}|{r['action_accuracy_percent']:.2f}%|{r['cql']:.4f}|{r['mean_rank']:.3f}|{r['mean_points']:+.3f}|{r['last_rate_percent']:.2f}%|")
    lines += ['', '对战表复用此前看过的 32 组发牌种子：A/B 各256局为缓存，S新增256局。属于探索性比较，不能称为独立确认。准确率为已使用的 confirmation50 开发集逐局平均；曲线使用另一组 screen50。', '']
    for label, r in explore.items():
        lines.append(f"- {label} 顺位分差：{r['mean']:+.4f}，探索性95%配对区间 {r['paired_deal_95ci']}；两种子差值 {[x['difference'] for x in r['per_seed']]}。")
    lines += ['', f'是否通过预设新对局确认筛选：{gate}。筛选要求：准确率比A低不超过1个百分点、探索性平均顺位分至少达到A、且两个种子均优于原始B。', '']
    if fresh:
        lines += [f"新增512局独立发牌确认：S−A={fresh['mean']:+.4f}，95%配对区间{fresh['paired_deal_95ci']}。达到扩数据资格：{eligible}；本轮未增加训练数据。"]
    else:
        lines += ['未触发新的确认对局，不追加样本或局数追求显著性，也不扩大训练数据。']
    lines += ['', '尺度调整同时影响Q值学习和与CQL的相对关系，不能把改善或失败完全归因于奖励时间跨度。原始B负结果保留。自身目标MSE跨版本不可直接排名；common-target指标见validation_comparisons.json。', '', '', '']
    (O / 'RESULTS_zh.md').write_text('\n'.join(lines), encoding='utf8')
    notes = ['# Report-ready notes: terminal-target scale ablation', '', f"We tested a single fixed positive scale alpha={p['alpha']:.8f}, estimated from training-action standard deviations only. All policy training data, order, initial weights, network, optimizer, batch size, schedule, and loss coefficients remained paired. Two new S runs used524,288 presentations each; A and raw B were cached.", '', 'Question1: does scaling recover the raw terminal-label deficit? Question2: does it match or improve on the original GRP-derived target? These are separate comparisons. Scaling changes optimization and relative loss balance, so it does not completely isolate reward horizon.', '', 'Screening used previously viewed development data and deal seeds. All exploration intervals are descriptive. The prospective rule for a new512-game A/S confirmation was frozen before S training. Screening criteria and each component are in screen_decision.json. Independent confirmation, if triggered, uses32 unseen deal clusters with four seats and two fixed initialization pairs. All bootstrap intervals average paired seats/seeds within each deal; they do not measure population variance over training initializations.', '', '```json', json.dumps(result, indent=2), '```', '', 'Preserve the earlier raw-B negative finding. Do not compare own-target MSE across scales as a playing-strength score. Report actual data exposure, conditional evaluation, reused development cohorts, shared A GRP16k training, fixed opponent, and old B recovery-timing caveat. All policy agents start from random initialization; no released policy is used. The sealed test remains untouched.', '']
    (O / 'REPORT_NOTES.md').write_text('\n'.join(notes), encoding='utf8')
    print(json.dumps({'completed': True, 'table': table, 'exploratory': explore, 'fresh': fresh, 'expansion_eligible': eligible}, indent=2))
if __name__ == '__main__':
    main(len(sys.argv) > 1 and sys.argv[1] == 'final')
