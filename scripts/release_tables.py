"""Canonical table rendering for Markdown checks. No file writes."""
from collections import defaultdict

ERAS = {'all': '全期', 'post1202': '改后'}
BUCKETS = {'all_B': '方案 B', 'continuous': '不断页'}


def table(header, rows):
    def line(row):
        return '| ' + ' | '.join(map(str, row)) + ' |'
    return '\n'.join([line(header), line(['---'] + ['---:'] * (len(header) - 1)),
                      *(line(row) for row in rows)])


def interval(values):
    return '[{:+.5f}, {:+.5f}]'.format(*values)


def render(metrics):
    rows = defaultdict(list)
    for era, period in ERAS.items():
        x = metrics[era]
        g = x['groups']['main']
        scene = x['scene_stats']
        cover = scene['h4_coverage']
        h4 = g['h4']['combined']
        h2 = g['h2']
        h1 = g['h1']['within_round']['pooled_lag_1_3']
        h3 = g['h3']['same_vs_next']
        rows['sample'].append([period, *(f'{g[k]:,}' for k in
                               ['sources', 'n_matches', 'n_clusters', 'pages', 'slots']),
                               f"{h4['n_offers']:,}", g['n_bans'], x['groups']['verified']['n_matches']])
        tests = [('H1 近三刷减全块', h1), ('H1 近三刷减互补', x['forensics']['h1']['exclude_near']),
                 ('H2 同页重卡减重排', h2['duplicate']), ('H3 同轮减下一轮', h3),
                 ('H4 弹窗对同轮减异轮', h4['same_vs_diff_round']),
                 ('H4 弹窗与商店同轮减异轮', h4['shop_cross_link'])]
        for name, z in tests:
            diff, p = f"{z['diff_pp']:+.6f}", f"{z['p_two_sided']:.6g}"
            if era == 'all':
                rows['quick'].append([name, diff, p, interval(z['ci95_pp'])])
            rows['tests'].append([period, name, z['n_clusters'], z['N1'], z['N2'],
                                  diff, p, interval(z['ci95_pp'])])
        mx = scene['matrix']
        rows['pairs'].append([period, h2['n_pairs_tested'], h2['n_pos'], h2['n_two'],
                              mx['n_cells_tested'], mx['n_cells_sig_pos_005'], mx['n_cells_sig_pos_holm_005'],
                              *(f"{z['tost_p']['0.15']:.4g}" for z in [h1, h3])])
        for k, name in [('main', '总计'), ('dark', '暗色'), ('light', '亮色')]:
            c = cover[k]
            rows['themes'].append([period, name, f"{c['verified']}/{c['parts']}",
                                   f"{c['covered_pages']}/{c['pages']}", c['parts_with_offers'],
                                   c['offers'], c['direct'], *[f"{c[j]['estimate']:+.5f} / {c[j]['p']:.5g}"
                                                             for j in ('pair', 'shop')]])
        before = metrics['turn5_comparison'][era]['previous']['h4']['dark']
        now = cover['dark']
        rows['dark'].append([period, before['n'], f"{before['shop']['diff_pp']:+.5f}",
                             f"{before['shop']['p']:.5g}", now['offers'],
                             f"{now['shop']['estimate']:+.5f}", f"{now['shop']['p']:.5g}"])
        b = scene['purchase_sensitivity']
        groups = b['all_B']['by_evidence']
        link = metrics['lane27']['by_era'][era]
        rows['buys'].append([period, link['covered_sources'], link['uncovered_sources'],
                             groups['existing_buy_only'], groups['continuous_open_backfill'],
                             groups['post_popup_or_reopen_verified'], b['continuous']['n_buys'],
                             b['all_B']['n_buys'], link['recovered_returns']])
        for key, bucket in BUCKETS.items():
            for window, label in [('k2_imm', '即时'), ('k2_all', '放宽')]:
                z = b[key][window]
                rows['hold'].append([period, bucket, label, z['n_clusters'], f"{z['mh_ratio']:.4f}",
                                     interval(z['ci95']), f"{z['theo_copyweighted_ratio']:.6f}",
                                     f"{z['p_vs_theo']:.5g}", f"{z['p_vs_1']:.5g}"])
            for tier, label in [('all', '全阶'), ('tier5', '仅五阶'), ('excluding_tier5', '去五阶')]:
                z = b[key]['zero_vs_purchase'][tier]
                rows['slopes'].append([period, bucket, label, z['pairs'],
                                       f"{z['excess_pp_per_10pp']:+.6f}", interval(z['ci95_pp'])])
        hud = x['forensics']['scene11']
        rows['hud'].append([period, hud['confirmed_lt100_pages'], hud['unknown_pages'],
                            hud['complete_only_witness_pages'], hud['strict_witness_pages'],
                            hud['strict_supported_unknown_pages']])
        for panel, label in [('confirmed_lt100', 'HUD 低层'), ('unknown', '未知'),
                             ('plus_strict_later', '低层加严格后页'), ('strict_addition_only', '仅新增')]:
            for level, z in hud['panels'][panel].items():
                t = z['slot4_vs_slots0_3_miracle_leak_check']
                rows['slots'].append([period, label, level, z['n_rolls_5slot'],
                                      ' / '.join(map(str, z['hits_per_slot'])), f"{t['diff_pp']:+.5f}",
                                      f"{t['p_page_paired_source_clustered']:.5g}", f"{z['joint_cluster_wald']['p']:.5g}"])
    headers = {
        'sample': '时期 分P 局段 来源簇 商店页 新槽 三选一 可推主盟约段 已核非改店段',
        'quick': '全期对照 差值（pp） 双侧p 95%区间（pp）',
        'tests': '时期 对照 有效簇 机会A 机会B 差值（pp） 双侧p 95%区间（pp）',
        'pairs': '时期 卡对 BH正向 BH双侧 店级×阶位 名义正向 Holm正向 H1等效p H3等效p',
        'themes': '时期 界面 签收分P 签收页 有奖励分P 弹窗 直读 弹窗对差/p 商店联动差/p',
        'dark': '时期 旧弹窗 旧联动差 旧p 现弹窗 现联动差 现p',
        'buys': '时期 有收据分P 未覆盖分P 既有 连续补扫 弹窗或重开 不断页合计 B合计 回溯原槽',
        'hold': '时期 证据 窗口 簇 RR 95%区间 自然扣池 对扣池p 对1的p',
        'slopes': '时期 证据 范围 格数 斜率（pp） 95%区间（pp）',
        'hud': '时期 HUD低层 未知 五张低于店级 严格证页 可补充未知页',
        'slots': '时期 组别 店级与阶位 完整页 各槽命中数 末减前四（pp） 聚类p 联合Wald检验p'}
    return {k: table(v.split(), rows[k]) for k, v in headers.items()}
