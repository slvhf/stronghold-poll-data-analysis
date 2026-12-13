"""Recompute both primary analyses directly from public v3.2 data."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from corestats.inference import Inference
from corestats.shop import Pages
from corestats.rewards import reward_tests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
RESULTS = ROOT / 'results'


def active_pools(draws):
    """Infer five core bonds using only single-core high-confidence evidence.

    Only observed IDs enter Pages.binding, so a per-era ID lookup from
    draws suffices. No assumptions about unobserved ancillary bonds.
    """
    catalog = {}
    for era, frame in draws.groupby('patch_era'):
        lookup = frame[['op_id', 'op_core_bonds']].drop_duplicates()
        catalog[era] = lookup.set_index('op_id', verify_integrity=True).op_core_bonds.str.split('|').to_dict()
    valid = (draws.conf.ge(.85) & draws.carryover_status.eq('new') &
             ~draws[['is_diy', 'is_empty', 'identity_ambiguous', 'tier_mismatch']].any(axis=1) &
             draws.op_core_bonds.str.fullmatch('[^|]+'))
    support = draws[valid].groupby(['video_id', 'op_core_bonds']).op_id.nunique()
    eras = draws.groupby('video_id').patch_era.first()
    pools = {}
    for vid, counts in support.unstack(fill_value=0).iterrows():
        active = set(counts[counts >= 3].index)
        if len(active) == 5 and (counts >= 2).sum() == 5:
            cards = catalog[eras[vid]]
            pools[vid] = {'active_core_ops': {op for op, bonds in cards.items() if active.intersection(bonds)}}
    return pools


def compare(label, actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-10, err_msg=label)


def slopes(era, scene):
    for bucket, tests in scene['purchase_sensitivity'].items():
        table = pd.read_parquet(RESULTS / 'tables' / era / f'zero_{bucket}.parquet')
        for name, mask in [('all', table.tier.notna()), ('tier5', table.tier == 5),
                           ('excluding_tier5', table.tier != 5)]:
            x = table.loc[mask]
            dx = x.rate - x.groupby(['segment', 'tier']).rate.transform('mean')
            slope = 10 * (dx * x.excess).sum() / (dx ** 2).sum()
            ref = tests['zero_vs_purchase'][name]
            compare(name, [len(x), slope], [ref['pairs'], ref['excess_pp_per_10pp']])
            print(f'  {bucket} {name}: {slope:+.6f} pp')


def replay(era, metrics):
    matches = pd.read_csv(DATA / 'matches_v32.csv')
    if era == 'post1202':
        matches = matches[matches.patch_era == 'v3_1_1_post1202']

    def read(name):
        x = pd.read_parquet(DATA / f'{name}_v32.parquet')
        return x[x.video_id.isin(matches.video_id)]

    rolls, draws, rewards = map(read, ('rolls', 'draws', 'rewards'))
    ref = metrics['groups']['main']
    pools = active_pools(draws)
    compare('core pools', len(pools), ref['n_bans'])
    pages = Pages(rolls, draws, Inference(matches), pools)
    pairs = pd.DataFrame(pages.binding(pools, {}))
    expected = pd.read_csv(RESULTS / ref['h2']['pairs_file'], float_precision='round_trip')
    idx = ['id_a', 'id_b']
    cols = ['n_matches', 'observed', 'expected', 'z', 'p_pos', 'q_pos', 'p_two', 'q_two']
    pd.testing.assert_frame_equal(pairs.set_index(idx).sort_index()[cols],
                                  expected.set_index(idx).sort_index()[cols], rtol=1e-9, atol=1e-10)
    compare('H2 BH', [len(pairs), (pairs.q_pos < .05).sum(), (pairs.q_two < .05).sum()],
            [ref['h2'][k] for k in ['n_pairs_tested', 'n_pos', 'n_two']])
    print(f'{era} | {len(matches)} segments | {len(pairs)} pairs checked')
    tests = [
        ('H1', pages.profile(True)['pooled_lag_1_3'], ref['h1']['within_round']['pooled_lag_1_3']),
        ('H1 complement', pages.profile(True, complement_only=True), metrics['forensics']['h1']['exclude_near']),
        ('H2 duplicate', pages.duplicate(5), ref['h2']['duplicate']),
        ('H3', pages.rounds()['same_vs_next'], ref['h3']['same_vs_next'])]
    actual = reward_tests(pages, rewards)
    for name in ('same_vs_diff_round', 'shop_cross_link'):
        tests.append(('H4 ' + name, actual['combined'][name], ref['h4']['combined'][name]))
    for label, result, target in tests:
        for key in ('N1', 'N2', 'n_clusters', 'diff_pp', 'p_two_sided', 'ci95_pp'):
            compare(label + ' ' + key, result[key], target[key])
        print(f"  {label}: {result['diff_pp']:+.6f} pp, p={result['p_two_sided']:.6g}")
    slopes(era, metrics['scene_stats'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--era', choices=['all', 'post1202', 'both'], default='both')
    choice = parser.parse_args().era
    metrics = json.loads((RESULTS / 'metrics_v32.json').read_bytes())
    for era in (['all', 'post1202'] if choice == 'both' else [choice]):
        replay(era, metrics[era])
    print('PASS')
