"""Verify release bytes, public documentation, source partitions and event joins."""
import hashlib
import json
from pathlib import Path
import re

import pandas as pd

from release_tables import render

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
RESULTS = ROOT / 'results'
REJECTED = DATA / 'unreviewed_qc_rejected'
PART = ['bvid', 'page']
LOCKS = {
    "data/draws_v32.parquet": "d10c1d136942c22579ec6e462e897ef3f9621ffce0bcdd9b44b359428718d607",
    "data/matches_v32.csv": "9ff927143b84785e15f1d72587d5288958065fb63070b4e8af0fdf4750e4a33a",
    "data/rewards_v32.parquet": "3d18f70ba6193d32f9e27112a8d596d1c8013d004075c23760e132581cf02203",
    "data/rolls_v32.parquet": "891861f872ed8021657de3f85e927be7f3b17e4ebcffc3cb710dc7e412bc479b",
    "results/REPORT_v32.md": "c921f94a4bd5fe82f56b751aacdd0068c698944d7a25d8f705ea841ddcf8b508",
    "results/metrics_v32.json": "aa3c43b78d33e7d55eb067ea0e415ff4394eaaa14fbb315a53cbf56ff72e9622"
}
BAD = re.compile(
    r"(?i)(?:\b[a-z]:[\\/]|/(?:home|users|mnt|root|tmp)/|\\\\[a-z0-9.-]+\\|"
    r"\b(?:sessdata|cookie|token|password|passwd|api[_-]?key|authorization|secret|access[_-]?key)\b\s*['\"]?\s*[:=]|"
    r"密码\s*[:=：]|-----BEGIN [A-Z ]*PRIVATE KEY|github_pat_[\w]{20,}|gh[pousr]_[\w]{20,}|"
    r"sk-[\w-]{24,}|AKIA[A-Z0-9]{16}|https?://[^/\s]+:[^/\s]+@|"
    r"(?:run_logs|\.cache|v3_2_unified|\.worktrees)[\\/])"
)
BLOCK = {'.mp4', '.webm', '.mkv', '.mov', '.wav', '.mp3', '.flac', '.m4a', '.zip',
         '.7z', '.pkl', '.pickle', '.png', '.jpg', '.jpeg', '.webp', '.gif', '.log'}


def require(condition, label):
    if not condition:
        raise ValueError(label)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_index(base):
    files = set()
    for row in (base / 'SHA256SUMS').read_text('utf8').splitlines():
        expected, name = row.split('  ', 1)
        path = base / name
        require(path.resolve().is_relative_to(base) and path not in files, name)
        require(path.is_file() and not path.is_symlink() and sha(path) == expected, name)
        files.add(path)
    return files | {base / 'SHA256SUMS'}


def scan(files):
    for p in files:
        require(p.stat().st_size < 50_000_000 and p.suffix.lower() not in BLOCK, p)
        require(not {'.cache', 'run_logs'}.intersection(p.relative_to(ROOT).parts), p)
        if p.suffix == '.parquet':
            import pyarrow.parquet as pq
            require(not BAD.search(str(pq.read_schema(p).metadata)), p.name)
            frame = pd.read_parquet(p)
            for key, col in frame.select_dtypes(include=['object', 'string', 'category']).items():
                require(not BAD.search('\n'.join(map(str, col.dropna().unique()))), (p.name, key))
        else:
            require(not BAD.search(p.read_text('utf-8-sig')), p.name)
    largest = max(files, key=lambda p: p.stat().st_size)
    print(f"PASS scan: {len(files)} files, {sum(p.stat().st_size for p in files):,} bytes, "
          f"max {largest.name} {largest.stat().st_size:,} bytes")


def docs(metrics, manifest):
    readme = (ROOT / 'README.md').read_text('utf8')
    notes = (ROOT / 'docs/AUDIT_AND_SENSITIVITY_NOTES.md').read_text('utf8')
    for name, block in render(metrics).items():
        if name in ('sample', 'quick'):
            require(block in readme, 'README ' + name)
        if name != 'quick':
            require(block in notes, 'audit ' + name)
    h2 = metrics['all']['groups']['main']['h2']
    require(f"{h2['n_pairs_tested']:,} 对" in readme and h2['n_pos'] == 0 and h2['n_two'] == 1, 'BH')
    stress = manifest['wave2_audit']['stress_only']
    require('\n'.join(stress['table']) in notes, 'independent stress estimates')
    ref = metrics['all']['scene_stats']['purchase_sensitivity']['all_B']
    require(f"{ref['k2_imm']['mh_ratio']:.4f} 到 0.8932" in notes and
            f"{ref['zero_vs_purchase']['tier5']['excess_pp_per_10pp']:+.5f} 到 +3.35224" in notes, 'stress baseline')
    require('0.0016' in notes and '+0.03 pp' in notes and f"{stress['candidates']} 笔候选" in notes, 'stress change')
    old = metrics['video_bridge']['data']['corpus']['all']['initial']
    require(f"{old['n_segments']:,} 个候选局段、{old['pages']:,} 个候选页" in notes, 'candidate segments')
    for p in (ROOT / 'README.md', REJECTED / 'README.md'):
        require('Unreviewed' in p.read_text('utf8')[:220] and '交集为 0' in p.read_text('utf8')[:220], p)
    print('PASS documentation: both samples, H1-H4, themes, evidence buckets, HUD, audit')


def appendix(metrics, parts, ledger):
    stats = metrics['full_corpus']['rejected_appendix']
    events = pd.read_csv(REJECTED / 'rejected_qc_ledger.csv')
    raw = pd.read_parquet(REJECTED / 'rejected_rolls_raw.parquet')
    ids = pd.MultiIndex.from_frame(events[PART]).unique()
    require(events.rejection_id.is_unique and not events.human_reviewed.any(), 'rejections')
    require(len(events) == stats['events'] and len(ids) == stats['parts'], 'event counts')
    require(len(raw) == stats['refreshes'] and not raw.human_reviewed.any(), 'raw rows')
    require(events.selected_rejection.sum() == stats['current'] and
            raw.selected_rejection.sum() == stats['current_refreshes'], 'current rejections')
    require(not raw.duplicated(['rejection_id', 'source_row']).any(), 'duplicate raw row')
    parents = events.set_index('rejection_id')
    for key in ('video_id', 'rolls_sha256', 'selected_rejection'):
        require(raw.rejection_id.map(parents[key]).eq(raw[key]).all(), 'raw ' + key)
    require(events.rejection_id.isin(raw.rejection_id).sum() == len(events) - stats['empty_files'], 'empty events')
    require(set(ids) == set(ledger[ledger.rejection_events > 0].index), 'rejection ledger')
    require(len(parts.intersection(ids)) == stats['overlap_parts'] == 0, 'rejected part in main')
    print(f'PASS isolation: {len(parts)} main, {len(ids)} rejected, intersection 0')


def check_mode(frame, intervals, clocks):
    keys = PART + ['mode_segment']
    joined = frame[keys + clocks].merge(intervals, how='left', on=keys, validate='m:1')
    require(frame.verified_mode.eq('abyss_4p').all() and joined.verdict.eq('PASS_ABYSS_4P').all()
            and joined.reader_eligible.eq(True).all(), 'mode verdict')
    for k in clocks:
        require((joined[k].ge(joined.start_sec) & joined[k].lt(joined.stop_sec)).all(), 'mode clock ' + k)


def samples(metrics):
    matches = pd.read_csv(DATA / 'matches_v32.csv').set_index('video_id', verify_integrity=True)
    ledger = pd.read_csv(DATA / 'extraction_qc_v32.csv').set_index(PART, verify_integrity=True)
    intervals = pd.read_csv(DATA / 'mode_intervals_v32.csv', float_precision='round_trip')
    rolls, draws, rewards = [pd.read_parquet(DATA / f'{n}_v32.parquet') for n in ('rolls', 'draws', 'rewards')]
    parts = pd.MultiIndex.from_frame(matches[PART]).unique()
    require(set(parts) == set(ledger[ledger.in_main].index) and
            ledger.loc[parts].reward_coverage.eq('replace').all(), 'signed sources')
    require(metrics['reward_coverage']['active_missing'] == 0, 'reward coverage')
    require(ledger.receipt_accepted.count() == metrics['full_corpus']['unique']
            and ledger.receipt_accepted.sum() == metrics['full_corpus']['prior_qc_pass'], 'receipt counts')
    require(ledger.part_verdict.count() == metrics['mode_gate']['parts'] and
            ledger.rescan_selected.sum() == metrics['rescue147']['selected'] and
            ledger.rescan_quality.count() == metrics['rescue147']['completed'], 'mode totals')
    require(ledger.loc[parts].rescan_selected.sum() == metrics['reward_coverage']['rescue_parts'], 'rescan')
    appendix(metrics, parts, ledger)
    for frame, key in [(rolls, 'pages'), (draws, 'slots'), (rewards, 'rewards')]:
        count = frame.groupby('video_id').size().reindex(matches.index, fill_value=0)
        require(count.sum() == len(frame) and count.eq(matches[key]).all(), key)
        require(matches.groupby(PART)[key].sum().eq(ledger.loc[parts, 'main_' + key]).all(), 'ledger ' + key)
        for col in PART + ['source_id', 'patch_era']:
            require(frame.video_id.map(matches[col]).eq(frame[col]).all(), col)
        check_mode(frame, intervals, ['ts_sec'] if key == 'rewards' else ['t_sec', 'snapshot_t_sec'])
    require(not rewards.duplicated(['source_id', 'reward_episode']).any() and
            rewards.is_clean_3card_reward.all(), 'reward identity')
    require(not draws.duplicated(['clean_roll_id', 'slot_idx']).any() and
            draws.slot_idx.between(0, 4).all(), 'slots')
    pages = rolls.set_index('clean_roll_id', verify_integrity=True)
    require(draws.groupby('clean_roll_id').size().eq(pages.n_readable_new).all(), 'slot counts')
    require(draws.clean_roll_id.map(pages.video_id).eq(draws.video_id).all(), 'slot owner')
    require(not draws[['op_id', 'op_name', 'tier', 'op_bonds']].isna().any().any() and
            draws.groupby(['patch_era', 'op_id'])[['op_name', 'tier', 'op_bonds']].nunique().eq(1).all().all(),
            'operator identity')
    buys = pd.read_parquet(DATA / 'purchase_binding_v32.parquet')
    require(len(buys) == metrics['lane27']['events'], 'purchase inputs')
    used = buys[buys.used]
    keys = ['video_id', 'clean_roll_id', 'slot_idx', 'op_id', 'op_name']
    require(len(used.merge(draws[keys], on=keys, validate='1:1')) == len(used), 'purchase joins')
    hud = pd.read_parquet(DATA / 'later_page_evidence_v32.parquet')
    require(hud.clean_roll_id.is_unique and set(hud.clean_roll_id) == set(pages.index), 'HUD')
    for era in ('all', 'post1202'):
        x = metrics[era]
        g = x['groups']['main']
        seg = matches if era == 'all' else matches[matches.patch_era.eq('v3_1_1_post1202')]
        counts = [len(seg), seg.source_id.nunique(), seg.cluster_id.nunique(), seg.pages.sum(), seg.slots.sum()]
        require(counts == [g[k] for k in ('n_matches', 'sources', 'n_clusters', 'pages', 'slots')], era)
        scene = x['scene_stats']
        for theme, ref in scene['h4_coverage'].items():
            z = seg if theme == 'main' else seg[seg.ui_theme == theme]
            require([z.source_id.nunique(), z.pages.sum(), z.rewards.sum(), z.direct_rewards.sum()] ==
                    [ref[k] for k in ('verified', 'covered_pages', 'offers', 'direct')], era + theme)
        sub = used[used.video_id.isin(seg.index)]
        require(sub.purchase_evidence_source.value_counts().to_dict() ==
                scene['purchase_sensitivity']['all_B']['by_evidence'], era + ' evidence')
        later = hud[hud.video_id.isin(seg.index)]
        require(later.strict_witness.sum() == x['forensics']['scene11']['strict_witness_pages'] and
                later.strict_supported.sum() == x['forensics']['scene11']['strict_supported_unknown_pages'], 'later')
        print(f'PASS {era}: {counts[0]} segments, {counts[2]} clusters, {counts[3]} pages, '
              f'{counts[4]} slots, {seg.rewards.sum()} offers, {len(sub)} purchases')


def main():
    manifest = json.loads((RESULTS / 'manifest_v32.json').read_bytes())
    require(manifest['sha256'] == LOCKS, 'lock list')
    for name, expected in LOCKS.items():
        require(sha(ROOT / name) == expected, name)
    print('PASS 6/6 fixed SHA-256')
    files = check_index(ROOT)
    require(check_index(REJECTED) == {p for p in files if p.parent == REJECTED}, 'appendix index')
    actual = {p for p in ROOT.rglob('*') if p.is_file() and
              not set(p.relative_to(ROOT).parts) & {'.git', '.venv', 'venv', '__pycache__'}}
    require(files == actual, f'unlisted or missing: {actual ^ files}')
    scan(files)
    metrics = json.loads((RESULTS / 'metrics_v32.json').read_bytes())
    docs(metrics, manifest)
    samples(metrics)


if __name__ == '__main__':
    main()
