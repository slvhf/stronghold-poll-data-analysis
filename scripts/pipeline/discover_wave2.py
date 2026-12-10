#!/usr/bin/env python3
"""
Wave 2 high-yield VOD discovery script for Stronghold Protocol (CN 2.8.01 / act3autochess-v3_1_1).

Reads existing manifest.jsonl and pipeline_run/extracted/*.qc.json (read-only!),
never modifies manifest.jsonl, and builds strictly NEW post-2026-12-02 (pubdate >= 1796140800)
4-player Abyss matches (1200s..4800s) into manifest_wave2.jsonl:
  - Tier 1: New clean matches from Wave 1 accepted uploaders (~83%+ acceptance rate)
  - Tier 2: New clean matches from untested/fresh uploaders (excluding 0%-acceptance uploaders with rej>=2)
  - Tier 3: 30-80 min full-match commentary/guide VODs (strictly excluding solo/hard/N10-20/2p/3p/clips/PPT)
Also saves a side catalog `long_livestream_replays_wave2.jsonl` of >80m multi-match livestream replays
from accepted & fresh uploaders (kept strictly outside manifest_wave2.jsonl so single-match QC stays pure).
"""

from __future__ import annotations

import argparse
import collections
import datetime
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

STUDY_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(STUDY_DIR))

from discover_vods import (  # noqa: E402
    ABYSS_STRONG_RE,
    AUTOCHESS_CORE_RE,
    BiliClient,
    BandMatcher,
    COOP4_SIGNAL_RE,
    DANMAKU_RE,
    DEFAULT_BANDS_JSON,
    KNOWN_ABYSS_UPLOADERS,
    OTHER_ARKNIGHTS_MODE_RE,
    SEASON_RELEVANT_RE,
    SEASON_SKIP_RE,
    TZ_CN,
    has_autochess_context,
    parse_duration_str,
    strip_html,
)

# Hard exclusions: ALWAYS reject regardless of duration (wrong mode, pre-patch, non-match clips/discussions)
HARD_EXCLUDE_RE = re.compile(
    r"单人|单排|规程\s*20|N\s*(?:1[0-9]|20)|20\s*层|绝境|进阶模拟|标准模拟|双人|2人|二人|三人|3人|多人变单人|变单人|旁观版|"
    r"11\.(?:1\d|2\d|30)|版本更新前|更新前最后|削弱前|老版本|上版本|旧版本|补丁前|热补丁后|"
    r"一图流|ppt|强度榜|梯度榜|排行|测评|杂谈|速通剪辑|集锦|切片|高光|鬼畜|二创|整活剪辑|终端测试|盘点|纯享剪辑|整活向|"
    r"由夯到拉|从夯到拉|聊聊|浅谈|改进建议|卫戍现状|阵营强度|评价.{0,8}策略|为什么大家|谁才是方舟最强|特种vs近卫|"
    r"主题曲|录音棚|音乐|试听|故事集|主线|剧情|抽卡|寻访|代抽",
    re.IGNORECASE,
)

# Soft commentary/guide words: reject if <30m (short guide), allow as Tier 3 if 30-80m full-match length
COMMENTARY_RE = re.compile(
    r"攻略|教学|教程|保姆级|配队推荐|阵容推荐|从零精通|从基础到进阶|新手入门|机制解析|全讲解|讲解|水友复盘|复盘",
    re.IGNORECASE,
)

HARD_PART_EXCLUDE_RE = re.compile(
    r"多人变单人|变单人|单人|单排|绝境|进阶|标准|规程\s*20|N\s*(?:1[0-9]|20)|双人|2人|3人|三人|"
    r"集锦|切片|片头|总结|测试|杂谈|前瞻|开箱|聊天|朋友圈|英雄联盟|白银之城|最差的一届|代抽|抽卡|新游|战争回响",
    re.IGNORECASE,
)

# High-novelty WBI search queries that did NOT run in Wave 1 or Wave 2A
# Keep <= 42 queries total with gentle pacing (delay=1.55s) + breather at call 24 so zero throttling!
WAVE2_NOVEL_SEARCHES: list[tuple[str, str, int, int]] = [
    # Non-"卫戍" titles under 明日方舟
    ("明日方舟 终极模拟", "pubdate", 3, 2),
    ("明日方舟 终极模拟", "pubdate", 4, 1),
    ("明日方舟 规程", "pubdate", 3, 2),
    ("明日方舟 叙拉古", "pubdate", 3, 2),
    ("明日方舟 维多利亚", "pubdate", 3, 2),
    ("明日方舟 莱塔尼亚", "pubdate", 3, 2),
    ("明日方舟 卡西米尔", "pubdate", 3, 2),
    ("明日方舟 谢拉格", "pubdate", 3, 2),
    ("明日方舟 阿戈尔", "pubdate", 3, 1),
    ("明日方舟 乌萨斯", "pubdate", 3, 1),
    ("明日方舟 伊比利亚", "pubdate", 3, 1),
    ("明日方舟 铃兰", "pubdate", 3, 2),
    ("明日方舟 复奏", "pubdate", 3, 2),
    ("明日方舟 坚雷", "pubdate", 3, 2),
    ("明日方舟 贾维", "pubdate", 3, 1),
    ("明日方舟 昆图斯", "pubdate", 3, 1),
    ("明日方舟 苏苏洛", "pubdate", 3, 1),
    ("明日方舟 假想敌", "pubdate", 3, 2),
    ("明日方舟 自走棋", "pubdate", 3, 1),
    ("明日方舟 电表倒转", "pubdate", 3, 1),
    # Click / stow / dm sort passes to catch search-index gaps in pubdate
    ("卫戍协议 终极", "click", 3, 2),
    ("卫戍协议 终极", "click", 4, 2),
    ("卫戍协议 规程", "click", 3, 2),
    ("卫戍协议", "stow", 3, 2),
    ("卫戍协议", "dm", 3, 2),
    # 20-30m matches (duration=2) on targeted Abyss terms
    ("卫戍协议 终极", "pubdate", 2, 2),
    ("卫戍协议 规程", "pubdate", 2, 2),
    ("卫戍协议 4人", "pubdate", 2, 2),
    ("卫戍协议 野排", "pubdate", 2, 2),
    ("卫戍协议 叙拉古", "pubdate", 2, 2),
    ("卫戍协议 维多利亚", "pubdate", 2, 1),
    ("卫戍协议 莱塔尼亚", "pubdate", 2, 1),
    ("卫戍协议 铃兰", "pubdate", 2, 1),
    ("卫戍协议 坚雷", "pubdate", 2, 1),
    ("卫戍协议 复奏", "pubdate", 2, 1),
]

# Zero-412 tag firehose: core tags + meta carry ops + bonds + leaders (both tag/detail AND tag/top!)
WAVE2_TAGS: list[tuple[str, int, bool]] = [
    # (tag_name, detail_pages, also_tag_top)
    ("卫戍协议", 26, True),
    ("终极模拟", 12, True),
    ("卫戍协议：规程", 12, True),
    ("卫戍协议规程", 10, True),
    ("明日方舟卫戍协议", 12, True),
    ("卫戍", 10, True),
    ("卫戍协议·规程", 6, False),
    ("卫戍协议实况", 6, False),
    ("卫戍协议录播", 6, False),
    ("卫戍协议野排", 6, False),
    ("卫戍协议联机", 6, False),
    ("卫戍协议终极", 6, False),
    ("卫戍协议攻略", 8, True),
    ("电表倒转", 8, True),
    ("二本叙", 6, False),
    ("四合院", 6, False),
    ("假想敌", 8, True),
    ("帝国余晖", 6, False),
    ("冰锁", 6, False),
    # 10 core bonds (both detail + top)
    ("叙拉古", 10, True),
    ("谢拉格", 8, True),
    ("阿戈尔", 8, True),
    ("卡西米尔", 8, True),
    ("萨尔贡", 8, True),
    ("维多利亚", 8, True),
    ("莱塔尼亚", 8, True),
    ("乌萨斯", 8, True),
    ("伊比利亚", 8, True),
    ("大炎", 8, True),
    # Meta carry operators & popular leaders
    ("莫菲丝", 8, True),
    ("逻各斯", 8, True),
    ("维什戴尔", 8, True),
    ("圣聆初雪", 8, True),
    ("凛御银灰", 8, True),
    ("荒芜拉普兰德", 8, True),
    ("雷缪安", 8, True),
    ("仇白", 8, True),
    ("烛煌", 8, True),
    ("余", 8, True),
    ("云迹", 8, True),
    ("塞雷娅", 8, True),
    ("酒神", 8, True),
    ("乌尔比安", 6, True),
    ("拉普兰德", 6, True),
    ("银灰", 6, True),
    ("初雪", 6, True),
    ("新约能天使", 6, True),
    ("铃兰", 8, True),
    ("贾维", 6, True),
    ("昆图斯", 6, True),
    ("复奏", 6, True),
    ("坚雷", 6, True),
    ("苏苏洛", 6, True),
    ("裁度", 6, False),
    ("巫恋", 6, False),
    ("歌蕾蒂娅", 6, False),
    ("百炼嘉维尔", 6, False),
    ("变形者集群", 6, False),
    ("追随者", 6, False),
    ("杰西卡", 6, False),
    ("玛恩纳", 6, False),
    ("明日方舟", 12, False),
]


def load_wave1_and_qc(manifest_path: Path, extracted_dir: Path) -> dict[str, Any]:
    existing_match_ids: set[str] = set()
    existing_bv_pages: set[tuple[str, int]] = set()
    existing_bvs: set[str] = set()
    by_id: dict[str, dict[str, Any]] = {}
    up_to_mid: dict[str, int] = {}

    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        mid_id = r["match_id"]
        bv = r["bvid"]
        pg = int(r.get("page") or 1)
        existing_match_ids.add(mid_id)
        existing_bv_pages.add((bv, pg))
        existing_bvs.add(bv)
        by_id[mid_id] = r
        if r.get("uploader") and r.get("uploader_mid"):
            up_to_mid[r["uploader"]] = int(r["uploader_mid"])

    up_stats: dict[str, dict[str, Any]] = collections.defaultdict(
        lambda: {"acc": 0, "rej": 0, "mid": None, "acc_bvs": [], "themes": collections.Counter()}
    )
    if extracted_dir.exists():
        for p in sorted(extracted_dir.glob("*.qc.json")):
            try:
                q = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            vid = q.get("video_id") or p.name.replace(".qc.json", "")
            m = by_id.get(vid, {})
            up = m.get("uploader") or q.get("uploader") or ""
            if not up:
                continue
            st = up_stats[up]
            if m.get("uploader_mid"):
                st["mid"] = int(m["uploader_mid"])
            elif up in up_to_mid:
                st["mid"] = up_to_mid[up]
            if q.get("ui_theme"):
                st["themes"][str(q["ui_theme"])] += 1
            if q.get("accepted"):
                st["acc"] += 1
                if m.get("bvid") and m["bvid"] not in st["acc_bvs"]:
                    st["acc_bvs"].append(m["bvid"])
            else:
                st["rej"] += 1

    accepted_ups = {up: st for up, st in up_stats.items() if st["acc"] > 0}
    rejected_ups = {up for up, st in up_stats.items() if st["acc"] == 0 and st["rej"] >= 2}
    return {
        "existing_match_ids": existing_match_ids,
        "existing_bv_pages": existing_bv_pages,
        "existing_bvs": existing_bvs,
        "accepted_ups": accepted_ups,
        "rejected_ups": rejected_ups,
        "up_stats": up_stats,
        "up_to_mid": up_to_mid,
    }


def classify_wave2_bv(
    title: str,
    desc: str,
    tag: str,
    uploader: str,
    total_dur: int,
    accepted_ups: dict[str, Any],
    from_known_season: bool = False,
) -> tuple[bool, str, bool]:
    """Return (keep, confidence, is_commentary_guide)."""
    if OTHER_ARKNIGHTS_MODE_RE.search(title):
        return False, "reject_other_mode", False
    if HARD_EXCLUDE_RE.search(title):
        return False, "reject_hard_exclude", False

    combined = f"{title} {desc} {tag}"
    if not from_known_season and not has_autochess_context(title, desc, ""):
        if not (AUTOCHESS_CORE_RE.search(tag) and not OTHER_ARKNIGHTS_MODE_RE.search(combined)):
            return False, "reject_offtopic", False

    has_abyss_title = bool(ABYSS_STRONG_RE.search(title))
    if not has_abyss_title and re.search(
        r"绝境模拟|绝境难度|规程20|单人模拟|单人终极|进阶模拟|标准模拟|单人N20|N20单人",
        combined,
        re.IGNORECASE,
    ):
        return False, "reject_desc_non_abyss", False

    if total_dur < 1200:
        return False, "reject_too_short", False

    is_comm = bool(COMMENTARY_RE.search(title))
    if is_comm and total_dur < 1800:
        return False, "reject_short_guide", True

    if has_abyss_title:
        return True, "high", is_comm
    if from_known_season and total_dur >= 1500:
        return True, "high", is_comm
    if ABYSS_STRONG_RE.search(combined) and COOP4_SIGNAL_RE.search(combined):
        return True, "high", is_comm
    if (uploader in KNOWN_ABYSS_UPLOADERS or uploader in accepted_ups) and total_dur >= 1500:
        return True, "high" if not is_comm else "medium", is_comm
    return True, "medium", is_comm


def interleave_tier(entries: list[dict[str, Any]], max_per_uploader: int) -> list[dict[str, Any]]:
    def quality_key(e: dict[str, Any]) -> tuple[Any, ...]:
        ar_ok = 1 if e.get("aspect_ratio_group") == "16:9" else 0
        conf = 2 if e.get("abyss_confidence") == "high" else 1
        no_mod = 1 if not e.get("band_modifies_shop") else 0
        no_dm = 1 if not e.get("has_burned_danmaku") else 0
        has_band = 1 if e.get("band_hint_id") else 0
        return (-conf, -no_dm, -ar_ok, -no_mod, -has_band, -e.get("pubdate", 0), e.get("match_id", ""))

    by_up: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for e in entries:
        by_up[e["uploader"]].append(e)

    ordered_by_up: dict[str, collections.deque[dict[str, Any]]] = {}
    for up, items in by_up.items():
        by_band: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for it in items:
            by_band[it.get("band_hint_id") or "_unknown_"].append(it)
        for b_items in by_band.values():
            b_items.sort(key=quality_key)
        band_keys = sorted(by_band.keys(), key=lambda bk: quality_key(by_band[bk][0]))
        band_deques = [collections.deque(by_band[bk]) for bk in band_keys]
        up_seq: list[dict[str, Any]] = []
        while band_deques and len(up_seq) < max_per_uploader:
            next_round = []
            for dq in band_deques:
                if len(up_seq) >= max_per_uploader:
                    break
                up_seq.append(dq.popleft())
                if dq:
                    next_round.append(dq)
            band_deques = next_round
        if up_seq:
            ordered_by_up[up] = collections.deque(up_seq)

    up_order = sorted(
        ordered_by_up.keys(),
        key=lambda u: (
            -ordered_by_up[u][0].get("wave1_uploader_acc", 0),
            0 if any(x.get("abyss_confidence") == "high" for x in ordered_by_up[u]) else 1,
            0 if any(x.get("aspect_ratio_group") == "16:9" for x in ordered_by_up[u]) else 1,
            -len(ordered_by_up[u]),
            u,
        ),
    )

    result: list[dict[str, Any]] = []
    active = list(up_order)
    while active:
        nxt = []
        for up in active:
            dq = ordered_by_up[up]
            if dq:
                result.append(dq.popleft())
            if dq:
                nxt.append(up)
        active = nxt
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Build high-yield Wave 2 manifest_wave2.jsonl.")
    parser.add_argument("--min-date", default="2026-12-02")
    parser.add_argument("--min-dur", type=int, default=1200)
    parser.add_argument("--max-dur", type=int, default=4800)
    parser.add_argument("--max-per-uploader", type=int, default=25)
    parser.add_argument("--target-max", type=int, default=350)
    parser.add_argument("--manifest-wave1", type=Path, default=STUDY_DIR / "manifest.jsonl")
    parser.add_argument("--extracted-dir", type=Path, default=STUDY_DIR / "pipeline_run" / "extracted")
    parser.add_argument("--out", type=Path, default=STUDY_DIR / "manifest_wave2.jsonl")
    parser.add_argument("--out-long", type=Path, default=STUDY_DIR / "long_livestream_replays_wave2.jsonl")
    parser.add_argument("--bands-json", type=Path, default=DEFAULT_BANDS_JSON)
    parser.add_argument("--search-delay", type=float, default=1.45)
    parser.add_argument("--api-delay", type=float, default=0.07)
    parser.add_argument("--max-bfs-nodes", type=int, default=900)
    parser.add_argument("--max-search-calls", type=int, default=65)
    args = parser.parse_args()

    dt_min = datetime.datetime.strptime(args.min_date, "%Y-%m-%d").replace(tzinfo=TZ_CN)
    min_pubdate = int(dt_min.timestamp())
    print(f"[info] Wave 2 strict cutoff: pubdate >= {min_pubdate} ({dt_min.isoformat()})", flush=True)

    w1 = load_wave1_and_qc(args.manifest_wave1, args.extracted_dir)
    existing_match_ids: set[str] = w1["existing_match_ids"]
    existing_bv_pages: set[tuple[str, int]] = w1["existing_bv_pages"]
    existing_bvs: set[str] = w1["existing_bvs"]
    accepted_ups: dict[str, dict[str, Any]] = w1["accepted_ups"]
    rejected_ups: set[str] = w1["rejected_ups"]

    print(
        f"[info] Loaded Wave 1: {len(existing_match_ids)} matches ({len(existing_bvs)} BVs), "
        f"{len(accepted_ups)} accepted uploaders, {len(rejected_ups)} excluded 0%-acceptance uploaders",
        flush=True,
    )

    band_matcher = BandMatcher(args.bands_json)
    client = BiliClient(search_delay=args.search_delay, api_delay=args.api_delay)

    raw_bvs: dict[str, dict[str, Any]] = {}
    primary_queue: collections.deque[str] = collections.deque()
    bridge_queue: collections.deque[str] = collections.deque()
    enqueued_bfs: set[str] = set()
    view_cache: dict[str, dict[str, Any]] = {}
    seasons_seen: set[int] = set()
    series_seen: set[int] = set()

    def enqueue_bfs(bvid: str, is_bridge: bool = False) -> None:
        if not bvid or bvid in enqueued_bfs:
            return
        enqueued_bfs.add(bvid)
        if is_bridge:
            bridge_queue.append(bvid)
        else:
            primary_queue.append(bvid)

    def register_bv(
        bvid: str,
        pubdate: int,
        title: str,
        desc: str,
        tag: str,
        total_dur: int,
        uploader: str,
        uploader_mid: Any,
        play: int,
        source: str,
        from_known_season: bool = False,
        should_bfs: bool = False,
        is_bridge: bool = False,
    ) -> None:
        if not bvid or pubdate < min_pubdate:
            return
        up_clean = (uploader or "").strip()
        if up_clean in rejected_ups:
            return
        if bvid not in raw_bvs:
            raw_bvs[bvid] = {
                "bvid": bvid,
                "pubdate": pubdate,
                "title": strip_html(title),
                "description": strip_html(desc),
                "tag": strip_html(tag),
                "total_duration_sec": int(total_dur or 0),
                "uploader": up_clean,
                "uploader_mid": uploader_mid,
                "play": int(play or 0),
                "source_queries": [source],
                "from_known_season": from_known_season,
            }
        else:
            rec = raw_bvs[bvid]
            if source not in rec["source_queries"]:
                rec["source_queries"].append(source)
            if desc and not rec["description"]:
                rec["description"] = strip_html(desc)
            if tag and not rec["tag"]:
                rec["tag"] = strip_html(tag)
            if from_known_season:
                rec["from_known_season"] = True
            if total_dur and not rec["total_duration_sec"]:
                rec["total_duration_sec"] = int(total_dur)
            if up_clean and not rec["uploader"]:
                rec["uploader"] = up_clean
            if uploader_mid and not rec["uploader_mid"]:
                rec["uploader_mid"] = uploader_mid
        if should_bfs:
            enqueue_bfs(bvid, is_bridge=is_bridge)

    # ---- Stage 1: Accepted uploaders' seasons/series (zero search quota!) ----
    stage1_new = 0
    for up_name, st in sorted(accepted_ups.items(), key=lambda kv: (-kv[1]["acc"], kv[0])):
        mid = st.get("mid")
        if not mid:
            continue
        try:
            seasons_list, series_list = client.get_seasons_series_list(mid)
        except Exception:
            continue
        for s in seasons_list:
            meta = s.get("meta") or {}
            sid = int(meta.get("season_id") or 0)
            sname = meta.get("name") or ""
            if not sid or sid in seasons_seen or SEASON_SKIP_RE.search(sname):
                continue
            seasons_seen.add(sid)
            try:
                arcs = client.get_season_archives(mid, sid, page_size=100)
            except Exception:
                continue
            for a in arcs:
                abv = a.get("bvid") or ""
                apd = int(a.get("pubdate") or 0)
                adur = int(a.get("duration") or 0)
                atitle = a.get("title") or ""
                if not abv or apd < min_pubdate or adur < args.min_dur or OTHER_ARKNIGHTS_MODE_RE.search(atitle):
                    continue
                if not (has_autochess_context(atitle, "", sname) or SEASON_RELEVANT_RE.search(sname)):
                    continue
                if abv not in existing_bvs and abv not in raw_bvs:
                    stage1_new += 1
                register_bv(
                    bvid=abv,
                    pubdate=apd,
                    title=atitle,
                    desc="",
                    tag=sname,
                    total_dur=adur,
                    uploader=up_name,
                    uploader_mid=mid,
                    play=int((a.get("stat") or {}).get("view") or 0),
                    source=f"acc_season:{sname[:20]}",
                    from_known_season=(up_name in KNOWN_ABYSS_UPLOADERS or bool(re.search(r"卫戍|规程|终极", sname))),
                    should_bfs=(abv not in existing_bvs and not HARD_EXCLUDE_RE.search(atitle)),
                )
        for s in series_list:
            meta = s.get("meta") or {}
            sid = int(meta.get("series_id") or 0)
            sname = meta.get("name") or ""
            if not sid or sid in series_seen or SEASON_SKIP_RE.search(sname):
                continue
            series_seen.add(sid)
            try:
                arcs = client.get_series_archives(mid, sid, page_size=100)
            except Exception:
                continue
            for a in arcs:
                abv = a.get("bvid") or ""
                apd = int(a.get("pubdate") or 0)
                adur = int(a.get("duration") or 0)
                atitle = a.get("title") or ""
                if not abv or apd < min_pubdate or adur < args.min_dur or OTHER_ARKNIGHTS_MODE_RE.search(atitle):
                    continue
                if abv not in existing_bvs and abv not in raw_bvs:
                    stage1_new += 1
                register_bv(
                    bvid=abv,
                    pubdate=apd,
                    title=atitle,
                    desc=a.get("desc") or "",
                    tag=sname,
                    total_dur=adur,
                    uploader=up_name,
                    uploader_mid=mid,
                    play=int((a.get("stat") or {}).get("view") or 0),
                    source=f"acc_series:{sname[:20]}",
                    from_known_season=(up_name in KNOWN_ABYSS_UPLOADERS or bool(re.search(r"卫戍|规程|终极", sname))),
                    should_bfs=(abv not in existing_bvs and not HARD_EXCLUDE_RE.search(atitle)),
                )

    print(f"[info] Stage 1 (accepted uploaders' seasons/series): +{stage1_new} new BVs", flush=True)

    # ---- Stage 2: High-Novelty WBI Search (明日方舟 + click/stow/dm + duration=2 + newly accepted uploaders) ----
    search_calls = 0
    stage2_new = 0
    for kw, order, dur_bucket, max_pages in WAVE2_NOVEL_SEARCHES:
        if client.search_blocked or search_calls >= args.max_search_calls:
            break
        for page in range(1, max_pages + 1):
            if client.search_blocked or search_calls >= args.max_search_calls:
                break
            search_calls += 1
            try:
                items = client.search_videos(kw, order=order, duration=dur_bucket, page=page)
            except Exception as e:
                print(f"[warn] search failed ({kw}, {order}, d={dur_bucket}, p={page}): {e}", file=sys.stderr)
                break
            if not items:
                break
            oldest_pd = None
            for it in items:
                pd = int(it.get("pubdate") or 0)
                if pd > 0:
                    oldest_pd = pd if oldest_pd is None else min(oldest_pd, pd)
                if pd < min_pubdate:
                    continue
                bvid = it.get("bvid") or ""
                title = strip_html(it.get("title") or "")
                desc = strip_html(it.get("description") or "")
                tag = strip_html(it.get("tag") or "")
                up = (it.get("author") or "").strip()
                dur = parse_duration_str(it.get("duration"))
                if not bvid or dur < args.min_dur or up in rejected_ups or OTHER_ARKNIGHTS_MODE_RE.search(title):
                    continue
                if HARD_EXCLUDE_RE.search(title):
                    continue
                if not has_autochess_context(title, desc, tag):
                    continue
                if bvid not in existing_bvs and bvid not in raw_bvs:
                    stage2_new += 1
                register_bv(
                    bvid=bvid,
                    pubdate=pd,
                    title=title,
                    desc=desc,
                    tag=tag,
                    total_dur=dur,
                    uploader=up,
                    uploader_mid=it.get("mid"),
                    play=int(it.get("play") or 0),
                    source=f"w2_search:{kw}|{order}|d{dur_bucket}",
                    should_bfs=(bvid not in existing_bvs),
                )
            if order == "pubdate" and oldest_pd is not None and oldest_pd < min_pubdate:
                break

    print(f"[info] Stage 2 (high-novelty WBI search, {search_calls} calls): +{stage2_new} new BVs", flush=True)

    # ---- Stage 3: Zero-412 Tag Firehose (tag/detail + tag/top across 60+ core/bond/meta-op tags) ----
    stage3_new = 0
    tag_pages = 0
    for tag_name, max_pages, do_top in WAVE2_TAGS:
        try:
            tid = client.get_tag_id(tag_name)
        except Exception:
            tid = None
        if not tid:
            continue
        is_core = tag_name in (
            "卫戍协议", "终极模拟", "卫戍协议：规程", "卫戍协议规程", "明日方舟卫戍协议",
            "卫戍", "卫戍协议·规程", "卫戍协议实况", "卫戍协议录播", "卫戍协议野排",
            "卫戍协议联机", "卫戍协议终极", "卫戍协议攻略",
        )
        if do_top:
            for pn in range(1, 8):
                try:
                    arcs = client.get_tag_top_page(tid, pn=pn, ps=50)
                except Exception:
                    break
                if not arcs:
                    break
                tag_pages += 1
                for a in arcs:
                    pd = int(a.get("pubdate") or 0)
                    if pd < min_pubdate:
                        continue
                    bvid = a.get("bvid") or ""
                    title = strip_html(a.get("title") or "")
                    desc = strip_html(a.get("desc") or "")
                    up = ((a.get("owner") or {}).get("name") or "").strip()
                    dur = int(a.get("duration") or 0)
                    if not bvid or dur < args.min_dur or up in rejected_ups or OTHER_ARKNIGHTS_MODE_RE.search(title):
                        continue
                    if HARD_EXCLUDE_RE.search(title):
                        continue
                    if not is_core and not has_autochess_context(title, desc, ""):
                        continue
                    if bvid not in existing_bvs and bvid not in raw_bvs:
                        stage3_new += 1
                    register_bv(
                        bvid=bvid,
                        pubdate=pd,
                        title=title,
                        desc=desc,
                        tag=tag_name if is_core else (a.get("tname") or ""),
                        total_dur=dur,
                        uploader=up,
                        uploader_mid=(a.get("owner") or {}).get("mid"),
                        play=int((a.get("stat") or {}).get("view") or 0),
                        source=f"w2_tagtop:{tag_name}",
                        should_bfs=(bvid not in existing_bvs),
                    )
        for pn in range(1, max_pages + 1):
            try:
                arcs = client.get_tag_detail_page(tid, pn=pn, ps=40)
            except Exception:
                break
            if not arcs:
                break
            tag_pages += 1
            oldest_pd = None
            for a in arcs:
                pd = int(a.get("pubdate") or 0)
                if pd > 0:
                    oldest_pd = pd if oldest_pd is None else min(oldest_pd, pd)
                if pd < min_pubdate:
                    continue
                bvid = a.get("bvid") or ""
                title = strip_html(a.get("title") or "")
                desc = strip_html(a.get("desc") or "")
                up = ((a.get("owner") or {}).get("name") or "").strip()
                dur = int(a.get("duration") or 0)
                if not bvid or dur < args.min_dur or up in rejected_ups or OTHER_ARKNIGHTS_MODE_RE.search(title):
                    continue
                if HARD_EXCLUDE_RE.search(title):
                    continue
                if not is_core and not has_autochess_context(title, desc, ""):
                    continue
                if bvid not in existing_bvs and bvid not in raw_bvs:
                    stage3_new += 1
                register_bv(
                    bvid=bvid,
                    pubdate=pd,
                    title=title,
                    desc=desc,
                    tag=tag_name if is_core else (a.get("tname") or ""),
                    total_dur=dur,
                    uploader=up,
                    uploader_mid=(a.get("owner") or {}).get("mid"),
                    play=int((a.get("stat") or {}).get("view") or 0),
                    source=f"w2_tag:{tag_name}",
                    should_bfs=(bvid not in existing_bvs),
                )
            if oldest_pd is not None and oldest_pd < min_pubdate:
                break

    print(f"[info] Stage 3 (tag firehose, {tag_pages} pages): +{stage3_new} new BVs (raw_bvs={len(raw_bvs)})", flush=True)

    # ---- Stage 4: ViewDetail Related-Graph BFS seeded by ALL accepted match BVs + newly discovered BVs ----
    for up_name, st in accepted_ups.items():
        for abv in st.get("acc_bvs", []):
            enqueue_bfs(abv, is_bridge=False)

    related_checked: set[str] = set()
    bfs_expanded = 0
    stage4_new = 0

    while (primary_queue or bridge_queue) and bfs_expanded < args.max_bfs_nodes:
        bvid = primary_queue.popleft() if primary_queue else bridge_queue.popleft()
        bfs_expanded += 1
        if bvid in related_checked:
            continue
        related_checked.add(bvid)
        try:
            det = client.get_view_detail(bvid)
        except Exception:
            continue
        v = det.get("View") or {}
        rels = det.get("Related") or []
        tags_str = " ".join(t.get("tag_name", "") for t in (det.get("Tags") or []))
        if v:
            view_cache[bvid] = v
            pd = int(v.get("pubdate") or 0)
            up = ((v.get("owner") or {}).get("name") or "").strip()
            mid = (v.get("owner") or {}).get("mid")
            if pd >= min_pubdate and bvid not in existing_bvs and up not in rejected_ups:
                register_bv(
                    bvid=bvid,
                    pubdate=pd,
                    title=v.get("title") or "",
                    desc=v.get("desc") or "",
                    tag=tags_str or (v.get("tname") or ""),
                    total_dur=int(v.get("duration") or 0),
                    uploader=up,
                    uploader_mid=mid,
                    play=int((v.get("stat") or {}).get("view") or 0),
                    source="w2_view",
                )
            season = v.get("ugc_season")
            if season and up not in rejected_ups:
                sid = int(season.get("id") or 0)
                if sid and sid not in seasons_seen:
                    seasons_seen.add(sid)
                    stitle = season.get("title") or ""
                    if not SEASON_SKIP_RE.search(stitle):
                        is_known = (up in accepted_ups or up in KNOWN_ABYSS_UPLOADERS) and bool(
                            SEASON_RELEVANT_RE.search(stitle)
                        )
                        for sec in season.get("sections") or []:
                            for ep in sec.get("episodes") or []:
                                ep_bv = ep.get("bvid") or ""
                                arc = ep.get("arc") or {}
                                ep_pd = int(arc.get("pubdate") or 0)
                                ep_dur = int(arc.get("duration") or (ep.get("page") or {}).get("duration") or 0)
                                ep_title = ep.get("title") or arc.get("title") or ""
                                if not ep_bv or ep_pd < min_pubdate or ep_dur < args.min_dur:
                                    continue
                                if OTHER_ARKNIGHTS_MODE_RE.search(ep_title) or HARD_EXCLUDE_RE.search(ep_title):
                                    continue
                                if not is_known and not has_autochess_context(ep_title, arc.get("desc") or "", stitle):
                                    continue
                                if ep_bv not in existing_bvs and ep_bv not in raw_bvs:
                                    stage4_new += 1
                                register_bv(
                                    bvid=ep_bv,
                                    pubdate=ep_pd,
                                    title=ep_title,
                                    desc=arc.get("desc") or "",
                                    tag=stitle,
                                    total_dur=ep_dur,
                                    uploader=up,
                                    uploader_mid=mid,
                                    play=int((arc.get("stat") or {}).get("view") or 0),
                                    source=f"w2_season:{stitle[:20]}",
                                    from_known_season=is_known,
                                )

        for r in rels:
            rbv = r.get("bvid") or ""
            rpd = int(r.get("pubdate") or 0)
            rdur = int(r.get("duration") or 0)
            rtitle = r.get("title") or ""
            rdesc = r.get("desc") or ""
            rtag = r.get("tname") or ""
            rup = ((r.get("owner") or {}).get("name") or "").strip()
            if not rbv or rpd < min_pubdate or rdur < 120 or rup in rejected_ups:
                continue
            if OTHER_ARKNIGHTS_MODE_RE.search(rtitle) or HARD_EXCLUDE_RE.search(rtitle):
                continue
            if not has_autochess_context(rtitle, rdesc, rtag):
                continue
            is_full = rdur >= args.min_dur
            if is_full:
                if rbv not in existing_bvs and rbv not in raw_bvs:
                    stage4_new += 1
                register_bv(
                    bvid=rbv,
                    pubdate=rpd,
                    title=rtitle,
                    desc=rdesc,
                    tag=rtag,
                    total_dur=rdur,
                    uploader=rup,
                    uploader_mid=(r.get("owner") or {}).get("mid"),
                    play=int((r.get("stat") or {}).get("view") or 0),
                    source=f"w2_related:{bvid}",
                    should_bfs=(rbv not in existing_bvs),
                    is_bridge=False,
                )
            elif rbv not in existing_bvs:
                enqueue_bfs(rbv, is_bridge=True)

    print(
        f"[info] Stage 4 (BFS {bfs_expanded} nodes, {len(seasons_seen)} seasons): +{stage4_new} new BVs (raw_bvs={len(raw_bvs)})",
        flush=True,
    )

    # Scan seasons/series of newly discovered uploaders too (up to 150)
    new_up_mids: dict[int, str] = {}
    for bv_info in raw_bvs.values():
        up = bv_info["uploader"]
        mid = bv_info.get("uploader_mid")
        if mid and up not in accepted_ups and up not in rejected_ups:
            new_up_mids[int(mid)] = up
    stage4b_new = 0
    for mid, up_name in list(new_up_mids.items())[:150]:
        try:
            seasons_list, series_list = client.get_seasons_series_list(mid)
        except Exception:
            continue
        for s in seasons_list:
            meta = s.get("meta") or {}
            sid = int(meta.get("season_id") or 0)
            sname = meta.get("name") or ""
            if not sid or sid in seasons_seen or not SEASON_RELEVANT_RE.search(sname) or SEASON_SKIP_RE.search(sname):
                continue
            seasons_seen.add(sid)
            try:
                arcs = client.get_season_archives(mid, sid, page_size=100)
            except Exception:
                continue
            for a in arcs:
                abv = a.get("bvid") or ""
                apd = int(a.get("pubdate") or 0)
                adur = int(a.get("duration") or 0)
                atitle = a.get("title") or ""
                if not abv or apd < min_pubdate or adur < args.min_dur or OTHER_ARKNIGHTS_MODE_RE.search(atitle) or HARD_EXCLUDE_RE.search(atitle):
                    continue
                if not has_autochess_context(atitle, "", sname):
                    continue
                if abv not in existing_bvs and abv not in raw_bvs:
                    stage4b_new += 1
                register_bv(
                    bvid=abv,
                    pubdate=apd,
                    title=atitle,
                    desc="",
                    tag=sname,
                    total_dur=adur,
                    uploader=up_name,
                    uploader_mid=mid,
                    play=int((a.get("stat") or {}).get("view") or 0),
                    source=f"w2_space_season:{sname[:20]}",
                )
    print(f"[info] Stage 4B (new uploaders' seasons): +{stage4b_new} new BVs (raw_bvs={len(raw_bvs)})", flush=True)

    # ---- Stage 5: Filter candidates & expand multi-part BVs via pagelist ----
    kept_bvs: list[tuple[dict[str, Any], str, bool]] = []
    reject_reasons = collections.Counter()
    for bv_info in raw_bvs.values():
        if bv_info["uploader"] in rejected_ups:
            reject_reasons["rejected_wave1_uploader"] += 1
            continue
        keep, conf, is_comm = classify_wave2_bv(
            bv_info["title"],
            bv_info["description"],
            bv_info["tag"],
            bv_info["uploader"],
            bv_info["total_duration_sec"],
            accepted_ups=accepted_ups,
            from_known_season=bv_info.get("from_known_season", False),
        )
        if not keep:
            reject_reasons[conf] += 1
            continue
        kept_bvs.append((bv_info, conf, is_comm))

    print(
        f"[info] Candidate BVs after filtering: {len(kept_bvs)} / {len(raw_bvs)} (rejected: {dict(reject_reasons)})",
        flush=True,
    )

    tier1_acc: list[dict[str, Any]] = []
    tier2_new: list[dict[str, Any]] = []
    tier3_comm: list[dict[str, Any]] = []
    long_replays: list[dict[str, Any]] = []
    part_rejects = collections.Counter()

    for bv_info, conf, is_comm in kept_bvs:
        bvid = bv_info["bvid"]
        pages = view_cache.get(bvid, {}).get("pages") or []
        if not pages:
            try:
                pages = client.get_pagelist(bvid)
            except Exception:
                continue
        if not pages:
            continue

        total_pages = len(pages)
        pub_dt = datetime.datetime.fromtimestamp(bv_info["pubdate"], TZ_CN)
        upload_date = pub_dt.strftime("%Y%m%d")
        upload_iso = pub_dt.strftime("%Y-%m-%d %H:%M:%S+08:00")

        no_dm_start_page = None
        for p in pages:
            if "无弹幕" in (p.get("part") or ""):
                no_dm_start_page = int(p.get("page") or 1)
                break

        bv_entries: list[dict[str, Any]] = []
        seen_part_sig: dict[tuple[int, str], int] = {}

        for p in pages:
            page_num = int(p.get("page") or 1)
            dur = int(p.get("duration") or 0)
            part_name = (p.get("part") or "").strip()

            match_id = bvid if total_pages == 1 else f"{bvid}_p{page_num:02d}"
            if match_id in existing_match_ids or (bvid, page_num) in existing_bv_pages:
                part_rejects["already_in_wave1"] += 1
                continue
            if no_dm_start_page is not None and page_num < no_dm_start_page:
                part_rejects["dup_danmaku_half"] += 1
                continue

            dim = p.get("dimension") or {}
            w = int(dim.get("width") or 0)
            h = int(dim.get("height") or 0)
            rot = int(dim.get("rotate") or 0)
            if rot in (90, 270) or (rot == 1 and w < h):
                w, h = h, w

            if w > 0 and h > 0 and w < h:
                part_rejects["portrait_video"] += 1
                continue
            if HARD_PART_EXCLUDE_RE.search(part_name):
                part_rejects["part_title_exclude"] += 1
                continue

            up_name = bv_info["uploader"]
            is_acc_up = up_name in accepted_ups
            url = (
                f"https://www.bilibili.com/video/{bvid}"
                if total_pages == 1
                else f"https://www.bilibili.com/video/{bvid}?p={page_num}"
            )

            # Record >4800s livestream replays in side catalog (kept strictly out of manifest_wave2.jsonl)
            if dur > args.max_dur:
                part_rejects["part_too_long"] += 1
                if dur <= 28800 and not is_comm:
                    long_replays.append({
                        "match_id": match_id,
                        "bvid": bvid,
                        "page": page_num,
                        "url": url,
                        "uploader": up_name,
                        "is_accepted_uploader": is_acc_up,
                        "title": bv_info["title"],
                        "part_name": part_name,
                        "upload_date": upload_date,
                        "duration_sec": dur,
                        "duration_min": round(dur / 60.0, 1),
                        "width": w,
                        "height": h,
                    })
                continue

            min_needed = 1800 if is_comm else args.min_dur
            if dur < min_needed:
                part_rejects["part_too_short"] += 1
                continue

            norm_part = re.sub(r"以下为无弹幕原画面\s*", "", part_name).strip()
            sig = (dur, norm_part)
            has_dm = bool(DANMAKU_RE.search(bv_info["title"]) or DANMAKU_RE.search(part_name))
            if no_dm_start_page is not None and page_num >= no_dm_start_page:
                has_dm = False

            ar = round(w / h, 3) if (w > 0 and h > 0) else None
            if ar is None:
                ar_group = "unknown"
            elif abs(ar - 16 / 9) <= 0.08:
                ar_group = "16:9"
            elif ar >= 2.0:
                ar_group = "ultrawide_20:9+"
            elif ar <= 1.55:
                ar_group = "4:3_or_tablet"
            else:
                ar_group = f"other_{ar:.2f}"

            if total_pages > 1:
                band_info = band_matcher.match(primary_text=part_name, secondary_text=bv_info["title"])
                src_map = {"primary": "part", "secondary": "title"}
            else:
                band_info = band_matcher.match(primary_text=bv_info["title"], secondary_text=part_name)
                src_map = {"primary": "title", "secondary": "part"}
            if band_info["band_hint_source"] in src_map:
                band_info["band_hint_source"] = src_map[band_info["band_hint_source"]]

            w1_st = accepted_ups.get(up_name, {"acc": 0, "rej": 0})
            if is_acc_up and not is_comm:
                tier = "accepted_uploader"
            elif not is_comm:
                tier = "new_uploader_clean"
            else:
                tier = "commentary_full_match_30m+"

            entry_obj = {
                "match_id": match_id,
                "bvid": bvid,
                "page": page_num,
                "total_pages": total_pages,
                "cid": p.get("cid"),
                "url": url,
                "uploader": up_name,
                "uploader_mid": bv_info["uploader_mid"],
                "title": bv_info["title"],
                "part_name": part_name,
                "pubdate": bv_info["pubdate"],
                "upload_date": upload_date,
                "upload_time_cn": upload_iso,
                "part_ctime": p.get("ctime"),
                "duration_sec": dur,
                "width": w,
                "height": h,
                "aspect_ratio": ar,
                "aspect_ratio_group": ar_group,
                "play": bv_info["play"],
                "abyss_confidence": conf,
                "has_burned_danmaku": has_dm,
                "has_commentary_hint": is_comm,
                "band_hint_id": band_info["band_hint_id"],
                "band_hint_name": band_info["band_hint_name"],
                "band_hint_source": band_info["band_hint_source"],
                "band_modifies_shop": band_info["band_modifies_shop"],
                "band_shop_modifier_reason": band_info["band_shop_modifier_reason"],
                "local_path": None,
                "already_downloaded": False,
                "source_queries": bv_info["source_queries"],
                "wave2_source_tier": tier,
                "wave1_uploader_acc": int(w1_st["acc"]),
                "wave1_uploader_total": int(w1_st["acc"] + w1_st["rej"]),
            }
            if sig in seen_part_sig:
                bv_entries[seen_part_sig[sig]] = entry_obj
                part_rejects["dup_same_part"] += 1
            else:
                seen_part_sig[sig] = len(bv_entries)
                bv_entries.append(entry_obj)

        for e in bv_entries:
            if e["wave2_source_tier"] == "accepted_uploader":
                tier1_acc.append(e)
            elif e["wave2_source_tier"] == "new_uploader_clean":
                tier2_new.append(e)
            else:
                tier3_comm.append(e)

    seen_ids: set[str] = set()
    def dedup(lst: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for e in lst:
            if e["match_id"] not in seen_ids:
                seen_ids.add(e["match_id"])
                out.append(e)
        return out

    t1 = interleave_tier(dedup(tier1_acc), max_per_uploader=args.max_per_uploader)
    t2 = interleave_tier(dedup(tier2_new), max_per_uploader=args.max_per_uploader)
    t3 = interleave_tier(dedup(tier3_comm), max_per_uploader=args.max_per_uploader)

    # Enforce global <= max_per_uploader cap across all 3 tiers combined
    combined: list[dict[str, Any]] = []
    up_used: dict[str, int] = collections.Counter()
    for e in t1 + t2 + t3:
        if up_used[e["uploader"]] >= args.max_per_uploader:
            continue
        up_used[e["uploader"]] += 1
        combined.append(e)
        if args.target_max > 0 and len(combined) >= args.target_max:
            break

    for idx, item in enumerate(combined, 1):
        item["manifest_rank"] = idx

    assert args.out.resolve() != args.manifest_wave1.resolve(), "Refusing to overwrite Wave 1 manifest!"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = args.out.with_suffix(args.out.suffix + ".tmp")
    with tmp_out.open("w", encoding="utf-8") as f:
        for e in combined:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    tmp_out.replace(args.out)

    # Also write side catalog of >80m livestream replays
    long_dedup = list({x["match_id"]: x for x in long_replays}.values())
    long_dedup.sort(key=lambda x: (0 if x["is_accepted_uploader"] else 1, -x["duration_sec"]))
    tmp_long = args.out_long.with_suffix(args.out_long.suffix + ".tmp")
    with tmp_long.open("w", encoding="utf-8") as f:
        for x in long_dedup:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    tmp_long.replace(args.out_long)

    ups = collections.Counter(e["uploader"] for e in combined)
    bands = collections.Counter(e["band_hint_name"] or "<unknown>" for e in combined)
    tiers = collections.Counter(e["wave2_source_tier"] for e in combined)
    confs = collections.Counter(e["abyss_confidence"] for e in combined)
    ars = collections.Counter(e["aspect_ratio_group"] for e in combined)
    mods = sum(1 for e in combined if e["band_modifies_shop"])
    acc_long = [x for x in long_dedup if x["is_accepted_uploader"]]

    print(f"\n=== WAVE 2 DISCOVERY SUMMARY ===", flush=True)
    print(f"Manifest written: {args.out}")
    print(f"Total NEW unique matches (1200..4800s): {len(combined)} (part rejects: {dict(part_rejects)})")
    print(f"Tier split: {dict(tiers)}")
    print(f"Distinct uploaders: {len(ups)} (max per uploader={max(ups.values()) if ups else 0})")
    print(f"Distinct inferred leaders (excl. <unknown>): {len([k for k in bands if k != '<unknown>'])}")
    print(f"Confidence split: {dict(confs)}")
    print(f"Aspect ratio split: {dict(ars)}")
    print(f"band_modifies_shop=True: {mods} / {len(combined)}")
    print(
        f"Side catalog >80m livestream replays ({args.out_long.name}): {len(long_dedup)} videos "
        f"({sum(x['duration_sec'] for x in long_dedup)/3600:.1f}h total; "
        f"{len(acc_long)} from ACCEPTED uploaders = {sum(x['duration_sec'] for x in acc_long)/3600:.1f}h!)"
    )
    print("\nTop 25 Wave 2 uploaders:")
    for up, c in ups.most_common(25):
        tag = "[ACC]" if up in accepted_ups else "[NEW]"
        print(f"  {tag} {up:22s}: {c}")
    print("\nTop 20 inferred leaders:")
    for b, c in bands.most_common(20):
        print(f"  {b:16s}: {c}")
    print("\nFirst 30 Wave 2 entries:")
    for e in combined[:30]:
        t = {"accepted_uploader": "ACC", "new_uploader_clean": "NEW", "commentary_full_match_30m+": "COM"}[e["wave2_source_tier"]]
        mod = " [SHOP_MOD]" if e["band_modifies_shop"] else ""
        print(
            f"  #{e['manifest_rank']:3d} [{t}] {e['match_id']:17s} | {e['upload_date']} | "
            f"{e['duration_sec']//60:2d}m | {e['aspect_ratio_group']:15s} | {e['abyss_confidence']:6s} | "
            f"{str(e['band_hint_name'] or '?'):8s}{mod} | up={e['uploader'][:14]:14s} | "
            f"{(e['part_name'] if e['total_pages']>1 else e['title'])[:38]}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
