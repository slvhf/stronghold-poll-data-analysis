#!/usr/bin/env python3
"""
Season 3 (act3autochess-v3_1, pre-2026-12-02) 4-player Abyss VOD discovery script.

Empirically verified CN Season 3 (`卫戍协议：规程`) launch date: 2026-11-09 (`1794153600`),
pre-2.8.01 window ending 2026-12-01 23:59:59+08:00 (`pubdate < 1796140800`).

Reads manifest_all.jsonl (read-only!) and pipeline_run/extracted/*.qc.json (read-only!)
to enforce zero overlap with existing 456 post-12/02 matches and classify uploaders into:
  - known_accepted (prior QC accepted >= 1; placed FIRST)
  - untested (placed SECOND)
  - known_dark_or_rejected (prior QC acc == 0 and [rej >= 2 or dark/calib failure]; placed LAST)

Writes atomically ONLY to manifest_s3_v31.jsonl (never modifies manifest.jsonl or manifest_all.jsonl).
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

# Verified CN Season 3 launch: 2026-11-09 00:00:00+08:00 (1794153600)
# Peak/post-unlock window: 2026-11-16 00:00:00+08:00 (1794758400)
# v3_1_1 (2.8.01) cutoff: 2026-12-02 00:00:00+08:00 (1796140800)
DEFAULT_MIN_DATE = "2026-11-09"
DEFAULT_MAX_DATE_EXCL = "2026-12-02"
NOV16_TS = 1794758400  # 2026-11-16 00:00:00+08:00

# Hard exclusions: ALWAYS reject regardless of duration
S3_TITLE_EXCLUDE_RE = re.compile(
    r"单人|单排|规程\s*20|N\s*(?:1[0-9]|20)|20\s*层|绝境|险境|进阶模拟|标准模拟|双人|2人|二人|三人|3人|多人变单人|变单人|旁观版|"
    r"卫戍协议[：:·\s]*盟约|盟约版本|第二期|二期卫戍|梓兰|松桐|"
    r"一图流|ppt|强度榜|梯度榜|排行|测评|杂谈|速通剪辑|集锦|切片|高光|鬼畜|二创|整活剪辑|"
    r"终端测试|盘点|纯享剪辑|整活向|由夯到拉|从夯到拉|聊聊|浅谈|改进建议|卫戍现状|阵营强度|评价.{0,8}策略|为什么大家|"
    r"更新前瞻|更新内容|更新了什么|分析.{0,10}更新|版本前瞻|前瞻|简单说两下|简评|"
    r"主题曲|录音棚|音乐|试听|故事集|主线|剧情|抽卡|寻访|代抽",
    re.IGNORECASE,
)

# Soft commentary/guide words: reject if <35m (2100s), allow as lower-priority full match if 35-80m
S3_COMMENTARY_RE = re.compile(
    r"攻略|教学|教程|保姆级|配队推荐|阵容推荐|从零精通|从基础到进阶|新手入门|机制解析|全讲解|讲解|水友复盘|复盘",
    re.IGNORECASE,
)

S3_PART_EXCLUDE_RE = re.compile(
    r"多人变单人|变单人|单人|单排|绝境|险境|进阶|标准|规程\s*20|N\s*(?:1[0-9]|20)|双人|2人|3人|三人|"
    r"盟约|梓兰|松桐|教学|教程|攻略|集锦|切片|片头|总结|测试|杂谈|讲解|复盘|"
    r"前瞻|开箱|聊天|朋友圈|英雄联盟|白银之城|最差的一届|代抽|抽卡|新游|战争回响",
    re.IGNORECASE,
)

# Tag firehose plan: (tag_name, detail_pages, also_tag_top)
# For specific tags, pn=1..25 reaches all the way back past 2026-11-09 with ZERO 412!
S3_TAGS: list[tuple[str, int, bool]] = [
    # Highest-yield core Season 3 tags
    ("卫戍协议：规程", 25, True),
    ("终极模拟", 20, True),
    ("卫戍协议规程", 15, True),
    ("卫戍协议·规程", 10, False),
    ("明日方舟卫戍协议", 25, True),
    ("卫戍", 20, True),
    ("卫戍协议", 10, True),  # tag/top reaches Nov 13..Dec 1!
    ("卫戍协议实况", 12, False),
    ("卫戍协议录播", 12, False),
    ("卫戍协议野排", 12, False),
    ("卫戍协议联机", 12, False),
    ("卫戍协议终极", 12, False),
    ("卫戍协议第三期", 12, False),
    ("卫戍协议三期", 12, False),
    ("卫戍协议3", 12, False),
    ("明日方舟自走棋", 10, False),
    ("假想敌", 15, True),
    ("帝国余晖", 10, False),
    ("冰锁", 10, False),
    ("矩兽", 10, False),
    ("电表倒转", 15, True),
    ("二本叙", 10, False),
    ("四合院", 10, False),
    # All 10 core bonds
    ("叙拉古", 20, True),
    ("谢拉格", 15, True),
    ("阿戈尔", 15, True),
    ("卡西米尔", 15, True),
    ("萨尔贡", 15, True),
    ("维多利亚", 18, True),
    ("莱塔尼亚", 18, True),
    ("乌萨斯", 18, True),
    ("伊比利亚", 18, True),
    ("大炎", 15, True),
    # Secondary bonds
    ("精准", 12, False),
    ("远见", 12, False),
    ("灵巧", 12, False),
    ("坚守", 10, False),
    ("助力", 10, False),
    ("迅捷", 10, False),
    ("奇迹", 10, False),
    ("投资人", 10, False),
    ("突袭", 10, False),
    ("不屈", 10, False),
    ("聚合", 10, False),
    ("奥术", 12, False),
    # Popular Season 3 leaders & meta carry ops
    ("铃兰", 15, True),
    ("贾维", 12, True),
    ("昆图斯", 12, True),
    ("复奏", 12, True),
    ("坚雷", 12, True),
    ("苏苏洛", 12, True),
    ("裁度", 12, True),
    ("巫恋", 12, True),
    ("歌蕾蒂娅", 12, True),
    ("百炼嘉维尔", 10, False),
    ("变形者集群", 12, True),
    ("变形者", 10, False),
    ("追随者", 12, True),
    ("杰西卡", 12, True),
    ("玛恩纳", 10, False),
    ("森蚺", 10, False),
    ("鸭爵", 10, False),
    ("小贾斯汀", 10, False),
    ("信仰搅拌机", 10, False),
    ("引星棘刺", 10, False),
    ("怒潮凛冬", 10, False),
    ("车尔尼", 10, False),
    ("望", 10, False),
    ("莫菲丝", 12, True),
    ("逻各斯", 12, True),
    ("维什戴尔", 12, True),
    ("圣聆初雪", 10, True),
    ("凛御银灰", 10, True),
    ("荒芜拉普兰德", 10, True),
    ("大丑", 12, True),
    # Additional Season 3 leaders, meta operators & slang tags (zero-412!)
    ("阿米娅", 10, False),
    ("歌利亚", 8, False),
    ("大帝", 8, False),
    ("风丸", 8, False),
    ("妮芙", 8, False),
    ("但书", 8, False),
    ("大嘴莫布", 8, False),
    ("华法琳", 8, False),
    ("桑葚", 8, False),
    ("奥达", 8, False),
    ("老鲤", 8, False),
    ("缪尔赛思", 10, False),
    ("坎诺特", 8, False),
    ("琳琅诗怀雅", 8, False),
    ("雅拉", 8, False),
    ("渡桥", 8, False),
    ("布丁", 8, False),
    ("拜松", 10, False),
    ("杜遥夜", 8, False),
    ("娜仁图亚", 10, False),
    ("佩佩", 10, False),
    ("洛洛", 8, False),
    ("哈洛德", 8, False),
    ("克莱门莎", 8, False),
    ("焰尾", 8, False),
    ("耶拉", 8, False),
    ("休露丝", 8, False),
    ("调和", 8, False),
    ("协防干员", 8, False),
    ("独行", 8, False),
    ("绝技", 8, False),
    ("军丑", 10, True),
    ("酒神", 10, True),
    ("云迹", 10, True),
    ("塞雷娅", 10, True),
    ("雷缪安", 10, True),
    ("仇白", 10, True),
    ("烛煌", 10, True),
    ("余", 10, True),
    ("乌尔比安", 10, True),
    ("拉普兰德", 10, True),
    ("灵知", 8, False),
    ("幽灵鲨", 8, False),
    ("新约能天使", 10, True),
    ("卫戍协议攻略", 12, True),
    ("萨米的意志", 8, False),
    ("盐风主教", 8, False),
    ("播报", 8, False),
    ("走地", 10, False),
]

# Targeted WBI searches specifically designed for Season 3 (Nov 09 - Dec 01):
# click / stow / dm / totalrank surface Nov 09 - Dec 01 full-match videos & collections on pages 1-4!
S3_SEARCH_PLAN: list[tuple[str, str, int, int]] = [
    ("卫戍协议 终极模拟", "click", 3, 4),
    ("卫戍协议 终极模拟", "click", 4, 4),
    ("卫戍协议 终极模拟", "stow", 3, 3),
    ("卫戍协议 规程 终极", "click", 3, 4),
    ("卫戍协议 规程 终极", "click", 4, 3),
    ("卫戍协议 规程", "click", 3, 4),
    ("卫戍协议 规程", "click", 4, 4),
    ("卫戍协议 规程", "stow", 3, 3),
    ("卫戍协议 规程", "dm", 3, 3),
    ("卫戍协议 四人终极", "click", 3, 3),
    ("卫戍协议 4人终极", "click", 3, 4),
    ("卫戍协议 终极", "click", 3, 4),
    ("卫戍协议 终极", "click", 4, 4),
    ("卫戍协议 终极", "dm", 3, 3),
    ("卫戍协议 终极 合集", "click", 4, 3),
    ("卫戍协议 规程 合集", "click", 4, 3),
    ("卫戍协议 假想敌", "click", 3, 3),
    ("卫戍协议 联机 终极", "click", 3, 3),
    ("卫戍协议 野排 终极", "click", 3, 3),
    ("卫戍协议 实况", "click", 3, 3),
    ("卫戍协议 录播", "click", 4, 3),
    ("卫戍协议 乌萨斯", "click", 3, 2),
    ("卫戍协议 伊比利亚", "click", 3, 2),
    ("卫戍协议 莱塔尼亚", "click", 3, 2),
]


def load_existing_and_qc(manifest_all_path: Path, extracted_dir: Path) -> dict[str, Any]:
    existing_ids: set[str] = set()
    existing_bp: set[tuple[str, int]] = set()
    existing_bvs: set[str] = set()
    by_id: dict[str, dict[str, Any]] = {}
    up_to_mid: dict[str, int] = {}

    if manifest_all_path.exists():
        for line in manifest_all_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            mid_id = r["match_id"]
            bv = r["bvid"]
            pg = int(r.get("page") or 1)
            existing_ids.add(mid_id)
            existing_bp.add((bv, pg))
            existing_bvs.add(bv)
            by_id[mid_id] = r
            if r.get("uploader") and r.get("uploader_mid"):
                up_to_mid[r["uploader"]] = int(r["uploader_mid"])

    up_stats: dict[str, dict[str, Any]] = collections.defaultdict(
        lambda: {
            "acc": 0,
            "rej": 0,
            "mid": None,
            "acc_bvs": [],
            "themes": collections.Counter(),
            "dark_or_calib_rej": 0,
        }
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
            th = str(q.get("ui_theme") or "")
            if th:
                st["themes"][th] += 1
            if q.get("accepted"):
                st["acc"] += 1
                if m.get("bvid") and m["bvid"] not in st["acc_bvs"]:
                    st["acc_bvs"].append(m["bvid"])
            else:
                st["rej"] += 1
                reasons_str = " ".join(str(x) for x in (q.get("reject_reasons") or []))
                if th in ("ursus", "dark") or "low_slot_match_rate" in reasons_str or "calib_failed" in reasons_str:
                    st["dark_or_calib_rej"] += 1

    known_accepted = {u: st for u, st in up_stats.items() if st["acc"] >= 1}
    known_dark_or_rejected = {
        u
        for u, st in up_stats.items()
        if st["acc"] == 0 and (st["rej"] >= 2 or st["dark_or_calib_rej"] >= 1)
    }

    return {
        "existing_ids": existing_ids,
        "existing_bp": existing_bp,
        "existing_bvs": existing_bvs,
        "known_accepted": known_accepted,
        "known_dark_or_rejected": known_dark_or_rejected,
        "up_stats": up_stats,
        "up_to_mid": up_to_mid,
    }


def is_s3_candidate_bv(
    title: str,
    desc: str,
    tag: str,
    pubdate: int,
    uploader: str,
    total_dur: int,
    known_accepted: dict[str, Any],
    from_known_season: bool = False,
) -> tuple[bool, str, bool]:
    if OTHER_ARKNIGHTS_MODE_RE.search(title):
        return False, "reject_other_mode", False
    if S3_TITLE_EXCLUDE_RE.search(title):
        return False, "reject_title_exclude", False

    combined = f"{title} {desc} {tag}"
    if not from_known_season and not has_autochess_context(title, desc, ""):
        if not (AUTOCHESS_CORE_RE.search(tag) and not OTHER_ARKNIGHTS_MODE_RE.search(combined)):
            return False, "reject_offtopic", False

    has_abyss_title = bool(ABYSS_STRONG_RE.search(title))
    has_abyss_any = bool(ABYSS_STRONG_RE.search(combined))

    if not has_abyss_title and re.search(
        r"绝境模拟|绝境难度|险境模拟|规程20|单人模拟|单人终极|进阶模拟|标准模拟|单人N20|N20单人|卫戍协议[：:·\s]*盟约",
        combined,
        re.IGNORECASE,
    ):
        return False, "reject_desc_non_abyss", False

    if total_dur < 1200:
        return False, "reject_too_short", False

    is_comm = bool(S3_COMMENTARY_RE.search(title))
    if is_comm and total_dur < 2100:
        return False, "reject_short_guide", True

    # Launch week (Nov 09 - Nov 15): accept Abyss/4P signals, known creators, OR full-match length (30m+) non-guide gameplay
    if pubdate < NOV16_TS:
        if has_abyss_title or (has_abyss_any and COOP4_SIGNAL_RE.search(combined)):
            return True, "high", is_comm
        if "终极模拟" in tag or "假想敌" in title or uploader in known_accepted or uploader in KNOWN_ABYSS_UPLOADERS:
            return True, "medium", is_comm
        if not is_comm and total_dur >= 1800 and (has_autochess_context(title, desc, "") or AUTOCHESS_CORE_RE.search(tag)):
            return True, "medium", False
        return False, "reject_early_week_no_abyss", is_comm

    # Nov 16 - Dec 01 (full Season 3 Abyss era)
    if has_abyss_title:
        return True, "high", is_comm
    if from_known_season and total_dur >= 1500:
        return True, "high", is_comm
    if has_abyss_any and COOP4_SIGNAL_RE.search(combined):
        return True, "high", is_comm
    if (uploader in KNOWN_ABYSS_UPLOADERS or uploader in known_accepted) and total_dur >= 1500:
        return True, "high" if not is_comm else "medium", is_comm
    if has_abyss_any:
        return True, "medium", is_comm
    if total_dur >= 1200 and (has_autochess_context(title, desc, "") or AUTOCHESS_CORE_RE.search(tag)):
        return True, "medium", is_comm
    return False, "reject_no_abyss_signal", is_comm


def interleave_bucket(entries: list[dict[str, Any]], max_per_uploader: int) -> list[dict[str, Any]]:
    def quality_key(e: dict[str, Any]) -> tuple[Any, ...]:
        ar_ok = 1 if e.get("aspect_ratio_group") in ("16:9", "ultrawide_20:9+") else 0
        ar_169 = 1 if e.get("aspect_ratio_group") == "16:9" else 0
        conf = 2 if e.get("abyss_confidence") == "high" else 1
        post_nov16 = 1 if e.get("pubdate", 0) >= NOV16_TS else 0
        no_dm = 1 if not e.get("has_burned_danmaku") else 0
        no_comm = 1 if not e.get("has_commentary_hint") else 0
        no_mod = 1 if not e.get("band_modifies_shop") else 0
        has_band = 1 if e.get("band_hint_id") else 0
        return (-no_comm, -conf, -no_dm, -ar_ok, -ar_169, -post_nov16, -no_mod, -has_band, -e.get("pubdate", 0), e.get("match_id", ""))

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
            nxt_round = []
            for dq in band_deques:
                if len(up_seq) >= max_per_uploader:
                    break
                up_seq.append(dq.popleft())
                if dq:
                    nxt_round.append(dq)
            band_deques = nxt_round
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
    parser = argparse.ArgumentParser(description="Discover Season 3 (v3_1, Nov 09 - Dec 01) 4P Abyss VODs.")
    parser.add_argument("--min-date", default=DEFAULT_MIN_DATE, help="Inclusive start date YYYY-MM-DD (UTC+8)")
    parser.add_argument("--max-date-excl", default=DEFAULT_MAX_DATE_EXCL, help="Exclusive end date YYYY-MM-DD (UTC+8)")
    parser.add_argument("--min-dur", type=int, default=1200)
    parser.add_argument("--max-dur", type=int, default=4800)
    parser.add_argument("--manifest-existing", type=Path, default=STUDY_DIR / "manifest_all.jsonl")
    parser.add_argument("--extracted-dir", type=Path, default=STUDY_DIR / "pipeline_run" / "extracted")
    parser.add_argument("--out", type=Path, default=STUDY_DIR / "manifest_s3_v31.jsonl")
    parser.add_argument("--bands-json", type=Path, default=DEFAULT_BANDS_JSON)
    parser.add_argument("--search-delay", type=float, default=1.25)
    parser.add_argument("--api-delay", type=float, default=0.06)
    parser.add_argument("--max-search-calls", type=int, default=65)
    parser.add_argument("--max-bfs-nodes", type=int, default=1500)
    parser.add_argument("--max-uploader-scans", type=int, default=350)
    parser.add_argument("--cap-accepted-up", type=int, default=45, help="Max matches per known_accepted uploader")
    parser.add_argument("--cap-untested-up", type=int, default=25, help="Max matches per untested uploader")
    parser.add_argument("--cap-rejected-up", type=int, default=15, help="Max matches per known_dark_or_rejected uploader")
    args = parser.parse_args()

    dt_min = datetime.datetime.strptime(args.min_date, "%Y-%m-%d").replace(tzinfo=TZ_CN)
    dt_max = datetime.datetime.strptime(args.max_date_excl, "%Y-%m-%d").replace(tzinfo=TZ_CN)
    min_pubdate = int(dt_min.timestamp())
    max_pubdate_excl = int(dt_max.timestamp())
    print(
        f"[info] Season 3 v3_1 window: {args.min_date} ({min_pubdate}) <= pubdate < {args.max_date_excl} ({max_pubdate_excl})",
        flush=True,
    )

    ex = load_existing_and_qc(args.manifest_existing, args.extracted_dir)
    existing_ids: set[str] = ex["existing_ids"]
    existing_bp: set[tuple[str, int]] = ex["existing_bp"]
    known_accepted: dict[str, dict[str, Any]] = ex["known_accepted"]
    known_dark_or_rejected: set[str] = ex["known_dark_or_rejected"]
    up_stats: dict[str, dict[str, Any]] = ex["up_stats"]
    up_to_mid: dict[str, int] = ex["up_to_mid"]

    print(
        f"[info] Existing manifest_all: {len(existing_ids)} matches | "
        f"known_accepted uploaders: {len(known_accepted)} | "
        f"known_dark_or_rejected uploaders: {len(known_dark_or_rejected)}",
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
    mids_scanned: set[int] = set()

    def enqueue_bfs(bvid: str, is_bridge: bool = False) -> None:
        if not bvid or bvid in enqueued_bfs:
            return
        enqueued_bfs.add(bvid)
        if is_bridge:
            bridge_queue.append(bvid)
        else:
            primary_queue.append(bvid)

    def in_window(pd: int) -> bool:
        return min_pubdate <= pd < max_pubdate_excl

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
        if not bvid or not in_window(pubdate):
            return
        up_clean = (uploader or "").strip()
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

    def scan_uploader_space(mid: int, up_name: str, is_priority_up: bool) -> int:
        if not mid or mid in mids_scanned:
            return 0
        mids_scanned.add(mid)
        added = 0
        try:
            seasons_list, series_list = client.get_seasons_series_list(mid)
        except Exception:
            return 0

        for s in seasons_list:
            meta = s.get("meta") or {}
            sid = int(meta.get("season_id") or 0)
            sname = meta.get("name") or ""
            total_eps = int(meta.get("total") or 0)
            if not sid or sid in seasons_seen or SEASON_SKIP_RE.search(sname):
                continue
            if not is_priority_up and not SEASON_RELEVANT_RE.search(sname):
                continue
            seasons_seen.add(sid)
            max_pg = 2 if total_eps > 100 else 1
            for pg in range(1, max_pg + 1):
                url = (
                    "https://api.bilibili.com/x/polymer/web-space/seasons_archives_list"
                    f"?mid={mid}&season_id={sid}&sort_reverse=true&page_num={pg}&page_size=100"
                )
                try:
                    res = client.get_json(url, use_cookie=False, is_search=False)
                    arcs = (res.get("data") or {}).get("archives") or []
                except Exception:
                    break
                if not arcs:
                    break
                for a in arcs:
                    abv = a.get("bvid") or ""
                    apd = int(a.get("pubdate") or 0)
                    adur = int(a.get("duration") or 0)
                    atitle = a.get("title") or ""
                    if not abv or not in_window(apd) or adur < args.min_dur:
                        continue
                    if OTHER_ARKNIGHTS_MODE_RE.search(atitle):
                        continue
                    if not (has_autochess_context(atitle, "", sname) or re.search(r"卫戍|规程|终极", sname)):
                        continue
                    if abv not in raw_bvs:
                        added += 1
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
                        source=f"s3_season:{sname[:18]}",
                        from_known_season=(up_name in known_accepted or up_name in KNOWN_ABYSS_UPLOADERS),
                        should_bfs=(not S3_TITLE_EXCLUDE_RE.search(atitle) and up_name not in known_dark_or_rejected),
                    )
                if min(int(a.get("pubdate") or 0) for a in arcs) < min_pubdate:
                    break

        for s in series_list:
            meta = s.get("meta") or {}
            sid = int(meta.get("series_id") or 0)
            sname = meta.get("name") or ""
            if not sid or sid in series_seen or SEASON_SKIP_RE.search(sname):
                continue
            if not is_priority_up and not SEASON_RELEVANT_RE.search(sname):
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
                if not abv or not in_window(apd) or adur < args.min_dur or OTHER_ARKNIGHTS_MODE_RE.search(atitle):
                    continue
                if not (has_autochess_context(atitle, a.get("desc") or "", sname) or re.search(r"卫戍|规程|终极", sname)):
                    continue
                if abv not in raw_bvs:
                    added += 1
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
                    source=f"s3_series:{sname[:18]}",
                    from_known_season=(up_name in known_accepted or up_name in KNOWN_ABYSS_UPLOADERS),
                    should_bfs=(not S3_TITLE_EXCLUDE_RE.search(atitle) and up_name not in known_dark_or_rejected),
                )
        return added

    # ---- Engine 1: Scan seasons/series of ALL 62+ known_accepted uploaders FIRST, then Wave 1 untested uploaders ----
    e1_acc = 0
    for up_name, st in sorted(known_accepted.items(), key=lambda kv: (-kv[1]["acc"], kv[0])):
        mid = st.get("mid") or up_to_mid.get(up_name)
        if mid:
            e1_acc += scan_uploader_space(int(mid), up_name, is_priority_up=True)

    e1_other = 0
    for up_name, mid in sorted(up_to_mid.items()):
        if up_name in known_accepted or up_name in known_dark_or_rejected:
            continue
        e1_other += scan_uploader_space(int(mid), up_name, is_priority_up=False)

    print(
        f"[info] Engine 1 (Wave 1 uploaders' seasons/series): +{e1_acc} from known_accepted, +{e1_other} from untested ({len(raw_bvs)} total)",
        flush=True,
    )

    # ---- Engine 2: Zero-412 Direct Tag Firehose across 75+ Season 3 tags (detail + top) ----
    e2_new = 0
    tag_pages = 0
    for tag_name, max_pages, do_top in S3_TAGS:
        try:
            tid = client.get_tag_id(tag_name)
        except Exception:
            tid = None
        if not tid:
            continue
        is_core = tag_name in (
            "卫戍协议：规程", "终极模拟", "卫戍协议规程", "卫戍协议·规程", "明日方舟卫戍协议",
            "卫戍", "卫戍协议", "卫戍协议实况", "卫戍协议录播", "卫戍协议野排",
            "卫戍协议联机", "卫戍协议终极", "卫戍协议第三期", "卫戍协议三期", "卫戍协议3", "明日方舟自走棋",
        )
        if do_top:
            for pn in range(1, 11):
                try:
                    arcs = client.get_tag_top_page(tid, pn=pn, ps=50)
                except Exception:
                    break
                if not arcs:
                    break
                tag_pages += 1
                for a in arcs:
                    pd = int(a.get("pubdate") or 0)
                    if not in_window(pd):
                        continue
                    bvid = a.get("bvid") or ""
                    title = strip_html(a.get("title") or "")
                    desc = strip_html(a.get("desc") or "")
                    dur = int(a.get("duration") or 0)
                    if not bvid or dur < 120 or OTHER_ARKNIGHTS_MODE_RE.search(title):
                        continue
                    if not is_core and not has_autochess_context(title, desc, ""):
                        continue
                    is_full = dur >= args.min_dur and not S3_TITLE_EXCLUDE_RE.search(title)
                    if bvid not in raw_bvs and dur >= args.min_dur:
                        e2_new += 1
                    register_bv(
                        bvid=bvid,
                        pubdate=pd,
                        title=title,
                        desc=desc,
                        tag=tag_name if is_core else (a.get("tname") or ""),
                        total_dur=dur,
                        uploader=(a.get("owner") or {}).get("name", ""),
                        uploader_mid=(a.get("owner") or {}).get("mid"),
                        play=int((a.get("stat") or {}).get("view") or 0),
                        source=f"s3_tagtop:{tag_name}",
                        should_bfs=is_full,
                        is_bridge=not is_full,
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
                if not in_window(pd):
                    continue
                bvid = a.get("bvid") or ""
                title = strip_html(a.get("title") or "")
                desc = strip_html(a.get("desc") or "")
                dur = int(a.get("duration") or 0)
                if not bvid or dur < 120 or OTHER_ARKNIGHTS_MODE_RE.search(title):
                    continue
                if not is_core and not has_autochess_context(title, desc, ""):
                    continue
                is_full = dur >= args.min_dur and not S3_TITLE_EXCLUDE_RE.search(title)
                if bvid not in raw_bvs and dur >= args.min_dur:
                    e2_new += 1
                register_bv(
                    bvid=bvid,
                    pubdate=pd,
                    title=title,
                    desc=desc,
                    tag=tag_name if is_core else (a.get("tname") or ""),
                    total_dur=dur,
                    uploader=(a.get("owner") or {}).get("name", ""),
                    uploader_mid=(a.get("owner") or {}).get("mid"),
                    play=int((a.get("stat") or {}).get("view") or 0),
                    source=f"s3_tag:{tag_name}",
                    should_bfs=is_full,
                    is_bridge=not is_full,
                )
            if oldest_pd is not None and oldest_pd < min_pubdate:
                break

    print(
        f"[info] Engine 2 (Tag Firehose, {tag_pages} pages): +{e2_new} >=20m BVs ({len(raw_bvs)} total, {len(primary_queue)} BFS seeds)",
        flush=True,
    )

    # ---- Engine 3: Opportunistic WBI Search (click/stow/dm + accepted uploaders) ----
    search_calls = 0
    e3_new = 0
    # First search top 22 known_accepted uploaders (especially those without seasons)
    acc_search_ups = [
        up for up, st in sorted(known_accepted.items(), key=lambda kv: (-kv[1]["acc"], kv[0]))
    ][:22]
    for up_name in acc_search_ups:
        if client.search_blocked or search_calls >= min(25, args.max_search_calls // 2):
            break
        search_calls += 1
        try:
            items = client.search_videos(f"{up_name} 卫戍", order="pubdate", duration=0, page=1)
        except Exception:
            break
        for it in items:
            if (it.get("author") or "").strip() != up_name:
                continue
            pd = int(it.get("pubdate") or 0)
            if not in_window(pd):
                continue
            bvid = it.get("bvid") or ""
            title = strip_html(it.get("title") or "")
            desc = strip_html(it.get("description") or "")
            tag = strip_html(it.get("tag") or "")
            dur = parse_duration_str(it.get("duration"))
            if not bvid or dur < args.min_dur or OTHER_ARKNIGHTS_MODE_RE.search(title):
                continue
            if bvid not in raw_bvs:
                e3_new += 1
            register_bv(
                bvid=bvid,
                pubdate=pd,
                title=title,
                desc=desc,
                tag=tag,
                total_dur=dur,
                uploader=up_name,
                uploader_mid=it.get("mid"),
                play=int(it.get("play") or 0),
                source=f"s3_acc_search:{up_name}",
                should_bfs=(not S3_TITLE_EXCLUDE_RE.search(title)),
            )

    for kw, order, dur_b, max_p in S3_SEARCH_PLAN:
        if client.search_blocked or search_calls >= args.max_search_calls:
            break
        for pg in range(1, max_p + 1):
            if client.search_blocked or search_calls >= args.max_search_calls:
                break
            search_calls += 1
            try:
                items = client.search_videos(kw, order=order, duration=dur_b, page=pg)
            except Exception:
                break
            if not items:
                break
            for it in items:
                pd = int(it.get("pubdate") or 0)
                if not in_window(pd):
                    continue
                bvid = it.get("bvid") or ""
                title = strip_html(it.get("title") or "")
                desc = strip_html(it.get("description") or "")
                tag = strip_html(it.get("tag") or "")
                up = (it.get("author") or "").strip()
                dur = parse_duration_str(it.get("duration"))
                if not bvid or dur < args.min_dur or OTHER_ARKNIGHTS_MODE_RE.search(title):
                    continue
                if bvid not in raw_bvs:
                    e3_new += 1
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
                    source=f"s3_search:{kw}|{order}|d{dur_b}",
                    should_bfs=(not S3_TITLE_EXCLUDE_RE.search(title)),
                )

    print(
        f"[info] Engine 3 (WBI search, {search_calls} calls): +{e3_new} new BVs ({len(raw_bvs)} total, {len(primary_queue)} BFS seeds)",
        flush=True,
    )

    # Monotonically seed from any existing manifest_s3_v31.jsonl so prior discoveries are preserved + expanded
    prior_s3_bvs: list[str] = []
    if args.out.exists():
        try:
            for line in args.out.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    if obj.get("bvid"):
                        prior_s3_bvs.append(obj["bvid"])
        except Exception:
            pass
    for pbv in dict.fromkeys(prior_s3_bvs):
        enqueue_bfs(pbv, is_bridge=False)

    # ---- Engine 4: Deep Multi-Hop ViewDetail (View + ugc_season + Related) BFS ----
    # Also seed BFS with Wave 1 accepted BVs so their Related graphs pull Season 3 siblings!
    for st in known_accepted.values():
        for abv in st.get("acc_bvs", [])[:2]:
            enqueue_bfs(abv, is_bridge=True)

    related_checked: set[str] = set()
    bfs_expanded = 0
    bridge_expanded = 0
    e4_new = 0

    while (primary_queue or bridge_queue) and bfs_expanded < args.max_bfs_nodes:
        if primary_queue:
            bvid = primary_queue.popleft()
        else:
            bvid = bridge_queue.popleft()
            bridge_expanded += 1
        if bvid in related_checked:
            continue
        related_checked.add(bvid)
        bfs_expanded += 1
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
            if in_window(pd):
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
                    source="s3_view",
                )
            season = v.get("ugc_season")
            if season:
                sid = int(season.get("id") or 0)
                if sid and sid not in seasons_seen:
                    seasons_seen.add(sid)
                    stitle = season.get("title") or ""
                    if not SEASON_SKIP_RE.search(stitle):
                        is_known = (up in known_accepted or up in KNOWN_ABYSS_UPLOADERS) and bool(
                            SEASON_RELEVANT_RE.search(stitle)
                        )
                        ep_enq = 0
                        for sec in season.get("sections") or []:
                            for ep in sec.get("episodes") or []:
                                ep_bv = ep.get("bvid") or ""
                                arc = ep.get("arc") or {}
                                ep_pd = int(arc.get("pubdate") or 0)
                                ep_dur = int(arc.get("duration") or (ep.get("page") or {}).get("duration") or 0)
                                ep_title = ep.get("title") or arc.get("title") or ""
                                if not ep_bv or not in_window(ep_pd) or ep_dur < args.min_dur:
                                    continue
                                if OTHER_ARKNIGHTS_MODE_RE.search(ep_title):
                                    continue
                                if not is_known and not has_autochess_context(ep_title, arc.get("desc") or "", stitle):
                                    continue
                                if ep_bv not in raw_bvs:
                                    e4_new += 1
                                do_bfs = ep_enq < 3 and not S3_TITLE_EXCLUDE_RE.search(ep_title)
                                if do_bfs:
                                    ep_enq += 1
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
                                    source=f"s3_ugc_season:{stitle[:18]}",
                                    from_known_season=is_known,
                                    should_bfs=do_bfs,
                                )

        for r in rels:
            rbv = r.get("bvid") or ""
            rpd = int(r.get("pubdate") or 0)
            rdur = int(r.get("duration") or 0)
            rtitle = r.get("title") or ""
            rdesc = r.get("desc") or ""
            rtag = r.get("tname") or ""
            if not rbv or not in_window(rpd) or rdur < 120:
                continue
            if OTHER_ARKNIGHTS_MODE_RE.search(rtitle):
                continue
            if not has_autochess_context(rtitle, rdesc, rtag):
                continue
            is_full = rdur >= args.min_dur and not S3_TITLE_EXCLUDE_RE.search(rtitle)
            if is_full:
                if rbv not in raw_bvs:
                    e4_new += 1
                register_bv(
                    bvid=rbv,
                    pubdate=rpd,
                    title=rtitle,
                    desc=rdesc,
                    tag=rtag,
                    total_dur=rdur,
                    uploader=(r.get("owner") or {}).get("name", ""),
                    uploader_mid=(r.get("owner") or {}).get("mid"),
                    play=int((r.get("stat") or {}).get("view") or 0),
                    source=f"s3_related:{bvid}",
                    should_bfs=True,
                    is_bridge=False,
                )
            else:
                enqueue_bfs(rbv, is_bridge=True)

    print(
        f"[info] Engine 4 (BFS {bfs_expanded} nodes [{bridge_expanded} bridges], {len(seasons_seen)} seasons): +{e4_new} BVs ({len(raw_bvs)} total)",
        flush=True,
    )

    # Guarantee every prior_s3_bv is hydrated even if BFS hit max_bfs_nodes
    for pbv in dict.fromkeys(prior_s3_bvs):
        if pbv in raw_bvs:
            continue
        try:
            v = client.get_view(pbv)
        except Exception:
            v = {}
        if v:
            view_cache[pbv] = v
            pd = int(v.get("pubdate") or 0)
            if in_window(pd):
                register_bv(
                    bvid=pbv,
                    pubdate=pd,
                    title=v.get("title") or "",
                    desc=v.get("desc") or "",
                    tag=v.get("tname") or "",
                    total_dur=int(v.get("duration") or 0),
                    uploader=(v.get("owner") or {}).get("name", ""),
                    uploader_mid=(v.get("owner") or {}).get("mid"),
                    play=int((v.get("stat") or {}).get("view") or 0),
                    source="s3_prior_seed",
                )

    # ---- Engine 5: Scan seasons/series of newly discovered Season 3 uploaders ----
    s3_up_mids: dict[int, str] = {}
    for bv_info in raw_bvs.values():
        mid = bv_info.get("uploader_mid")
        up = bv_info["uploader"]
        if mid and int(mid) not in mids_scanned and bv_info["total_duration_sec"] >= args.min_dur:
            s3_up_mids[int(mid)] = up
    e5_new = 0
    for mid, up in list(s3_up_mids.items())[: args.max_uploader_scans]:
        e5_new += scan_uploader_space(mid, up, is_priority_up=(up in known_accepted))

    print(
        f"[info] Engine 5 (scanned {min(len(s3_up_mids), args.max_uploader_scans)} new S3 uploaders' spaces): +{e5_new} BVs ({len(raw_bvs)} total)",
        flush=True,
    )

    # ---- Filter candidate BVs ----
    kept_bvs: list[tuple[dict[str, Any], str, bool]] = []
    reject_reasons = collections.Counter()
    for bv_info in raw_bvs.values():
        keep, conf, is_comm = is_s3_candidate_bv(
            bv_info["title"],
            bv_info["description"],
            bv_info["tag"],
            bv_info["pubdate"],
            bv_info["uploader"],
            bv_info["total_duration_sec"],
            known_accepted=known_accepted,
            from_known_season=bv_info.get("from_known_season", False),
        )
        if not keep:
            reject_reasons[conf] += 1
            continue
        kept_bvs.append((bv_info, conf, is_comm))

    print(
        f"[info] Candidate S3 BVs after filtering: {len(kept_bvs)} / {len(raw_bvs)} (rejected: {dict(reject_reasons)})",
        flush=True,
    )

    # ---- Expand multi-part BVs via pagelist ----
    bucket_acc: list[dict[str, Any]] = []
    bucket_unt: list[dict[str, Any]] = []
    bucket_rej: list[dict[str, Any]] = []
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
            part_ctime = int(p.get("ctime") or 0)

            match_id = bvid if total_pages == 1 else f"{bvid}_p{page_num:02d}"
            if match_id in existing_ids or (bvid, page_num) in existing_bp:
                part_rejects["overlap_existing"] += 1
                continue
            # For multi-part collections started pre-12/02, skip parts uploaded on/after 12/02 (v3_1_1)!
            if total_pages > 1 and part_ctime >= max_pubdate_excl:
                part_rejects["part_post_1202"] += 1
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
            min_part_dur = 2100 if is_comm else args.min_dur
            if dur < min_part_dur:
                part_rejects["part_too_short"] += 1
                continue
            if dur > args.max_dur:
                part_rejects["part_too_long"] += 1
                continue
            if S3_PART_EXCLUDE_RE.search(part_name):
                part_rejects["part_title_exclude"] += 1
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

            url = (
                f"https://www.bilibili.com/video/{bvid}"
                if total_pages == 1
                else f"https://www.bilibili.com/video/{bvid}?p={page_num}"
            )
            up_name = bv_info["uploader"]
            if up_name in known_accepted:
                prior_status = "known_accepted"
            elif up_name in known_dark_or_rejected:
                prior_status = "known_dark_or_rejected"
            else:
                prior_status = "untested"
            w1_st = up_stats.get(up_name, {"acc": 0, "rej": 0})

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
                "part_ctime": part_ctime or None,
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
                "patch_era": "v3_1_pre1202" if (part_ctime or bv_info["pubdate"]) < 1796140800 else "v3_1_1_post1202",
                "pub_window": (
                    "s3_post1202"
                    if (part_ctime or bv_info["pubdate"]) >= 1796140800
                    else ("s3_nov16_dec01" if bv_info["pubdate"] >= NOV16_TS else "s3_nov09_nov15")
                ),
                "uploader_prior_status": prior_status,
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
            st_lbl = e["uploader_prior_status"]
            if st_lbl == "known_accepted":
                bucket_acc.append(e)
            elif st_lbl == "untested":
                bucket_unt.append(e)
            else:
                bucket_rej.append(e)

    seen_ids: set[str] = set()
    def dedup(lst: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for e in lst:
            if e["match_id"] not in seen_ids:
                seen_ids.add(e["match_id"])
                out.append(e)
        return out

    ord_acc = interleave_bucket(dedup(bucket_acc), max_per_uploader=args.cap_accepted_up)
    ord_unt = interleave_bucket(dedup(bucket_unt), max_per_uploader=args.cap_untested_up)
    ord_rej = interleave_bucket(dedup(bucket_rej), max_per_uploader=args.cap_rejected_up)

    final = ord_acc + ord_unt + ord_rej
    for idx, item in enumerate(final, 1):
        item["manifest_rank"] = idx

    # Safety assertions before atomic write
    assert args.out.resolve() != (STUDY_DIR / "manifest.jsonl").resolve()
    assert args.out.resolve() != (STUDY_DIR / "manifest_all.jsonl").resolve()
    assert all(e["match_id"] not in existing_ids for e in final)
    assert all(min_pubdate <= e["pubdate"] < max_pubdate_excl for e in final)
    assert all(args.min_dur <= e["duration_sec"] <= args.max_dur for e in final)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = args.out.with_suffix(args.out.suffix + ".tmp")
    with tmp_out.open("w", encoding="utf-8") as f:
        for e in final:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    tmp_out.replace(args.out)

    ups = collections.Counter(e["uploader"] for e in final)
    bands = collections.Counter(e["band_hint_name"] or "<unknown>" for e in final)
    status_cnt = collections.Counter(e["uploader_prior_status"] for e in final)
    win_cnt = collections.Counter(e["pub_window"] for e in final)
    confs = collections.Counter(e["abyss_confidence"] for e in final)
    ars = collections.Counter(e["aspect_ratio_group"] for e in final)
    mods = sum(1 for e in final if e["band_modifies_shop"])

    print(f"\n=== SEASON 3 (v3_1) DISCOVERY SUMMARY ===", flush=True)
    print(f"Manifest written: {args.out}")
    print(f"Total NEW Season 3 matches: {len(final)} ({sum(e['duration_sec'] for e in final)/3600:.1f} hours)")
    print(f"Part rejects: {dict(part_rejects)}")
    print(f"Uploader prior status split: {dict(status_cnt)}")
    print(f"Date window split: {dict(win_cnt)} (range: {min(e['upload_date'] for e in final) if final else ''}..{max(e['upload_date'] for e in final) if final else ''})")
    print(f"Distinct uploaders: {len(ups)} (known_accepted ups with S3 hits: {len({e['uploader'] for e in ord_acc})})")
    print(f"Distinct inferred leaders (excl. <unknown>): {len([k for k in bands if k != '<unknown>'])}")
    print(f"Confidence split: {dict(confs)}")
    print(f"Aspect ratio split: {dict(ars)}")
    print(f"band_modifies_shop=True: {mods} / {len(final)}")
    print("\nTop 25 Season 3 uploaders:")
    for up, c in ups.most_common(25):
        st_tag = "ACC" if up in known_accepted else ("REJ" if up in known_dark_or_rejected else "NEW")
        print(f"  [{st_tag}] {up:22s}: {c}")
    print("\nTop 20 inferred leaders:")
    for b, c in bands.most_common(20):
        print(f"  {b:16s}: {c}")
    print("\nFirst 25 entries (known_accepted block):")
    for e in final[:25]:
        st_tag = {"known_accepted": "ACC", "untested": "NEW", "known_dark_or_rejected": "REJ"}[e["uploader_prior_status"]]
        mod = " [SHOP_MOD]" if e["band_modifies_shop"] else ""
        print(
            f"  #{e['manifest_rank']:4d} [{st_tag}] {e['match_id']:17s} | {e['upload_date']} | "
            f"{e['duration_sec']//60:2d}m | {e['aspect_ratio_group']:15s} | {e['abyss_confidence']:6s} | "
            f"{str(e['band_hint_name'] or '?'):8s}{mod} | up={e['uploader'][:14]:14s} | "
            f"{(e['part_name'] if e['total_pages']>1 else e['title'])[:38]}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
