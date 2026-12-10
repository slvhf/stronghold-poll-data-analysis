#!/usr/bin/env python3
"""
Zero-manual-intervention Bilibili VOD discovery script for Stronghold Protocol
(act3autochess-v3_1_1 / CN 2.8.01, post-2026-12-02) 4-player Abyss (终极模拟) matches.

Uses direct anonymous public Bilibili HTTP APIs only (no proxy, no browser cookies):
- https://api.bilibili.com/x/frontend/finger/spi (anonymous guest buvid3/buvid4)
- https://api.bilibili.com/x/web-interface/search/type (opportunistic keyword search)
- https://api.bilibili.com/x/web-interface/view (metadata + ugc_season expansion)
- https://api.bilibili.com/x/web-interface/archive/related (multi-hop related-VOD graph BFS)
- https://api.bilibili.com/x/polymer/web-space/seasons_series_list (uploader collections/series)
- https://api.bilibili.com/x/polymer/web-space/seasons_archives_list (collection episodes)
- https://api.bilibili.com/x/series/archives (series episodes)
- https://api.bilibili.com/x/player/pagelist (multi-part expansion + dimension)
"""

from __future__ import annotations

import argparse
import collections
import datetime
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

WBI_MIXIN_TAB = [
    46, 47, 18, 2, 53, 8, 23, 32, 15, 50, 10, 31, 58, 3, 45, 35, 27, 43, 5, 49,
    33, 9, 42, 19, 29, 28, 14, 39, 12, 38, 41, 13, 37, 48, 7, 16, 24, 55, 40,
    61, 26, 17, 0, 1, 60, 51, 30, 4, 22, 25, 54, 21, 56, 59, 6, 63, 57, 62, 11,
    36, 20, 34, 44, 52,
]

TZ_CN = datetime.timezone(datetime.timedelta(hours=8))
# 2026-12-02 00:00:00 UTC+8 = 1796140800 (CN 2.8.01 / act3autochess-v3_1_1 launch).
# NOTE: 1764604800 is 2025-12-02 (1 year earlier); always derive from YYYY-MM-DD in UTC+8!
DEFAULT_MIN_DATE = "2026-12-02"
DEFAULT_BANDS_JSON = Path(__file__).resolve().parents[2] / "data" / "game_spec" / "act3autochess-v3_1_1" / "bands.json"
DEFAULT_STUDY_DIR = Path(__file__).resolve().parents[2]

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

# Verified post-2026-12-02 seed BVs (downloaded files + multi-part Abyss collections + diverse uploaders)
# so discovery succeeds cleanly even when Bilibili rate-limits anonymous search/type (HTTP 412).
SEED_BVS = [
    "BV1mxkDz1EV7",  # 藍莓與黑巧_ (铃兰, 4P Abyss)
    "BV1fCkUzxEwX",  # GoKuRaKuJyouDou (追随者, 4P Abyss + ugc_season)
    "BV1saktzVEHM",  # GoKuRaKuJyouDou (追随者, 4P Abyss)
    "BV1FakWzZEaZ",  # 丶明久 (28-part 4P Abyss collection)
    "BV1BtC5zaENK",  # 柠檬味の小小猪 (巫恋, 4P Abyss + ugc_season)
    "BV1obCAzwE1u",  # 柠檬味の小小猪 (歌蒂, 4P Abyss)
    "BV1R4k4zoEUj",  # 深糖幻梦QAQ (14-part 4P Abyss collection)
    "BV1pakqzNEZj",  # 凯猫猫凯尔希 (5-part 4P Abyss collection)
    "BV1p8kqziEDd",  # chino_100001 (野排铃兰)
    "BV1bmkkzbE1M",  # 神秘萨科塔 (搅拌机野排)
    "BV1m1CGzGECF",  # 枫夜秋寒 (铃兰双80播报)
    "BV17MkzzbEMB",  # 可爱的信使 (终极萨谢)
    "BV1dxk4ztEjv",  # 逃生糕手澄闪喵 (复奏维终极)
    "BV1cU1rzDERU",  # 转瞬即逝Elapse (四人联动卫戍录播 5 parts)
]

# Stage A0: Direct public anonymous Bilibili tag firehose (x/tag/info + x/tag/detail + x/tag/top, zero WBI/412).
# (tag_name, max_pages) - each page returns 40 newest videos; stops early when oldest < min_date.
TAG_FIREHOSE_PLAN: list[tuple[str, int]] = [
    # Core Stronghold Protocol tags
    ("卫戍协议", 26),
    ("终极模拟", 12),
    ("卫戍协议：规程", 12),
    ("卫戍协议规程", 10),
    ("卫戍", 10),
    ("卫戍协议·规程", 6),
    ("明日方舟卫戍协议", 12),
    ("明日方舟自走棋", 6),
    ("卫戍协议实况", 6),
    ("卫戍协议录播", 6),
    ("卫戍协议野排", 6),
    ("卫戍协议联机", 6),
    ("卫戍协议第三期", 6),
    ("卫戍协议三期", 6),
    ("卫戍协议3", 6),
    ("假想敌", 8),
    ("帝国余晖", 6),
    ("冰锁", 6),
    ("矩兽", 6),
    ("电表倒转", 8),
    ("二本叙", 6),
    ("四合院", 6),
    # All 10 core bonds
    ("叙拉古", 10),
    ("谢拉格", 8),
    ("阿戈尔", 8),
    ("卡西米尔", 8),
    ("萨尔贡", 8),
    ("维多利亚", 8),
    ("莱塔尼亚", 8),
    ("乌萨斯", 8),
    ("伊比利亚", 8),
    ("大炎", 8),
    # All 16 secondary bonds
    ("精准", 6),
    ("远见", 6),
    ("灵巧", 6),
    ("坚守", 6),
    ("助力", 6),
    ("迅捷", 6),
    ("奇迹", 6),
    ("投资人", 6),
    ("突袭", 6),
    ("不屈", 6),
    ("调和", 5),
    ("协防干员", 5),
    ("独行", 5),
    ("绝技", 5),
    ("聚合", 6),
    ("奥术", 6),
    # Leaders (top + long-tail)
    ("铃兰", 8),
    ("贾维", 6),
    ("昆图斯", 6),
    ("复奏", 6),
    ("坚雷", 6),
    ("苏苏洛", 6),
    ("裁度", 6),
    ("巫恋", 6),
    ("歌蕾蒂娅", 6),
    ("百炼嘉维尔", 6),
    ("变形者集群", 6),
    ("变形者", 5),
    ("追随者", 6),
    ("追随者们", 5),
    ("小贾斯汀", 5),
    ("信仰搅拌机", 5),
    ("杰西卡", 5),
    ("玛恩纳", 5),
    ("缪尔赛思", 5),
    ("鸭爵", 5),
    ("休露丝", 5),
    ("耶拉", 5),
    ("洛洛", 5),
    ("哈洛德", 5),
    ("车尔尼", 5),
    ("怒潮凛冬", 5),
    ("引星棘刺", 5),
    ("杜遥夜", 5),
    ("佩佩", 5),
    ("娜仁图亚", 5),
    ("琳琅诗怀雅", 5),
    ("华法琳", 5),
    ("奥达", 5),
    ("老鲤", 5),
    ("森蚺", 5),
    ("大帝", 5),
    ("坎诺特", 5),
    ("布丁", 5),
    ("拜松", 5),
    ("焰尾", 5),
    ("风丸", 5),
    ("妮芙", 5),
    ("但书", 5),
    ("桑葚", 5),
    ("三船光平", 5),
    ("渡桥", 5),
    ("雅拉", 5),
    ("克莱门莎", 5),
]
TAG_TOP_SCAN_NAMES = ["卫戍协议", "终极模拟", "卫戍协议：规程", "明日方舟卫戍协议", "卫戍协议规程"]

# Stage A search plan (opportunistic WBI search):
# Targeted 2.8.01 mode / boss / bond / leader queries + broad chronological sweeps.
SEARCH_PLAN: list[tuple[str, str, int, int]] = [
    # Targeted Abyss / mode / coop / boss queries first
    ("卫戍协议 终极", "pubdate", 3, 10),
    ("卫戍协议 终极", "pubdate", 4, 6),
    ("卫戍协议 终极模拟", "pubdate", 3, 10),
    ("卫戍协议 终极模拟", "pubdate", 4, 6),
    ("卫戍协议 规程", "pubdate", 3, 10),
    ("卫戍协议 规程", "pubdate", 4, 6),
    ("卫戍协议 4人", "pubdate", 3, 8),
    ("卫戍协议 四人", "pubdate", 3, 6),
    ("卫戍协议 野排", "pubdate", 3, 8),
    ("卫戍协议 联机", "pubdate", 3, 8),
    ("卫戍协议 联机", "pubdate", 4, 5),
    ("卫戍协议 假想敌", "pubdate", 3, 8),
    ("卫戍协议 帝国余晖", "pubdate", 3, 5),
    ("卫戍协议 冰锁", "pubdate", 3, 5),
    ("卫戍协议 播报", "pubdate", 3, 6),
    ("卫戍协议 录播", "pubdate", 4, 6),
    ("卫戍协议 实况", "pubdate", 3, 6),
    ("卫戍协议 合集", "pubdate", 4, 6),
    ("明日方舟 终极模拟", "pubdate", 3, 8),
    ("明日方舟 终极模拟", "pubdate", 4, 5),
    ("明日方舟 规程", "pubdate", 3, 8),
    ("明日方舟 规程", "pubdate", 4, 5),
    ("明日方舟 假想敌", "pubdate", 3, 6),
    ("卫戍协议 铃兰", "pubdate", 3, 6),
    ("卫戍协议 贾维", "pubdate", 3, 6),
    ("卫戍协议 昆图斯", "pubdate", 3, 6),
    ("卫戍协议 复奏", "pubdate", 3, 6),
    ("卫戍协议 坚雷", "pubdate", 3, 6),
    ("卫戍协议 维多利亚", "pubdate", 3, 5),
    ("卫戍协议 叙拉古", "pubdate", 3, 6),
    ("卫戍协议 莱塔尼亚", "pubdate", 3, 5),
    ("卫戍协议 大炎", "pubdate", 3, 5),
    ("卫戍协议 乌萨斯", "pubdate", 3, 5),
    ("卫戍协议 阿戈尔", "pubdate", 3, 5),
    ("卫戍协议 伊比利亚", "pubdate", 3, 5),
    ("卫戍协议 谢拉格", "pubdate", 3, 5),
    ("卫戍协议 卡西米尔", "pubdate", 3, 5),
    ("卫戍协议 萨尔贡", "pubdate", 3, 5),
    ("卫戍协议", "pubdate", 3, 15),
    ("卫戍协议", "pubdate", 4, 8),
    ("卫戍", "pubdate", 3, 15),
    ("卫戍", "pubdate", 4, 8),
]

# Leaders whose band effect directly alters shop roll odds, replaces shop slots,
# injects a shop-pick modal, or modifies refresh economics (plus user-specified flags).
SHOP_MODIFYING_BANDS: dict[str, str] = {
    "band_siracusa": "refresh_gold_refund (裁度)",
    "band_treasure": "flagged_special_band (寻宝人)",
    "band_support": "roll_override_higher_tier (雅拉)",
    "band_high": "roll_override_deployed_prefer (渡桥)",
    "band_yan": "roll_override_yan_prefer (杜遥夜)",
    "band_pepe": "roll_override_sargon_prefer (佩佩)",
    "band_transfer": "slot_replace_same_tier (风丸)",
    "band_iberia": "slot_replace_iberia (引星棘刺)",
    "band_substitute": "slot_swap_on_starter_sell (巫恋)",
    "band_equipment": "slot_replace_and_modal_equip (Mechanist)",
    "band_jesica": "shop_modal_paging_module (杰西卡)",
    "band_fang": "shop_modal_beacon (芬)",
    "band_random": "random_command_can_roll_shop_mod (追随者们)",
}

BAND_ALIASES: dict[str, str] = {
    "追随者": "band_random",
    "追随者们": "band_random",
    "变形者": "band_damaztic",
    "变形者集群": "band_damaztic",
    "大变": "band_damaztic",
    "歌蒂": "band_egir",
    "歌蕾蒂娅": "band_egir",
    "百嘉": "band_survive",
    "嘉维尔": "band_survive",
    "百炼嘉维尔": "band_survive",
    "小贾": "band_fund",
    "贾斯汀": "band_fund",
    "小贾斯汀": "band_fund",
    "搅拌机": "band_protect",
    "信仰搅拌机": "band_protect",
    "大嘴": "band_evolve",
    "莫布": "band_evolve",
    "大嘴莫布": "band_evolve",
    "缪缪": "band_upgrade",
    "缪尔赛思": "band_upgrade",
    "凛冬": "band_ursus",
    "怒潮": "band_ursus",
    "怒潮凛冬": "band_ursus",
    "棘刺": "band_iberia",
    "引星": "band_iberia",
    "引星棘刺": "band_iberia",
    "诗怀雅": "band_rich",
    "琳琅诗怀雅": "band_rich",
    "伊奥莱塔": "band_ioleta",
    "罗素": "band_ioleta",
    "三船": "band_sell",
    "三船光平": "band_sell",
    "机械师": "band_equipment",
    "图亚": "band_sargon",
    "娜仁图亚": "band_sargon",
    "老玛": "band_mlynar",
    "牢玛": "band_mlynar",
    "叔叔": "band_mlynar",
    "玛恩纳": "band_mlynar",
    "杜遥夜": "band_yan",
    "遥夜": "band_yan",
    "铁皮": "band_mech",
    "暴躁铁皮": "band_mech",
    "铃兰队": "band_gain",
    "巫恋队": "band_substitute",
    "昆图斯队": "band_mess",
    "贾维队": "band_bond",
    "复奏队": "band_bonus",
    "坚雷队": "band_limit",
    "神民": "__custom_shenmin__",
}

KNOWN_ABYSS_UPLOADERS = {
    "丶明久",
    "GoKuRaKuJyouDou",
    "柠檬味の小小猪",
    "藍莓與黑巧_",
    "深糖幻梦QAQ",
    "凯猫猫凯尔希",
}

OTHER_ARKNIGHTS_MODE_RE = re.compile(
    r"肉鸽|集成战略|界园|萨卡兹|水月|傀影|探索者|危机合约|生息演算|保全派驻|引航者|矢量突破|剿灭作战|挂机作业|摆完挂机|抄作业|SideStory|故事集|剧情解析|抽卡|寻访|模组测评|终末地|鸣潮|三角洲|无畏契约|冠位战|崩铁|原神|"
    r"估价|验机|看机|iPhone|苹果折叠|数码|售后纠纷|葛小强|冠军厨|最差一届|最差的一届|直播带货|开箱评测",
    re.IGNORECASE,
)

TITLE_EXCLUDE_PATTERNS = [
    r"单人",
    r"单排",
    r"规程\s*20",
    r"N\s*(?:1[0-9]|20)",
    r"20\s*层",
    r"绝境",
    r"进阶模拟",
    r"标准模拟",
    r"双人",
    r"2人",
    r"二人",
    r"三人",
    r"3人",
    r"多人变单人",
    r"变单人",
    r"旁观版",
    r"11\.(?:1\d|2\d|30)",
    r"攻略",
    r"教学",
    r"教程",
    r"保姆级",
    r"一图流",
    r"ppt",
    r"强度榜",
    r"梯度榜",
    r"排行",
    r"测评",
    r"杂谈",
    r"速通剪辑",
    r"集锦",
    r"切片",
    r"高光",
    r"鬼畜",
    r"二创",
    r"整活剪辑",
    r"配队推荐",
    r"阵容推荐",
    r"从零精通",
    r"从基础到进阶",
    r"新手入门",
    r"机制解析",
    r"终端测试",
    r"盘点",
    r"纯享剪辑",
    r"整活向",
    r"由夯到拉",
    r"从夯到拉",
    r"全讲解",
    r"讲解",
    r"聊聊",
    r"浅谈",
    r"改进建议",
    r"卫戍现状",
    r"阵营强度",
    r"补丁前",
    r"热补丁后",
    r"版本更新前",
    r"更新前最后",
    r"削弱前",
    r"老版本",
    r"上版本",
    r"旧版本",
    r"水友复盘",
    r"复盘",
    r"评价.{0,8}策略",
    r"为什么大家",
    r"谁才是方舟最强",
    r"特种vs近卫",
]
TITLE_EXCLUDE_RE = re.compile("|".join(TITLE_EXCLUDE_PATTERNS), re.IGNORECASE)

PART_EXCLUDE_PATTERNS = [
    r"多人变单人",
    r"变单人",
    r"单人",
    r"单排",
    r"绝境",
    r"进阶",
    r"标准",
    r"规程\s*20",
    r"N\s*(?:1[0-9]|20)",
    r"双人",
    r"2人",
    r"3人",
    r"三人",
    r"教学",
    r"教程",
    r"攻略",
    r"集锦",
    r"切片",
    r"片头",
    r"总结",
    r"测试",
    r"杂谈",
    r"讲解",
    r"复盘",
    r"前瞻",
    r"开箱",
    r"聊天",
    r"朋友圈",
    r"英雄联盟",
    r"白银之城",
    r"最差的一届",
]
PART_EXCLUDE_RE = re.compile("|".join(PART_EXCLUDE_PATTERNS), re.IGNORECASE)
DANMAKU_RE = re.compile(r"带弹幕|附弹幕|弹幕版", re.IGNORECASE)

ABYSS_STRONG_RE = re.compile(
    r"终极模拟|四人终极|4人终极|联机终极|野排终极|终极野排|终极联机|终极实况|终极录播|终极通关|终极假想敌|终极",
    re.IGNORECASE,
)
COOP4_SIGNAL_RE = re.compile(
    r"四人|4人|联机|野排|四排|4排|组排|假想敌|队友|同盟|播报|双隐|隐藏|双80|80%|50%|帝国余晖|冰锁|茧|胄|铳|鳍|矩|合集|实战|实况|录播|录像|全局|回放|连胜|无漏",
    re.IGNORECASE,
)
AUTOCHESS_CORE_RE = re.compile(r"卫戍协议|卫戍|终极模拟|假想敌|盟约", re.IGNORECASE)
AUTOCHESS_BOND_RE = re.compile(
    r"叙拉古|谢拉格|阿戈尔|卡西米尔|萨尔贡|维多利亚|莱塔尼亚|乌萨斯|伊比利亚|大炎|精准|远见|灵巧|坚守|不屈|奇迹|投资人|协防|聚合|奥术|迅捷|调和|精灵奥|四合院|二本叙|走地叙|走地炎|走地维|铃兰队|复奏|裁度|昆图斯|追随者|歌蒂|巫恋|贾维|坚雷|搅拌机",
    re.IGNORECASE,
)
SEASON_RELEVANT_RE = re.compile(r"卫戍|规程|全局|回放|实况|录播|明日方舟|合集|终极|联机|自走棋|记录|卫|单局|pov|组排", re.IGNORECASE)
SEASON_SKIP_RE = re.compile(r"肉鸽|攻略|教学|简评|抽卡|终末地|鸣潮|三角洲|无畏契约|冠位战|环境速报|崩铁|原神|音乐|剧情", re.IGNORECASE)


def strip_html(text: str) -> str:
    return re.sub(r"<[^>]+>", "", text or "").strip()


def parse_duration_str(val: Any) -> int:
    if isinstance(val, (int, float)):
        return int(val)
    s = str(val or "").strip()
    if not s:
        return 0
    parts = [int(p) for p in s.split(":") if p.isdigit()]
    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    if len(parts) == 3:
        return parts[0] * 3600 + parts[1] * 60 + parts[2]
    return 0


def has_autochess_context(title: str, desc: str = "", tag: str = "") -> bool:
    if OTHER_ARKNIGHTS_MODE_RE.search(title):
        return False
    combined = f"{title} {desc} {tag}"
    if AUTOCHESS_CORE_RE.search(combined):
        return True
    hits = set(m.group(0) for m in AUTOCHESS_BOND_RE.finditer(title))
    return len(hits) >= 2


class BiliClient:
    def __init__(self, search_delay: float = 1.05, api_delay: float = 0.09):
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.search_delay = search_delay
        self.api_delay = api_delay
        self.cookie = ""
        self.wbi_mixin = ""
        self._last_search = 0.0
        self._last_api = 0.0
        self._search_count = 0
        self._consec_empty_p1 = 0
        self.search_blocked = False
        self.refresh_anon_session()

    def _throttle(self, is_search: bool) -> None:
        now = time.time()
        if is_search:
            dt = now - self._last_search
            if dt < self.search_delay:
                time.sleep(self.search_delay - dt)
            self._last_search = time.time()
        else:
            dt = now - self._last_api
            if dt < self.api_delay:
                time.sleep(self.api_delay - dt)
            self._last_api = time.time()

    def get_json(self, url: str, use_cookie: bool = False, is_search: bool = False, retries: int = 3) -> dict[str, Any]:
        for attempt in range(retries):
            self._throttle(is_search=is_search)
            headers = {
                "User-Agent": UA,
                "Referer": "https://www.bilibili.com/",
                "Accept": "application/json, text/plain, */*",
            }
            if use_cookie and self.cookie:
                headers["Cookie"] = self.cookie
            req = urllib.request.Request(url, headers=headers)
            try:
                with self.opener.open(req, timeout=18) as resp:
                    body = resp.read().decode("utf-8").strip()
                    return json.loads(body) if body else {}
            except urllib.error.HTTPError as e:
                if e.code in (412, 429):
                    if is_search:
                        if attempt + 1 < retries:
                            time.sleep(2.5 * (attempt + 1))
                            self.refresh_anon_session()
                            continue
                        self.search_blocked = True
                    elif attempt + 1 < retries:
                        time.sleep(2.0 * (attempt + 1))
                        continue
                raise
            except Exception:
                if attempt + 1 < retries:
                    time.sleep(1.0 * (attempt + 1))
                    continue
                raise
        return {}

    def refresh_anon_session(self) -> None:
        try:
            spi = self.get_json("https://api.bilibili.com/x/frontend/finger/spi", use_cookie=False, retries=2)
            data = spi.get("data") or {}
            b3 = data.get("b_3", "")
            b4 = data.get("b_4", "")
            if b3:
                self.cookie = f"buvid3={b3}; buvid4={b4}"
            nav = self.get_json("https://api.bilibili.com/x/web-interface/nav", use_cookie=True, retries=2)
            wbi_img = (nav.get("data") or {}).get("wbi_img") or {}
            img_key = wbi_img.get("img_url", "").rsplit("/", 1)[-1].split(".")[0]
            sub_key = wbi_img.get("sub_url", "").rsplit("/", 1)[-1].split(".")[0]
            orig = img_key + sub_key
            if len(orig) >= 64:
                self.wbi_mixin = "".join(orig[i] for i in WBI_MIXIN_TAB)[:32]
        except Exception as e:
            print(f"[warn] anon spi/nav session fetch failed: {e}", file=sys.stderr)

    def _wbi_sign(self, params: dict[str, Any]) -> str:
        p = dict(params)
        p["wts"] = int(time.time())
        clean = {
            k: "".join(c for c in str(v) if c not in "!'()*")
            for k, v in sorted(p.items())
        }
        q = urllib.parse.urlencode(clean)
        if self.wbi_mixin:
            clean["w_rid"] = hashlib.md5((q + self.wbi_mixin).encode("utf-8")).hexdigest()
            return urllib.parse.urlencode(clean)
        return q

    def search_videos(self, keyword: str, order: str, duration: int, page: int) -> list[dict[str, Any]]:
        if self.search_blocked:
            return []
        self._search_count += 1
        # Proactive cool-down + fresh anonymous SPI/WBI session every 32 search calls to avoid silent empty throttling
        if self._search_count > 1 and self._search_count % 32 == 1:
            time.sleep(8.0)
            self.refresh_anon_session()
        params: dict[str, Any] = {
            "search_type": "video",
            "keyword": keyword,
            "order": order,
            "page": page,
        }
        if duration:
            params["duration"] = duration
        for attempt in range(2):
            if self.wbi_mixin:
                url = "https://api.bilibili.com/x/web-interface/wbi/search/type?" + self._wbi_sign(params)
            else:
                url = "https://api.bilibili.com/x/web-interface/search/type?" + urllib.parse.urlencode(params)
            res = self.get_json(url, use_cookie=True, is_search=True, retries=2)
            if res.get("code") == 0:
                items = res.get("data", {}).get("result") or []
                if items:
                    self._consec_empty_p1 = 0
                    return items
                # On page 1 empty result, wait and refresh anonymous session once before declaring empty
                if page == 1 and attempt == 0:
                    time.sleep(6.0)
                    self.refresh_anon_session()
                    continue
                if page == 1:
                    self._consec_empty_p1 += 1
                    if self._consec_empty_p1 >= 4:
                        print("[warn] Search API returned 4 consecutive empty page-1 responses; pausing search and proceeding to BFS/space expansion.", flush=True)
                        self.search_blocked = True
                return []
            if res.get("code") in (-412, -352) and attempt == 0:
                time.sleep(10.0)
                self.refresh_anon_session()
                continue
            return []
        return []

    def get_view(self, bvid: str) -> dict[str, Any]:
        url = f"https://api.bilibili.com/x/web-interface/view?bvid={urllib.parse.quote(bvid)}"
        res = self.get_json(url, use_cookie=False, is_search=False)
        return res.get("data") or {}

    def get_view_detail(self, bvid: str) -> dict[str, Any]:
        """Single-call View + Tags + Related (2x fewer requests than view + related)."""
        url = f"https://api.bilibili.com/x/web-interface/view/detail?bvid={urllib.parse.quote(bvid)}"
        res = self.get_json(url, use_cookie=False, is_search=False)
        return res.get("data") or {}

    def get_tag_id(self, tag_name: str) -> int | None:
        url = "https://api.bilibili.com/x/tag/info?tag_name=" + urllib.parse.quote(tag_name)
        res = self.get_json(url, use_cookie=False, is_search=False)
        tid = (res.get("data") or {}).get("tag_id")
        return int(tid) if tid else None

    def get_tag_detail_page(self, tag_id: int, pn: int, ps: int = 40) -> list[dict[str, Any]]:
        url = f"https://api.bilibili.com/x/tag/detail?pn={pn}&ps={ps}&tag_id={tag_id}"
        res = self.get_json(url, use_cookie=False, is_search=False)
        if res.get("code") != 0:
            return []
        return ((res.get("data") or {}).get("news") or {}).get("archives") or []

    def get_tag_top_page(self, tag_id: int, pn: int, ps: int = 50) -> list[dict[str, Any]]:
        url = f"https://api.bilibili.com/x/web-interface/tag/top?pn={pn}&ps={ps}&tid={tag_id}"
        res = self.get_json(url, use_cookie=False, is_search=False)
        if res.get("code") != 0:
            return []
        data = res.get("data")
        return data if isinstance(data, list) else []

    def get_pagelist(self, bvid: str) -> list[dict[str, Any]]:
        url = f"https://api.bilibili.com/x/player/pagelist?bvid={urllib.parse.quote(bvid)}"
        res = self.get_json(url, use_cookie=False, is_search=False)
        if res.get("code") != 0:
            return []
        return res.get("data") or []

    def get_related(self, bvid: str) -> list[dict[str, Any]]:
        url = f"https://api.bilibili.com/x/web-interface/archive/related?bvid={urllib.parse.quote(bvid)}"
        res = self.get_json(url, use_cookie=False, is_search=False)
        if res.get("code") != 0:
            return []
        return res.get("data") or []

    def get_seasons_series_list(self, mid: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        url = f"https://api.bilibili.com/x/polymer/web-space/seasons_series_list?mid={mid}&page_num=1&page_size=20"
        res = self.get_json(url, use_cookie=False, is_search=False)
        if res.get("code") != 0:
            return [], []
        lists = (res.get("data") or {}).get("items_lists") or {}
        return lists.get("seasons_list") or [], lists.get("series_list") or []

    def get_season_archives(self, mid: int, season_id: int, page_size: int = 100) -> list[dict[str, Any]]:
        url = (
            "https://api.bilibili.com/x/polymer/web-space/seasons_archives_list"
            f"?mid={mid}&season_id={season_id}&sort_reverse=true&page_num=1&page_size={page_size}"
        )
        res = self.get_json(url, use_cookie=False, is_search=False)
        if res.get("code") != 0:
            return []
        return (res.get("data") or {}).get("archives") or []

    def get_series_archives(self, mid: int, series_id: int, page_size: int = 100) -> list[dict[str, Any]]:
        url = f"https://api.bilibili.com/x/series/archives?mid={mid}&series_id={series_id}&pn=1&ps={page_size}"
        res = self.get_json(url, use_cookie=False, is_search=False)
        if res.get("code") != 0:
            return []
        return (res.get("data") or {}).get("archives") or []


class BandMatcher:
    def __init__(self, bands_json_path: Path):
        raw = json.loads(bands_json_path.read_text(encoding="utf-8"))
        self.id_to_name: dict[str, str] = {}
        self.tokens: list[tuple[str, str, str]] = []

        for bid, info in raw.items():
            name = info.get("name", "")
            self.id_to_name[bid] = name
            clean = name.strip("“”\"'")
            if clean:
                self.tokens.append((clean.lower(), bid, name))
            if name and name != clean:
                self.tokens.append((name.lower(), bid, name))

        for alias, bid in BAND_ALIASES.items():
            canon = self.id_to_name.get(bid, alias)
            self.tokens.append((alias.lower(), bid, canon))

        self.tokens.sort(key=lambda x: (-len(x[0]), x[0]))
        self.short_one_char_ids = {
            bid for bid, nm in self.id_to_name.items() if len(nm.strip("“”\"'")) == 1
        }

    def match(self, primary_text: str, secondary_text: str = "") -> dict[str, Any]:
        for src_label, text in [("primary", primary_text), ("secondary", secondary_text)]:
            if not text:
                continue
            hit = self._match_single(text)
            if hit is not None:
                bid, name = hit
                if bid == "__custom_shenmin__":
                    return {
                        "band_hint_id": None,
                        "band_hint_name": "神民",
                        "band_hint_source": src_label,
                        "band_modifies_shop": True,
                        "band_shop_modifier_reason": "flagged_special_band (神民)",
                    }
                reason = SHOP_MODIFYING_BANDS.get(bid)
                return {
                    "band_hint_id": bid,
                    "band_hint_name": name,
                    "band_hint_source": src_label,
                    "band_modifies_shop": reason is not None,
                    "band_shop_modifier_reason": reason,
                }

        return {
            "band_hint_id": None,
            "band_hint_name": None,
            "band_hint_source": None,
            "band_modifies_shop": False,
            "band_shop_modifier_reason": None,
        }

    def _match_single(self, text: str) -> tuple[str, str] | None:
        t_low = text.lower()
        for tok, bid, canon in self.tokens:
            if len(tok) <= 1:
                continue
            if tok.isascii():
                if re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", t_low):
                    return bid, canon
            else:
                if tok in t_low:
                    return bid, canon

        for tok, bid, canon in self.tokens:
            if len(tok) != 1 or bid not in self.short_one_char_ids:
                continue
            pat = (
                rf"(?:^|[\s\[\]【】()（）/\-·_.,，。0-9]){re.escape(tok)}"
                rf"(?:队|策略|指令|[\s\[\]【】()（）/\-·_]|$)"
            )
            if re.search(pat, text):
                if tok == "陈" and re.search(r"[火水异]陈", text):
                    continue
                if tok == "望" and re.search(r"[希绝渴观展]望|望[见向远]", text):
                    continue
                if tok == "芬" and re.search(r"[气香]芬|芬[芳兰]", text):
                    continue
                if tok == "夕" and re.search(r"[除朝前今昨]夕", text):
                    continue
                return bid, canon
        return None


def scan_local_videos(videos_dir: Path) -> dict[tuple[str, int], str]:
    found: dict[tuple[str, int], str] = {}
    if not videos_dir.exists():
        return found
    for p in sorted(videos_dir.iterdir()):
        if not p.is_file():
            continue
        if p.name.endswith(".part") or p.suffix.lower() not in (".mp4", ".mkv", ".flv", ".webm"):
            continue
        stem = p.stem
        m = re.match(r"^(BV[0-9A-Za-z]+)_p(\d+)$", stem)
        if m:
            found[(m.group(1), int(m.group(2)))] = str(p)
        else:
            m2 = re.match(r"^(BV[0-9A-Za-z]+)$", stem)
            if m2:
                found[(m2.group(1), 1)] = str(p)
    return found


def is_candidate_bv(
    title: str,
    desc: str,
    tag: str,
    bvid: str,
    uploader: str,
    total_dur: int,
    from_known_season: bool = False,
) -> tuple[bool, str]:
    if bvid in SEED_BVS:
        return True, "high"

    if OTHER_ARKNIGHTS_MODE_RE.search(title):
        return False, "reject_other_ak_mode"

    if not from_known_season and not has_autochess_context(title, desc, tag):
        return False, "reject_offtopic"

    if TITLE_EXCLUDE_RE.search(title):
        return False, "reject_title_exclude"

    combined = f"{title} {desc} {tag}"
    has_abyss_title = bool(ABYSS_STRONG_RE.search(title))
    has_abyss_any = bool(ABYSS_STRONG_RE.search(combined))

    if not has_abyss_title and re.search(
        r"绝境模拟|绝境难度|规程20|单人模拟|单人终极|进阶模拟|标准模拟|单人N20|N20单人",
        combined,
        re.IGNORECASE,
    ):
        return False, "reject_desc_non_abyss"

    if total_dur < 1200:
        return False, "reject_too_short"

    if has_abyss_title:
        return True, "high"
    if from_known_season and total_dur >= 1500:
        return True, "high"
    if has_abyss_any and COOP4_SIGNAL_RE.search(combined):
        return True, "high"
    if uploader in KNOWN_ABYSS_UPLOADERS and total_dur >= 1500:
        return True, "high"
    if has_abyss_any:
        return True, "medium"
    if total_dur >= 1500 and COOP4_SIGNAL_RE.search(combined):
        return True, "medium"
    # Keep ANY >=20m Stronghold Protocol video or multi-part collection (>4200s too!)
    # so Stage D pagelist can expand multi-part collections into individual 1200..4800s matches!
    if total_dur >= 1200 and has_autochess_context(title, desc, ""):
        return True, "medium"
    # Also accept when tag explicitly confirms 卫戍协议 and title/desc aren't off-topic spam
    if total_dur >= 1800 and AUTOCHESS_CORE_RE.search(tag) and not OTHER_ARKNIGHTS_MODE_RE.search(combined):
        return True, "medium"

    return False, "reject_no_abyss_signal"


def round_robin_interleave(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Interleave across uploaders AND inferred leaders so even the first 50-100
    entries maximize uploader + leader diversity, prioritizing high-confidence
    16:9 standard-shop matches within each uploader/leader slice.
    """
    def quality_key(e: dict[str, Any]) -> tuple[Any, ...]:
        ar_ok = 1 if e.get("aspect_ratio_group") == "16:9" else 0
        conf = 2 if e.get("abyss_confidence") == "high" else 1
        no_mod = 1 if not e.get("band_modifies_shop") else 0
        no_dm = 1 if not e.get("has_burned_danmaku") else 0
        has_band = 1 if e.get("band_hint_id") else 0
        local = 1 if e.get("local_path") else 0
        return (-local, -conf, -no_dm, -ar_ok, -no_mod, -has_band, -e.get("pubdate", 0), e.get("match_id", ""))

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
        while band_deques:
            next_round = []
            for dq in band_deques:
                up_seq.append(dq.popleft())
                if dq:
                    next_round.append(dq)
            band_deques = next_round
        ordered_by_up[up] = collections.deque(up_seq)

    up_order = sorted(
        ordered_by_up.keys(),
        key=lambda u: (
            0 if any(x.get("abyss_confidence") == "high" for x in ordered_by_up[u]) else 1,
            0 if any(x.get("aspect_ratio_group") == "16:9" for x in ordered_by_up[u]) else 1,
            -len(ordered_by_up[u]),
            u,
        ),
    )

    result: list[dict[str, Any]] = []
    active_ups = list(up_order)
    while active_ups:
        next_ups = []
        for up in active_ups:
            dq = ordered_by_up[up]
            if dq:
                result.append(dq.popleft())
            if dq:
                next_ups.append(up)
        active_ups = next_ups

    for idx, item in enumerate(result, 1):
        item["manifest_rank"] = idx
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Discover post-2026-12-02 4P Abyss Stronghold Protocol VODs.")
    parser.add_argument("--min-date", default=DEFAULT_MIN_DATE, help="Minimum publish date YYYY-MM-DD (UTC+8)")
    parser.add_argument("--min-dur", type=int, default=1200, help="Min match part duration in seconds")
    parser.add_argument("--max-dur", type=int, default=4800, help="Max match part duration in seconds")
    parser.add_argument("--bands-json", type=Path, default=DEFAULT_BANDS_JSON)
    parser.add_argument("--videos-dir", type=Path, default=DEFAULT_STUDY_DIR / "videos")
    parser.add_argument("--out", type=Path, default=DEFAULT_STUDY_DIR / "manifest.jsonl")
    parser.add_argument("--search-delay", type=float, default=1.05, help="Delay between search API calls (sec)")
    parser.add_argument("--api-delay", type=float, default=0.09, help="Delay between non-search API calls (sec)")
    parser.add_argument("--max-bfs-nodes", type=int, default=750, help="Max nodes for related+season BFS (incl. bridges)")
    parser.add_argument("--max-uploader-scans", type=int, default=220, help="Max uploaders for seasons/series space scan")
    parser.add_argument("--max-search-calls", type=int, default=160, help="Hard cap on search API calls")
    parser.add_argument("--skip-search", action="store_true", default=False, help="Skip search/type and use BFS+space only")
    parser.add_argument("--high-only", action="store_true", default=False, help="Keep high-confidence Abyss matches only")
    args = parser.parse_args()

    dt_min = datetime.datetime.strptime(args.min_date, "%Y-%m-%d").replace(tzinfo=TZ_CN)
    min_pubdate = int(dt_min.timestamp())
    print(f"[info] Strict post-{args.min_date} cutoff: pubdate >= {min_pubdate} ({dt_min.isoformat()})", flush=True)

    band_matcher = BandMatcher(args.bands_json)
    local_map = scan_local_videos(args.videos_dir)
    print(f"[info] Found {len(local_map)} finished local video files in {args.videos_dir}", flush=True)

    client = BiliClient(search_delay=args.search_delay, api_delay=args.api_delay)
    raw_bvs: dict[str, dict[str, Any]] = {}
    # Two-tier BFS queue: primary (full-length match candidates) popped before bridges (shorter autochess videos)
    primary_queue: collections.deque[str] = collections.deque()
    bridge_queue: collections.deque[str] = collections.deque()
    enqueued_bfs: set[str] = set()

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
        if bvid not in raw_bvs:
            raw_bvs[bvid] = {
                "bvid": bvid,
                "pubdate": pubdate,
                "title": strip_html(title),
                "description": strip_html(desc),
                "tag": strip_html(tag),
                "total_duration_sec": int(total_dur or 0),
                "uploader": (uploader or "").strip(),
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
            if uploader and not rec["uploader"]:
                rec["uploader"] = uploader.strip()
            if uploader_mid and not rec["uploader_mid"]:
                rec["uploader_mid"] = uploader_mid
        if should_bfs:
            enqueue_bfs(bvid, is_bridge=is_bridge)

    # ---- Stage A0: Direct Public Anonymous Tag Firehose (zero WBI / zero 412) ----
    tag_pages_fetched = 0
    tag_bvs_added = 0
    for tag_name, max_pages in TAG_FIREHOSE_PLAN:
        try:
            tid = client.get_tag_id(tag_name)
        except Exception:
            tid = None
        if not tid:
            continue
        is_core_stronghold_tag = tag_name in (
            "卫戍协议", "终极模拟", "卫戍协议：规程", "卫戍协议规程", "卫戍", "卫戍协议·规程",
            "明日方舟卫戍协议", "明日方舟自走棋", "卫戍协议实况", "卫戍协议录播", "卫戍协议野排",
            "卫戍协议联机", "卫戍协议第三期", "卫戍协议三期", "卫戍协议3",
        )
        # For high-volume core tags, also scan x/web-interface/tag/top (catches Dec 2-6 popular videos past pn=25!)
        if tag_name in TAG_TOP_SCAN_NAMES:
            for pn in range(1, 11):
                try:
                    top_arcs = client.get_tag_top_page(tid, pn=pn, ps=50)
                except Exception:
                    break
                if not top_arcs:
                    break
                tag_pages_fetched += 1
                for a in top_arcs:
                    pd = int(a.get("pubdate") or 0)
                    if pd < min_pubdate:
                        continue
                    bvid = a.get("bvid") or ""
                    title = strip_html(a.get("title") or "")
                    desc = strip_html(a.get("desc") or "")
                    dur = int(a.get("duration") or 0)
                    if not bvid or dur < 120 or OTHER_ARKNIGHTS_MODE_RE.search(title):
                        continue
                    is_full = (dur >= args.min_dur) and (not TITLE_EXCLUDE_RE.search(title))
                    if bvid not in raw_bvs and dur >= args.min_dur:
                        tag_bvs_added += 1
                    register_bv(
                        bvid=bvid,
                        pubdate=pd,
                        title=title,
                        desc=desc,
                        tag=tag_name,
                        total_dur=dur,
                        uploader=(a.get("owner") or {}).get("name", ""),
                        uploader_mid=(a.get("owner") or {}).get("mid"),
                        play=int((a.get("stat") or {}).get("view") or 0),
                        source=f"tag_top:{tag_name}",
                        should_bfs=is_full,
                        is_bridge=not is_full,
                    )
        for pn in range(1, max_pages + 1):
            try:
                arcs = client.get_tag_detail_page(tid, pn=pn, ps=40)
            except Exception as e:
                print(f"[warn] tag/detail failed ({tag_name}, pn={pn}): {e}", file=sys.stderr)
                break
            if not arcs:
                break
            tag_pages_fetched += 1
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
                dur = int(a.get("duration") or 0)
                if not bvid or dur < 120:
                    continue
                if OTHER_ARKNIGHTS_MODE_RE.search(title):
                    continue
                if not is_core_stronghold_tag and not has_autochess_context(title, desc, ""):
                    continue
                is_full = (dur >= args.min_dur) and (not TITLE_EXCLUDE_RE.search(title))
                if bvid not in raw_bvs and dur >= args.min_dur:
                    tag_bvs_added += 1
                register_bv(
                    bvid=bvid,
                    pubdate=pd,
                    title=title,
                    desc=desc,
                    tag=tag_name if is_core_stronghold_tag else (a.get("tname") or ""),
                    total_dur=dur,
                    uploader=(a.get("owner") or {}).get("name", ""),
                    uploader_mid=(a.get("owner") or {}).get("mid"),
                    play=int((a.get("stat") or {}).get("view") or 0),
                    source=f"tag:{tag_name}",
                    should_bfs=is_full,
                    is_bridge=not is_full,
                )
            if oldest_pd is not None and oldest_pd < min_pubdate:
                break

    print(
        f"[info] Stage A0 (Tag Firehose, {tag_pages_fetched} pages): +{tag_bvs_added} >=20m BVs ({len(raw_bvs)} total, {len(primary_queue)} BFS seeds)",
        flush=True,
    )

    # ---- Stage A: Opportunistic Search API ----
    search_calls = 0
    if not args.skip_search:
        for kw, order, dur_bucket, max_pages in SEARCH_PLAN:
            if client.search_blocked or search_calls >= args.max_search_calls:
                if client.search_blocked:
                    print("[warn] Search API throttled; switching immediately to view/season/related BFS.", flush=True)
                break
            for page in range(1, max_pages + 1):
                if client.search_blocked or search_calls >= args.max_search_calls:
                    break
                search_calls += 1
                try:
                    items = client.search_videos(kw, order=order, duration=dur_bucket, page=page)
                except Exception as e:
                    print(f"[warn] search failed ({kw}, {order}, d={dur_bucket}, p={page}): {e}", file=sys.stderr, flush=True)
                    break
                if not items:
                    break
                oldest_pd = None
                for it in items:
                    pd = int(it.get("pubdate") or 0)
                    if pd > 0:
                        oldest_pd = pd if oldest_pd is None else min(oldest_pd, pd)
                    bvid = it.get("bvid") or ""
                    title = strip_html(it.get("title") or "")
                    dur = parse_duration_str(it.get("duration"))
                    is_full = dur >= args.min_dur and not TITLE_EXCLUDE_RE.search(title)
                    register_bv(
                        bvid=bvid,
                        pubdate=pd,
                        title=title,
                        desc=it.get("description") or "",
                        tag=it.get("tag") or "",
                        total_dur=dur,
                        uploader=it.get("author") or "",
                        uploader_mid=it.get("mid"),
                        play=int(it.get("play") or 0),
                        source=f"search:{kw}|{order}|d{dur_bucket}",
                        should_bfs=is_full,
                    )
                if order == "pubdate" and oldest_pd is not None and oldest_pd < min_pubdate:
                    break

    # Seed with existing manifest BVs (for monotonic expansion!) + SEED_BVS + local downloaded BVs
    existing_manifest_bvs: list[str] = []
    if args.out.exists():
        try:
            for line in args.out.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                ebv = obj.get("bvid")
                if ebv:
                    existing_manifest_bvs.append(ebv)
        except Exception as e:
            print(f"[warn] could not read existing manifest for seeds: {e}", file=sys.stderr)

    must_have_bvs = list(dict.fromkeys(SEED_BVS + sorted({bv for bv, _ in local_map.keys()}) + existing_manifest_bvs))
    for bvid in must_have_bvs:
        enqueue_bfs(bvid, is_bridge=False)

    print(
        f"[info] Stage A complete (search_calls={search_calls}): {len(raw_bvs)} BVs, {len(primary_queue)} initial BFS seeds",
        flush=True,
    )

    # ---- Stage B: Multi-Hop ViewDetail (View + ugc_season + Related in 1 call) BFS ----
    view_cache: dict[str, dict[str, Any]] = {}
    seasons_seen: set[int] = set()
    related_checked: set[str] = set()
    bfs_expanded = 0
    bridge_expanded = 0

    while (primary_queue or bridge_queue) and bfs_expanded < args.max_bfs_nodes:
        if primary_queue:
            bvid = primary_queue.popleft()
            is_bridge_node = False
        else:
            bvid = bridge_queue.popleft()
            is_bridge_node = True
            bridge_expanded += 1
        bfs_expanded += 1

        rels: list[dict[str, Any]] = []
        if bvid not in view_cache and bvid not in related_checked:
            related_checked.add(bvid)
            try:
                det = client.get_view_detail(bvid)
            except Exception as e:
                print(f"[warn] view/detail failed {bvid}: {e}", file=sys.stderr)
                det = {}
            v = det.get("View") or {}
            rels = det.get("Related") or []
            tags_str = " ".join(t.get("tag_name", "") for t in (det.get("Tags") or []))
            if v:
                view_cache[bvid] = v
                pd = int(v.get("pubdate") or 0)
                title = v.get("title") or ""
                desc = v.get("desc") or ""
                dur = int(v.get("duration") or 0)
                up = (v.get("owner") or {}).get("name", "")
                mid = (v.get("owner") or {}).get("mid")
                play = int((v.get("stat") or {}).get("view") or 0)
                if pd >= min_pubdate:
                    register_bv(
                        bvid=bvid,
                        pubdate=pd,
                        title=title,
                        desc=desc,
                        tag=tags_str or (v.get("tname") or ""),
                        total_dur=dur,
                        uploader=up,
                        uploader_mid=mid,
                        play=play,
                        source="view_seed" if bvid in must_have_bvs else "view",
                    )

                season = v.get("ugc_season")
                if season:
                    sid = int(season.get("id") or 0)
                    if sid not in seasons_seen:
                        seasons_seen.add(sid)
                        stitle = season.get("title") or ""
                        is_known_abyss_season = (up in KNOWN_ABYSS_UPLOADERS) and bool(
                            SEASON_RELEVANT_RE.search(stitle) and not SEASON_SKIP_RE.search(stitle)
                        )
                        ep_enqueued = 0
                        for sec in season.get("sections") or []:
                            for ep in sec.get("episodes") or []:
                                ep_bv = ep.get("bvid") or ""
                                arc = ep.get("arc") or {}
                                ep_pd = int(arc.get("pubdate") or 0)
                                ep_dur = int(arc.get("duration") or (ep.get("page") or {}).get("duration") or 0)
                                ep_title = ep.get("title") or arc.get("title") or ""
                                if not ep_bv or ep_pd < min_pubdate or ep_dur < args.min_dur:
                                    continue
                                if not is_known_abyss_season and not has_autochess_context(ep_title, arc.get("desc") or "", stitle):
                                    continue
                                do_bfs = ep_enqueued < 3 and not TITLE_EXCLUDE_RE.search(ep_title)
                                if do_bfs:
                                    ep_enqueued += 1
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
                                    source=f"ugc_season:{stitle[:24]}",
                                    from_known_season=is_known_abyss_season,
                                    should_bfs=do_bfs,
                                )
        elif bvid not in related_checked:
            related_checked.add(bvid)
            try:
                rels = client.get_related(bvid)
            except Exception as e:
                print(f"[warn] related failed {bvid}: {e}", file=sys.stderr)
                rels = []

        for r in rels:
            rbv = r.get("bvid") or ""
            rpd = int(r.get("pubdate") or 0)
            rdur = int(r.get("duration") or 0)
            rtitle = r.get("title") or ""
            rdesc = r.get("desc") or ""
            rtag = r.get("tname") or ""
            if not rbv or rpd < min_pubdate or rdur < 120:
                continue
            if not has_autochess_context(rtitle, rdesc, rtag):
                continue
            is_full_match = (rdur >= args.min_dur) and (not TITLE_EXCLUDE_RE.search(rtitle))
            if is_full_match:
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
                    source=f"related:{bvid}",
                    should_bfs=True,
                    is_bridge=False,
                )
            else:
                enqueue_bfs(rbv, is_bridge=True)

    print(
        f"[info] Stage B (BFS expanded {bfs_expanded} nodes [{bridge_expanded} bridges], {len(seasons_seen)} seasons): "
        f"{len(raw_bvs)} unique post-{args.min_date} BVs",
        flush=True,
    )

    # Guarantee every seed / local / prior-manifest BV is hydrated even if BFS hit max_bfs_nodes
    for bvid in must_have_bvs:
        if bvid in raw_bvs:
            continue
        try:
            v = client.get_view(bvid)
        except Exception:
            v = {}
        if v:
            view_cache[bvid] = v
            pd = int(v.get("pubdate") or 0)
            if pd >= min_pubdate:
                register_bv(
                    bvid=bvid,
                    pubdate=pd,
                    title=v.get("title") or "",
                    desc=v.get("desc") or "",
                    tag=v.get("tname") or "",
                    total_dur=int(v.get("duration") or 0),
                    uploader=(v.get("owner") or {}).get("name", ""),
                    uploader_mid=(v.get("owner") or {}).get("mid"),
                    play=int((v.get("stat") or {}).get("view") or 0),
                    source="prior_or_seed",
                )

    # ---- Stage C: Uploader seasons/series space scan for all discovered uploaders ----
    # Harvest additional Stronghold Protocol seasons/series from uploaders who have >=1 candidate BV!
    uploader_mids: dict[int, str] = {}
    for bv_info in raw_bvs.values():
        keep, _ = is_candidate_bv(
            bv_info["title"],
            bv_info["description"],
            bv_info["tag"],
            bv_info["bvid"],
            bv_info["uploader"],
            bv_info["total_duration_sec"],
            from_known_season=bv_info.get("from_known_season", False),
        )
        if keep and bv_info.get("uploader_mid"):
            uploader_mids[int(bv_info["uploader_mid"])] = bv_info["uploader"]

    space_added = 0
    series_seen: set[int] = set()
    for mid, up_name in list(uploader_mids.items())[: args.max_uploader_scans]:
        try:
            seasons_list, series_list = client.get_seasons_series_list(mid)
        except Exception as e:
            print(f"[warn] seasons_series_list failed mid={mid}: {e}", file=sys.stderr)
            continue

        for s in seasons_list:
            meta = s.get("meta") or {}
            sid = int(meta.get("season_id") or 0)
            sname = meta.get("name") or ""
            if not sid or sid in seasons_seen:
                continue
            if not SEASON_RELEVANT_RE.search(sname) or SEASON_SKIP_RE.search(sname):
                continue
            seasons_seen.add(sid)
            try:
                arcs = client.get_season_archives(mid, sid, page_size=100)
            except Exception:
                continue
            is_known = up_name in KNOWN_ABYSS_UPLOADERS
            for a in arcs:
                abv = a.get("bvid") or ""
                apd = int(a.get("pubdate") or 0)
                adur = int(a.get("duration") or 0)
                atitle = a.get("title") or ""
                if not abv or apd < min_pubdate or adur < args.min_dur:
                    continue
                if not is_known and not has_autochess_context(atitle, "", sname):
                    continue
                if abv not in raw_bvs:
                    space_added += 1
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
                    source=f"space_season:{sname[:20]}",
                    from_known_season=is_known,
                )

        for s in series_list:
            meta = s.get("meta") or {}
            sid = int(meta.get("series_id") or 0)
            sname = meta.get("name") or ""
            if not sid or sid in series_seen:
                continue
            if not SEASON_RELEVANT_RE.search(sname) or SEASON_SKIP_RE.search(sname):
                continue
            series_seen.add(sid)
            try:
                arcs = client.get_series_archives(mid, sid, page_size=100)
            except Exception:
                continue
            is_known = up_name in KNOWN_ABYSS_UPLOADERS
            for a in arcs:
                abv = a.get("bvid") or ""
                apd = int(a.get("pubdate") or 0)
                adur = int(a.get("duration") or 0)
                atitle = a.get("title") or ""
                if not abv or apd < min_pubdate or adur < args.min_dur:
                    continue
                if not is_known and not has_autochess_context(atitle, a.get("desc") or "", sname):
                    continue
                if abv not in raw_bvs:
                    space_added += 1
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
                    source=f"space_series:{sname[:20]}",
                    from_known_season=is_known,
                )

    print(
        f"[info] Stage C (scanned {min(len(uploader_mids), args.max_uploader_scans)} uploaders' seasons/series): "
        f"+{space_added} new post-{args.min_date} BVs (total={len(raw_bvs)})",
        flush=True,
    )

    # Final candidate BV filter
    kept_bvs: list[tuple[dict[str, Any], str]] = []
    reject_reasons = collections.Counter()
    for bv_info in raw_bvs.values():
        keep, conf = is_candidate_bv(
            bv_info["title"],
            bv_info["description"],
            bv_info["tag"],
            bv_info["bvid"],
            bv_info["uploader"],
            bv_info["total_duration_sec"],
            from_known_season=bv_info.get("from_known_season", False),
        )
        if not keep:
            reject_reasons[conf] += 1
            continue
        if args.high_only and conf != "high":
            reject_reasons["filtered_medium"] += 1
            continue
        kept_bvs.append((bv_info, conf))

    print(
        f"[info] Candidate BVs after filtering: {len(kept_bvs)} / {len(raw_bvs)} (rejected: {dict(reject_reasons)})",
        flush=True,
    )

    # ---- Stage D: Expand multi-part BVs via pagelist API ----
    manifest_entries: list[dict[str, Any]] = []
    part_rejects = collections.Counter()

    for bv_info, conf in kept_bvs:
        bvid = bv_info["bvid"]
        pages = view_cache.get(bvid, {}).get("pages") or []
        if not pages:
            try:
                pages = client.get_pagelist(bvid)
            except Exception as e:
                print(f"[warn] pagelist failed for {bvid}: {e}", file=sys.stderr)
                continue
        if not pages:
            continue

        total_pages = len(pages)
        pub_dt = datetime.datetime.fromtimestamp(bv_info["pubdate"], TZ_CN)
        upload_date = pub_dt.strftime("%Y%m%d")
        upload_iso = pub_dt.strftime("%Y-%m-%d %H:%M:%S+08:00")

        # Detect split danmaku + clean-original duplicate multi-part uploads (e.g. p1..p9 with danmaku, p10..p18 "无弹幕原画面")
        no_dm_start_page = None
        for p in pages:
            pn = (p.get("part") or "").strip()
            if "无弹幕" in pn:
                no_dm_start_page = int(p.get("page") or 1)
                break
        # Also deduplicate identical-duration duplicate parts inside the same BV (preferring the later clean copy!)
        bv_entries: list[dict[str, Any]] = []
        seen_part_sig: dict[tuple[int, str], int] = {}

        for p in pages:
            page_num = int(p.get("page") or 1)
            dur = int(p.get("duration") or 0)
            part_name = (p.get("part") or "").strip()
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
            if dur < args.min_dur:
                part_rejects["part_too_short"] += 1
                continue
            if dur > args.max_dur:
                part_rejects["part_too_long"] += 1
                continue
            if total_pages > 1 and PART_EXCLUDE_RE.search(part_name):
                part_rejects["part_title_exclude"] += 1
                continue
            if total_pages == 1 and PART_EXCLUDE_RE.search(part_name) and bvid not in SEED_BVS:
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

            match_id = bvid if total_pages == 1 else f"{bvid}_p{page_num:02d}"
            url = (
                f"https://www.bilibili.com/video/{bvid}"
                if total_pages == 1
                else f"https://www.bilibili.com/video/{bvid}?p={page_num}"
            )
            local_path = local_map.get((bvid, page_num))

            entry_obj = {
                "match_id": match_id,
                "bvid": bvid,
                "page": page_num,
                "total_pages": total_pages,
                "cid": p.get("cid"),
                "url": url,
                "uploader": bv_info["uploader"],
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
                "band_hint_id": band_info["band_hint_id"],
                "band_hint_name": band_info["band_hint_name"],
                "band_hint_source": band_info["band_hint_source"],
                "band_modifies_shop": band_info["band_modifies_shop"],
                "band_shop_modifier_reason": band_info["band_shop_modifier_reason"],
                "local_path": local_path,
                "already_downloaded": local_path is not None,
                "source_queries": bv_info["source_queries"],
            }
            if sig in seen_part_sig:
                # Replace earlier copy (often burned-danmaku half) with later copy (often clean no-danmaku half)
                bv_entries[seen_part_sig[sig]] = entry_obj
                part_rejects["dup_same_part"] += 1
            else:
                seen_part_sig[sig] = len(bv_entries)
                bv_entries.append(entry_obj)

        manifest_entries.extend(bv_entries)

    dedup = {e["match_id"]: e for e in manifest_entries}
    manifest_entries = round_robin_interleave(list(dedup.values()))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = args.out.with_suffix(args.out.suffix + ".tmp")
    with tmp_out.open("w", encoding="utf-8") as f:
        for e in manifest_entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    tmp_out.replace(args.out)

    ups = collections.Counter(e["uploader"] for e in manifest_entries)
    bands = collections.Counter(e["band_hint_name"] or "<unknown>" for e in manifest_entries)
    confs = collections.Counter(e["abyss_confidence"] for e in manifest_entries)
    ars = collections.Counter(e["aspect_ratio_group"] for e in manifest_entries)
    mods = sum(1 for e in manifest_entries if e["band_modifies_shop"])
    local_cnt = sum(1 for e in manifest_entries if e["already_downloaded"])

    print(f"\n=== DISCOVERY SUMMARY ===", flush=True)
    print(f"Manifest written: {args.out}")
    print(f"Total unique matches: {len(manifest_entries)} (part rejects: {dict(part_rejects)})")
    print(f"Already downloaded (local_path set): {local_cnt}")
    print(f"Distinct uploaders: {len(ups)}")
    print(f"Distinct inferred leaders (excl. <unknown>): {len([k for k in bands if k != '<unknown>'])}")
    print(f"Confidence split: {dict(confs)}")
    print(f"Aspect ratio split: {dict(ars)}")
    print(f"band_modifies_shop=True: {mods} / {len(manifest_entries)}")
    print("\nTop 25 uploaders:")
    for up, c in ups.most_common(25):
        print(f"  {up:24s}: {c}")
    print("\nTop 25 inferred leaders:")
    for b, c in bands.most_common(25):
        print(f"  {b:16s}: {c}")
    print("\nFirst 30 interleaved manifest entries:")
    for e in manifest_entries[:30]:
        loc = " [LOCAL]" if e["already_downloaded"] else ""
        mod = " [SHOP_MOD]" if e["band_modifies_shop"] else ""
        print(
            f"  #{e['manifest_rank']:3d} {e['match_id']:17s} | {e['upload_date']} | "
            f"{e['duration_sec']//60:2d}m | {e['aspect_ratio_group']:15s} | {e['abyss_confidence']:6s} | "
            f"{str(e['band_hint_name'] or '?'):8s}{mod}{loc} | up={e['uploader'][:14]:14s} | "
            f"{(e['part_name'] if e['total_pages']>1 else e['title'])[:42]}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
