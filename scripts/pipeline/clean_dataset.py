#!/usr/bin/env python3
"""
Automated cleaning, deduplication, enrichment, ban inference, and QC packager
for Arknights Stronghold Protocol (v3_1_1 / 2.8.01) 4-player Abyss shop-roll
VOD extraction outputs.

Inputs:
- `--work-dir`: pipeline_run directory containing `state.sqlite` (optional) and
  `extracted/<video_id>.{rolls.csv,qc.json,snapshots.jsonl}` (or directly in work-dir)
- `--spec`: `v3_1_1_shop_spec.json` (operators, tiers, bonds, expected slots, pool copies)
- Optional `--manifest`: `manifest.jsonl` (auto-discovered from work-dir if omitted)

Outputs (in `--out-dir`):
- `rolls_raw_clean.csv` + `rolls_raw_clean.parquet` (or `.csv.gz` if pyarrow unavailable)
- `all_transitions_clean.parquet` (all deduplicated transitions incl. buy_only/freeze_toggle/level_up_expand)
- `card_draws_clean.csv` + `card_draws_clean.parquet` (1-row-per-slot exploded table)
- `matches_summary.csv` (per-match uploader, band, inferred bans, DIY counts, QC metrics)
- `cleaning_report.json` (exact drop counts, distributions, QC metrics, empirical vs theoretical check)
- `audit_random_100.png` (stratified random visual sanity sheet of 60-100 rolls across accepted videos)
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime
import importlib.util
import json
import math
import os
import random
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import pyarrow  # noqa: F401
    HAS_PYARROW = True
except ImportError:
    HAS_PYARROW = False

try:
    from PIL import Image, ImageDraw, ImageFont
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

SCRIPT_DIR = Path(__file__).resolve().parent

DEFAULT_EXPECTED_SLOTS: dict[int, int] = {1: 3, 2: 4, 3: 4, 4: 5, 5: 5, 6: 5}
DEFAULT_POOL_COPIES: dict[int, int] = {1: 12, 2: 14, 3: 18, 4: 16, 5: 8, 6: 5}

# Official act3autochess-v3_1_1 10 core bonds (ID -> CN Name)
DEFAULT_CORE_BONDS: dict[str, str] = {
    "yanShip": "炎",
    "sargonShip": "萨尔贡",
    "victoriaShip": "维多利亚",
    "kjeragShip": "谢拉格",
    "egirShip": "阿戈尔",
    "siracusaShip": "叙拉古",
    "kazimierzShip": "卡西米尔",
    "ursusShip": "乌萨斯",
    "iberiaShip": "伊比利亚",
    "lethaniaShip": "莱塔尼亚",
}

DEFAULT_SHOP_MODIFYING_BANDS: set[str] = {
    "band_siracusa",
    "band_treasure",
    "band_support",
    "band_high",
    "band_yan",
    "band_pepe",
    "band_transfer",
    "band_iberia",
    "band_substitute",
    "band_equipment",
    "band_jesica",
    "band_fang",
    "band_random",
}

_SCRIPT_BUNDLE_VERSIONS = Path(__file__).resolve().parent / "bundle_data" / "versions"
DEFAULT_FALLBACK_GAME_DATA_DIR = (
    _SCRIPT_BUNDLE_VERSIONS / "act3autochess-v3_1_1"
    if (_SCRIPT_BUNDLE_VERSIONS / "act3autochess-v3_1_1").exists()
    else Path(__file__).resolve().parents[2] / "data" / "game_spec" / "act3autochess-v3_1_1"
)
DEFAULT_V3_1_GAME_DATA_DIR = (
    _SCRIPT_BUNDLE_VERSIONS / "act3autochess-v3_1"
    if (_SCRIPT_BUNDLE_VERSIONS / "act3autochess-v3_1").exists()
    else Path(__file__).resolve().parents[2] / "data" / "game_spec" / "act3autochess-v3_1"
)
PATCH_V3_1_1_RELEASE_DATE = "20261202"
GENERIC_DIY_PLACEHOLDER_NAMES = {"甄选干员", "diy", "DIY"}

PRIMARY_REFRESH_EVENTS = {"round_start", "manual_refresh", "free_refresh"}
DROP_TRACKED_EVENTS = {"buy_only", "freeze_toggle", "level_up_expand", "unknown_transition"}

EMPTY_SENTINELS = {"", "none", "null", "nan", "empty", "sold", "bought", "-", "n/a", "<empty>", "unknown"}


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return False
    if isinstance(val, (int, float)):
        if isinstance(val, float) and math.isnan(val):
            return False
        return bool(val)
    return str(val).strip().lower() in ("1", "true", "yes", "y", "t")


def parse_optional_bool(val: Any) -> bool | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, float) and math.isnan(val):
        return None
    s = str(val).strip().lower()
    if s in ("", "none", "null", "nan"):
        return None
    if s in ("1", "true", "yes", "y", "t"):
        return True
    if s in ("0", "false", "no", "n", "f"):
        return False
    return None


def parse_int(val: Any, default: int | None = None) -> int | None:
    if val is None:
        return default
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return default if math.isnan(val) else int(round(val))
    s = str(val).strip()
    if not s or s.lower() in ("none", "null", "nan"):
        return default
    try:
        return int(float(s))
    except (TypeError, ValueError):
        return default


def parse_float(val: Any, default: float | None = None) -> float | None:
    if val is None:
        return default
    if isinstance(val, bool):
        return float(val)
    if isinstance(val, (int, float)):
        return default if math.isnan(float(val)) else float(val)
    s = str(val).strip()
    if not s or s.lower() in ("none", "null", "nan"):
        return default
    try:
        v = float(s)
        return default if math.isnan(v) else v
    except (TypeError, ValueError):
        return default


def parse_list_field(val: Any) -> list[Any]:
    """Parse JSON list, pipe-separated, semicolon-separated, or comma-separated strings."""
    if val is None:
        return []
    if isinstance(val, list):
        return val
    if isinstance(val, tuple):
        return list(val)
    if isinstance(val, float) and math.isnan(val):
        return []
    s = str(val).strip()
    if not s or s.lower() in ("none", "null", "nan", "[]"):
        return []
    if s.startswith("[") and s.endswith("]"):
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                return parsed
        except json.JSONDecodeError:
            pass
    for sep in ("|", ";", ","):
        if sep in s:
            return [x.strip() for x in s.split(sep) if x.strip()]
    return [s]


def is_empty_op(op_val: Any) -> bool:
    if op_val is None:
        return True
    if isinstance(op_val, float) and math.isnan(op_val):
        return True
    return str(op_val).strip().lower() in EMPTY_SENTINELS


def format_video_resolution(qc: dict[str, Any] | None) -> str:
    """Format extracted video resolution from `qc.json["resolution"]` (e.g. `852x480`, `1280x720`)."""
    if isinstance(qc, dict):
        res = qc.get("resolution")
        if isinstance(res, (list, tuple)) and len(res) >= 2:
            w = parse_int(res[0])
            h = parse_int(res[1])
            if w and h and w > 0 and h > 0:
                return f"{w}x{h}"
        elif isinstance(res, str) and "x" in res.lower():
            return res.strip().lower()
    return "unknown"


def _normalize_upload_date_yyyymmdd(upload_date: str | None) -> str:
    s = re.sub(r"[^0-9]", "", str(upload_date or "").strip())
    return s[:8] if len(s) >= 8 else ""


def resolve_patch_era(
    meta: dict[str, Any],
    qc: dict[str, Any],
    upload_date: str | None,
) -> tuple[str, str]:
    """Resolve `(patch_era, version_hint)` from manifest `patch_era`, `upload_date`, and `qc["version_hint"]`.

    Cross-check rules:
    - `upload_date < 20261202` is physically pre-patch -> always `v3_1_pre1202`.
    - Explicit manifest `patch_era == v3_1_pre1202` -> `v3_1_pre1202`.
    - Post-1202 uploads (including Dec 2 patch day or delayed compilations) whose in-video
      `qc["version_hint"] == "act3autochess-v3_1"` (observed `乌有`/`矩`, 0 v3_1_1-only ops)
      are corrected to `v3_1_pre1202`.
    - Otherwise use manifest `patch_era`, fallback `upload_date >= 20261202` -> `v3_1_1_post1202`,
      then `version_hint`.
    """
    version_hint = str(qc.get("version_hint") or "").strip() or "unknown_act3"

    raw_era = str(meta.get("patch_era") or "").strip()
    raw_era_low = raw_era.lower()
    if raw_era_low in ("v3_1_pre1202", "v3_1", "act3autochess-v3_1"):
        manifest_era = "v3_1_pre1202"
    elif raw_era_low in ("v3_1_1_post1202", "v3_1_1", "act3autochess-v3_1_1"):
        manifest_era = "v3_1_1_post1202"
    else:
        manifest_era = ""

    ud8 = _normalize_upload_date_yyyymmdd(upload_date)
    if ud8:
        date_era = "v3_1_pre1202" if ud8 < PATCH_V3_1_1_RELEASE_DATE else "v3_1_1_post1202"
    else:
        date_era = ""

    if date_era == "v3_1_pre1202":
        patch_era = "v3_1_pre1202"
    elif manifest_era == "v3_1_pre1202":
        patch_era = "v3_1_pre1202"
    elif version_hint == "act3autochess-v3_1":
        patch_era = "v3_1_pre1202"
    elif manifest_era == "v3_1_1_post1202":
        patch_era = "v3_1_1_post1202"
    elif date_era == "v3_1_1_post1202":
        patch_era = "v3_1_1_post1202"
    elif version_hint == "act3autochess-v3_1_1":
        patch_era = "v3_1_1_post1202"
    else:
        patch_era = "unknown"

    return patch_era, version_hint


class SpecCatalog:
    """Unified, schema-resilient Season 3 (`v3_1` / `v3_1_1`) shop specification & operator/bond catalog."""

    def __init__(
        self,
        spec_path: Path | None,
        fallback_game_data_dir: Path | None = None,
        *,
        override_game_data_dir: Path | None = None,
        era_label: str = "v3_1_1",
    ) -> None:
        self.spec_path = spec_path
        self.era_label = era_label
        self.raw_spec: dict[str, Any] = {}
        self.expected_slots: dict[int, int] = dict(DEFAULT_EXPECTED_SLOTS)
        self.pool_copies: dict[int, int] = dict(DEFAULT_POOL_COPIES)
        self.core_bond_ids: list[str] = list(DEFAULT_CORE_BONDS.keys())
        self.bond_alias_to_id: dict[str, str] = {}
        self.bond_id_to_name: dict[str, str] = dict(DEFAULT_CORE_BONDS)
        self.shop_modifying_bands: set[str] = set(DEFAULT_SHOP_MODIFYING_BANDS)
        self.theoretical_tier_probs: dict[int, dict[int, float]] = {}

        # Operator records keyed by canonical op_id, plus exact-name and alias lookup maps
        self.operators_by_id: dict[str, dict[str, Any]] = {}
        self.op_alias_to_id: dict[str, str] = {}
        self.op_name_to_id: dict[str, str] = {}

        for bid, bname in DEFAULT_CORE_BONDS.items():
            self._register_bond(bid, bname, is_core=True)

        if spec_path and spec_path.exists():
            self._load_spec_json(spec_path)

        # If spec didn't include full operator/bond metadata, optionally supplement read-only from official data
        if fallback_game_data_dir and fallback_game_data_dir.exists():
            self._supplement_from_game_data(fallback_game_data_dir)

        # Optional era-specific operator catalog override (e.g. official act3autochess-v3_1/chess.json)
        if override_game_data_dir and override_game_data_dir.exists():
            self._override_operators_from_game_data(override_game_data_dir)

        self.core_bond_set: set[str] = set(self.core_bond_ids)

    def _register_bond(self, bond_id: str, name: str | None = None, is_core: bool = False) -> None:
        bid = str(bond_id).strip()
        if not bid:
            return
        self.bond_alias_to_id[bid.lower()] = bid
        if name:
            nm = str(name).strip()
            if nm:
                self.bond_id_to_name[bid] = nm
                self.bond_alias_to_id[nm.lower()] = bid
        if is_core and bid not in self.core_bond_ids:
            self.core_bond_ids.append(bid)

    def normalize_bond(self, raw_bond: Any) -> str | None:
        if raw_bond is None:
            return None
        s = str(raw_bond).strip()
        if not s or s.lower() in EMPTY_SENTINELS:
            return None
        hit = self.bond_alias_to_id.get(s.lower())
        if hit:
            return hit
        # Also try stripping "Ship" or matching prefix
        if (s + "ship").lower() in self.bond_alias_to_id:
            return self.bond_alias_to_id[(s + "ship").lower()]
        return s

    def normalize_core_bond(self, raw_bond: Any) -> str | None:
        nb = self.normalize_bond(raw_bond)
        if nb and nb in self.core_bond_set:
            return nb
        return None

    def _register_operator(self, rec: dict[str, Any]) -> None:
        op_id = str(
            rec.get("op_id")
            or rec.get("chessId")
            or rec.get("chess_id")
            or rec.get("id")
            or rec.get("charId")
            or rec.get("name")
            or ""
        ).strip()
        if not op_id:
            return
        name = str(rec.get("name") or rec.get("op_name") or rec.get("cn_name") or op_id).strip()
        tier = parse_int(rec.get("tier") if rec.get("tier") is not None else rec.get("level"), 0) or 0
        raw_bonds = (
            rec.get("bonds")
            or rec.get("bondIds")
            or rec.get("bond_ids")
            or rec.get("factions")
            or []
        )
        if isinstance(raw_bonds, str):
            raw_bonds = parse_list_field(raw_bonds)
        norm_bonds: set[str] = set()
        for b in raw_bonds:
            nb = self.normalize_bond(b)
            if nb:
                norm_bonds.add(nb)
        core_bonds = {b for b in norm_bonds if b in self.core_bond_ids}
        chess_type = str(rec.get("chessType") or rec.get("pool") or rec.get("chess_type") or "").upper()
        is_diy = parse_bool(rec.get("is_diy") if rec.get("is_diy") is not None else rec.get("isDiy", False)) or (
            chess_type == "DIY"
        )
        is_golden = parse_bool(rec.get("isGolden", rec.get("is_golden", False)))
        if is_golden:
            return  # prefer base shop card definitions
        is_visible = rec.get("visible", True)
        if is_visible is False and not is_diy:
            return

        entry = {
            "op_id": op_id,
            "name": name,
            "tier": tier,
            "bonds": norm_bonds,
            "core_bonds": core_bonds,
            "is_diy": is_diy,
            "chess_type": chess_type or ("DIY" if is_diy else "BUILTIN"),
            "copies": parse_int(rec.get("copies") or rec.get("pool_copies"), None),
        }
        self.operators_by_id[op_id] = entry

        if name and (not is_diy) and name not in GENERIC_DIY_PLACEHOLDER_NAMES:
            self.op_name_to_id[name.lower()] = op_id

        for alias in (
            op_id,
            None if (is_diy and name in GENERIC_DIY_PLACEHOLDER_NAMES) else name,
            rec.get("charId"),
            rec.get("char_id"),
            rec.get("baseId"),
            rec.get("appellation"),
        ):
            if alias:
                key = str(alias).strip().lower()
                if key and key not in self.op_alias_to_id:
                    self.op_alias_to_id[key] = op_id

    def lookup_operator_by_name(self, op_name: Any) -> dict[str, Any] | None:
        if is_empty_op(op_name):
            return None
        s = str(op_name).strip()
        if not s or s in GENERIC_DIY_PLACEHOLDER_NAMES:
            return None
        oid = self.op_name_to_id.get(s.lower())
        if oid:
            return self.operators_by_id.get(oid)
        return None

    def lookup_operator(self, op_key: Any) -> dict[str, Any] | None:
        if is_empty_op(op_key):
            return None
        s = str(op_key).strip()
        if s in self.operators_by_id:
            return self.operators_by_id[s]
        oid = self.op_alias_to_id.get(s.lower())
        if oid:
            return self.operators_by_id.get(oid)
        return None

    def _load_spec_json(self, path: Path) -> None:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return
        self.raw_spec = data

        # 1. Expected slots per shop level (supports nested `shop_slots_by_level.slots`)
        for key in ("expected_slots", "shop_slots", "shopSlots", "chess_slots_by_level", "slots_by_level", "shop_slots_by_level"):
            obj = data.get(key)
            if isinstance(obj, dict) and isinstance(obj.get("slots"), dict):
                obj = obj["slots"]
            if isinstance(obj, dict):
                for lv_k, lv_v in obj.items():
                    lv = parse_int(lv_k)
                    if lv is None:
                        continue
                    if isinstance(lv_v, dict):
                        c = parse_int(lv_v.get("chess") or lv_v.get("chess_slots") or lv_v.get("slots"))
                    else:
                        c = parse_int(lv_v)
                    if c is not None and c > 0:
                        self.expected_slots[lv] = c

        # 2. Pool copies by tier (prefer multiplayer 4p copies if present)
        for key in ("pool_copies_multi", "pool_copies", "poolCopies", "copies_by_tier", "tier_copies"):
            obj = data.get(key)
            if isinstance(obj, dict):
                for tk, tv in obj.items():
                    t = parse_int(tk)
                    c = parse_int(tv)
                    if t is not None and c is not None and c > 0:
                        self.pool_copies[t] = c
                if key == "pool_copies_multi":
                    break

        # 3. Core bonds & all bonds
        for key in ("bonds", "all_bonds", "bond_catalog"):
            obj = data.get(key)
            if isinstance(obj, dict):
                for bk, bv in obj.items():
                    if isinstance(bv, dict):
                        bid = str(bv.get("bondId") or bv.get("bond_id") or bv.get("id") or bk)
                        bname = bv.get("name") or bv.get("cn_name")
                        is_core = parse_bool(bv.get("isCore", bv.get("is_core", False)))
                        self._register_bond(bid, bname, is_core=is_core)
                    elif isinstance(bv, str):
                        self._register_bond(bk, bv, is_core=(bk in DEFAULT_CORE_BONDS))
            elif isinstance(obj, list):
                for bv in obj:
                    if isinstance(bv, dict):
                        bid = str(bv.get("bondId") or bv.get("bond_id") or bv.get("id") or "")
                        bname = bv.get("name") or bv.get("cn_name")
                        is_core = parse_bool(bv.get("isCore", bv.get("is_core", False)))
                        self._register_bond(bid, bname, is_core=is_core)

        for key in ("core_bonds", "coreBonds", "core_bond_ids"):
            obj = data.get(key)
            if isinstance(obj, list):
                parsed_core: list[str] = []
                for item in obj:
                    if isinstance(item, dict):
                        bid = str(item.get("bondId") or item.get("bond_id") or item.get("id") or "")
                        bname = item.get("name") or item.get("cn_name")
                        self._register_bond(bid, bname, is_core=True)
                        if bid:
                            parsed_core.append(bid)
                    else:
                        nb = self.normalize_bond(item)
                        if nb:
                            self._register_bond(nb, is_core=True)
                            parsed_core.append(nb)
                if len(parsed_core) >= 5:
                    self.core_bond_ids = list(dict.fromkeys(parsed_core))
            elif isinstance(obj, dict):
                parsed_core = []
                for bk, bv in obj.items():
                    if isinstance(bv, dict):
                        bid = str(bv.get("bondId") or bv.get("id") or bk)
                        self._register_bond(bid, bv.get("name") or bv.get("cn_name"), is_core=True)
                        parsed_core.append(bid)
                    else:
                        self._register_bond(bk, str(bv) if bv else None, is_core=True)
                        parsed_core.append(bk)
                if len(parsed_core) >= 5:
                    self.core_bond_ids = list(dict.fromkeys(parsed_core))

        # 4. Shop-modifying bands
        for key in ("shop_modifying_bands", "bands_modifying_shop", "shopModifyingBands"):
            obj = data.get(key)
            if isinstance(obj, dict):
                self.shop_modifying_bands.update(str(k) for k in obj.keys())
            elif isinstance(obj, list):
                for item in obj:
                    if isinstance(item, dict):
                        bid = item.get("band_id") or item.get("bandId") or item.get("id")
                        if bid:
                            self.shop_modifying_bands.add(str(bid))
                    elif item:
                        self.shop_modifying_bands.add(str(item))
        shop_aff = data.get("shop_affecting_bands_and_items_and_bonds")
        if isinstance(shop_aff, dict):
            for sec_key in ("direct_shop_odds_or_slot_bias", "slot_consumption_or_non_refresh_mutation"):
                sec = shop_aff.get(sec_key)
                if isinstance(sec, dict):
                    for k, v in sec.items():
                        if str(k).startswith("band_"):
                            self.shop_modifying_bands.add(str(k))
                        if isinstance(v, list):
                            for it in v:
                                if isinstance(it, dict):
                                    bid = it.get("bandId") or it.get("band_id") or it.get("id")
                                    if bid and str(bid).startswith("band_"):
                                        self.shop_modifying_bands.add(str(bid))
                elif isinstance(sec, list):
                    for it in sec:
                        if isinstance(it, dict):
                            bid = it.get("bandId") or it.get("band_id") or it.get("id")
                            if bid and str(bid).startswith("band_"):
                                self.shop_modifying_bands.add(str(bid))

        # 5. Operators / Chess cards (supports `chess_catalog` from v3_1_1_shop_spec.json)
        for key in ("chess_catalog", "operators", "chess", "cards", "shop_pool", "pool", "builtin_operators", "diy_operators"):
            obj = data.get(key)
            is_diy_section = key == "diy_operators"
            if isinstance(obj, dict):
                for ok, ov in obj.items():
                    if isinstance(ov, dict):
                        rec = dict(ov)
                        rec.setdefault("op_id", ok)
                        if is_diy_section:
                            rec.setdefault("is_diy", True)
                        self._register_operator(rec)
            elif isinstance(obj, list):
                for ov in obj:
                    if isinstance(ov, dict):
                        rec = dict(ov)
                        if is_diy_section:
                            rec.setdefault("is_diy", True)
                        self._register_operator(rec)

        # 6. Optional precomputed theoretical tier probabilities by shop level
        for key in ("theoretical_tier_probs", "tier_probs_by_level", "shop_tier_probs", "level_tier_probs"):
            obj = data.get(key)
            if isinstance(obj, dict):
                for lk, lv_probs in obj.items():
                    lv = parse_int(lk)
                    if lv is None:
                        continue
                    if isinstance(lv_probs, dict):
                        self.theoretical_tier_probs[lv] = {
                            int(tk): float(tv) for tk, tv in lv_probs.items() if parse_int(tk) is not None
                        }
                    elif isinstance(lv_probs, list):
                        self.theoretical_tier_probs[lv] = {
                            i + 1: float(p) for i, p in enumerate(lv_probs)
                        }

    def _supplement_from_game_data(self, game_dir: Path) -> None:
        """Read-only fallback for bonds/operators if spec omitted detailed bond-membership mappings."""
        bonds_p = game_dir / "bonds.json"
        if bonds_p.exists():
            try:
                bdata = json.loads(bonds_p.read_text(encoding="utf-8"))
                items = bdata.values() if isinstance(bdata, dict) else bdata
                for b in items:
                    if isinstance(b, dict) and b.get("bondId"):
                        self._register_bond(
                            b["bondId"],
                            b.get("name"),
                            is_core=bool(b.get("isCore", False)),
                        )
            except Exception:
                pass

        chess_p = game_dir / "chess.json"
        if chess_p.exists() and len(self.operators_by_id) < 50:
            try:
                cdata = json.loads(chess_p.read_text(encoding="utf-8"))
                items = cdata.values() if isinstance(cdata, dict) else cdata
                for c in items:
                    if isinstance(c, dict):
                        self._register_operator(c)
            except Exception:
                pass

    def _override_operators_from_game_data(self, game_dir: Path) -> None:
        """Replace operator/bond definitions with the exact official era data (`chess.json` + `bonds.json`)."""
        bonds_p = game_dir / "bonds.json"
        if bonds_p.exists():
            try:
                bdata = json.loads(bonds_p.read_text(encoding="utf-8"))
                items = bdata.values() if isinstance(bdata, dict) else bdata
                for b in items:
                    if isinstance(b, dict) and b.get("bondId"):
                        self._register_bond(
                            b["bondId"],
                            b.get("name"),
                            is_core=bool(b.get("isCore", False)),
                        )
            except Exception:
                pass

        chess_p = game_dir / "chess.json"
        if chess_p.exists():
            try:
                cdata = json.loads(chess_p.read_text(encoding="utf-8"))
                items = cdata.values() if isinstance(cdata, dict) else cdata
                self.operators_by_id.clear()
                self.op_alias_to_id.clear()
                self.op_name_to_id.clear()
                for c in items:
                    if isinstance(c, dict):
                        self._register_operator(c)
            except Exception:
                pass

    def compute_fallback_copy_weighted_tier_probs(self) -> dict[int, dict[int, float]]:
        """Compute exact copy-weighted theoretical tier distribution P(tier=t | level=L)
        from the unbanned-symmetric built-in pool (expectation across uniform 5/10 core bans)."""
        if self.theoretical_tier_probs:
            return self.theoretical_tier_probs

        # Aggregate expected copies per tier across built-in (non-DIY) visible operators.
        # Under uniform 5/10 core ban, every single-core operator is active with prob 0.5,
        # and every coreless operator (add-on only) is active with prob ~ 1 - (5/16)^k.
        tier_weights: dict[int, float] = {t: 0.0 for t in range(1, 7)}
        for op in self.operators_by_id.values():
            if op["is_diy"]:
                continue
            t = int(op["tier"])
            if t not in tier_weights:
                continue
            copies = float(op.get("copies") or self.pool_copies.get(t, 1))
            if op["core_bonds"]:
                # Single core bond -> active in exactly 5/10 = 0.5 of Abyss matches
                active_prob = 0.5
            else:
                # Coreless operator -> active unless all its addon bonds are banned (approx 5/16)
                k = max(1, len(op["bonds"]))
                active_prob = 1.0 - (5.0 / 16.0) ** k
            tier_weights[t] += copies * active_prob

        if sum(tier_weights.values()) <= 0:
            # Minimal fallback using pool_copies directly
            tier_weights = {t: float(self.pool_copies.get(t, 1)) for t in range(1, 7)}

        probs_by_lv: dict[int, dict[int, float]] = {}
        for lv in range(1, 7):
            denom = sum(tier_weights[t] for t in range(1, lv + 1))
            probs_by_lv[lv] = {
                t: (tier_weights[t] / denom if (t <= lv and denom > 0) else 0.0)
                for t in range(1, 7)
            }
        return probs_by_lv


def load_theoretical_baseline(
    spec: SpecCatalog, search_dirs: list[Path], num_diy_t5: int = 2, num_diy_t6: int = 2
) -> tuple[dict[int, dict[str, Any]], str]:
    """Load exact theoretical tier probs, within-page dup rates, and consecutive overlap
    expectations from `theoretical_baseline.py` (exact 116,424-draw Abyss expectation) if available;
    otherwise fall back to `SpecCatalog` copy-weighted tier probabilities."""
    for d in search_dirs:
        tb_path = d / "theoretical_baseline.py"
        if tb_path.exists():
            try:
                module_spec = importlib.util.spec_from_file_location("_theoretical_baseline", tb_path)
                if module_spec and module_spec.loader:
                    mod = importlib.util.module_from_spec(module_spec)
                    sys.modules[module_spec.name] = mod
                    module_spec.loader.exec_module(mod)
                    # Preferred exact Abyss expectation entrypoint in theoretical_baseline.py
                    fn_abyss = getattr(mod, "compute_abyss_ban_expectation", None)
                    if callable(fn_abyss) and spec.raw_spec and "chess_catalog" in spec.raw_spec:
                        res = fn_abyss(spec.raw_spec, num_diy_t5=num_diy_t5, num_diy_t6=num_diy_t6)
                        levels = res.get("levels", {})
                        out: dict[int, dict[str, Any]] = {}
                        for lv in range(1, 7):
                            row = levels.get(lv) or levels.get(str(lv))
                            if not row:
                                continue
                            tp = row.get("chess_tier_probs_mean") or row.get("chess_tier_probs") or {}
                            dup = row.get("within_page_duplicates_mean") or row.get("within_page_duplicates") or {}
                            ov = row.get("consecutive_refresh_overlap_mean") or row.get("consecutive_refresh_overlap") or {}
                            out[lv] = {
                                "tier_probs": {int(tk): float(tv) for tk, tv in tp.items()},
                                "theo_same_page_dup_iid": (dup.get("iid_with_replacement") or {}).get("p_any_duplicate"),
                                "theo_same_page_dup_hyp": (dup.get("hypergeometric_copy_draw") or {}).get("p_any_duplicate"),
                                "theo_overlap_multiset_iid": (ov.get("iid_with_replacement") or {}).get("expected_multiset_overlap"),
                                "theo_overlap_shared_iid": (ov.get("iid_with_replacement") or {}).get("expected_shared_unique_cards"),
                                "theo_overlap_p_any_iid": (ov.get("iid_with_replacement") or {}).get("p_any_card_overlap"),
                            }
                        if len(out) >= 4:
                            return (
                                out,
                                f"theoretical_baseline.py:compute_abyss_ban_expectation(diy={num_diy_t5}+{num_diy_t6},draws={res.get('total_ban_configurations_enumerated')})",
                            )
            except Exception:
                pass
    probs = spec.compute_fallback_copy_weighted_tier_probs()
    src = "v3_1_1_shop_spec.json" if spec.theoretical_tier_probs else "copy_weighted_spec_fallback"
    return {lv: {"tier_probs": probs[lv]} for lv in range(1, 7)}, src


def load_manifest_index(work_dir: Path, manifest_override: Path | None) -> dict[str, dict[str, Any]]:
    """Load manifest metadata from `--manifest`, `state.sqlite`, `manifest_snapshot.jsonl`, or `manifest.jsonl`."""
    index: dict[str, dict[str, Any]] = {}

    def _ingest_jsonl(p: Path) -> None:
        if not p.exists():
            return
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                try:
                    raw = json.loads(s)
                except json.JSONDecodeError:
                    continue
                vid = str(raw.get("video_id") or raw.get("match_id") or "").strip()
                if vid:
                    index[vid] = raw

    candidates = [
        SCRIPT_DIR / "manifest.jsonl",
        SCRIPT_DIR / "manifest_all.jsonl",
        SCRIPT_DIR / "manifest_s3_v31.jsonl",
        work_dir.parent / "manifest.jsonl",
        work_dir.parent / "manifest_all.jsonl",
        work_dir.parent / "manifest_s3_v31.jsonl",
        work_dir / "manifest.jsonl",
        work_dir / "manifest_snapshot.jsonl",
    ]
    for c in candidates:
        _ingest_jsonl(c)

    # Also read manifest_json stored in state.sqlite (takes precedence over default files)
    db_path = work_dir / "state.sqlite"
    if db_path.exists():
        try:
            conn = sqlite3.connect(str(db_path))
            conn.row_factory = sqlite3.Row
            for row in conn.execute("SELECT video_id, manifest_json, uploader, band_hint, band_hint_name, band_modifies_shop, bvid, page, url, title, part_title, upload_date, pubdate, duration_sec FROM videos"):
                vid = row["video_id"]
                meta = dict(index.get(vid, {}))
                if row["manifest_json"]:
                    try:
                        meta.update(json.loads(row["manifest_json"]))
                    except json.JSONDecodeError:
                        pass
                meta.setdefault("video_id", vid)
                meta.setdefault("bvid", row["bvid"])
                meta.setdefault("page", row["page"])
                meta.setdefault("url", row["url"])
                meta.setdefault("uploader", row["uploader"])
                meta.setdefault("title", row["title"])
                meta.setdefault("part_title", row["part_title"])
                meta.setdefault("upload_date", row["upload_date"])
                meta.setdefault("pubdate", row["pubdate"])
                meta.setdefault("duration_sec", row["duration_sec"])
                meta.setdefault("band_hint_id", row["band_hint"])
                meta.setdefault("band_hint_name", row["band_hint_name"])
                meta["band_modifies_shop"] = bool(row["band_modifies_shop"]) or parse_bool(meta.get("band_modifies_shop"))
                index[vid] = meta
            conn.close()
        except Exception:
            pass

    # Explicit --manifest override merges cleanly on top if provided
    if manifest_override is not None and manifest_override.exists():
        with manifest_override.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                try:
                    raw = json.loads(s)
                except json.JSONDecodeError:
                    continue
                vid = str(raw.get("video_id") or raw.get("match_id") or "").strip()
                if vid:
                    merged = dict(index.get(vid, {}))
                    merged.update(raw)
                    index[vid] = merged
    return index


def discover_accepted_videos(
    work_dir: Path, extracted_dir: Path
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Find all accepted videos from `state.sqlite` (if present) or `<extracted_dir>/*.qc.json`."""
    video_stats = {
        "discovered_total": 0,
        "accepted_videos": 0,
        "rejected_videos": 0,
        "skipped_bad_uploader_videos": 0,
        "failed_videos": 0,
        "missing_rolls_csv": 0,
    }
    accepted: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    db_path = work_dir / "state.sqlite"
    if db_path.exists():
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT video_id, state FROM videos ORDER BY manifest_rank ASC, video_id ASC").fetchall()
        conn.close()
        video_stats["discovered_total"] = len(rows)
        for r in rows:
            vid = r["video_id"]
            st = r["state"]
            if st == "done_accepted":
                rolls_csv = extracted_dir / f"{vid}.rolls.csv"
                qc_json = extracted_dir / f"{vid}.qc.json"
                if not rolls_csv.exists():
                    video_stats["missing_rolls_csv"] += 1
                    continue
                qc = {}
                if qc_json.exists():
                    try:
                        qc = json.loads(qc_json.read_text(encoding="utf-8"))
                    except Exception:
                        qc = {}
                accepted.append(
                    {
                        "video_id": vid,
                        "rolls_csv": rolls_csv,
                        "qc_json": qc_json,
                        "snapshots_jsonl": extracted_dir / f"{vid}.snapshots.jsonl",
                        "qc": qc,
                    }
                )
                seen_ids.add(vid)
                video_stats["accepted_videos"] += 1
            elif st == "done_rejected":
                video_stats["rejected_videos"] += 1
            elif st == "done_skipped_bad_uploader":
                video_stats["skipped_bad_uploader_videos"] += 1
            elif st in ("failed_dl", "failed_extract"):
                video_stats["failed_videos"] += 1

    # Also scan extracted_dir/*.qc.json when state.sqlite absent or has extra manually extracted videos
    if not db_path.exists() and extracted_dir.exists():
        qc_files = sorted(extracted_dir.glob("*.qc.json"))
        video_stats["discovered_total"] = len(qc_files)
        for qc_path in qc_files:
            vid = qc_path.name[: -len(".qc.json")]
            if vid in seen_ids:
                continue
            try:
                qc = json.loads(qc_path.read_text(encoding="utf-8"))
            except Exception:
                video_stats["failed_videos"] += 1
                continue
            if bool(qc.get("accepted", False)):
                rolls_csv = extracted_dir / f"{vid}.rolls.csv"
                if not rolls_csv.exists():
                    video_stats["missing_rolls_csv"] += 1
                    continue
                accepted.append(
                    {
                        "video_id": vid,
                        "rolls_csv": rolls_csv,
                        "qc_json": qc_path,
                        "snapshots_jsonl": extracted_dir / f"{vid}.snapshots.jsonl",
                        "qc": qc,
                    }
                )
                seen_ids.add(vid)
                video_stats["accepted_videos"] += 1
            else:
                video_stats["rejected_videos"] += 1

    return accepted, video_stats


def _extract_slots_from_wide_row(row: dict[str, Any], spec: SpecCatalog) -> list[dict[str, Any]]:
    """Parse slots from wide columns (`slot0_*`, `slot_0_*`, `slot1_*`, `slot_1_*`),
    JSON `slots`/`cards` column, or parallel list columns (`slot_ops`, `slot_tiers`, `slot_confs`)."""
    # 1. Structured JSON `slots` / `chess_slots` / `cards`
    for col in ("slots_json", "chess_slots_json", "slots", "chess_slots", "cards"):
        raw_val = row.get(col)
        if raw_val not in (None, "") and not (isinstance(raw_val, float) and math.isnan(raw_val)):
            parsed = parse_list_field(raw_val)
            if parsed and isinstance(parsed[0], dict):
                out: list[dict[str, Any]] = []
                for idx, s in enumerate(parsed):
                    if parse_bool(s.get("is_item", False)) or str(s.get("kind", "")).lower() == "item":
                        continue
                    op_id_raw = s.get("op_id") or s.get("chess_id") or s.get("card_id") or s.get("id")
                    op_name_raw = s.get("op_name") or s.get("name") or s.get("op")
                    op_raw = op_id_raw or op_name_raw
                    tier = parse_int(s.get("tier") if s.get("tier") is not None else s.get("matched_tier"))
                    badge_tier = parse_int(s.get("badge_tier") if s.get("badge_tier") is not None else s.get("ui_tier"))
                    conf = parse_float(s.get("conf") if s.get("conf") is not None else s.get("score"))
                    tm = parse_optional_bool(s.get("tier_mismatch"))
                    if tm is None and tier is not None and badge_tier is not None and tier > 0 and badge_tier > 0:
                        tm = tier != badge_tier
                    out.append(
                        {
                            "slot_idx": parse_int(s.get("slot_idx", s.get("slot")), idx),
                            "op_id_raw": None if is_empty_op(op_id_raw) else str(op_id_raw).strip(),
                            "op_name_raw": None if is_empty_op(op_name_raw) else str(op_name_raw).strip(),
                            "op_raw": None if is_empty_op(op_raw) else str(op_raw).strip(),
                            "tier": tier,
                            "badge_tier": badge_tier,
                            "conf": conf,
                            "tier_mismatch": bool(tm) if tm is not None else False,
                            "is_frozen": parse_bool(s.get("frozen", s.get("is_frozen", False))),
                            "is_empty": parse_bool(s.get("empty", s.get("is_empty", s.get("bought", s.get("sold", False)))))
                            or is_empty_op(op_raw),
                            "is_diy_hint": parse_optional_bool(s.get("is_diy", s.get("diy"))),
                            "bonds_hint": parse_list_field(s.get("bonds") or s.get("bond_ids")),
                        }
                    )
                if out:
                    return out

    # 2. Wide columns: detect indices via regex `^slot_?(\d+)_(.+)$`
    slot_buckets: dict[int, dict[str, Any]] = collections.defaultdict(dict)
    for k, v in row.items():
        m = re.match(r"^slot_?(\d+)_(.+)$", str(k))
        if m:
            idx = int(m.group(1))
            attr = m.group(2).lower()
            slot_buckets[idx][attr] = v

    if slot_buckets:
        sorted_indices = sorted(slot_buckets.keys())
        # Normalize 1-based indexing (`1..5`) to 0-based (`0..4`)
        offset = 1 if (0 not in slot_buckets and min(sorted_indices) == 1) else 0
        out = []
        for raw_idx in sorted_indices:
            attrs = slot_buckets[raw_idx]
            if parse_bool(attrs.get("is_item", False)) or str(attrs.get("kind", "")).lower() == "item":
                continue
            # Skip completely absent padding columns (e.g. slot3/slot4 empty strings on level-1 roll with k_slots=3)
            all_blank = all(
                val is None
                or (isinstance(val, float) and math.isnan(val))
                or str(val).strip() == ""
                for val in attrs.values()
            )
            if all_blank:
                continue

            op_id_raw = (
                attrs.get("op_id")
                or attrs.get("chess_id")
                or attrs.get("card_id")
                or attrs.get("id")
            )
            op_name_raw = (
                attrs.get("op_name")
                or attrs.get("name")
                or attrs.get("op")
                or attrs.get("card")
            )
            op_raw = op_id_raw or op_name_raw
            tier = parse_int(
                attrs.get("tier")
                if attrs.get("tier") not in (None, "")
                else attrs.get("matched_tier", attrs.get("rarity"))
            )
            badge_tier = parse_int(
                attrs.get("badge_tier")
                if attrs.get("badge_tier") not in (None, "")
                else attrs.get("ui_tier", attrs.get("icon_tier"))
            )
            conf = parse_float(
                attrs.get("conf")
                if attrs.get("conf") not in (None, "")
                else attrs.get("score", attrs.get("sim"))
            )
            tm = parse_optional_bool(attrs.get("tier_mismatch"))
            if tm is None and tier is not None and badge_tier is not None and tier > 0 and badge_tier > 0:
                tm = tier != badge_tier
            is_empty = parse_bool(
                attrs.get("empty", attrs.get("is_empty", attrs.get("bought", attrs.get("sold", False))))
            ) or is_empty_op(op_raw)
            out.append(
                {
                    "slot_idx": raw_idx - offset,
                    "op_id_raw": None if is_empty_op(op_id_raw) else str(op_id_raw).strip(),
                    "op_name_raw": None if is_empty_op(op_name_raw) else str(op_name_raw).strip(),
                    "op_raw": None if is_empty_op(op_raw) else str(op_raw).strip(),
                    "tier": tier,
                    "badge_tier": badge_tier,
                    "conf": conf,
                    "tier_mismatch": bool(tm) if tm is not None else False,
                    "is_frozen": parse_bool(attrs.get("frozen", attrs.get("is_frozen", False))),
                    "is_empty": is_empty,
                    "is_diy_hint": parse_optional_bool(attrs.get("is_diy", attrs.get("diy"))),
                    "is_backup": parse_bool(attrs.get("is_backup", False)),
                    "bonds_hint": parse_list_field(attrs.get("bonds") or attrs.get("bond_ids")),
                }
            )
        if out:
            return out

    # 3. Parallel list columns (`slot_ops` / `slot_names` / `slot_ids`, `slot_tiers`, `slot_confs`, ...)
    ops_col = None
    for c in ("slot_ops", "slot_ids", "slot_names", "slot_cards", "ops", "cards"):
        if row.get(c) not in (None, "") and not (isinstance(row.get(c), float) and math.isnan(row.get(c))):
            ops_col = parse_list_field(row.get(c))
            break
    if ops_col:
        tiers_col = parse_list_field(row.get("slot_tiers") or row.get("tiers"))
        badges_col = parse_list_field(row.get("slot_badge_tiers") or row.get("badge_tiers"))
        confs_col = parse_list_field(row.get("slot_confs") or row.get("confs") or row.get("slot_scores"))
        tm_col = parse_list_field(row.get("slot_tier_mismatches") or row.get("tier_mismatches"))
        frz_col = parse_list_field(row.get("slot_frozen") or row.get("frozen_mask"))
        emp_col = parse_list_field(row.get("slot_empty") or row.get("slot_bought"))

        out = []
        for idx, op_val in enumerate(ops_col):
            t = parse_int(tiers_col[idx]) if idx < len(tiers_col) else None
            bt = parse_int(badges_col[idx]) if idx < len(badges_col) else None
            cf = parse_float(confs_col[idx]) if idx < len(confs_col) else None
            tm = parse_optional_bool(tm_col[idx]) if idx < len(tm_col) else None
            if tm is None and t is not None and bt is not None and t > 0 and bt > 0:
                tm = t != bt
            frz = parse_bool(frz_col[idx]) if idx < len(frz_col) else False
            emp = (parse_bool(emp_col[idx]) if idx < len(emp_col) else False) or is_empty_op(op_val)
            out.append(
                {
                    "slot_idx": idx,
                    "op_raw": None if is_empty_op(op_val) else str(op_val).strip(),
                    "tier": t,
                    "badge_tier": bt,
                    "conf": cf,
                    "tier_mismatch": bool(tm) if tm is not None else False,
                    "is_frozen": frz,
                    "is_empty": emp,
                    "is_diy_hint": None,
                    "bonds_hint": [],
                }
            )
        return out

    return []


def load_video_rolls(rolls_csv: Path, video_id: str, spec: SpecCatalog) -> list[dict[str, Any]]:
    """Load `<video_id>.rolls.csv` supporting wide, JSON-slot, parallel-list, AND long (1-row-per-slot) layouts."""
    if not rolls_csv.exists() or rolls_csv.stat().st_size == 0:
        return []

    raw_rows: list[dict[str, Any]] = []
    with rolls_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return []
        fieldnames = [fn.strip() for fn in reader.fieldnames]
        for row in reader:
            raw_rows.append({k.strip(): v for k, v in row.items() if k is not None})

    if not raw_rows:
        return []

    # Detect long format (each row has a single `slot_idx` + `op_id`/`op_name`)
    is_long = (
        ("slot_idx" in fieldnames or "slot_index" in fieldnames)
        and not any(re.match(r"^slot_?\d+_", fn) for fn in fieldnames)
        and "slots" not in fieldnames
        and "slots_json" not in fieldnames
        and "slot_ops" not in fieldnames
    )

    normalized: list[dict[str, Any]] = []

    if is_long:
        grouped: dict[Any, list[dict[str, Any]]] = collections.defaultdict(list)
        group_order: list[Any] = []
        for idx, r in enumerate(raw_rows):
            gk = r.get("roll_idx") or r.get("event_idx") or r.get("t_sec") or r.get("timestamp") or idx
            if gk not in grouped:
                group_order.append(gk)
            grouped[gk].append(r)

        for r_idx, gk in enumerate(group_order):
            sub = grouped[gk]
            head = sub[0]
            slots = []
            for s_pos, sr in enumerate(sub):
                if parse_bool(sr.get("is_item", False)) or str(sr.get("kind", "")).lower() == "item":
                    continue
                op_id_raw = sr.get("op_id") or sr.get("chess_id") or sr.get("id")
                op_name_raw = sr.get("op_name") or sr.get("name") or sr.get("op")
                op_raw = op_id_raw or op_name_raw
                tier = parse_int(sr.get("tier") if sr.get("tier") not in (None, "") else sr.get("matched_tier"))
                badge_tier = parse_int(sr.get("badge_tier") if sr.get("badge_tier") not in (None, "") else sr.get("ui_tier"))
                conf = parse_float(sr.get("conf") if sr.get("conf") not in (None, "") else sr.get("score"))
                tm = parse_optional_bool(sr.get("tier_mismatch"))
                if tm is None and tier is not None and badge_tier is not None and tier > 0 and badge_tier > 0:
                    tm = tier != badge_tier
                slots.append(
                    {
                        "slot_idx": parse_int(sr.get("slot_idx", sr.get("slot_index")), s_pos),
                        "op_id_raw": None if is_empty_op(op_id_raw) else str(op_id_raw).strip(),
                        "op_name_raw": None if is_empty_op(op_name_raw) else str(op_name_raw).strip(),
                        "op_raw": None if is_empty_op(op_raw) else str(op_raw).strip(),
                        "tier": tier,
                        "badge_tier": badge_tier,
                        "conf": conf,
                        "tier_mismatch": bool(tm) if tm is not None else False,
                        "is_frozen": parse_bool(sr.get("frozen", sr.get("is_frozen", False))),
                        "is_empty": parse_bool(sr.get("empty", sr.get("is_empty", sr.get("bought", False))))
                        or is_empty_op(op_raw),
                        "is_diy_hint": parse_optional_bool(sr.get("is_diy", sr.get("diy"))),
                        "bonds_hint": parse_list_field(sr.get("bonds") or sr.get("bond_ids")),
                    }
                )
            slots.sort(key=lambda x: x["slot_idx"])
            normalized.append(_build_normalized_roll_record(head, slots, video_id, r_idx, spec))
    else:
        for r_idx, row in enumerate(raw_rows):
            slots = _extract_slots_from_wide_row(row, spec)
            slots.sort(key=lambda x: x["slot_idx"])
            normalized.append(_build_normalized_roll_record(row, slots, video_id, r_idx, spec))

    return normalized


def _build_normalized_roll_record(
    row: dict[str, Any],
    slots: list[dict[str, Any]],
    video_id: str,
    seq_idx: int,
    spec: SpecCatalog,
) -> dict[str, Any]:
    t_sec = parse_float(
        row.get("ts_sec")
        if row.get("ts_sec") not in (None, "")
        else (
            row.get("t_sec")
            if row.get("t_sec") not in (None, "")
            else row.get("timestamp", row.get("time_sec", row.get("ts", row.get("t"))))
        )
    )
    frame_idx = parse_int(row.get("frame_idx", row.get("frame", row.get("snap_idx"))), seq_idx)
    roll_idx = parse_int(row.get("roll_idx", row.get("snap_idx", row.get("event_idx", row.get("idx")))), seq_idx)
    round_num = parse_int(row.get("round", row.get("round_num", row.get("round_idx"))))
    shop_level = parse_int(row.get("shop_level", row.get("level", row.get("shop_lv"))))
    raw_event = str(
        row.get("event_type") or row.get("transition_type") or row.get("event") or row.get("type") or ""
    ).strip().lower()
    if not raw_event:
        raw_event = "unknown_transition"

    # Trim padding slots if explicit k_slots is provided.
    # Note: extract_shop_rolls.py emits k_slots = total shop slots (1 item + k_chess) alongside item_id/item_name.
    has_item_cols = ("item_id" in row) or ("item_name" in row)
    k_slots_explicit = parse_int(row.get("k_slots", row.get("num_slots", row.get("n_slots", row.get("chess_slots_count")))))
    if has_item_cols and k_slots_explicit is not None and k_slots_explicit >= 4:
        k_chess_explicit = k_slots_explicit - 1
    else:
        k_chess_explicit = k_slots_explicit
    if k_chess_explicit is not None and k_chess_explicit > 0 and len(slots) > k_chess_explicit:
        slots = slots[:k_chess_explicit]
    k_slots = k_chess_explicit if (k_chess_explicit is not None and k_chess_explicit > 0) else len(slots)

    # Enrich each slot from the active patch-era SpecCatalog (preferring exact operator name
    # when present so v3_1 chessId shifts like 矩/星极 and 乌有/历阵锐枪芬 never collide!).
    enriched_slots: list[dict[str, Any]] = []
    for s in slots:
        op_id_raw = s.get("op_id_raw")
        op_name_raw = s.get("op_name_raw")
        op_raw = s.get("op_raw")
        cat = None
        if op_name_raw:
            cat = spec.lookup_operator_by_name(op_name_raw)
        if cat is None and op_id_raw:
            cat = spec.lookup_operator(op_id_raw)
        if cat is None and op_raw:
            cat = spec.lookup_operator(op_raw)

        op_id = cat["op_id"] if cat else (op_id_raw or op_raw)
        op_name = cat["name"] if cat else (op_name_raw or op_id_raw or op_raw)
        tier = s["tier"]
        if (tier is None or tier <= 0) and cat and cat["tier"] > 0:
            tier = int(cat["tier"])
        badge_tier = s["badge_tier"]
        tier_mismatch = bool(s["tier_mismatch"])
        if not tier_mismatch and tier is not None and badge_tier is not None and tier > 0 and badge_tier > 0:
            tier_mismatch = tier != badge_tier

        is_diy = (
            bool(s["is_diy_hint"])
            if s.get("is_diy_hint") is not None
            else (bool(cat["is_diy"]) if cat else False)
        )
        # For built-in operators resolved in the active era's catalog, use the EXACT official
        # era bonds (never merge stale v3_1_1 `slot*_bonds` hints from rolls.csv onto v3_1 ops!).
        bonds: set[str] = set()
        if cat is not None and not cat["is_diy"] and not is_diy:
            bonds.update(cat["bonds"])
        else:
            if cat is not None:
                bonds.update(cat["bonds"])
            for bh in s.get("bonds_hint") or []:
                nb = spec.normalize_bond(bh)
                if nb:
                    bonds.add(nb)
        core_bonds = {b for b in bonds if b in spec.core_bond_set}
        enriched_slots.append(
            {
                "slot_idx": int(s["slot_idx"]),
                "op_id": op_id,
                "op_name": op_name,
                "op_raw": op_raw,
                "tier": tier,
                "badge_tier": badge_tier,
                "conf": s["conf"],
                "tier_mismatch": tier_mismatch,
                "is_frozen": bool(s["is_frozen"]),
                "is_empty": bool(s["is_empty"]) or (op_id is None),
                "is_diy": is_diy,
                "is_backup": bool(s.get("is_backup", False)),
                "bonds": sorted(bonds),
                "core_bonds": sorted(core_bonds),
            }
        )

    # Active top-bar bonds
    active_bonds_raw = None
    has_active_bonds_col = False
    for col in ("active_bonds", "active_top_bonds", "top_bar_bonds", "active_bond_ids"):
        if col in row:
            has_active_bonds_col = True
            active_bonds_raw = row.get(col)
            break
    has_active_bonds_info = has_active_bonds_col and str(active_bonds_raw or "").strip().lower() not in ("", "none", "null", "nan")
    # Distinguish explicit empty list "[]" (info present, 0 active bonds) from missing ""
    if has_active_bonds_col and str(active_bonds_raw or "").strip() == "[]":
        has_active_bonds_info = True
    active_bonds_norm: list[str] = []
    active_bond_layers: dict[str, int] = {}
    if has_active_bonds_info:
        for b in parse_list_field(active_bonds_raw):
            b_str = str(b).strip()
            if not b_str:
                continue
            b_parts = b_str.split(":", 1)
            b_head = b_parts[0].strip()
            nb = spec.normalize_bond(b_head)
            if nb:
                active_bonds_norm.append(nb)
                if len(b_parts) == 2:
                    lv_int = parse_int(b_parts[1].strip())
                    if lv_int is not None:
                        prev_v = active_bond_layers.get(nb)
                        if prev_v is None or lv_int > prev_v:
                            active_bond_layers[nb] = lv_int
        active_bonds_norm = sorted(set(active_bonds_norm))

    mira_active_any = "miraShip" in active_bonds_norm
    mira_layers_obs = active_bond_layers.get("miraShip")
    prev_diff_slots_raw = parse_int(row.get("prev_diff_slots"))

    frozen_carryover_col = parse_optional_bool(
        row.get("frozen_carryover", row.get("has_frozen_carryover", row.get("prev_frozen")))
    )
    num_frozen_slots = sum(1 for s in enriched_slots if s["is_frozen"])
    num_frozen_col = parse_int(row.get("num_frozen_carryover", row.get("num_frozen")), 0) or 0
    frozen_carryover = bool(frozen_carryover_col) or (num_frozen_slots > 0) or (num_frozen_col > 0)

    is_free_refresh = (raw_event == "free_refresh") or parse_bool(
        row.get("is_free_refresh", row.get("free_refresh", False))
    )

    audit_crop_path = str(
        row.get("audit_crop_path") or row.get("crop_path") or row.get("audit_image") or ""
    ).strip()

    item_id_raw = str(row.get("item_id") or "").strip() or None
    item_name_raw = str(row.get("item_name") or "").strip() or None
    item_tier_val = parse_int(row.get("item_tier"))
    item_conf_val = parse_float(row.get("item_conf"))

    return {
        "video_id": video_id,
        "roll_idx": roll_idx,
        "seq_idx": seq_idx,
        "t_sec": t_sec,
        "frame_idx": frame_idx,
        "round": round_num,
        "shop_level": shop_level,
        "event_type": raw_event,
        "k_slots": k_slots,
        "slots": enriched_slots,
        "item_id": item_id_raw,
        "item_name": item_name_raw,
        "item_tier": item_tier_val,
        "item_conf": item_conf_val,
        "frozen_carryover": frozen_carryover,
        "num_frozen_slots": max(num_frozen_slots, num_frozen_col),
        "is_free_refresh": is_free_refresh,
        "gold": parse_int(row.get("gold", row.get("funds", row.get("shop_gold")))),
        "active_bonds": active_bonds_norm,
        "active_bond_layers": active_bond_layers,
        "mira_active_any": mira_active_any,
        "mira_layers_obs": mira_layers_obs,
        "prev_diff_slots_raw": prev_diff_slots_raw,
        "has_active_bonds_info": has_active_bonds_info,
        "audit_crop_path": audit_crop_path,
    }


def extract_special_buy_events(snapshots_jsonl: Path | None) -> dict[str, list[tuple[float, int | None]]]:
    """Scan `<video_id>.snapshots.jsonl` for exact shop purchases of special-refresh triggers:
    - `chess_char_4_09_a` (灵知: queues 1–3 special 谢拉格 refresh charges)
    - `chess_item_5_09_e_a` (人事部记录: immediate full same-bond special refresh on equip)
    - `chess_item_5_06_e_a` (投机骰子: replaces player's active command from 3 random commands)
    """
    out: dict[str, list[tuple[float, int | None]]] = {
        "lingzhi": [],
        "hr_record": [],
        "spec_dice": [],
    }
    if not snapshots_jsonl or not snapshots_jsonl.exists():
        return out
    prev_slots: dict[int, str] = {}
    prev_round: int | None = None
    try:
        with snapshots_jsonl.open("r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    s = json.loads(ln)
                except Exception:
                    continue
                ts = parse_float(s.get("ts_sec"))
                rnd = parse_int(s.get("round"))
                ev = str(s.get("event_type") or "").strip().lower()
                cur_slots: dict[int, str] = {}
                for sl in s.get("slots") or []:
                    if not isinstance(sl, dict):
                        continue
                    idx = parse_int(sl.get("slot_idx"))
                    st = str(sl.get("status") or "").upper()
                    cid = str(sl.get("id") or "").strip()
                    if idx is not None and st == "OCCUPIED" and cid:
                        cur_slots[idx] = cid
                if ev == "buy_only" and ts is not None and prev_slots and (prev_round is None or rnd == prev_round):
                    for idx, old_id in prev_slots.items():
                        if idx not in cur_slots:
                            if old_id == "chess_char_4_09_a":
                                out["lingzhi"].append((ts, rnd))
                            elif old_id == "chess_item_5_09_e_a":
                                out["hr_record"].append((ts, rnd))
                            elif old_id == "chess_item_5_06_e_a":
                                out["spec_dice"].append((ts, rnd))
                prev_slots = cur_slots
                prev_round = rnd
    except Exception:
        pass
    return out


def infer_match_core_bonds(
    rolls: list[dict[str, Any]],
    qc: dict[str, Any],
    snapshots_jsonl: Path | None,
    spec: SpecCatalog,
    conf_threshold: float,
) -> dict[str, Any]:
    """Infer active & banned core bonds for a match by cross-checking opening briefing
    (if present in qc/snapshots), qc.json observations, and high-conf matched draws."""
    all_core = list(spec.core_bond_ids)
    core_set = set(all_core)

    # 1. Count core bonds across all matched draws in clean rolls
    strict_counts: collections.Counter[str] = collections.Counter()
    all_counts: collections.Counter[str] = collections.Counter()
    total_core_draws = 0

    for r in rolls:
        for s in r["slots"]:
            if s["is_empty"] or not s["op_id"]:
                continue
            c_bonds = [b for b in s["core_bonds"] if b in core_set]
            if not c_bonds:
                continue
            conf = s["conf"]
            high_conf = (conf is None or conf >= conf_threshold) and not s["tier_mismatch"]
            for cb in c_bonds:
                all_counts[cb] += 1
                if high_conf:
                    strict_counts[cb] += 1
            if high_conf:
                total_core_draws += 1

    # 2. Check qc.json observed/briefing fields
    qc_obs: set[str] = set()
    for b in parse_list_field(qc.get("observed_core_bonds")):
        nb = spec.normalize_core_bond(b)
        if nb:
            qc_obs.add(nb)

    briefing_active: set[str] = set()
    briefing_banned: set[str] = set()
    for key in ("briefing_active_core_bonds", "opening_active_core_bonds", "active_core_bonds"):
        for b in parse_list_field(qc.get(key)):
            nb = spec.normalize_core_bond(b)
            if nb:
                briefing_active.add(nb)
    for key in ("briefing_banned_core_bonds", "opening_banned_core_bonds"):
        for b in parse_list_field(qc.get(key)):
            nb = spec.normalize_core_bond(b)
            if nb:
                briefing_banned.add(nb)

    # Optional: peek first 20 lines of snapshots.jsonl for briefing metadata if not in qc
    if not briefing_active and not briefing_banned and snapshots_jsonl and snapshots_jsonl.exists():
        try:
            with snapshots_jsonl.open("r", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if i >= 20:
                        break
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        for key in ("briefing_active_core_bonds", "active_core_bonds"):
                            for b in parse_list_field(obj.get(key)):
                                nb = spec.normalize_core_bond(b)
                                if nb:
                                    briefing_active.add(nb)
                        for key in ("briefing_banned_core_bonds", "banned_core_bonds"):
                            for b in parse_list_field(obj.get(key)):
                                nb = spec.normalize_core_bond(b)
                                if nb:
                                    briefing_banned.add(nb)
                        if briefing_active or briefing_banned:
                            break
        except Exception:
            pass

    if briefing_banned and not briefing_active:
        briefing_active = core_set - briefing_banned
    elif briefing_active and not briefing_banned:
        briefing_banned = core_set - briefing_active

    # 3. Combine counts & decide active vs banned
    counts = strict_counts if sum(strict_counts.values()) > 0 else all_counts
    observed_from_draws = sorted(b for b, c in counts.items() if c > 0)
    if not observed_from_draws and qc_obs:
        observed_from_draws = sorted(qc_obs)

    n_obs = len(observed_from_draws)
    expected_active = 5  # mode_multi_abyss bans 5 of 10 core bonds

    if len(briefing_active) == expected_active:
        inferred_active = sorted(briefing_active)
        inferred_banned = sorted(core_set - briefing_active)
        # Cross-check: how many high-conf draws fell in briefing-banned bonds?
        banned_hits = sum(counts.get(b, 0) for b in inferred_banned)
        active_hits = sum(counts.get(b, 0) for b in inferred_active)
        if active_hits + banned_hits > 0:
            agree = active_hits / (active_hits + banned_hits)
            conf = round(max(0.1, min(0.999, 0.999 * agree)), 4)
        else:
            conf = 0.95
        source = "briefing+observed"
    elif n_obs == expected_active:
        inferred_active = observed_from_draws
        inferred_banned = sorted(core_set - set(inferred_active))
        min_active_cnt = min(counts.get(b, 1) for b in inferred_active)
        # Probability an actually active core bond was missed in `total_core_draws` (~0.06 min share)
        miss_prob = (1.0 - 0.06) ** max(1, total_core_draws)
        # Also penalize if least-frequent active bond only appeared once
        support_factor = 1.0 if min_active_cnt >= 3 else (0.90 if min_active_cnt == 2 else 0.78)
        conf = round(max(0.25, min(0.999, (1.0 - miss_prob) * support_factor)), 4)
        source = "observed_exact5"
    elif n_obs > expected_active:
        # Rank by frequency; top 5 are active, >5 could be OCR noise or non-Abyss mode
        ranked = sorted(all_core, key=lambda b: (-counts.get(b, 0), b))
        inferred_active = sorted(ranked[:expected_active])
        inferred_banned = sorted(ranked[expected_active:])
        c5 = max(1, counts.get(ranked[expected_active - 1], 1))
        c6 = counts.get(ranked[expected_active], 0)
        noise_ratio = c6 / c5
        conf = round(max(0.05, min(0.90, 0.85 * (1.0 - min(1.0, noise_ratio)))), 4)
        source = "observed_noisy_gt5"
    elif n_obs > 0:
        # Fewer than 5 observed (short video or sparse draws) -> unobserved are candidate bans, lower conf
        inferred_active = observed_from_draws
        inferred_banned = sorted(core_set - set(inferred_active))
        conf = round(min(0.65, 0.12 * n_obs * (1.0 - (1.0 - 0.06) ** max(1, total_core_draws))), 4)
        source = "observed_incomplete_lt5"
    else:
        # Fallback to qc.json directly
        qc_banned = sorted(
            b for b in (spec.normalize_core_bond(x) for x in parse_list_field(qc.get("inferred_banned_core_bonds"))) if b
        )
        inferred_banned = qc_banned
        inferred_active = sorted(core_set - set(qc_banned)) if qc_banned else []
        conf = 0.25 if qc_banned else 0.0
        source = "qc_fallback"

    return {
        "n_observed_core_bonds": n_obs,
        "observed_core_bonds": observed_from_draws,
        "inferred_active_core_bonds": inferred_active,
        "inferred_banned_core_bonds": inferred_banned,
        "ban_inference_conf": conf,
        "ban_inference_source": source,
        "core_bond_draw_counts": {b: int(counts.get(b, 0)) for b in all_core if counts.get(b, 0) > 0},
    }


def collect_match_diy_stats(
    rolls: list[dict[str, Any]], qc: dict[str, Any], spec: SpecCatalog, conf_threshold: float
) -> dict[str, Any]:
    """Identify distinct DIY tier-5 and tier-6 operators observed in this match."""
    diy_t5: set[str] = set()
    diy_t6: set[str] = set()
    diy_other: set[str] = set()

    for r in rolls:
        for s in r["slots"]:
            if s["is_empty"] or not s["op_id"]:
                continue
            if s["conf"] is not None and s["conf"] < conf_threshold:
                continue
            if s["is_diy"]:
                # Avoid collapsing distinct DIY slot IDs (`chess_char_5_diy1_a` vs `diy2_a`)
                # that share the generic placeholder name "甄选干员".
                nm = s["op_name"] or ""
                label = s["op_id"] if (not nm or nm in ("甄选干员", "DIY")) else nm
                t = s["tier"]
                if t == 5:
                    diy_t5.add(label)
                elif t == 6:
                    diy_t6.add(label)
                else:
                    diy_other.add(label)

    for raw_name in parse_list_field(qc.get("observed_diy_names")):
        nm = str(raw_name).strip()
        if not nm or nm.lower() in EMPTY_SENTINELS:
            continue
        cat = spec.lookup_operator(nm)
        label = cat["name"] if cat else nm
        t = int(cat["tier"]) if (cat and cat["tier"] > 0) else 0
        if t == 5:
            diy_t5.add(label)
        elif t == 6:
            diy_t6.add(label)
        else:
            diy_other.add(label)

    all_diy = sorted(diy_t5 | diy_t6 | diy_other)
    return {
        "num_diy_observed_in_match_t5": len(diy_t5),
        "num_diy_observed_in_match_t6": len(diy_t6),
        "observed_diy_names_t5": sorted(diy_t5),
        "observed_diy_names_t6": sorted(diy_t6),
        "observed_diy_names": all_diy,
    }


def compute_same_page_dup_pairs(slots: list[dict[str, Any]]) -> tuple[int, set[str]]:
    """Count unordered duplicate operator pairs among non-empty matched chess slots."""
    counts: collections.Counter[str] = collections.Counter()
    for s in slots:
        if not s["is_empty"] and s["op_id"]:
            counts[s["op_id"]] += 1
    dup_pairs = sum(c * (c - 1) // 2 for c in counts.values() if c >= 2)
    dup_ops = {op for op, c in counts.items() if c >= 2}
    return dup_pairs, dup_ops


def compute_multiset_overlap(curr_ops: list[str], prev_ops: list[str]) -> int:
    c1 = collections.Counter(curr_ops)
    c2 = collections.Counter(prev_ops)
    return sum(min(c1[k], c2[k]) for k in c1.keys() & c2.keys())


def discover_audit_crops_for_video(
    extracted_dir: Path, video_id: str, rolls: list[dict[str, Any]]
) -> list[tuple[Path, str]]:
    """Locate audit crop images for a given accepted video with readable captions."""
    found: dict[Path, str] = {}

    # 1. Explicit paths referenced in rolls.csv
    for r in rolls:
        cp = r.get("audit_crop_path")
        if cp:
            p = Path(cp)
            if not p.is_absolute():
                p = extracted_dir / p
            if p.exists() and p.is_file():
                ops_str = ",".join((s["op_name"] or "?") for s in r["slots"][:5])
                cap = f"{video_id} R{r['round']} L{r['shop_level']} {r['event_type']} | {ops_str}"
                found[p.resolve()] = cap

    # 2. Common directory/glob layouts emitted by extract_shop_rolls.py
    glob_patterns = [
        extracted_dir / f"{video_id}_audit_crops",
        extracted_dir / "audit_crops" / video_id,
        extracted_dir / "crops" / video_id,
        extracted_dir / video_id / "audit_crops",
    ]
    img_exts = (".png", ".jpg", ".jpeg", ".webp")
    for folder in glob_patterns:
        if folder.exists() and folder.is_dir():
            for p in sorted(folder.iterdir()):
                if p.is_file() and p.suffix.lower() in img_exts:
                    rp = p.resolve()
                    found.setdefault(rp, f"{video_id} | {p.stem}")

    for flat_dir in (extracted_dir, extracted_dir / "audit_crops", extracted_dir / "crops"):
        if flat_dir.exists() and flat_dir.is_dir():
            for p in sorted(flat_dir.glob(f"{video_id}*")):
                if p.is_file() and p.suffix.lower() in img_exts:
                    name_low = p.name.lower()
                    if "calib" in name_low:
                        continue
                    rp = p.resolve()
                    found.setdefault(rp, f"{video_id} | {p.stem}")

    return list(found.items())


def _load_font(size: int) -> Any:
    if not HAS_PIL:
        return None
    win_fonts = [
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\arial.ttf"),
    ]
    for fp in win_fonts:
        if fp.exists():
            try:
                return ImageFont.truetype(str(fp), size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def build_audit_contact_sheet(
    crops_by_video: dict[str, list[tuple[Path, str]]],
    out_path: Path,
    max_tiles: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Stratified random sample of audit crops across ALL accepted videos stitched into one PNG."""
    if not HAS_PIL:
        return {"created": False, "reason": "PIL_not_installed", "num_tiles": 0}

    non_empty = {vid: items for vid, items in crops_by_video.items() if items}
    if not non_empty:
        return {"created": False, "reason": "no_audit_crops_found", "num_tiles": 0}

    rng = random.Random(seed)
    vids = sorted(non_empty.keys())
    shuffled_by_vid: dict[str, list[tuple[Path, str]]] = {}
    for vid in vids:
        arr = list(non_empty[vid])
        rng.shuffle(arr)
        shuffled_by_vid[vid] = arr

    # Round-robin stratified sampling across videos so every accepted video is represented
    sampled: list[tuple[str, Path, str]] = []
    cursors = {vid: 0 for vid in vids}
    while len(sampled) < max_tiles:
        progressed = False
        for vid in vids:
            if len(sampled) >= max_tiles:
                break
            c = cursors[vid]
            if c < len(shuffled_by_vid[vid]):
                p, cap = shuffled_by_vid[vid][c]
                sampled.append((vid, p, cap))
                cursors[vid] += 1
                progressed = True
        if not progressed:
            break

    if not sampled:
        return {"created": False, "reason": "empty_sample", "num_tiles": 0}

    # Determine tile dimensions from median aspect ratio
    tile_w = 360
    tile_img_h = 110
    header_h = 24
    tile_h = tile_img_h + header_h
    pad = 6
    cols = 4 if len(sampled) <= 32 else 5
    rows_n = math.ceil(len(sampled) / cols)

    canvas_w = cols * tile_w + (cols + 1) * pad
    canvas_h = rows_n * tile_h + (rows_n + 1) * pad + 34
    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 20, 26))
    draw = ImageDraw.Draw(canvas)
    title_font = _load_font(16)
    cap_font = _load_font(12)

    n_vids_repr = len({vid for vid, _, _ in sampled})
    draw.text(
        (pad, 8),
        f"Stronghold Protocol Shop Roll Audit Sheet | {len(sampled)} random rolls across {n_vids_repr} videos (seed={seed})",
        fill=(235, 240, 248),
        font=title_font,
    )

    placed = 0
    for idx, (_vid, img_path, caption) in enumerate(sampled):
        try:
            with Image.open(img_path) as im:
                im_rgb = im.convert("RGB")
                # Fit preserving aspect ratio into (tile_w, tile_img_h)
                iw, ih = im_rgb.size
                scale = min(tile_w / max(1, iw), tile_img_h / max(1, ih))
                nw = max(1, int(round(iw * scale)))
                nh = max(1, int(round(ih * scale)))
                resized = im_rgb.resize((nw, nh), Image.Resampling.LANCZOS)
        except Exception:
            continue

        r_i = placed // cols
        c_i = placed % cols
        x0 = pad + c_i * (tile_w + pad)
        y0 = 34 + pad + r_i * (tile_h + pad)

        draw.rectangle([x0, y0, x0 + tile_w, y0 + tile_h], fill=(30, 34, 44), outline=(70, 78, 96))
        draw.rectangle([x0, y0, x0 + tile_w, y0 + header_h], fill=(42, 48, 64))
        draw.text((x0 + 4, y0 + 4), caption[:52], fill=(240, 244, 250), font=cap_font)

        ox = x0 + (tile_w - nw) // 2
        oy = y0 + header_h + (tile_img_h - nh) // 2
        canvas.paste(resized, (ox, oy))
        placed += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")
    return {
        "created": True,
        "path": str(out_path),
        "num_tiles": placed,
        "num_videos_represented": n_vids_repr,
        "total_available_crops": sum(len(v) for v in non_empty.values()),
    }


def compute_empirical_vs_theoretical_check(
    card_df: pd.DataFrame,
    rolls_df: pd.DataFrame,
    theo_by_lv: dict[int, dict[str, Any]],
    theo_source: str,
) -> dict[str, Any]:
    """Compare empirical clean-baseline tier distribution, same-page duplicate rate, and
    consecutive-roll overlap against the exact theoretical copy-weighted baseline."""
    report: dict[str, Any] = {
        "theoretical_source": theo_source,
        "by_shop_level": {},
    }
    if card_df.empty:
        return report

    base_cards = card_df[card_df["is_clean_baseline_roll"] & card_df["tier"].notna()].copy()
    if base_cards.empty:
        base_cards = card_df[card_df["is_complete_roll"] & card_df["tier"].notna()].copy()
        report["subset_used"] = "is_complete_roll_fallback"
    else:
        report["subset_used"] = "is_clean_baseline_roll"

    base_rolls = rolls_df[rolls_df["is_clean_baseline_roll"]].copy() if not rolls_df.empty else pd.DataFrame()

    for lv in range(1, 7):
        sub = base_cards[base_cards["shop_level"] == lv]
        n = int(len(sub))
        if n == 0:
            continue
        t_counts = sub["tier"].astype(int).value_counts().to_dict()
        lv_meta = theo_by_lv.get(lv, {})
        lv_theo = lv_meta.get("tier_probs", {})
        tiers_detail: dict[str, Any] = {}
        chi2_stat = 0.0
        max_abs_diff = 0.0
        for t in range(1, lv + 1):
            obs = int(t_counts.get(t, 0))
            p_emp = obs / n
            p_th = float(lv_theo.get(t, 0.0))
            exp_n = p_th * n
            diff = p_emp - p_th
            max_abs_diff = max(max_abs_diff, abs(diff))
            se = math.sqrt(max(1e-12, p_th * (1.0 - p_th) / n)) if 0.0 < p_th < 1.0 else None
            z = (diff / se) if se else None
            if exp_n >= 1.0:
                chi2_stat += ((obs - exp_n) ** 2) / exp_n
            tiers_detail[f"T{t}"] = {
                "count": obs,
                "emp_prob": round(p_emp, 5),
                "theo_prob": round(p_th, 5),
                "diff": round(diff, 5),
                "z_score": round(z, 2) if z is not None else None,
            }

        # Same-page duplicate rate & prev-roll overlap summary at this level
        r_sub = base_rolls[base_rolls["shop_level"] == lv] if not base_rolls.empty else pd.DataFrame()
        dup_rate = float(r_sub["same_page_has_dup"].mean()) if len(r_sub) > 0 else None
        overlap_sub = r_sub[r_sub["has_prev_roll_in_round"] & r_sub["prev_roll_same_level"]] if len(r_sub) > 0 else pd.DataFrame()
        overlap_mean = (
            float(overlap_sub["prev_roll_overlap_count"].mean())
            if len(overlap_sub) > 0
            else None
        )

        report["by_shop_level"][str(lv)] = {
            "n_card_draws": n,
            "n_rolls": int(len(r_sub)),
            "chi2_stat": round(chi2_stat, 3),
            "df": max(0, lv - 1),
            "max_abs_tier_diff": round(max_abs_diff, 5),
            "emp_same_page_has_dup_rate": round(dup_rate, 5) if dup_rate is not None else None,
            "theo_same_page_dup_iid": round(lv_meta["theo_same_page_dup_iid"], 5)
            if lv_meta.get("theo_same_page_dup_iid") is not None
            else None,
            "theo_same_page_dup_hyp": round(lv_meta["theo_same_page_dup_hyp"], 5)
            if lv_meta.get("theo_same_page_dup_hyp") is not None
            else None,
            "emp_prev_roll_same_level_overlap_mean": round(overlap_mean, 5) if overlap_mean is not None else None,
            "theo_overlap_multiset_iid": round(lv_meta["theo_overlap_multiset_iid"], 5)
            if lv_meta.get("theo_overlap_multiset_iid") is not None
            else None,
            "tiers": tiers_detail,
        }
    return report


def export_table(df: pd.DataFrame, out_dir: Path, stem: str, write_csv: bool = True, write_parquet: bool = True) -> list[str]:
    written: list[str] = []
    if write_csv:
        csv_p = out_dir / f"{stem}.csv"
        df.to_csv(csv_p, index=False, encoding="utf-8-sig")
        written.append(str(csv_p))
    if write_parquet:
        if HAS_PYARROW:
            pq_p = out_dir / f"{stem}.parquet"
            df.to_parquet(pq_p, index=False, engine="pyarrow")
            written.append(str(pq_p))
        else:
            gz_p = out_dir / f"{stem}.csv.gz"
            df.to_csv(gz_p, index=False, encoding="utf-8", compression="gzip")
            written.append(str(gz_p))
    return written


def clean_dataset(args: argparse.Namespace) -> dict[str, Any]:
    work_dir = Path(args.work_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    spec_path = Path(args.spec).resolve() if args.spec else None
    fallback_dir = Path(args.fallback_game_data_dir) if args.fallback_game_data_dir else None
    v3_1_dir = Path(args.v3_1_game_data_dir) if getattr(args, "v3_1_game_data_dir", None) else None

    spec = SpecCatalog(spec_path, fallback_game_data_dir=fallback_dir, era_label="v3_1_1")
    spec_v3_1: SpecCatalog | None = None
    if v3_1_dir and (v3_1_dir / "chess.json").exists():
        spec_v3_1 = SpecCatalog(
            spec_path,
            fallback_game_data_dir=fallback_dir,
            override_game_data_dir=v3_1_dir,
            era_label="v3_1",
        )

    if args.extracted_dir:
        extracted_dir = Path(args.extracted_dir).resolve()
    else:
        cand = work_dir / "extracted"
        extracted_dir = cand if cand.exists() and (any(cand.glob("*.rolls.csv")) or any(cand.glob("*.qc.json"))) else work_dir

    manifest_override = Path(args.manifest).resolve() if args.manifest else None
    manifest_idx = load_manifest_index(work_dir, manifest_override)
    accepted_videos, video_stats = discover_accepted_videos(work_dir, extracted_dir)

    drop_counts: collections.Counter[str] = collections.Counter()
    all_transition_rows: list[dict[str, Any]] = []
    clean_roll_rows: list[dict[str, Any]] = []
    card_draw_rows: list[dict[str, Any]] = []
    match_summary_rows: list[dict[str, Any]] = []
    crops_by_video: dict[str, list[tuple[Path, str]]] = {}

    total_raw_rows_loaded = 0

    for v_item in accepted_videos:
        vid = v_item["video_id"]
        qc = v_item["qc"]
        meta = manifest_idx.get(vid, {})

        uploader = str(meta.get("uploader") or qc.get("uploader") or "unknown").strip()
        bvid = str(meta.get("bvid") or "").strip()
        page = parse_int(meta.get("page"), 1) or 1
        upload_date = str(meta.get("upload_date") or "").strip()
        duration_sec = parse_float(meta.get("duration_sec"), 0.0) or 0.0
        patch_era, version_hint = resolve_patch_era(meta, qc, upload_date)
        video_resolution = format_video_resolution(qc)
        active_spec = spec_v3_1 if (patch_era == "v3_1_pre1202" and spec_v3_1 is not None) else spec
        DIRECT_SHOP_MOD_BANDS = {
            "band_support", "band_yan", "band_pepe", "band_high",
            "band_transfer", "band_iberia", "band_equipment",
            "band_substitute", "band_random",
        }
        DIRECT_SHOP_MOD_NAMES = {
            "雅拉", "杜遥夜", "佩佩", "渡桥", "风丸",
            "引星棘刺", "Mechanist", "巫恋", "追随者们", "“追随者们”",
        }
        band_hint_id = str(meta.get("band_hint_id") or meta.get("band_hint") or "").strip()
        band_hint_name = str(
            meta.get("band_hint_name") or meta.get("band_hint") or band_hint_id or "unknown"
        ).strip()
        band_known = bool(band_hint_id) and band_hint_name.lower() not in ("", "unknown", "none", "<unknown>")
        band_modifies_shop = (
            parse_bool(meta.get("band_modifies_shop", False))
            or (band_hint_id in active_spec.shop_modifying_bands)
            or (band_hint_id in DIRECT_SHOP_MOD_BANDS)
            or (band_hint_name in DIRECT_SHOP_MOD_NAMES)
        )

        raw_rolls = load_video_rolls(v_item["rolls_csv"], vid, active_spec)
        total_raw_rows_loaded += len(raw_rolls)

        # Sort chronologically
        raw_rolls.sort(key=lambda r: (
            r["t_sec"] if r["t_sec"] is not None else float("inf"),
            r["frame_idx"] if r["frame_idx"] is not None else 0,
            r["seq_idx"],
        ))

        # Pass 1: Drop malformed + deduplicate exact consecutive timestamps & dt < dup_dt_sec identical glitches
        dedup_transitions: list[dict[str, Any]] = []
        prev_rec: dict[str, Any] | None = None
        prev_sig: tuple[Any, ...] | None = None

        for rec in raw_rolls:
            if rec["t_sec"] is None or len(rec["slots"]) == 0:
                drop_counts["drop_malformed_row"] += 1
                continue

            slots_sig = tuple((s["op_id"] or "", s["is_empty"], s["is_frozen"]) for s in rec["slots"])
            curr_sig = (rec["round"], rec["shop_level"], slots_sig)

            if prev_rec is not None and prev_sig is not None:
                dt = rec["t_sec"] - prev_rec["t_sec"]
                if abs(dt) < 1e-6 and curr_sig == prev_sig:
                    drop_counts["drop_exact_dup_timestamp"] += 1
                    continue
                if 0.0 <= dt < args.dup_dt_sec and curr_sig == prev_sig:
                    drop_counts["drop_fast_glitch_dup"] += 1
                    continue

            dedup_transitions.append(rec)
            prev_rec = rec
            prev_sig = curr_sig

        # Pass 2: Infer per-match active/banned core bonds & DIY operators using all deduplicated refresh events
        refresh_candidates = [r for r in dedup_transitions if r["event_type"] in PRIMARY_REFRESH_EVENTS]
        ban_info = infer_match_core_bonds(
            rolls=refresh_candidates if refresh_candidates else dedup_transitions,
            qc=qc,
            snapshots_jsonl=v_item["snapshots_jsonl"],
            spec=active_spec,
            conf_threshold=args.conf_threshold,
        )
        diy_info = collect_match_diy_stats(
            rolls=refresh_candidates if refresh_candidates else dedup_transitions,
            qc=qc,
            spec=active_spec,
            conf_threshold=args.conf_threshold,
        )
        special_buys = extract_special_buy_events(v_item["snapshots_jsonl"])

        # Pass 3: Walk ALL deduplicated transitions chronologically to track preceding unbought slots
        # accurately across buy_only / freeze_toggle transitions before filtering to primary refreshes!
        last_unbought_ops_in_round: list[str] | None = None
        last_slot_ids_in_round: list[str | None] | None = None
        last_item_id_in_round: str | None = None
        last_level_in_round: int | None = None
        last_round: int | None = None
        mira_ge100_latched = False
        lingzhi_charges_left = 0
        lingzhi_buy_idx = 0
        hr_buy_idx = 0
        dice_latched = False
        dice_buy_idx = 0
        clean_refresh_count_by_round: collections.Counter[int] = collections.Counter()
        # History of clean refreshes in this match: (t_sec, round, shop_level, unbought_ops, item_id)
        clean_refresh_history: list[tuple[float, int, int, list[str], str | None]] = []
        vid_clean_rolls: list[dict[str, Any]] = []
        vid_card_draws: list[dict[str, Any]] = []

        for trans_idx, rec in enumerate(dedup_transitions):
            rnd = rec["round"]
            lv = rec["shop_level"]
            ev = rec["event_type"]
            slots = rec["slots"]
            k_slots = rec["k_slots"]

            if rnd != last_round:
                last_unbought_ops_in_round = None
                last_slot_ids_in_round = None
                last_item_id_in_round = None
                last_level_in_round = None
                last_round = rnd
                lingzhi_charges_left = 0

            # Latch miraShip >= 100 once observed (permanent for remainder of match)
            if rec.get("mira_layers_obs") is not None and rec["mira_layers_obs"] >= 100:
                mira_ge100_latched = True

            # Advance purchase-triggered special-refresh trackers up to current t_sec
            cur_ts = rec["t_sec"]
            while lingzhi_buy_idx < len(special_buys["lingzhi"]) and special_buys["lingzhi"][lingzhi_buy_idx][0] <= cur_ts:
                b_ts, b_rnd = special_buys["lingzhi"][lingzhi_buy_idx]
                if b_rnd is None or b_rnd == rnd:
                    lingzhi_charges_left = max(lingzhi_charges_left, 3)  # up to 3x via 投资人
                lingzhi_buy_idx += 1
            after_buy_hr_record = False
            while hr_buy_idx < len(special_buys["hr_record"]) and special_buys["hr_record"][hr_buy_idx][0] <= cur_ts:
                b_ts, b_rnd = special_buys["hr_record"][hr_buy_idx]
                if (cur_ts - b_ts) <= 25.0 and (b_rnd is None or b_rnd == rnd):
                    after_buy_hr_record = True
                hr_buy_idx += 1
            while dice_buy_idx < len(special_buys["spec_dice"]) and special_buys["spec_dice"][dice_buy_idx][0] <= cur_ts:
                dice_latched = True
                dice_buy_idx += 1

            # Record compact transition row for all_transitions_clean.parquet
            all_transition_rows.append(
                {
                    "video_id": vid,
                    "transition_idx": trans_idx,
                    "roll_idx": rec["roll_idx"],
                    "t_sec": rec["t_sec"],
                    "frame_idx": rec["frame_idx"],
                    "round": rnd,
                    "shop_level": lv,
                    "event_type": ev,
                    "k_slots": k_slots,
                    "slot_op_ids": "|".join(s["op_id"] or "" for s in slots),
                    "slot_op_names": "|".join(s["op_name"] or "" for s in slots),
                    "slot_tiers": "|".join(str(s["tier"] or "") for s in slots),
                    "slot_confs": "|".join(f"{s['conf']:.3f}" if s["conf"] is not None else "" for s in slots),
                    "slot_empty_mask": "|".join("1" if s["is_empty"] else "0" for s in slots),
                    "slot_frozen_mask": "|".join("1" if s["is_frozen"] else "0" for s in slots),
                    "frozen_carryover": rec["frozen_carryover"],
                    "uploader": uploader,
                    "patch_era": patch_era,
                    "version_hint": version_hint,
                    "video_resolution": video_resolution,
                    "band_hint_id": band_hint_id,
                    "band_modifies_shop": band_modifies_shop,
                }
            )

            # Current unbought (non-empty) chess operators visible in shop
            curr_unbought_ops = [s["op_id"] for s in slots if not s["is_empty"] and s["op_id"]]
            curr_unbought_excl_frozen = [
                s["op_id"] for s in slots if (not s["is_empty"] and not s["is_frozen"] and s["op_id"])
            ]

            # Rule 1: Event type filter for primary refresh table
            if ev not in PRIMARY_REFRESH_EVENTS:
                if ev in DROP_TRACKED_EVENTS:
                    drop_counts[f"drop_event_{ev}"] += 1
                else:
                    drop_counts["drop_event_other"] += 1
                # IMPORTANT: update last_unbought_ops_in_round so buy_only reflects actual remaining unbought cards!
                if ev in ("buy_only", "freeze_toggle", "level_up_expand"):
                    last_unbought_ops_in_round = curr_unbought_ops
                    last_slot_ids_in_round = [None if s["is_empty"] else s["op_id"] for s in slots]
                    last_item_id_in_round = rec.get("item_id")
                    if lv in range(1, 7):
                        last_level_in_round = lv
                continue

            # Rule 3: Validate shop_level in 1..6, round in 1..16 (16 = Abyss hidden round ??), k_slots == expected_slots[shop_level]
            if lv not in range(1, 7):
                drop_counts["drop_invalid_shop_level"] += 1
                last_unbought_ops_in_round = curr_unbought_ops
                continue
            if rnd not in range(1, 17):
                drop_counts["drop_invalid_round"] += 1
                last_unbought_ops_in_round = curr_unbought_ops
                continue
            exp_k = active_spec.expected_slots.get(lv)
            if exp_k is not None and k_slots != exp_k:
                drop_counts["drop_slot_count_mismatch"] += 1
                last_unbought_ops_in_round = curr_unbought_ops
                last_level_in_round = lv
                continue

            # Compute quality metrics & flags
            n_matched = sum(1 for s in slots if not s["is_empty"] and s["op_id"])
            n_high_conf = sum(
                1
                for s in slots
                if (not s["is_empty"] and s["op_id"] and s["conf"] is not None and s["conf"] >= args.conf_threshold)
            )
            n_tier_mismatches = sum(1 for s in slots if s["tier_mismatch"])
            confs_valid = [s["conf"] for s in slots if s["conf"] is not None]
            min_conf = min(confs_valid) if confs_valid else None
            mean_conf = (sum(confs_valid) / len(confs_valid)) if confs_valid else None

            is_complete_roll = (
                (n_matched == k_slots)
                and (n_high_conf == k_slots)
                and (n_tier_mismatches == 0)
            )

            # Behavioral & mechanical special-refresh detectors (work even when band_id is unknown!)
            curr_slot_ids = [None if s["is_empty"] else s["op_id"] for s in slots]
            curr_item_id = rec.get("item_id")
            same_lvl_prev = (last_slot_ids_in_round is not None) and (last_level_in_round == lv) and (len(last_slot_ids_in_round) == len(curr_slot_ids))
            if same_lvl_prev:
                chess_changed_pos = sum(
                    1 for a, b in zip(last_slot_ids_in_round, curr_slot_ids)
                    if a != b and b is not None
                )
                chess_unchanged_occupied = sum(
                    1 for a, b in zip(last_slot_ids_in_round, curr_slot_ids)
                    if a is not None and a == b
                )
            else:
                chess_changed_pos = None
                chess_unchanged_occupied = 0

            is_single_slot_mutate = bool(
                same_lvl_prev and chess_changed_pos == 1 and chess_unchanged_occupied >= 2
            ) or bool(
                ev != "round_start" and rec.get("prev_diff_slots_raw") == 1 and chess_unchanged_occupied >= 2
            )
            is_item_only_mutate = bool(
                same_lvl_prev
                and chess_changed_pos == 0
                and last_item_id_in_round is not None
                and curr_item_id is not None
                and curr_item_id != last_item_id_in_round
            )
            has_over_level_card = any(
                (not s["is_empty"]) and (s["tier"] is not None) and (s["tier"] > lv)
                for s in slots
            )
            non_empty_core_sets = [set(s["core_bonds"]) for s in slots if not s["is_empty"] and s["op_id"]]
            if len(non_empty_core_sets) >= 4:
                common_core = set.intersection(*non_empty_core_sets)
                suspected_all_same_bond_refresh = len(common_core) > 0
            else:
                suspected_all_same_bond_refresh = False

            after_buy_lingzhi = False
            if lingzhi_charges_left > 0 and ev in ("manual_refresh", "free_refresh"):
                after_buy_lingzhi = True
                lingzhi_charges_left -= 1

            is_special_refresh_suspected = (
                is_single_slot_mutate
                or is_item_only_mutate
                or has_over_level_card
                or after_buy_lingzhi
                or after_buy_hr_record
                or dice_latched
                or suspected_all_same_bond_refresh
            )
            is_clean_baseline_roll = (
                is_complete_roll
                and (not band_modifies_shop)
                and (not rec["frozen_carryover"])
                and (not rec["is_free_refresh"])
                and (not mira_ge100_latched)
                and (not is_special_refresh_suspected)
            )
            is_zero_mira_strict_roll = is_clean_baseline_roll and (not rec["mira_active_any"])
            is_known_band_zero_mira_roll = is_zero_mira_strict_roll and band_known
            kjerag_active_in_match = "kjeragShip" in ban_info["inferred_active_core_bonds"]
            lingzhi_possible = bool(kjerag_active_in_match and (lv >= 4 or rnd >= 4))
            is_zero_lingzhi_zero_mira_roll = is_zero_mira_strict_roll and (not lingzhi_possible)

            # Rule 5: Analytical helper columns
            dup_pairs, dup_ops = compute_same_page_dup_pairs(slots)
            same_page_has_dup = dup_pairs > 0

            has_prev_in_round = last_unbought_ops_in_round is not None
            if has_prev_in_round:
                prev_overlap_all = compute_multiset_overlap(curr_unbought_ops, last_unbought_ops_in_round)
                prev_overlap_excl_frz = compute_multiset_overlap(
                    curr_unbought_excl_frozen, last_unbought_ops_in_round
                )
                prev_same_level = (last_level_in_round == lv)
                prev_unbought_set = set(last_unbought_ops_in_round)
            else:
                prev_overlap_all = None
                prev_overlap_excl_frz = None
                prev_same_level = False
                prev_unbought_set = set()

            active_bonds_set = set(rec["active_bonds"])
            has_ab_info = rec["has_active_bonds_info"]
            slot_bond_matches: list[bool | None] = []
            for s in slots:
                if not has_ab_info or s["is_empty"] or not s["op_id"]:
                    slot_bond_matches.append(None)
                else:
                    slot_bond_matches.append(bool(set(s["bonds"]) & active_bonds_set))

            n_match_ab = sum(1 for x in slot_bond_matches if x is True) if has_ab_info else None
            frac_match_ab = (n_match_ab / k_slots) if (n_match_ab is not None and k_slots > 0) else None

            clean_roll_id = f"{vid}_r{len(vid_clean_rolls):04d}"

            # Sequence & timing columns for "牌浪 / 牌包" lag analysis
            refresh_seq_in_match = len(vid_clean_rolls)
            refresh_seq_in_round = clean_refresh_count_by_round[rnd]
            clean_refresh_count_by_round[rnd] += 1

            if clean_refresh_history:
                prev1_t, prev1_rnd, prev1_lv, _prev1_ops, prev1_item = clean_refresh_history[-1]
                dt_since_prev_refresh: float | None = round(rec["t_sec"] - prev1_t, 3)
                same_round_as_prev = bool(rnd == prev1_rnd)
                same_level_as_prev = bool(lv == prev1_lv)
                if same_round_as_prev and same_level_as_prev and curr_item_id is not None and prev1_item is not None:
                    item_repeat_prev1: bool | None = bool(curr_item_id == prev1_item)
                else:
                    item_repeat_prev1 = None
            else:
                dt_since_prev_refresh = None
                same_round_as_prev = False
                same_level_as_prev = False
                item_repeat_prev1 = None

            if len(clean_refresh_history) >= 2:
                _prev2_t, _prev2_rnd, prev2_lv, prev2_ops, _prev2_item = clean_refresh_history[-2]
                if prev2_lv == lv:
                    prev2_roll_overlap_count: int | None = compute_multiset_overlap(curr_unbought_ops, prev2_ops)
                else:
                    prev2_roll_overlap_count = None
            else:
                prev2_roll_overlap_count = None

            clean_refresh_history.append((rec["t_sec"], rnd, lv, list(curr_unbought_ops), curr_item_id))

            roll_out: dict[str, Any] = {
                "clean_roll_id": clean_roll_id,
                "video_id": vid,
                "bvid": bvid,
                "page": page,
                "uploader": uploader,
                "upload_date": upload_date,
                "patch_era": patch_era,
                "version_hint": version_hint,
                "video_resolution": video_resolution,
                "band_hint_id": band_hint_id,
                "band_hint_name": band_hint_name,
                "band_known": band_known,
                "band_modifies_shop": band_modifies_shop,
                "roll_idx": rec["roll_idx"],
                "refresh_seq_in_match": refresh_seq_in_match,
                "refresh_seq_in_round": refresh_seq_in_round,
                "t_sec": round(rec["t_sec"], 3),
                "dt_since_prev_refresh": dt_since_prev_refresh,
                "same_round_as_prev": same_round_as_prev,
                "same_level_as_prev": same_level_as_prev,
                "frame_idx": rec["frame_idx"],
                "round": rnd,
                "shop_level": lv,
                "event_type": ev,
                "k_slots": k_slots,
                "gold": rec["gold"],
                "is_free_refresh": rec["is_free_refresh"],
                "frozen_carryover": rec["frozen_carryover"],
                "num_frozen_slots": rec["num_frozen_slots"],
                "mira_active_any": rec["mira_active_any"],
                "mira_layers_obs": rec["mira_layers_obs"],
                "mira_ge100_latched": mira_ge100_latched,
                "after_buy_lingzhi": after_buy_lingzhi,
                "after_buy_hr_record": after_buy_hr_record,
                "after_buy_spec_dice": dice_latched,
                "is_single_slot_mutate": is_single_slot_mutate,
                "is_item_only_mutate": is_item_only_mutate,
                "has_over_level_card": has_over_level_card,
                "suspected_all_same_bond_refresh": suspected_all_same_bond_refresh,
                "is_special_refresh_suspected": is_special_refresh_suspected,
                "n_matched_slots": n_matched,
                "n_high_conf_slots": n_high_conf,
                "n_tier_mismatches": n_tier_mismatches,
                "min_slot_conf": round(min_conf, 4) if min_conf is not None else None,
                "mean_slot_conf": round(mean_conf, 4) if mean_conf is not None else None,
                "is_complete_roll": is_complete_roll,
                "is_clean_baseline_roll": is_clean_baseline_roll,
                "is_zero_mira_strict_roll": is_zero_mira_strict_roll,
                "is_known_band_zero_mira_roll": is_known_band_zero_mira_roll,
                "kjerag_active_in_match": kjerag_active_in_match,
                "lingzhi_possible": lingzhi_possible,
                "is_zero_lingzhi_zero_mira_roll": is_zero_lingzhi_zero_mira_roll,
                # Analytical helpers
                "same_page_dup_pairs": dup_pairs,
                "same_page_has_dup": same_page_has_dup,
                "has_prev_roll_in_round": has_prev_in_round,
                "prev_roll_overlap_count": prev_overlap_all,
                "prev_roll_overlap_excl_frozen": prev_overlap_excl_frz,
                "prev_roll_same_level": prev_same_level,
                "prev2_roll_overlap_count": prev2_roll_overlap_count,
                "item_repeat_prev1": item_repeat_prev1,
                "has_active_bonds_info": has_ab_info,
                "active_bonds": "|".join(rec["active_bonds"]),
                "slot_matches_active_bond_count": n_match_ab,
                "slot_matches_active_bond_frac": round(frac_match_ab, 4) if frac_match_ab is not None else None,
                "slot_matches_active_bond": any(x is True for x in slot_bond_matches) if has_ab_info else None,
                # Match-level ban & DIY enrichment
                "n_observed_core_bonds": ban_info["n_observed_core_bonds"],
                "inferred_active_core_bonds": "|".join(ban_info["inferred_active_core_bonds"]),
                "inferred_banned_core_bonds": "|".join(ban_info["inferred_banned_core_bonds"]),
                "ban_inference_conf": ban_info["ban_inference_conf"],
                "num_diy_observed_in_match_t5": diy_info["num_diy_observed_in_match_t5"],
                "num_diy_observed_in_match_t6": diy_info["num_diy_observed_in_match_t6"],
                # Equipment slot (slot 0) raw fields
                "item_id": rec.get("item_id"),
                "item_name": rec.get("item_name"),
                "item_tier": rec.get("item_tier"),
                "item_conf": round(rec["item_conf"], 4) if rec.get("item_conf") is not None else None,
                # Compact raw slot strings (zero raw data loss)
                "slot_op_ids": "|".join(s["op_id"] or "" for s in slots),
                "slot_op_names": "|".join(s["op_name"] or "" for s in slots),
                "slot_tiers": "|".join(str(s["tier"] or "") for s in slots),
                "slot_badge_tiers": "|".join(str(s["badge_tier"] or "") for s in slots),
                "slot_confs": "|".join(f"{s['conf']:.4f}" if s["conf"] is not None else "" for s in slots),
                "slot_tier_mismatches": "|".join("1" if s["tier_mismatch"] else "0" for s in slots),
                "slot_frozen_mask": "|".join("1" if s["is_frozen"] else "0" for s in slots),
                "slot_is_backup_mask": "|".join("1" if s.get("is_backup") else "0" for s in slots),
            }

            # Also keep wide slot0..slot4 columns for effortless inspection
            for s_i in range(5):
                if s_i < len(slots):
                    sl = slots[s_i]
                    roll_out[f"slot{s_i}_op_id"] = sl["op_id"]
                    roll_out[f"slot{s_i}_op_name"] = sl["op_name"]
                    roll_out[f"slot{s_i}_tier"] = sl["tier"]
                    roll_out[f"slot{s_i}_conf"] = round(sl["conf"], 4) if sl["conf"] is not None else None
                else:
                    roll_out[f"slot{s_i}_op_id"] = None
                    roll_out[f"slot{s_i}_op_name"] = None
                    roll_out[f"slot{s_i}_tier"] = None
                    roll_out[f"slot{s_i}_conf"] = None

            vid_clean_rolls.append(roll_out)

            # Exploded 1-row-per-slot rows for card_draws_clean
            for s_pos, sl in enumerate(slots):
                vid_card_draws.append(
                    {
                        "clean_roll_id": clean_roll_id,
                        "video_id": vid,
                        "bvid": bvid,
                        "uploader": uploader,
                        "patch_era": patch_era,
                        "version_hint": version_hint,
                        "video_resolution": video_resolution,
                        "band_hint_id": band_hint_id,
                        "band_hint_name": band_hint_name,
                        "band_modifies_shop": band_modifies_shop,
                        "refresh_seq_in_match": refresh_seq_in_match,
                        "refresh_seq_in_round": refresh_seq_in_round,
                        "t_sec": round(rec["t_sec"], 3),
                        "round": rnd,
                        "shop_level": lv,
                        "event_type": ev,
                        "k_slots": k_slots,
                        "slot_idx": sl["slot_idx"],
                        "op_id": sl["op_id"],
                        "op_name": sl["op_name"],
                        "tier": sl["tier"],
                        "badge_tier": sl["badge_tier"],
                        "conf": round(sl["conf"], 4) if sl["conf"] is not None else None,
                        "tier_mismatch": sl["tier_mismatch"],
                        "is_empty": sl["is_empty"],
                        "is_frozen": sl["is_frozen"],
                        "is_diy": sl["is_diy"],
                        "is_backup": bool(sl.get("is_backup", False)),
                        "op_bonds": "|".join(sl["bonds"]),
                        "op_core_bonds": "|".join(sl["core_bonds"]),
                        "slot_matches_active_bond": slot_bond_matches[s_pos],
                        "is_same_page_dup_card": (sl["op_id"] in dup_ops) if sl["op_id"] else False,
                        "appeared_in_prev_unbought": (
                            (sl["op_id"] in prev_unbought_set) if (has_prev_in_round and sl["op_id"]) else None
                        ),
                        "prev_roll_same_level": prev_same_level,
                        "is_free_refresh": rec["is_free_refresh"],
                        "frozen_carryover": rec["frozen_carryover"],
                        "mira_active_any": rec["mira_active_any"],
                        "mira_ge100_latched": mira_ge100_latched,
                        "is_special_refresh_suspected": is_special_refresh_suspected,
                        "is_complete_roll": is_complete_roll,
                        "is_clean_baseline_roll": is_clean_baseline_roll,
                        "is_zero_mira_strict_roll": is_zero_mira_strict_roll,
                        "is_known_band_zero_mira_roll": is_known_band_zero_mira_roll,
                        "kjerag_active_in_match": kjerag_active_in_match,
                        "lingzhi_possible": lingzhi_possible,
                        "is_zero_lingzhi_zero_mira_roll": is_zero_lingzhi_zero_mira_roll,
                        "n_observed_core_bonds": ban_info["n_observed_core_bonds"],
                        "inferred_banned_core_bonds": "|".join(ban_info["inferred_banned_core_bonds"]),
                        "ban_inference_conf": ban_info["ban_inference_conf"],
                        "num_diy_observed_in_match_t5": diy_info["num_diy_observed_in_match_t5"],
                        "num_diy_observed_in_match_t6": diy_info["num_diy_observed_in_match_t6"],
                    }
                )

            # Update previous unbought slots for next roll in this round
            last_unbought_ops_in_round = curr_unbought_ops
            last_slot_ids_in_round = curr_slot_ids
            last_item_id_in_round = curr_item_id
            last_level_in_round = lv

        clean_roll_rows.extend(vid_clean_rolls)
        card_draw_rows.extend(vid_card_draws)

        # Match summary row
        n_clean = len(vid_clean_rolls)
        n_comp = sum(1 for r in vid_clean_rolls if r["is_complete_roll"])
        n_base = sum(1 for r in vid_clean_rolls if r["is_clean_baseline_roll"])
        confs_v = [r["mean_slot_conf"] for r in vid_clean_rolls if r["mean_slot_conf"] is not None]
        dup_rates_v = [1.0 if r["same_page_has_dup"] else 0.0 for r in vid_clean_rolls if r["is_complete_roll"]]
        ov_v = [
            r["prev_roll_overlap_count"]
            for r in vid_clean_rolls
            if r["has_prev_roll_in_round"] and r["prev_roll_same_level"] and r["prev_roll_overlap_count"] is not None
        ]

        match_summary_rows.append(
            {
                "video_id": vid,
                "bvid": bvid,
                "page": page,
                "uploader": uploader,
                "upload_date": upload_date,
                "patch_era": patch_era,
                "version_hint": version_hint,
                "video_resolution": video_resolution,
                "duration_sec": duration_sec,
                "band_hint_id": band_hint_id,
                "band_hint_name": band_hint_name,
                "band_modifies_shop": band_modifies_shop,
                "n_raw_rows": len(raw_rolls),
                "n_dedup_transitions": len(dedup_transitions),
                "n_clean_rolls": n_clean,
                "n_complete_rolls": n_comp,
                "n_clean_baseline_rolls": n_base,
                "n_card_draws": len(vid_card_draws),
                "n_observed_core_bonds": ban_info["n_observed_core_bonds"],
                "observed_core_bonds": "|".join(ban_info["observed_core_bonds"]),
                "inferred_active_core_bonds": "|".join(ban_info["inferred_active_core_bonds"]),
                "inferred_banned_core_bonds": "|".join(ban_info["inferred_banned_core_bonds"]),
                "ban_inference_conf": ban_info["ban_inference_conf"],
                "ban_inference_source": ban_info["ban_inference_source"],
                "num_diy_observed_in_match_t5": diy_info["num_diy_observed_in_match_t5"],
                "num_diy_observed_in_match_t6": diy_info["num_diy_observed_in_match_t6"],
                "observed_diy_names": "|".join(diy_info["observed_diy_names"]),
                "qc_slot_match_rate": parse_float(qc.get("slot_match_rate")),
                "qc_tier_badge_agree_rate": parse_float(qc.get("tier_badge_agree_rate")),
                "qc_level_slot_consistency": parse_float(qc.get("level_slot_consistency")),
                "mean_slot_conf": round(sum(confs_v) / len(confs_v), 4) if confs_v else None,
                "same_page_dup_rate": round(sum(dup_rates_v) / len(dup_rates_v), 4) if dup_rates_v else None,
                "prev_roll_overlap_mean": round(sum(ov_v) / len(ov_v), 4) if ov_v else None,
            }
        )

        crops_by_video[vid] = discover_audit_crops_for_video(extracted_dir, vid, dedup_transitions)

    # Convert to DataFrames & export
    rolls_df = pd.DataFrame(clean_roll_rows)
    cards_df = pd.DataFrame(card_draw_rows)
    trans_df = pd.DataFrame(all_transition_rows)
    matches_df = pd.DataFrame(match_summary_rows)

    written_files: list[str] = []
    written_files.extend(export_table(rolls_df, out_dir, "rolls_raw_clean", write_csv=True, write_parquet=True))
    written_files.extend(export_table(cards_df, out_dir, "card_draws_clean", write_csv=True, write_parquet=True))
    written_files.extend(export_table(trans_df, out_dir, "all_transitions_clean", write_csv=(not HAS_PYARROW), write_parquet=True))
    written_files.extend(export_table(matches_df, out_dir, "matches_summary", write_csv=True, write_parquet=False))

    # Stitch visual sanity check contact sheet (if audit crops exist)
    audit_sheet_info = build_audit_contact_sheet(
        crops_by_video=crops_by_video,
        out_path=out_dir / "audit_random_100.png",
        max_tiles=args.audit_max_tiles,
        seed=args.audit_seed,
    )

    # Empirical vs theoretical quick check (using median observed DIY counts if available, default 2+2)
    search_dirs = [SCRIPT_DIR]
    if spec_path:
        search_dirs.insert(0, spec_path.parent)
    med_diy_t5 = int(round(float(matches_df["num_diy_observed_in_match_t5"].median()))) if len(matches_df) > 0 else 2
    med_diy_t6 = int(round(float(matches_df["num_diy_observed_in_match_t6"].median()))) if len(matches_df) > 0 else 2
    med_diy_t5 = max(0, min(6, med_diy_t5))
    med_diy_t6 = max(0, min(6, med_diy_t6))
    theo_by_lv, theo_src = load_theoretical_baseline(spec, search_dirs, num_diy_t5=med_diy_t5, num_diy_t6=med_diy_t6)
    theo_check = compute_empirical_vs_theoretical_check(cards_df, rolls_df, theo_by_lv, theo_src)

    # Aggregate breakdown counts for cleaning_report.json
    def _value_counts_dict(df: pd.DataFrame, col: str) -> dict[str, int]:
        if df.empty or col not in df.columns:
            return {}
        vc = df[col].fillna("<missing>").astype(str).value_counts()
        return {str(k): int(v) for k, v in vc.items()}

    n_rolls = int(len(rolls_df))
    n_cards = int(len(cards_df))
    n_complete = int(rolls_df["is_complete_roll"].sum()) if n_rolls else 0
    n_baseline = int(rolls_df["is_clean_baseline_roll"].sum()) if n_rolls else 0
    n_free = int(rolls_df["is_free_refresh"].sum()) if n_rolls else 0
    n_band_mod = int(rolls_df["band_modifies_shop"].sum()) if n_rolls else 0
    n_frozen = int(rolls_df["frozen_carryover"].sum()) if n_rolls else 0

    ab_cards = cards_df[cards_df["slot_matches_active_bond"].notna()] if n_cards else pd.DataFrame()
    ov_rolls = (
        rolls_df[rolls_df["has_prev_roll_in_round"] & rolls_df["prev_roll_same_level"]]
        if n_rolls
        else pd.DataFrame()
    )

    report: dict[str, Any] = {
        "generated_at": utc_now_iso(),
        "work_dir": str(work_dir),
        "extracted_dir": str(extracted_dir),
        "spec_path": str(spec_path) if spec_path else None,
        "out_dir": str(out_dir),
        "pyarrow_available": HAS_PYARROW,
        "cleaning_params": {
            "conf_threshold": args.conf_threshold,
            "dup_dt_sec": args.dup_dt_sec,
            "expected_slots": {str(k): v for k, v in sorted(spec.expected_slots.items())},
            "v3_1_catalog_loaded": spec_v3_1 is not None,
            "v3_1_operator_count": len(spec_v3_1.operators_by_id) if spec_v3_1 is not None else 0,
            "v3_1_1_operator_count": len(spec.operators_by_id),
        },
        "videos": video_stats,
        "row_counts": {
            "raw_rows_loaded": total_raw_rows_loaded,
            "dedup_transitions_kept": int(len(trans_df)),
            "clean_rolls_total": n_rolls,
            "complete_rolls": n_complete,
            "clean_baseline_rolls": n_baseline,
            "free_refresh_rolls": n_free,
            "band_modifies_shop_rolls": n_band_mod,
            "frozen_carryover_rolls": n_frozen,
            "card_draws_total": n_cards,
        },
        "drop_counts": dict(sorted(drop_counts.items())),
        "qc_rates": {
            "complete_roll_rate": round(n_complete / n_rolls, 5) if n_rolls else None,
            "clean_baseline_roll_rate": round(n_baseline / n_rolls, 5) if n_rolls else None,
            "mean_slot_conf": round(float(cards_df["conf"].dropna().mean()), 5)
            if (n_cards and cards_df["conf"].notna().any())
            else None,
            "tier_mismatch_rate": round(float(cards_df["tier_mismatch"].mean()), 5) if n_cards else None,
            "exact5_ban_inference_match_rate": round(
                float((matches_df["n_observed_core_bonds"] == 5).mean()), 5
            )
            if len(matches_df) > 0
            else None,
            "mean_ban_inference_conf": round(float(matches_df["ban_inference_conf"].mean()), 5)
            if len(matches_df) > 0
            else None,
        },
        "analytical_summary": {
            "same_page_has_dup_rate_all": round(float(rolls_df["same_page_has_dup"].mean()), 5) if n_rolls else None,
            "same_page_dup_pairs_mean_all": round(float(rolls_df["same_page_dup_pairs"].mean()), 5) if n_rolls else None,
            "prev_roll_same_level_overlap_mean": round(float(ov_rolls["prev_roll_overlap_count"].mean()), 5)
            if len(ov_rolls) > 0
            else None,
            "active_bond_match_rate": round(float(ab_cards["slot_matches_active_bond"].astype(bool).mean()), 5)
            if len(ab_cards) > 0
            else None,
            "n_cards_with_active_bond_info": int(len(ab_cards)),
        },
        "counts_by_shop_level": _value_counts_dict(rolls_df, "shop_level"),
        "counts_by_event_type": _value_counts_dict(rolls_df, "event_type"),
        "counts_by_round": _value_counts_dict(rolls_df, "round"),
        "counts_by_patch_era": _value_counts_dict(rolls_df, "patch_era"),
        "counts_by_version_hint": _value_counts_dict(rolls_df, "version_hint"),
        "counts_by_resolution": _value_counts_dict(rolls_df, "video_resolution"),
        "matches_by_patch_era": _value_counts_dict(matches_df, "patch_era"),
        "matches_by_resolution": _value_counts_dict(matches_df, "video_resolution"),
        "counts_by_uploader": _value_counts_dict(rolls_df, "uploader"),
        "counts_by_band": _value_counts_dict(rolls_df, "band_hint_name"),
        "empirical_vs_theoretical": theo_check,
        "audit_contact_sheet": audit_sheet_info,
        "exported_files": written_files,
    }

    report_path = out_dir / "cleaning_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"[CLEAN-DONE] videos={video_stats['accepted_videos']} | "
        f"rolls={n_rolls:,} (complete={n_complete:,}, baseline={n_baseline:,}) | "
        f"card_draws={n_cards:,} | drops={sum(drop_counts.values()):,} | "
        f"audit_tiles={audit_sheet_info.get('num_tiles', 0)} | out={out_dir}"
    )
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Automated cleaner, deduplicator, enricher, and QC packager for Arknights shop-roll VOD dataset."
    )
    p.add_argument("--work-dir", required=True, help="Pipeline working directory (containing state.sqlite / extracted/)")
    p.add_argument("--spec", default=str(SCRIPT_DIR / "v3_1_1_shop_spec.json"), help="Path to v3_1_1_shop_spec.json")
    p.add_argument("--out-dir", default="dataset_final", help="Output directory for cleaned dataset & QC reports")
    p.add_argument("--manifest", default=None, help="Optional override path to manifest.jsonl")
    p.add_argument("--extracted-dir", default=None, help="Optional override path to directory containing *.rolls.csv / *.qc.json")
    p.add_argument("--conf-threshold", type=float, default=0.70, help="Min per-slot confidence for is_complete_roll (default 0.70)")
    p.add_argument("--dup-dt-sec", type=float, default=0.40, help="Drop identical consecutive snapshots with dt < this seconds (default 0.40)")
    p.add_argument("--audit-max-tiles", type=int, default=100, help="Max random rolls stitched into audit_random_100.png (default 100)")
    p.add_argument("--audit-seed", type=int, default=42, help="Random seed for audit_random_100.png sampling")
    p.add_argument(
        "--fallback-game-data-dir",
        default=str(DEFAULT_FALLBACK_GAME_DATA_DIR),
        help="Optional read-only official v3_1_1 game data dir used ONLY if spec lacks full operator/bond catalog",
    )
    p.add_argument(
        "--v3-1-game-data-dir",
        default=str(DEFAULT_V3_1_GAME_DATA_DIR),
        help="Read-only official act3autochess-v3_1 game data dir for pre-12/02 VODs (maps 乌有, 矩, and exact v3_1 bonds)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    clean_dataset(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
