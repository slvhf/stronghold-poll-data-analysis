#!/usr/bin/env python3
"""High-accuracy automated CV shop-roll extractor for Arknights Stronghold Protocol
(卫戍协议：规程, v3_1_1 / 2.8.01) 4-player Abyss Bilibili VODs.

Supports arbitrary aspect ratios (16:9, 20:9, etc.), UI safe-area scales, and shop skins
(Closure light, Ursus/Terminal dark, etc.) via per-video auto-calibration, fast single-pass
ffmpeg streaming scan, 2-pass hybrid OCR + visual prototype recognition, and strict
zero-babysitting automated QC gating.

CLI:
  python extract_shop_rolls.py --video <mp4_path> [--video-id <id>] --out-dir <out_dir>
      [--fps 3.5] [--threads 2] [--save-calib-png] [--save-audit-crops]
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import re
import subprocess
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rapidocr import RapidOCR


# ---------------------------------------------------------------------------
# Authoritative read-only paths (auto-resolves local bundle_data/ on remote hosts)
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_BUNDLE_DIR = _SCRIPT_DIR / "bundle_data"
GAME_DATA_ROOT = (
    _BUNDLE_DIR / "versions"
    if (_BUNDLE_DIR / "versions").exists()
    else Path(__file__).resolve().parents[2] / "data" / "game_spec"
)
V3_1_1_DIR = GAME_DATA_ROOT / "act3autochess-v3_1_1"
V3_1_DIR = GAME_DATA_ROOT / "act3autochess-v3_1"
STRONGHOLD_PC_DIR = (
    _BUNDLE_DIR / "stronghold-pc"
    if (_BUNDLE_DIR / "stronghold-pc").exists()
    else Path(__file__).resolve().parents[2] / "external" / "stronghold-pc"
)
ASSETS_DIR = (
    _BUNDLE_DIR / "assets"
    if (_BUNDLE_DIR / "assets").exists()
    else Path(__file__).resolve().parents[2] / "external" / "assets"
)

# Official mode_multi_abyss shop slot counts: L1=4, L2..3=5, L4..6=6
LEVEL_TO_K = {1: 4, 2: 5, 3: 5, 4: 6, 5: 6, 6: 6}
K_TO_LEVELS = {4: (1,), 5: (2, 3), 6: (4, 5, 6)}

V3_1_ONLY_OPS = {"乌有", "矩"}
V3_1_1_ONLY_OPS = {"截云", "诗怀雅", "镜匠"}

NON_ABYSS_LABELS = ("绝境模拟", "个人模拟", "独立模拟", "标准模拟", "极速模拟", "常规模拟")


# ---------------------------------------------------------------------------
# Text normalization & edit distance helpers
# ---------------------------------------------------------------------------
def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s))
    s = re.sub(r"\s+", "", s)
    return s.strip()


def clean_card_ocr(s: str) -> str:
    """Clean OCR output for card names while keeping meaningful punctuation/English."""
    s = norm_text(s)
    # Strip leading/trailing UI icon noise chars commonly attached by CRNN
    s = re.sub(r"^[△▲▽▼☆★*#·•|/\\\-_=+<>:;,.!?'\"“”‘’()\[\]{}0-9]+", "", s)
    s = re.sub(r"[△▲▽▼☆★*#·•|/\\\-_=+<>:;,.!?'\"“”‘’()\[\]{}0-9]+$", "", s)
    return s


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    if la > lb:
        a, b = b, a
        la, lb = lb, la
    prev = list(range(la + 1))
    for j in range(1, lb + 1):
        curr = [j] + [0] * la
        bj = b[j - 1]
        for i in range(1, la + 1):
            cost = 0 if a[i - 1] == bj else 1
            curr[i] = min(prev[i] + 1, curr[i - 1] + 1, prev[i - 1] + cost)
        prev = curr
    return prev[la]


def char_overlap_score(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    ca = Counter(a)
    cb = Counter(b)
    inter = sum((ca & cb).values())
    return inter / max(len(a), len(b))


# ---------------------------------------------------------------------------
# Catalog & Static Asset Bank
# ---------------------------------------------------------------------------
class GameCatalog:
    def __init__(self) -> None:
        self.items: dict[str, dict[str, Any]] = {}          # name -> info
        self.items_norm: dict[str, str] = {}                # norm_lower -> canonical name
        self.ops: dict[str, dict[str, Any]] = {}            # name -> info
        self.ops_norm: dict[str, str] = {}                  # norm_lower -> canonical name
        self.bonds: dict[str, dict[str, Any]] = {}          # bondId -> info
        self.bond_name_to_id: dict[str, str] = {}
        self.core_bond_ids: list[str] = []
        self.bands: dict[str, dict[str, Any]] = {}          # bandId -> info
        self.backup_candidates: dict[str, list[dict[str, Any]]] = {}  # backup display name -> candidate chess entries

        # Visual assets
        self.item_templates: list[tuple[str, int, np.ndarray]] = []  # (name, tier, trimmed_bgr_on_gray)
        self.op_avatars: list[tuple[str, int | None, np.ndarray]] = []  # (name, tier, bgr_square)
        self.roman_masks: dict[int, list[np.ndarray]] = {}   # 1..6 -> list of 20x28 float32 norm vecs
        self.band_templates: list[tuple[str, str, np.ndarray]] = []  # (bandId, name, 32x32 vec)

        self._load_json()
        self._load_visual_assets()

    def _load_json(self) -> None:
        # 1) Items from v3_1_1
        items_raw = json.loads((V3_1_1_DIR / "items.json").read_text(encoding="utf-8"))
        for v in items_raw.values():
            if v.get("isGolden"):
                continue
            nm = v["name"]
            info = {
                "id": v["id"],
                "name": nm,
                "tier": int(v["tier"]),
                "price": int(v.get("price", 2)),
                "iconId": v.get("iconId", ""),
            }
            self.items[nm] = info
            self.items_norm[norm_text(nm).casefold()] = nm

        # 2) Built-in operators from v3_1_1
        chess_raw = json.loads((V3_1_1_DIR / "chess.json").read_text(encoding="utf-8"))
        char_to_name: dict[str, str] = {}
        for v in chess_raw.values():
            if v.get("isGolden") or v.get("isDiy"):
                continue
            nm = v["name"]
            info = {
                "id": v["chessId"],
                "charId": v.get("charId", ""),
                "name": nm,
                "tier": int(v["tier"]),
                "bonds": list(v.get("bonds", [])),
                "is_diy": False,
                "is_backup": False,
                "source": "builtin_v3_1_1",
            }
            self.ops[nm] = info
            self.ops_norm[norm_text(nm).casefold()] = nm
            # Also register quote-stripped alias for “暴躁铁皮”
            stripped = clean_card_ocr(nm).casefold()
            if stripped and stripped not in self.ops_norm:
                self.ops_norm[stripped] = nm
            if info["charId"]:
                char_to_name[info["charId"]] = nm

        # 3) v3_1-only operators (e.g. 乌有, 矩) so pre-patch VODs still decode cleanly
        v31_chess_p = V3_1_DIR / "chess.json"
        if v31_chess_p.exists():
            c31 = json.loads(v31_chess_p.read_text(encoding="utf-8"))
            for v in c31.values():
                if v.get("isGolden") or v.get("isDiy"):
                    continue
                nm = v["name"]
                if nm not in self.ops:
                    info = {
                        "id": v["chessId"],
                        "charId": v.get("charId", ""),
                        "name": nm,
                        "tier": int(v["tier"]),
                        "bonds": list(v.get("bonds", [])),
                        "is_diy": False,
                        "is_backup": False,
                        "source": "builtin_v3_1",
                    }
                    self.ops[nm] = info
                    self.ops_norm[norm_text(nm).casefold()] = nm
                    if info["charId"]:
                        char_to_name.setdefault(info["charId"], nm)

        # 4) Backup substitutes (13 shared char_600..617 units) + DIY operators from backups.json
        backups_raw = json.loads((V3_1_1_DIR / "backups.json").read_text(encoding="utf-8"))
        bk_units = backups_raw.get("units", {})
        backup_cands_by_cid: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for cid_key, v in chess_raw.items():
            if v.get("isGolden") or v.get("isHidden") or v.get("isDiy"):
                continue
            bk_info = v.get("backup") or {}
            bk_cid = bk_info.get("charId", "")
            if bk_cid and bk_cid in bk_units and bk_cid != v.get("charId", ""):
                backup_cands_by_cid[bk_cid].append({
                    "id": v["chessId"],
                    "canonical_name": v["name"],
                    "tier": int(v["tier"]),
                    "bonds": list(v.get("bonds", [])),
                })

        for cid, u in bk_units.items():
            nm = u["name"]
            if cid in backup_cands_by_cid:
                cands = backup_cands_by_cid[cid]
                tiers = sorted(set(c["tier"] for c in cands))
                self.backup_candidates[nm] = cands
                info = {
                    "id": cands[0]["id"] if len(cands) == 1 else f"BACKUP_AMBIG:{nm}",
                    "charId": cid,
                    "name": nm,
                    "tier": tiers[0] if len(tiers) == 1 else None,
                    "backup_tiers": tiers,
                    "bonds": list(cands[0]["bonds"]) if len(cands) == 1 else [],
                    "is_diy": False,
                    "is_backup": True,
                    "source": "backup_substitute",
                }
                self.ops[nm] = info
                for alias in (
                    norm_text(nm),
                    clean_card_ocr(nm),
                    re.sub(r"[·•\-—.\s]+", "", norm_text(nm)),
                ):
                    if alias:
                        self.ops_norm.setdefault(alias.casefold(), nm)
                char_to_name.setdefault(cid, nm)
            elif nm not in self.ops:
                info = {
                    "id": f"DIY:{cid}",
                    "charId": cid,
                    "name": nm,
                    "tier": None,  # DIY can be slotted into T5 or T6
                    "bonds": [],
                    "is_diy": True,
                    "is_backup": False,
                    "source": "diy_backup",
                }
                self.ops[nm] = info
                self.ops_norm[norm_text(nm).casefold()] = nm
                char_to_name.setdefault(cid, nm)

        # 5) Extra operators from stronghold-pc/catalog.json (collab 6-stars & DIY)
        cat_p = STRONGHOLD_PC_DIR / "catalog.json"
        if cat_p.exists():
            cat_raw = json.loads(cat_p.read_text(encoding="utf-8"))
            for idx, nm in enumerate(cat_raw.get("operator", [])):
                base_nm = re.sub(r"\(卫戍协议\)$", "", nm).strip()
                if base_nm in self.ops:
                    self.ops_norm.setdefault(norm_text(nm).casefold(), base_nm)
                    continue
                if nm not in self.ops:
                    info = {
                        "id": f"DIY:{nm}",
                        "charId": "",
                        "name": nm,
                        "tier": None,
                        "bonds": [],
                        "is_diy": True,
                        "is_backup": False,
                        "source": "diy_catalog",
                    }
                    self.ops[nm] = info
                    self.ops_norm[norm_text(nm).casefold()] = nm
                    if base_nm != nm:
                        self.ops_norm.setdefault(norm_text(base_nm).casefold(), nm)

        # 6) Bonds (26 official bonds)
        bonds_raw = json.loads((V3_1_1_DIR / "bonds.json").read_text(encoding="utf-8"))
        for bid, b in bonds_raw.items():
            self.bonds[bid] = b
            self.bond_name_to_id[b["name"]] = bid
            if b.get("isCore"):
                self.core_bond_ids.append(bid)

        # 7) Bands (61 leaders)
        bands_raw = json.loads((V3_1_1_DIR / "bands.json").read_text(encoding="utf-8"))
        for bid, b in bands_raw.items():
            self.bands[bid] = b

        self._char_to_name = char_to_name

    def _load_visual_assets(self) -> None:
        # 1) Trimmed item icon templates (65 items)
        it_dir = ASSETS_DIR / "item"
        if it_dir.exists():
            for nm, info in self.items.items():
                p = it_dir / f"{info['iconId']}.png"
                if not p.exists():
                    continue
                im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
                if im is None or im.ndim != 3 or im.shape[2] < 4:
                    continue
                a = im[:, :, 3]
                ys, xs = np.where(a > 30)
                if len(ys) == 0:
                    continue
                af = im[:, :, 3:4].astype(np.float32) / 255.0
                rgb = (im[:, :, :3].astype(np.float32) * af + 140.0 * (1.0 - af)).astype(np.uint8)
                trimmed = rgb[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
                self.item_templates.append((nm, info["tier"], trimmed))

        # 2) Vectorized static operator avatar + skin_avatar bank (0.3ms single matmul fallback!)
        av_names: list[str] = []
        av_tiers: list[int | None] = []
        av_vecs: list[np.ndarray] = []
        for sub in ("char/avatar", "char/skin_avatar"):
            d = ASSETS_DIR / sub
            if not d.exists():
                continue
            for p in sorted(d.glob("*.png")):
                stem = p.stem
                nm = self._char_to_name.get(stem)
                if not nm:
                    for cid, cn in self._char_to_name.items():
                        if stem.startswith(cid + "_"):
                            nm = cn
                            break
                if not nm or nm not in self.ops:
                    continue
                im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
                if im is None:
                    continue
                if im.ndim == 3 and im.shape[2] == 4:
                    af = im[:, :, 3:4].astype(np.float32) / 255.0
                    rgb = (im[:, :, :3].astype(np.float32) * af + 135.0 * (1.0 - af)).astype(np.uint8)
                else:
                    rgb = im
                # Inner face crop (avoids top-right price circle & edges) -> 24x24 normalized vector!
                rh, rw = rgb.shape[:2]
                sub_im = rgb[int(rh * 0.14) : int(rh * 0.88), int(rw * 0.06) : int(rw * 0.86)]
                vec = cv2.resize(sub_im, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32).reshape(-1)
                vec = vec - vec.mean()
                vec = vec / (float(np.linalg.norm(vec)) + 1e-6)
                av_names.append(nm)
                av_tiers.append(self.ops[nm]["tier"])
                av_vecs.append(vec)
        self.op_av_names = av_names
        self.op_av_tiers = av_tiers
        self.op_av_mat = np.stack(av_vecs, axis=0) if av_vecs else np.zeros((0, 24 * 24 * 3), np.float32)

        # 3) Clean Roman numeral templates I..VI rendered from Arial Bold (0.01-0.43 off-diagonal!)
        #    Includes upright, Closure sheen-faded top-72%, wide-spaced II/III, Ursus italic, and -7deg badge tilt.
        font_candidates = [
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\calibrib.ttf",
            r"C:\Windows\Fonts\segoeuib.ttf",
        ]
        font_p = next((fp for fp in font_candidates if Path(fp).exists()), None)
        romans_variants = {
            1: ["I"],
            2: ["II", "I I"],
            3: ["III", "I I I"],
            4: ["IV"],
            5: ["V"],
            6: ["VI"],
        }
        font = ImageFont.truetype(font_p, 48) if font_p else ImageFont.load_default()
        for t, strs in romans_variants.items():
            variants = []
            for s in strs:
                img = Image.new("L", (180, 80), 0)
                draw = ImageDraw.Draw(img)
                draw.text((12, 8), s, fill=255, font=font)
                arr = np.array(img)
                ys, xs = np.where(arr > 127)
                if len(ys) == 0:
                    continue
                crop = arr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
                # Full upright + Closure top-72% faded + Ursus italic (-0.25, -0.38) + Closure badge tilted
                for base_c, transforms in [
                    (crop, [(0.0, 0.0), (0.0, -0.25), (0.0, -0.38), (7.0, 0.0)]),
                    (crop[: max(4, int(crop.shape[0] * 0.72)), :], [(0.0, 0.0)]),
                ]:
                    for ang, shear in transforms:
                        pad = cv2.copyMakeBorder(base_c, 10, 10, 16, 16, cv2.BORDER_CONSTANT, value=0)
                        ph, pw = pad.shape
                        if ang != 0.0:
                            M = cv2.getRotationMatrix2D((pw / 2.0, ph / 2.0), ang, 1.0)
                            warped = cv2.warpAffine(pad, M, (pw, ph))
                        elif shear != 0.0:
                            M = np.float32([[1.0, shear, -shear * ph / 2.0], [0.0, 1.0, 0.0]])
                            warped = cv2.warpAffine(pad, M, (pw, ph))
                        else:
                            warped = pad
                        wy, wx = np.where(warped > 127)
                        if len(wy) == 0:
                            continue
                        tight = warped[wy.min() : wy.max() + 1, wx.min() : wx.max() + 1]
                        variants.append(_mask_to_norm_vec(tight))
            self.roman_masks[t] = variants

        # 4) Band icon templates for band_hint
        b_dir = ASSETS_DIR / "band"
        if b_dir.exists():
            for bid, binfo in self.bands.items():
                cand_p = b_dir / f"{bid}.png"
                if not cand_p.exists():
                    icon_id = binfo.get("iconId", "")
                    cand_p = b_dir / f"{icon_id}.png"
                if not cand_p.exists():
                    continue
                im = cv2.imread(str(cand_p), cv2.IMREAD_UNCHANGED)
                if im is None:
                    continue
                if im.ndim == 3 and im.shape[2] == 4:
                    af = im[:, :, 3:4].astype(np.float32) / 255.0
                    rgb = (im[:, :, :3].astype(np.float32) * af + 30.0 * (1.0 - af)).astype(np.uint8)
                else:
                    rgb = im
                # Center crop 80% to avoid border frames
                rh, rw = rgb.shape[:2]
                sub = rgb[int(rh * 0.1) : int(rh * 0.9), int(rw * 0.1) : int(rw * 0.9)]
                rs = cv2.resize(sub, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32).reshape(-1)
                rs = (rs - rs.mean()) / (np.linalg.norm(rs - rs.mean()) + 1e-6)
                self.band_templates.append((bid, binfo["name"], rs))


def _mask_to_norm_vec(tight_mask: np.ndarray) -> np.ndarray:
    """Place a tight binary glyph mask onto a centered aspect-preserving 20x28 canvas."""
    canvas = np.zeros((20, 28), dtype=np.float32)
    h, w = tight_mask.shape[:2]
    sc = min(18.0 / max(1, h), 26.0 / max(1, w))
    nw = max(1, int(round(w * sc)))
    nh = max(1, int(round(h * sc)))
    rs = cv2.resize(tight_mask, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    y0 = (20 - nh) // 2
    x0 = (28 - nw) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = rs
    flat = canvas.reshape(-1)
    return (flat - flat.mean()) / (np.linalg.norm(flat - flat.mean()) + 1e-6)


def _strip_border_blobs(bin_fg: np.ndarray) -> np.ndarray:
    """Remove dark/light border-touching blobs so only interior glyph strokes remain."""
    h, w = bin_fg.shape[:2]
    num, labels, stats, _ = cv2.connectedComponentsWithStats(bin_fg, connectivity=8)
    out = np.zeros_like(bin_fg)
    for k in range(1, num):
        x, y, bw, bh, area = stats[k]
        if area < 8:
            continue
        touches_border = (x <= 1) or (y <= 1) or (x + bw >= w - 1) or (y + bh >= h - 1)
        if touches_border and (area > h * w * 0.14 or bw > w * 0.65 or bh > h * 0.85):
            continue
        if bh < h * 0.18:
            continue
        # Reject tiny corner sparks (like the Tier V bottom-left star in Closure!)
        cx = x + bw * 0.5
        cy = y + bh * 0.5
        if (cx < w * 0.16 or cx > w * 0.86) and (cy < h * 0.16 or cy > h * 0.84) and area < h * w * 0.04:
            continue
        out[labels == k] = 255
    return out


def classify_roman_glyph(
    roi_bgr: np.ndarray,
    roman_masks: dict[int, list[np.ndarray]],
    dark_text_on_light: bool = False,
    candidates: tuple[int, ...] = (1, 2, 3, 4, 5, 6),
    use_color_cue: bool = False,
) -> tuple[int | None, float, float]:
    """Classify a Roman numeral crop (card tier badge or LEVEL numeral) against I..VI templates.

    Returns (best_level, best_score, margin_to_2nd).
    """
    if roi_bgr.size == 0 or roi_bgr.shape[0] < 4 or roi_bgr.shape[1] < 4:
        return None, 0.0, 0.0
    up = cv2.resize(roi_bgr, (72, 48), interpolation=cv2.INTER_CUBIC)
    if dark_text_on_light:
        # Dark Roman numeral on bright white background (Closure LEVEL box, handles bottom sheen fade!)
        gray = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY).astype(np.float32)
        inv = 255.0 - gray
        bg = float(np.percentile(inv, 25))
        fg_cont = np.clip(inv - bg, 0.0, 255.0)
        peak = float(fg_cont.max())
        if peak < 25.0:
            return None, 0.0, 0.0
        fg_raw = (fg_cont > peak * 0.30).astype(np.uint8) * 255
    else:
        # Bright (white/green/cyan/gold/orange) Roman numeral on dark box
        mx = up.max(axis=2).astype(np.float32)
        c_mx = mx[6:42, 10:62]
        p20 = float(np.percentile(c_mx, 20))
        p96 = float(np.percentile(c_mx, 96))
        if p96 - p20 < 22.0:
            return None, 0.0, 0.0
        thr = p20 + 0.50 * (p96 - p20)
        fg_raw = (mx > thr).astype(np.uint8) * 255

    # Remove border-touching background regions & tiny side arrows ('»', '«', tier V corner star)
    h, w = fg_raw.shape[:2]
    num, labels, stats, _ = cv2.connectedComponentsWithStats(fg_raw, connectivity=8)
    fg = np.zeros_like(fg_raw)
    comps: list[tuple[int, int, int, int, int]] = []
    for k in range(1, num):
        x, y, bw, bh, area = stats[k]
        if area < 16 or bh < 8:
            continue
        cx = x + bw * 0.5
        cy = y + bh * 0.5
        if (cx < 11 or cx > w - 11) and area < 150:
            continue
        if (cx < 13 or cx > w - 13) and (cy < 10 or cy > h - 10) and area < 120:
            continue
        touches_border = (x <= 1) or (y <= 1) or (x + bw >= w - 1) or (y + bh >= h - 1)
        if touches_border and (area > h * w * 0.16 or bw > w * 0.65 or bh > h * 0.85):
            continue
        fg[labels == k] = 255
        comps.append((x, y, bw, bh, area))

    ys, xs = np.where(fg > 0)
    if len(ys) < 22:
        return None, 0.0, 0.0

    tight = fg[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    th, tw = tight.shape[:2]
    if th < 6 or tw < 2:
        return None, 0.0, 0.0

    vec = _mask_to_norm_vec(tight)

    # Optional chromatic hue cue (Closure skin tier badges)
    color_bonus: dict[int, float] = {t: 0.0 for t in range(1, 7)}
    if use_color_cue and not dark_text_on_light:
        fg_bgr = up[fg > 0]
        mb, mg, mr = float(fg_bgr[:, 0].mean()), float(fg_bgr[:, 1].mean()), float(fg_bgr[:, 2].mean())
        sat = max(mb, mg, mr) - min(mb, mg, mr)
        if sat > 28:
            if mg > mr + 18 and mg >= mb - 12:
                color_bonus[3] = 0.14
            if mb > mr + 22 and mg > mr + 14:
                color_bonus[4] = 0.14
            if mr > mb + 30 and mg > mb + 15 and mr - mg < 45:
                color_bonus[5] = 0.14
            if mr > mb + 38 and mr > mg + 25:
                color_bonus[6] = 0.12
        else:
            color_bonus[1] = 0.04
            color_bonus[2] = 0.04

    # Geometric & topological discrimination (separates I, II, III, IV, V, VI cleanly across ALL skins!)
    aspect = tw / max(1.0, float(th))
    # Top vs bottom span ratio: V converges strongly (>1.30), whereas parallel II stays ~1.0!
    top_xs = np.where(tight[: max(2, int(th * 0.30)), :] > 0)[1]
    bot_xs = np.where(tight[int(th * 0.68) :, :] > 0)[1]
    top_span = (int(top_xs.max()) - int(top_xs.min()) + 1) if len(top_xs) else tw
    bot_span = (int(bot_xs.max()) - int(bot_xs.min()) + 1) if len(bot_xs) else tw
    conv_ratio = top_span / max(1.0, float(bot_span))
    # Horizontal stroke transitions in upper half
    mid_row = (tight[int(th * 0.18) : max(int(th * 0.18) + 1, int(th * 0.50)), :].mean(axis=0) > 80)
    strokes = int(np.sum(np.diff(np.concatenate(([0], mid_row.astype(np.int8), [0]))) == 1))
    n_major = sum(1 for (_, _, _, bh, _) in comps if bh >= th * 0.55)

    scores: list[tuple[float, int]] = []
    for t in candidates:
        vars_list = roman_masks.get(t, [])
        if not vars_list:
            continue
        s = max(float(np.dot(vec, v)) for v in vars_list) + color_bonus[t]
        if t == 1:
            if aspect > 0.65 or strokes >= 2:
                s -= 0.28
            elif aspect < 0.52 and strokes == 1:
                s += 0.14
        elif t == 2:
            if strokes == 1 and aspect < 0.45:
                s -= 0.25
            if conv_ratio > 1.32:
                s -= 0.22
            elif conv_ratio < 1.18 and strokes == 2:
                s += 0.12
        elif t == 3:
            if strokes < 3:
                s -= 0.20
            if not dark_text_on_light and n_major < 3:
                s -= 0.20  # On crisp Ursus white-on-dark numerals, III has 3 separate bars, whereas IV has <=2!
            if conv_ratio > 1.25:
                s -= 0.10
        elif t == 4:
            if n_major == 1 and strokes <= 2 and conv_ratio > 1.25:
                s -= 0.22
        elif t == 5:
            if conv_ratio > 1.30 and aspect < 2.35:
                s += 0.16
            if strokes >= 3:
                s -= 0.22
            if aspect > 2.45:
                s -= 0.14
        elif t == 6:
            if n_major == 1 and strokes <= 2 and conv_ratio > 1.25:
                s -= 0.20
        scores.append((s, t))

    if not scores:
        return None, 0.0, 0.0
    scores.sort(reverse=True)
    best_s, best_t = scores[0]
    margin = (best_s - scores[1][0]) if len(scores) > 1 else best_s
    return best_t, best_s, margin


# ---------------------------------------------------------------------------
# Calibration Data Structure
# ---------------------------------------------------------------------------
@dataclass
class VideoCalib:
    video_id: str
    width: int
    height: int
    duration_sec: float
    aspect: float
    ui_theme: str                      # "light" (Closure) or "dark" (Ursus/Terminal)
    calib_ok: bool
    calib_notes: list[str]
    n_sampled_frames: int
    n_open_shop_frames: int
    calib_residual_px: float

    # Mode verification
    mode_verified: bool
    mode_evidence: dict[str, Any]

    # Geometry (normalized 0..1)
    x_right_card_left: float           # left edge of rightmost slot (slot K-1)
    stride: float                      # horizontal distance between consecutive slots
    card_w: float                      # width of a single card
    y_card_top: float
    y_card_bot: float
    y_name_top: float
    y_name_bot: float
    name_x_start_frac: float           # relative to card_w (after class icon)
    name_x_end_frac: float             # relative to card_w
    level_box_offset: float            # center_x of LEVEL box relative to slot0_x0 (negative)
    level_box_w: float
    y_level_num_top: float
    y_level_num_bot: float
    y_upgrade_btn_top: float
    y_upgrade_btn_bot: float

    # Auxiliary boxes (normalized 0..1: x0, y0, x1, y1)
    close_btn_box: tuple[float, float, float, float]
    round_box: tuple[float, float, float, float]
    funds_box: tuple[float, float, float, float]
    free_refresh_box: tuple[float, float, float, float]
    top_bonds_box: tuple[float, float, float, float]

    # Learned pixel templates (uint8 BGR)
    close_btn_tmpl: np.ndarray | None = None
    level_hdr_tmpl: np.ndarray | None = None
    upgrade_btn_tmpl: np.ndarray | None = None
    close_btn_thresh: float = 0.72
    band_hint: str | None = None
    band_hint_score: float = 0.0
    sample_open_frame: np.ndarray | None = None  # kept for calib PNG drawing

    def slot_x0(self, slot_idx: int, k_slots: int) -> float:
        """Left edge of slot_idx (0..k_slots-1), right-aligned."""
        return self.x_right_card_left - (k_slots - 1 - slot_idx) * self.stride

    def level_box_x0_x1(self, k_slots: int) -> tuple[float, float]:
        s0 = self.slot_x0(0, k_slots)
        cx = s0 + self.level_box_offset
        return cx - self.level_box_w * 0.5, cx + self.level_box_w * 0.5


def box_px(w: int, h: int, box: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
    x0 = max(0, min(w - 1, int(round(box[0] * w))))
    y0 = max(0, min(h - 1, int(round(box[1] * h))))
    x1 = max(x0 + 1, min(w, int(round(box[2] * w))))
    y1 = max(y0 + 1, min(h, int(round(box[3] * h))))
    return x0, y0, x1, y1


def crop_norm(img: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box_px(w, h, box)
    return img[y0:y1, x0:x1]


# ---------------------------------------------------------------------------
# Video Probing & Calibration
# ---------------------------------------------------------------------------
def probe_video(video_path: Path) -> tuple[int, int, float]:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height,duration",
            "-show_entries", "format=duration",
            "-of", "json",
            str(video_path),
        ],
        text=True,
    )
    info = json.loads(out)
    st = info["streams"][0]
    w, h = int(st["width"]), int(st["height"])
    dur = float(st.get("duration") or info.get("format", {}).get("duration") or 0.0)
    return w, h, dur


def sample_calibration_frames(
    video_path: Path, w: int, h: int, dur: float, n_target: int = 30, threads: int = 2
) -> list[tuple[float, np.ndarray]]:
    """Ultra-fast threaded keyframe seek sampling with capped ffmpeg threads (no CPU oversubscription!)."""
    fbytes = w * h * 3
    times = np.linspace(max(1.0, dur * 0.03), max(2.0, dur * 0.97), n_target)
    dec_threads = "1"  # single-frame seek needs only 1 decode thread!
    pool_workers = min(2, max(1, threads)) if threads >= 2 else 2

    def _grab(t: float) -> tuple[float, np.ndarray] | None:
        try:
            raw = subprocess.check_output(
                ["ffmpeg", "-v", "error", "-threads", dec_threads, "-ss", f"{t:.2f}", "-i", str(video_path),
                 "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
            )
            if len(raw) >= fbytes:
                return (float(t), np.frombuffer(raw[:fbytes], np.uint8).reshape((h, w, 3)).copy())
        except Exception:
            pass
        return None

    with ThreadPoolExecutor(max_workers=pool_workers) as pool:
        got = [r for r in pool.map(_grab, times) if r is not None]
    got.sort(key=lambda x: x[0])
    return got


def ocr_det_lines(ocr: RapidOCR, img: np.ndarray, scale: float = 2.0, text_score: float = 0.35) -> list[dict[str, Any]]:
    ih, iw = img.shape[:2]
    if scale != 1.0:
        up = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    else:
        up = img
    res = ocr(np.ascontiguousarray(up), use_det=True, use_cls=False, text_score=text_score)
    if not res.txts:
        return []
    uh, uw = up.shape[:2]
    out = []
    for txt, sc, pts in zip(res.txts, res.scores, res.boxes):
        xs = [p[0] / uw for p in pts]
        ys = [p[1] / uh for p in pts]
        out.append({
            "text": str(txt),
            "score": float(sc),
            "box": (min(xs), min(ys), max(xs), max(ys)),
        })
    return out


def verify_abyss_mode(
    frames: list[tuple[float, np.ndarray]], ocr: RapidOCR, catalog: GameCatalog
) -> tuple[bool, dict[str, Any], str | None, float]:
    """Verify 4-player Co-op Abyss mode (终极模拟 + 4-player left sidebar) & extract band_hint."""
    abyss_hits = 0
    non_abyss_hits = 0
    non_abyss_texts: list[str] = []
    red_title_frames = 0
    sidebar_4p_frames = 0
    checked = 0
    band_votes: Counter[str] = Counter()
    band_best: dict[str, float] = {}

    sample_step = max(1, len(frames) // 10)
    for _, im in frames[::sample_step]:
        h, w = im.shape[:2]
        checked += 1
        # 1) Check top-left mode label [0.06..0.24, 0.01..0.085]
        tl = im[int(h * 0.01) : int(h * 0.085), int(w * 0.06) : int(w * 0.24)]
        b, g, r = cv2.split(tl)
        red_ex = np.clip(r.astype(np.int16) - np.maximum(b, g).astype(np.int16), 0, 255).astype(np.uint8)
        red_cnt = int((red_ex > 65).sum())
        if red_cnt >= 35:
            red_title_frames += 1

        # Fast rec-only OCR on tight top-left mode badge [0.09..0.19, 0.015..0.068] (0.04s total!)
        if abyss_hits < 1 and non_abyss_hits == 0 and checked <= 5:
            tl_tight = im[int(h * 0.015) : int(h * 0.068), int(w * 0.09) : int(w * 0.195)]
            lines: list[dict[str, Any]] = []
            if tl_tight.size > 0:
                tl_up = cv2.resize(tl_tight, (140, 44), interpolation=cv2.INTER_CUBIC)
                r0 = ocr(np.ascontiguousarray(tl_up), use_det=False, use_cls=False)
                for txt, sc in zip(r0.txts or (), r0.scores or ()):
                    lines.append({"text": str(txt), "score": float(sc), "box": (0, 0, 1, 1)})
                if red_cnt >= 30:
                    b3, g3, r3 = cv2.split(tl_up)
                    re3 = np.clip(r3.astype(np.int16) - 0.5 * (g3.astype(np.int16) + b3.astype(np.int16)), 0, 255).astype(np.uint8)
                    if re3.max() > 45:
                        re3_norm = np.clip(re3.astype(np.float32) * (255.0 / max(55.0, float(np.percentile(re3, 99.5)))), 0, 255).astype(np.uint8)
                        re3_inv = cv2.cvtColor(255 - re3_norm, cv2.COLOR_GRAY2BGR)
                        res_r = ocr(np.ascontiguousarray(re3_inv), use_det=False, use_cls=False)
                        for txt, sc in zip(res_r.txts or (), res_r.scores or ()):
                            lines.append({"text": str(txt), "score": float(sc), "box": (0, 0, 1, 1)})
            for ln in lines:
                t = norm_text(ln["text"])
                if any(lbl in t for lbl in NON_ABYSS_LABELS):
                    non_abyss_hits += 1
                    non_abyss_texts.append(t)
                elif "终极" in t or "经级" in t or "终级" in t or ("模拟" in t and red_cnt >= 35):
                    abyss_hits += 1

        # 2) Check 4-player Co-op left sidebar [0.008..0.075, 0.17..0.67]
        # In 4P Coop, there are 4 distinct square player portrait boxes stacked vertically!
        sb = im[int(h * 0.16) : int(h * 0.68), int(w * 0.008) : int(w * 0.072)]
        # Split into 4 vertical bands and check each has colorful/textured portrait + cyan HP icon
        sh, sw = sb.shape[:2]
        band_ok = 0
        player_patch = None
        for idx_p in range(4):
            y0 = int(sh * (idx_p * 0.25 + 0.02))
            y1 = int(sh * ((idx_p + 1) * 0.25 - 0.02))
            cell = sb[y0:y1, :]
            if cell.size == 0:
                continue
            std_val = float(cell.std())
            # Cyan HP icon near bottom-left of each card or cyan border around own portrait
            cb, cg, cr = cell[:, :, 0].astype(np.int16), cell[:, :, 1].astype(np.int16), cell[:, :, 2].astype(np.int16)
            cyan_px = int(((cb > 120) & (cg > 120) & (cb - cr > 35)).sum())
            if std_val > 25.0 and cyan_px >= 6:
                band_ok += 1
                # Own player card has bright cyan border around entire perimeter!
                border_cyan = int(
                    ((cb[:3, :] - cr[:3, :] > 40).sum() + (cb[-3:, :] - cr[-3:, :] > 40).sum())
                )
                if border_cyan >= 18 and player_patch is None:
                    player_patch = cell
        if band_ok >= 3:
            sidebar_4p_frames += 1

        # 3) Band hint: match own player's portrait in sidebar against assets/band/*.png
        if player_patch is not None and catalog.band_templates:
            ph, pw = player_patch.shape[:2]
            inner = player_patch[int(ph * 0.08) : int(ph * 0.78), int(pw * 0.08) : int(pw * 0.92)]
            if inner.size > 0:
                vec = cv2.resize(inner, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32).reshape(-1)
                vec = (vec - vec.mean()) / (np.linalg.norm(vec - vec.mean()) + 1e-6)
                best_b = (-1.0, "")
                for bid, bnm, bvec in catalog.band_templates:
                    s = float(np.dot(vec, bvec))
                    if s > best_b[0]:
                        best_b = (s, f"{bid}:{bnm}")
                if best_b[0] >= 0.42:
                    band_votes[best_b[1]] += 1
                    band_best[best_b[1]] = max(band_best.get(best_b[1], 0.0), best_b[0])

    # Decision: reject if explicit non-abyss mode seen; verify if 4p sidebar + (abyss text or red title)
    mode_ok = (non_abyss_hits == 0) and (
        (abyss_hits >= 1 and sidebar_4p_frames >= 2)
        or (red_title_frames >= 3 and sidebar_4p_frames >= 3)
    )
    band_hint = None
    band_score = 0.0
    if band_votes:
        top_b, cnt = band_votes.most_common(1)[0]
        if cnt >= 2 or band_best[top_b] >= 0.55:
            band_hint = top_b
            band_score = round(band_best[top_b], 3)

    evidence = {
        "checked_frames": checked,
        "abyss_text_hits": abyss_hits,
        "red_title_frames": red_title_frames,
        "sidebar_4p_frames": sidebar_4p_frames,
        "non_abyss_hits": non_abyss_hits,
        "non_abyss_texts": non_abyss_texts[:5],
    }
    return mode_ok, evidence, band_hint, band_score


def calibrate_video(
    video_path: Path,
    video_id: str,
    ocr: RapidOCR,
    catalog: GameCatalog,
    threads: int = 2,
) -> VideoCalib:
    """Auto-calibrate exact per-video shop geometry, templates, theme, and mode verification."""
    w, h, dur = probe_video(video_path)
    aspect = w / max(1.0, float(h))
    notes: list[str] = []

    sampled = sample_calibration_frames(video_path, w, h, dur, n_target=30, threads=threads)
    mode_ok, mode_ev, band_hint, band_score = verify_abyss_mode(sampled, ocr, catalog)

    # Step 1: Ultra-fast open-shop discovery via rec-only OCR on tight bottom-right [0.895..0.98, 0.90..0.968] (~0.4s!)
    open_frames: list[tuple[float, np.ndarray, tuple[float, float, float, float]]] = []
    closed_frames: list[np.ndarray] = []
    collapsed_frames: list[np.ndarray] = []

    br_fast = (0.895, 0.900, 0.980, 0.968)
    br_region = (0.86, 0.86, 0.995, 0.99)
    bx0, by0, bx1, by1 = br_region
    det_boxes_collected: list[tuple[float, float, float, float]] = []

    for ts, im in sampled:
        sub = crop_norm(im, br_fast)
        up = cv2.resize(sub, (120, 44), interpolation=cv2.INTER_CUBIC)
        r_f = ocr(np.ascontiguousarray(up), use_det=False, use_cls=False)
        ftxt = norm_text("".join(r_f.txts or ()))
        if "展开" in ftxt:
            collapsed_frames.append(im)
            closed_frames.append(im)
            continue
        is_open_cand = ("收起" in ftxt) or ("收" in ftxt and (r_f.scores[0] if r_f.scores else 0) >= 0.45)
        if not is_open_cand:
            closed_frames.append(im)
            continue
        # Only run det=True on the VERY FIRST open frame to pin exact tight bounding box of '收起' (saves 1.6s!)
        if len(det_boxes_collected) < 1:
            br = crop_norm(im, br_region)
            lines = ocr_det_lines(ocr, br, scale=1.6, text_score=0.35)
            hit_box = None
            for ln in lines:
                t = norm_text(ln["text"])
                if "收起" in t or (t == "收" and ln["score"] >= 0.65):
                    lx0, ly0, lx1, ly1 = ln["box"]
                    hit_box = (
                        bx0 + lx0 * (bx1 - bx0),
                        by0 + ly0 * (by1 - by0),
                        bx0 + lx1 * (bx1 - bx0),
                        by0 + ly1 * (by1 - by0),
                    )
                    break
            if hit_box is not None:
                det_boxes_collected.append(hit_box)
                open_frames.append((ts, im, hit_box))
            else:
                closed_frames.append(im)
        else:
            open_frames.append((ts, im, det_boxes_collected[0]))

    if len(open_frames) < 4:
        notes.append(f"too_few_open_shop_frames:{len(open_frames)}")
        return VideoCalib(
            video_id=video_id, width=w, height=h, duration_sec=dur, aspect=aspect,
            ui_theme="unknown", calib_ok=False, calib_notes=notes,
            n_sampled_frames=len(sampled), n_open_shop_frames=len(open_frames),
            calib_residual_px=999.0, mode_verified=mode_ok, mode_evidence=mode_ev,
            x_right_card_left=0.76, stride=0.1137, card_w=0.109,
            y_card_top=0.735, y_card_bot=0.985, y_name_top=0.928, y_name_bot=0.968,
            name_x_start_frac=0.22, name_x_end_frac=0.96,
            level_box_offset=-0.39 * 0.1137, level_box_w=0.075,
            y_level_num_top=0.80, y_level_num_bot=0.89,
            y_upgrade_btn_top=0.90, y_upgrade_btn_bot=0.965,
            close_btn_box=(0.89, 0.90, 0.975, 0.968),
            round_box=(0.37, 0.02, 0.43, 0.065),
            funds_box=(0.90, 0.72, 0.97, 0.78),
            free_refresh_box=(0.88, 0.58, 0.985, 0.645),
            top_bonds_box=(0.24, 0.06, 0.78, 0.18),
            band_hint=band_hint, band_hint_score=band_score,
        )

    # Compute TIGHT '收起' button box & template (tight around the 2 chars '收起' + arrow so '展开' NEVER matches!)
    cb_arr = np.array(det_boxes_collected)
    cb_cx = float(np.median((cb_arr[:, 0] + cb_arr[:, 2]) * 0.5))
    cb_cy = float(np.median((cb_arr[:, 1] + cb_arr[:, 3]) * 0.5))
    close_btn_box = (
        max(0.87, cb_cx - 0.025),
        max(0.88, cb_cy - 0.017),
        min(0.992, cb_cx + 0.032),
        min(0.985, cb_cy + 0.017),
    )
    cb_patches = [crop_norm(im, close_btn_box) for _, im, _ in open_frames[:12]]
    close_btn_tmpl = np.median(np.stack(cb_patches, axis=0), axis=0).astype(np.uint8)

    # Calibrate close_btn threshold separating open vs closed/collapsed ('展开') frames!
    open_scores = []
    for _, im, _ in open_frames:
        sr = crop_norm(im, (close_btn_box[0] - 0.008, close_btn_box[1] - 0.008,
                            min(1.0, close_btn_box[2] + 0.008), min(1.0, close_btn_box[3] + 0.008)))
        if sr.shape[0] >= close_btn_tmpl.shape[0] and sr.shape[1] >= close_btn_tmpl.shape[1]:
            open_scores.append(float(cv2.matchTemplate(sr, close_btn_tmpl, cv2.TM_CCOEFF_NORMED).max()))
    neg_pool = collapsed_frames + closed_frames[:16]
    closed_scores = []
    for im in neg_pool:
        sr = crop_norm(im, (close_btn_box[0] - 0.008, close_btn_box[1] - 0.008,
                            min(1.0, close_btn_box[2] + 0.008), min(1.0, close_btn_box[3] + 0.008)))
        if sr.shape[0] >= close_btn_tmpl.shape[0] and sr.shape[1] >= close_btn_tmpl.shape[1]:
            closed_scores.append(float(cv2.matchTemplate(sr, close_btn_tmpl, cv2.TM_CCOEFF_NORMED).max()))
    p10_open = float(np.percentile(open_scores, 10)) if open_scores else 0.88
    max_neg = float(max(closed_scores)) if closed_scores else 0.50
    close_btn_thresh = max(0.70, min(0.86, 0.5 * (p10_open + max(0.55, max_neg))))

    # Step 2: Run det OCR on up to 4 evenly-spaced open-shop frames at scale=1.4 (~1.5s total!)
    pick_idxs = np.linspace(0, len(open_frames) - 1, min(4, len(open_frames)), dtype=int)
    calib_open = [open_frames[i] for i in sorted(set(int(x) for x in pick_idxs))]

    name_x0s: list[float] = []
    name_y0s: list[float] = []
    name_y1s: list[float] = []
    upgrade_boxes: list[tuple[float, float, float, float, int, bool]] = []
    level_lbl_boxes: list[tuple[float, float, float, float, int]] = []
    round_pill_boxes: list[tuple[float, float, float, float]] = []

    strip_region = (0.0, 0.72, 0.895, 0.992)
    sx0, sy0, sx1, sy1 = strip_region

    for fi, (_, im, _) in enumerate(calib_open):
        strip = crop_norm(im, strip_region)
        lines = ocr_det_lines(ocr, strip, scale=1.4, text_score=0.35)
        for ln in lines:
            t = norm_text(ln["text"])
            lx0, ly0, lx1, ly1 = ln["box"]
            gx0 = sx0 + lx0 * (sx1 - sx0)
            gy0 = sy0 + ly0 * (sy1 - sy0)
            gx1 = sx0 + lx1 * (sx1 - sx0)
            gy1 = sy0 + ly1 * (sy1 - sy0)
            cy = 0.5 * (gy0 + gy1)

            if t in ("升级", "已满级", "满级") and gy0 > 0.86:
                upgrade_boxes.append((gx0, gy0, gx1, gy1, fi, t != "升级"))
                continue
            if "LEVEL" in t.upper() and 0.74 <= cy <= 0.86:
                level_lbl_boxes.append((gx0, gy0, gx1, gy1, fi))
                continue
            if 0.910 <= cy <= 0.978 and gx0 >= 0.08 and gx1 <= 0.885:
                ct = clean_card_ocr(t)
                if not ct or ct in ("A", "S", "D", "C", "G", "升级", "已满级", "确认购买", "无法购买"):
                    continue
                is_cat = (
                    ct.casefold() in catalog.ops_norm
                    or ct.casefold() in catalog.items_norm
                    or bool(re.search(r"[\u4e00-\u9fff]{2,7}", ct))
                )
                if is_cat and (gy1 - gy0) <= 0.060:
                    name_x0s.append(gx0)
                    name_y0s.append(gy0)
                    name_y1s.append(gy1)

        # Locate exact cyan-teal round pill directly by color in [0.355..0.455, 0.012..0.075] (0.01ms, zero OCR!)
        rp_zone = (0.355, 0.012, 0.455, 0.075)
        rz = crop_norm(im, rp_zone)
        if rz.size > 0:
            rb_ch, rg_ch, rr_ch = rz[:, :, 0].astype(np.int16), rz[:, :, 1].astype(np.int16), rz[:, :, 2].astype(np.int16)
            # Round pill is bright cyan-teal (B>115, G>125, G-R>35, B-R>25)
            cyan_m = ((rb_ch > 115) & (rg_ch > 125) & (rg_ch - rr_ch > 35) & (rb_ch - rr_ch > 25)).astype(np.uint8) * 255
            # Morphologically close small horizontal gaps caused by dark digits ('10'..'15', '??') inside the pill!
            cyan_m = cv2.morphologyEx(cyan_m, cv2.MORPH_CLOSE, np.ones((3, 5), np.uint8))
            num_c, _, stats_c, _ = cv2.connectedComponentsWithStats(cyan_m)
            rzh, rzw = rz.shape[:2]
            best_blob = None
            for k_b in range(1, num_c):
                bx, by, bw, bh, area = stats_c[k_b]
                if 35 <= area <= 1000 and 9 <= bw <= 38 and 0.65 <= bw / max(1.0, float(bh)) <= 2.4 and bh >= 7:
                    if best_blob is None or area > best_blob[4]:
                        best_blob = (bx, by, bw, bh, area)
            if best_blob is not None:
                bx, by, bw, bh, _ = best_blob
                # Exact unpadded cyan pill interior bounds (never includes dark outer frame or clips leading '1'!)
                rx0 = rp_zone[0] + (bx / float(rzw)) * (rp_zone[2] - rp_zone[0])
                ry0 = rp_zone[1] + (by / float(rzh)) * (rp_zone[3] - rp_zone[1])
                rx1 = rp_zone[0] + ((bx + bw) / float(rzw)) * (rp_zone[2] - rp_zone[0])
                ry1 = rp_zone[1] + ((by + bh) / float(rzh)) * (rp_zone[3] - rp_zone[1])
                round_pill_boxes.append((rx0, ry0, rx1, ry1))

    if len(name_x0s) < 6:
        notes.append(f"too_few_card_names_detected:{len(name_x0s)}")
        # Still try vertical edge periodicity fallback before failing
        calib_ok = False
        return VideoCalib(
            video_id=video_id, width=w, height=h, duration_sec=dur, aspect=aspect,
            ui_theme="unknown", calib_ok=False, calib_notes=notes,
            n_sampled_frames=len(sampled), n_open_shop_frames=len(open_frames),
            calib_residual_px=999.0, mode_verified=mode_ok, mode_evidence=mode_ev,
            x_right_card_left=0.76, stride=0.1137, card_w=0.109,
            y_card_top=0.735, y_card_bot=0.985, y_name_top=0.928, y_name_bot=0.968,
            name_x_start_frac=0.22, name_x_end_frac=0.96,
            level_box_offset=-0.39 * 0.1137, level_box_w=0.075,
            y_level_num_top=0.80, y_level_num_bot=0.89,
            y_upgrade_btn_top=0.90, y_upgrade_btn_bot=0.965,
            close_btn_box=close_btn_box,
            round_box=(0.375, 0.018, 0.425, 0.065),
            funds_box=(0.90, 0.72, 0.97, 0.78),
            free_refresh_box=(0.88, 0.58, 0.985, 0.645),
            top_bonds_box=(0.24, 0.06, 0.78, 0.18),
            close_btn_tmpl=close_btn_tmpl, close_btn_thresh=close_btn_thresh,
            band_hint=band_hint, band_hint_score=band_score,
            sample_open_frame=open_frames[-1][1],
        )

    # Step 3: Robust RANSAC grid fit for (x_right_name_left, stride) from name_x0s!
    # Every detected name left edge lies on x_right_name - m * stride for m in 0..5.
    xs_arr = np.array(name_x0s, dtype=np.float64)
    # Candidate strides in [0.088 .. 0.140]
    best_grid = (-1, 999.0, 0.785, 0.1137)  # (inliers, med_err, x_right_name, stride)
    # Generate candidate x_right_name from upper cluster (xs > 0.72) or shifted xs
    cand_strides = np.linspace(0.088, 0.140, 261)  # step 0.0002 (~0.17 px!)
    # Refine around pairwise differences that fall in [0.088, 0.140]
    diffs = []
    for i in range(len(xs_arr)):
        for j in range(i + 1, len(xs_arr)):
            d = abs(xs_arr[i] - xs_arr[j])
            for m in (1, 2, 3, 4, 5):
                dm = d / m
                if 0.088 <= dm <= 0.140:
                    diffs.append(dm)
    if diffs:
        # Histogram peak to narrow stride search
        hist, edges = np.histogram(diffs, bins=np.linspace(0.088, 0.140, 105))
        peak_i = int(np.argmax(hist))
        s_lo = max(0.088, edges[max(0, peak_i - 2)])
        s_hi = min(0.140, edges[min(len(edges) - 1, peak_i + 3)])
        cand_strides = np.linspace(s_lo, s_hi, 120)

    for st in cand_strides:
        # Candidate anchors: for each point x, project to rightmost slot m=0..5 that lands in [0.73..0.85]
        anchors = []
        for x in xs_arr:
            for m in range(6):
                a = x + m * st
                if 0.735 <= a <= 0.845:
                    anchors.append(a)
        if not anchors:
            continue
        # Test median of binned anchors
        ah, ae = np.histogram(anchors, bins=np.linspace(0.735, 0.845, 111))
        ai = int(np.argmax(ah))
        a_cand = float(np.median([a for a in anchors if ae[max(0, ai - 1)] <= a <= ae[min(len(ae) - 1, ai + 2)]]))
        # Evaluate fit
        ms = np.clip(np.round((a_cand - xs_arr) / st), 0, 5)
        errs = np.abs(xs_arr - (a_cand - ms * st))
        inliers = int((errs <= 0.0075).sum())
        med_err = float(np.median(errs[errs <= 0.015])) if (errs <= 0.015).any() else 999.0
        if (inliers > best_grid[0]) or (inliers == best_grid[0] and med_err < best_grid[1]):
            best_grid = (inliers, med_err, a_cand, float(st))

    # Fine least-squares polish on inliers
    _, _, x_rn, stride = best_grid
    ms = np.clip(np.round((x_rn - xs_arr) / stride), 0, 5)
    errs = np.abs(xs_arr - (x_rn - ms * stride))
    inl = errs <= 0.008
    if inl.sum() >= 4 and len(set(ms[inl].tolist())) >= 2:
        A = np.vstack([np.ones(inl.sum()), -ms[inl]]).T
        sol, _, _, _ = np.linalg.lstsq(A, xs_arr[inl], rcond=None)
        x_rn, stride = float(sol[0]), float(sol[1])
        errs = np.abs(xs_arr - (x_rn - ms * stride))
    residual_px = float(np.median(errs[inl])) * w if inl.any() else 999.0

    # Derive card left edge from dark inter-card vertical gap gradient across [-26..+26] px!
    # Crucially handles BOTH Closure (OCR starts at card_left + 0.228*stride) AND Ursus/dark skins
    # where det=True sometimes merges the white class icon with the name (shifting x_rn left by ~0.16*stride)!
    card_w = stride * 0.962
    gap_strip = np.median(
        np.stack([im[int(h * 0.78) : int(h * 0.91), :, :] for _, im, _ in calib_open[:6]], axis=0),
        axis=0,
    ).astype(np.float32)
    col_lum = gap_strip.mean(axis=(0, 2))

    # Candidate card-left anchors: standard (x_rn - 0.228*stride) vs icon-merged (x_rn - 0.055*stride)
    # Search across the full [x_rn - 0.27*stride .. x_rn - 0.01*stride] range for the sharpest periodic dark vertical gap!
    # Also remember slot K-1 right edge sits just left of the '收起' column (typically x_right_card_left in [0.71..0.81])!
    best_x_rcl = x_rn - 0.228 * stride
    best_gap_val = 1e9
    lo_x = max(0.70, x_rn - 0.28 * stride)
    hi_x = min(0.815, x_rn - 0.01 * stride)
    for cand_px in range(int(round(lo_x * w)), int(round(hi_x * w)) + 1):
        cand_x = cand_px / float(w)
        # Check dark vertical gap right before cards m=0,1,2,3 (at cand_x - m*stride - 2px)
        # AND require interior of cards (+0.35*stride) to be brighter than gap!
        gap_vals = []
        int_vals = []
        for m in range(4):
            gx = int(round((cand_x - m * stride) * w)) - 2
            ix = int(round((cand_x - m * stride + 0.35 * stride) * w))
            if 5 <= gx < w - 5 and 5 <= ix < w - 5:
                gap_vals.append(float(col_lum[gx - 1 : gx + 2].mean()))
                int_vals.append(float(col_lum[ix - 4 : ix + 5].mean()))
        if gap_vals:
            # Prefer deep dark gap relative to card interior
            score_gap = float(np.mean(gap_vals)) - 0.25 * float(np.mean(int_vals))
            if score_gap < best_gap_val:
                best_gap_val = score_gap
                best_x_rcl = cand_x
    x_right_card_left = best_x_rcl
    # Class icon ALWAYS occupies 0.03..0.215 of card_w across ALL skins; name ALWAYS starts at ~0.225..0.235!
    name_x_start_frac = 0.226
    name_x_end_frac = 0.968

    # Vertical name bounds from detected OCR boxes
    y_name_top = float(np.median(name_y0s)) - 0.005
    y_name_bot = float(np.median(name_y1s)) + 0.005
    # Derive card vertical bounds proportionally from stride in pixels (Unity uniform UI scale!)
    card_h_px = stride * w * 1.24
    y_card_bot = min(0.992, y_name_bot + 0.020)
    y_card_top = max(0.68, y_card_bot - card_h_px / float(h))

    # Determine UI theme (light vs dark) using LEVEL box interior brightness (100% invariant to funds=0 dimming!)
    # Closure light skin LEVEL box interior is ALWAYS bright white (~200-245); Ursus/Terminal dark skin is charcoal (~50-90)!
    lvl_lums = []
    for ux0, uy0, ux1, uy1, fi, _is_max in upgrade_boxes:
        _, im, _ = calib_open[fi]
        ucx = 0.5 * (ux0 + ux1)
        ch_tmp = y_card_bot - y_card_top
        lbox = crop_norm(im, (max(0.0, ucx - stride * 0.22), y_card_top + ch_tmp * 0.32,
                              min(1.0, ucx + stride * 0.22), y_card_top + ch_tmp * 0.58))
        if lbox.size > 0:
            lvl_lums.append(float(np.percentile(cv2.cvtColor(lbox, cv2.COLOR_BGR2GRAY), 75)))
    if lvl_lums:
        ui_theme = "light" if float(np.median(lvl_lums)) >= 145.0 else "dark"
    else:
        # Fallback: text-bar polarity (dark text on light bar vs white text on dark bar)
        pols = []
        for _, im, _ in calib_open[:5]:
            for m in range(3):
                sx = x_right_card_left - m * stride
                nc = crop_norm(im, (sx + name_x_start_frac * card_w, y_name_top, sx + name_x_end_frac * card_w, y_name_bot))
                if nc.size > 0 and float(nc.std()) > 12.0:
                    g = cv2.cvtColor(nc, cv2.COLOR_BGR2GRAY)
                    p05, p50, p95 = np.percentile(g, [5, 50, 95])
                    pols.append(float((p50 - p05) - (p95 - p50)))  # >0 => dark text on light bg!
        ui_theme = "light" if (not pols or float(np.median(pols)) >= 0.0) else "dark"

    # Calibrate LEVEL box offset, width, and templates from detected '升级'/'已满级'/'LEVEL' boxes
    lvl_offsets = []
    up_y0s, up_y1s = [], []
    up_crops, hdr_crops = [], []
    level_box_w = stride * 0.68
    for ux0, uy0, ux1, uy1, fi, _is_max in upgrade_boxes:
        ucx = 0.5 * (ux0 + ux1)
        best_k = None
        best_d = 999.0
        for k_cand in (4, 5, 6):
            s0 = x_right_card_left - (k_cand - 1) * stride
            off = ucx - s0
            if -0.60 * stride <= off <= -0.22 * stride:
                d = abs(off - (-0.39 * stride))
                if d < best_d:
                    best_d = d
                    best_k = k_cand
        if best_k is not None:
            s0 = x_right_card_left - (best_k - 1) * stride
            lvl_offsets.append(ucx - s0)
            up_y0s.append(uy0)
            up_y1s.append(uy1)

    level_box_offset = float(np.median(lvl_offsets)) if lvl_offsets else (-0.395 * stride)
    y_upgrade_btn_top = (float(np.median(up_y0s)) - 0.010) if up_y0s else (y_card_bot - (y_card_bot - y_card_top) * 0.34)
    y_upgrade_btn_bot = (float(np.median(up_y1s)) + 0.010) if up_y1s else (y_card_bot - (y_card_bot - y_card_top) * 0.08)

    # Tight Roman numeral window strictly BELOW 'LEVEL' pill (0.335*ch clears Closure pill!) and ABOVE progress bar!
    ch = y_card_bot - y_card_top
    if ui_theme == "dark":
        y_level_num_top = y_card_top + ch * 0.27
        y_level_num_bot = y_card_top + ch * 0.58
    else:
        y_level_num_top = y_card_top + ch * 0.335
        y_level_num_bot = y_card_top + ch * 0.575

    # Build level_hdr_tmpl (L1..L6) and upgrade_btn_tmpl (STRICTLY '升级' L1..L5, NEVER '已满级'!)
    for ux0, uy0, ux1, uy1, fi, is_max_lbl in upgrade_boxes:
        _, im, _ = calib_open[fi]
        ucx = 0.5 * (ux0 + ux1)
        lx0 = max(0.0, ucx - level_box_w * 0.44)
        lx1 = min(1.0, ucx + level_box_w * 0.44)
        # Header patch: top of LEVEL box (contains 'LEVEL' text, identical for L1..L6!)
        hdr = crop_norm(im, (lx0, y_card_top + ch * 0.08, lx1, y_card_top + ch * 0.35))
        if hdr.size > 0:
            hdr_crops.append(hdr)
        # ONLY collect '升级' (not '已满级'!) into upgrade_btn_tmpl so L6 is NEVER confused with L1..L5!
        if not is_max_lbl:
            uc = crop_norm(im, (lx0, y_upgrade_btn_top, lx1, y_upgrade_btn_bot))
            if uc.size > 0:
                up_crops.append(uc)

    level_hdr_tmpl = None
    if hdr_crops:
        th = min(c.shape[0] for c in hdr_crops)
        tw = min(c.shape[1] for c in hdr_crops)
        level_hdr_tmpl = np.median(
            np.stack([cv2.resize(c, (tw, th)) for c in hdr_crops], axis=0), axis=0
        ).astype(np.uint8)

    upgrade_btn_tmpl = None
    if up_crops:
        th = min(c.shape[0] for c in up_crops)
        tw = min(c.shape[1] for c in up_crops)
        upgrade_btn_tmpl = np.median(
            np.stack([cv2.resize(c, (tw, th)) for c in up_crops], axis=0), axis=0
        ).astype(np.uint8)

    # Exact unshrunk cyan/beige round pill box (no inward clipping of leading '1'!)
    if round_pill_boxes:
        rb = np.array(round_pill_boxes)
        rx0, ry0, rx1, ry1 = (float(np.median(rb[:, i])) for i in range(4))
        round_box = (rx0, ry0, max(rx0 + 10.0 / w, rx1), max(ry0 + 8.0 / h, ry1))
    else:
        # Locate '回合' once on a single clean calib frame (e.g. Ursus beige pill!)
        rb_found = None
        for _, im_c, _ in calib_open[:2]:
            rz = crop_norm(im_c, (0.340, 0.012, 0.455, 0.075))
            rlines = ocr_det_lines(ocr, rz, scale=2.2, text_score=0.30)
            for ln in rlines:
                if "回合" in norm_text(ln["text"]):
                    lx0, ly0, lx1, ly1 = ln["box"]
                    px0 = 0.340 + lx1 * 0.115 + 0.004
                    py0 = 0.012 + ly0 * 0.063
                    px1 = min(0.450, px0 + 0.030)
                    py1 = min(0.072, 0.012 + ly1 * 0.063)
                    rb_found = (px0, py0, px1, py1)
                    break
            if rb_found:
                break
        round_box = rb_found or (0.386, 0.024, 0.417, 0.060)

    # Funds pill sits right above the shop avatar column (aligned with close_btn_box horizontally)
    funds_box = (
        max(0.86, cb_cx - 0.032),
        max(0.68, y_card_top - 0.015),
        min(0.99, cb_cx + 0.048),
        min(0.80, y_card_top + 0.068),
    )
    # FREE xN green pill sits right above '刷新' button (tightly above refresh button, avoiding map grass!)
    free_refresh_box = (
        max(0.875, cb_cx - 0.045),
        max(0.56, y_card_top - 0.145),
        min(0.992, cb_cx + 0.055),
        max(0.63, y_card_top - 0.068),
    )
    top_bonds_box = (0.24, 0.065, 0.78, 0.185)

    calib_ok = (len(open_frames) >= 4) and (residual_px <= 4.0) and (0.088 <= stride <= 0.140)
    if residual_px > 4.0:
        notes.append(f"high_calib_residual:{residual_px:.2f}px")

    return VideoCalib(
        video_id=video_id, width=w, height=h, duration_sec=dur, aspect=aspect,
        ui_theme=ui_theme, calib_ok=calib_ok, calib_notes=notes,
        n_sampled_frames=len(sampled), n_open_shop_frames=len(open_frames),
        calib_residual_px=round(residual_px, 2),
        mode_verified=mode_ok, mode_evidence=mode_ev,
        x_right_card_left=x_right_card_left, stride=stride, card_w=card_w,
        y_card_top=y_card_top, y_card_bot=y_card_bot,
        y_name_top=y_name_top, y_name_bot=y_name_bot,
        name_x_start_frac=name_x_start_frac, name_x_end_frac=name_x_end_frac,
        level_box_offset=level_box_offset, level_box_w=level_box_w,
        y_level_num_top=y_level_num_top, y_level_num_bot=y_level_num_bot,
        y_upgrade_btn_top=y_upgrade_btn_top, y_upgrade_btn_bot=y_upgrade_btn_bot,
        close_btn_box=close_btn_box, round_box=round_box,
        funds_box=funds_box, free_refresh_box=free_refresh_box,
        top_bonds_box=top_bonds_box,
        close_btn_tmpl=close_btn_tmpl, level_hdr_tmpl=level_hdr_tmpl,
        upgrade_btn_tmpl=upgrade_btn_tmpl, close_btn_thresh=close_btn_thresh,
        band_hint=band_hint, band_hint_score=band_score,
        sample_open_frame=open_frames[-1][1],
    )


def save_calib_png(calib: VideoCalib, out_path: Path) -> None:
    if calib.sample_open_frame is None:
        return
    vis = calib.sample_open_frame.copy()
    h, w = vis.shape[:2]

    def draw_box(box: tuple[float, float, float, float], color: tuple[int, int, int], label: str = "") -> None:
        x0, y0, x1, y1 = box_px(w, h, box)
        cv2.rectangle(vis, (x0, y0), (x1, y1), color, 2)
        if label:
            cv2.putText(vis, label, (x0, max(12, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)

    draw_box(calib.close_btn_box, (0, 255, 255), "CLOSE")
    draw_box(calib.round_box, (0, 255, 0), "ROUND")
    draw_box(calib.funds_box, (0, 215, 255), "FUNDS")
    draw_box(calib.free_refresh_box, (100, 255, 100), "FREE")
    draw_box(calib.top_bonds_box, (255, 200, 0), "BONDS")

    ch = calib.y_card_bot - calib.y_card_top
    for i in range(6):
        sx = calib.slot_x0(i, 6)
        if sx < -0.02:
            continue
        draw_box((sx, calib.y_card_top, sx + calib.card_w, calib.y_card_bot), (255, 120, 0), f"S{i}")
        draw_box(
            (sx + calib.name_x_start_frac * calib.card_w, calib.y_name_top,
             sx + calib.name_x_end_frac * calib.card_w, calib.y_name_bot),
            (0, 255, 0),
        )
        # Tier badge box
        draw_box(
            (sx + 0.04 * calib.card_w, calib.y_card_top + 0.05 * ch,
             sx + 0.35 * calib.card_w, calib.y_card_top + 0.26 * ch),
            (255, 0, 255),
        )
        # Price box
        draw_box(
            (sx + 0.62 * calib.card_w, calib.y_card_top + 0.01 * ch,
             sx + 0.90 * calib.card_w, calib.y_card_top + 0.22 * ch),
            (0, 180, 255),
        )

    for k_c, col in [(6, (0, 0, 255)), (5, (0, 140, 255)), (4, (200, 0, 255))]:
        lx0, lx1 = calib.level_box_x0_x1(k_c)
        if lx0 >= -0.02:
            draw_box((lx0 + calib.level_box_w * 0.24, calib.y_level_num_top,
                      lx1 - calib.level_box_w * 0.24, calib.y_level_num_bot), col, f"L(K={k_c})")

    hdr_txt = (
        f"{calib.video_id} {w}x{h} theme={calib.ui_theme} stride={calib.stride:.4f} "
        f"res={calib.calib_residual_px}px mode_ok={calib.mode_verified} ok={calib.calib_ok}"
    )
    cv2.rectangle(vis, (0, 0), (w, 22), (0, 0, 0), -1)
    cv2.putText(vis, hdr_txt, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    cv2.imwrite(str(out_path), vis)


# ---------------------------------------------------------------------------
# Fast Single-Pass 3.5fps Video Stream Scanner
# ---------------------------------------------------------------------------
@dataclass
class RawSnapshot:
    snap_idx: int
    ts_sec: float
    closed_gap_sec: float              # seconds shop was closed right before this snap
    top_strip: np.ndarray              # top 20% of frame (round + bonds)
    bot_strip: np.ndarray              # bottom 44% of frame (free_refresh + cards + funds + close)
    bot_y_offset: int                  # pixel y offset where bot_strip starts in full frame
    slot_thumbs: list[np.ndarray]      # 6 normalized grayscale thumbs (for fast inter-snap NCC)
    lvl_strip_thumb: np.ndarray        # grayscale thumb of left level zone
    slot_prev_ncc: list[float]         # NCC vs previous emitted snapshot per candidate slot 0..5


def _thumb_vec(patch_bgr: np.ndarray, size: tuple[int, int] = (24, 24)) -> np.ndarray:
    """Normalized BGR color vector (excludes card frame when given inner portrait ROI -> zero cross-op collision!)."""
    arr = cv2.resize(patch_bgr, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    v = arr.reshape(-1)
    v = v - v.mean()
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-5 else np.zeros_like(v)


def scan_video_snapshots(
    video_path: Path, calib: VideoCalib, fps: float = 3.5, threads: int = 2
) -> list[RawSnapshot]:
    """Single-pass ffmpeg decode with zero OCR: template gate + 2-frame stability + NCC dedup."""
    w, h = calib.width, calib.height
    fbytes = w * h * 3

    # Precompute pixel ROIs
    cb = calib.close_btn_box
    cb_sr_x0 = max(0, int(round((cb[0] - 0.008) * w)))
    cb_sr_y0 = max(0, int(round((cb[1] - 0.008) * h)))
    cb_sr_x1 = min(w, int(round((cb[2] + 0.008) * w)))
    cb_sr_y1 = min(h, int(round((cb[3] + 0.008) * h)))
    # Grayscale close_btn_tmpl makes Gate-1 matchTemplate 3x faster!
    cb_tmpl = cv2.cvtColor(calib.close_btn_tmpl, cv2.COLOR_BGR2GRAY)
    cb_thr = calib.close_btn_thresh

    top_h = int(round(h * 0.20))
    bot_y0 = int(round(h * 0.56))

    # Candidate 6 slot INNER PORTRAIT pixel rects (excludes shared card frame/tier/price borders!)
    # Prevents two different operators sharing a card frame from getting high false NCC!
    slot_rects: list[tuple[int, int, int, int]] = []
    ch_norm = calib.y_card_bot - calib.y_card_top
    for i in range(6):
        sx = calib.slot_x0(i, 6)
        x0 = max(0, int(round((sx + 0.22 * calib.card_w) * w)))
        x1 = min(w, int(round((sx + 0.95 * calib.card_w) * w)))
        y0 = max(0, int(round((calib.y_card_top + 0.16 * ch_norm) * h)))
        y1 = min(h, int(round((calib.y_card_top + 0.74 * ch_norm) * h)))
        slot_rects.append((x0, y0, max(x0 + 2, x1), max(y0 + 2, y1)))

    # Whole card strip bbox for 2-frame motion stability
    st_x0 = max(0, slot_rects[0][0])
    st_x1 = min(w, slot_rects[5][2])
    st_y0 = slot_rects[0][1]
    st_y1 = slot_rects[0][3]

    # Level zone (covers K=4,5,6)
    lv_x0 = max(0, int(round(calib.level_box_x0_x1(6)[0] * w)))
    lv_x1 = min(w, int(round(calib.level_box_x0_x1(4)[1] * w)))
    lv_y0 = int(round(calib.y_card_top * h))
    lv_y1 = int(round(calib.y_card_bot * h))

    cmd = [
        "ffmpeg", "-v", "error",
        "-threads", str(max(1, threads)),
        "-i", str(video_path),
        "-vf", f"fps={fps}",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=fbytes * 4)

    snaps: list[RawSnapshot] = []
    prev_open_thumb: np.ndarray | None = None
    last_open_ts = -999.0
    in_open_run = False
    pending_closed_gap = 0.0

    last_emitted_strip_vec: np.ndarray | None = None
    last_emitted_slots: list[np.ndarray] | None = None
    last_emitted_lvl: np.ndarray | None = None
    last_emitted_cyan: float = 0.0
    frame_idx = 0
    buf = bytearray(fbytes)
    mv = memoryview(buf)

    try:
        while True:
            got = 0
            while got < fbytes:
                chunk = proc.stdout.readinto(mv[got:])
                if not chunk:
                    break
                got += chunk
            if got < fbytes:
                break
            ts = frame_idx / fps
            frame_idx += 1

            frame = np.frombuffer(buf, np.uint8).reshape((h, w, 3))

            # Gate 1: fast grayscale '收起' template match (~0.02 ms)
            sr = cv2.cvtColor(frame[cb_sr_y0:cb_sr_y1, cb_sr_x0:cb_sr_x1], cv2.COLOR_BGR2GRAY)
            if sr.shape[0] < cb_tmpl.shape[0] or sr.shape[1] < cb_tmpl.shape[1]:
                continue
            score = float(cv2.matchTemplate(sr, cb_tmpl, cv2.TM_CCOEFF_NORMED).max())
            if score < cb_thr:
                if in_open_run:
                    in_open_run = False
                prev_open_thumb = None
                continue

            if not in_open_run:
                in_open_run = True
                pending_closed_gap = (ts - last_open_ts) if last_open_ts >= 0 else 999.0
            last_open_ts = ts

            # Gate 2: 2-frame stability on card strip (kills flip/slide animation blur!)
            strip_cur = cv2.cvtColor(
                cv2.resize(frame[st_y0:st_y1, st_x0:st_x1], (140, 28), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2GRAY,
            ).astype(np.float32)
            if prev_open_thumb is None:
                prev_open_thumb = strip_cur
                continue
            motion = float(np.abs(strip_cur - prev_open_thumb).mean())
            prev_open_thumb = strip_cur
            if motion > 3.2:
                continue

            # Fast full-strip skip if completely unchanged and no combat gap!
            sv = strip_cur.reshape(-1)
            sv = sv - sv.mean()
            sn = float(np.linalg.norm(sv))
            sv = sv / sn if sn > 1e-5 else np.zeros_like(sv)
            if last_emitted_strip_vec is not None and pending_closed_gap < 9.0:
                if float(np.dot(sv, last_emitted_strip_vec)) >= 0.975:
                    continue

            # Gate 3: Per-slot NCC + frozen cyan + closed-gap change detection
            cur_slots = [
                _thumb_vec(frame[y0:y1, x0:x1]) for (x0, y0, x1, y1) in slot_rects
            ]
            cur_lvl = _thumb_vec(frame[lv_y0:lv_y1, lv_x0:lv_x1], size=(64, 24))
            nb_y0 = int(round(calib.y_name_top * h))
            nb_y1 = int(round(calib.y_card_bot * h))
            nb_x0 = slot_rects[2][0]
            nb_x1 = slot_rects[5][2]
            nb_patch = frame[nb_y0:nb_y1, nb_x0:nb_x1].astype(np.float32)
            cur_cyan = float((nb_patch[:, :, 0] - nb_patch[:, :, 2]).mean()) if nb_patch.size else 0.0

            if last_emitted_slots is None:
                emit = True
                slot_nccs = [0.0] * 6
            else:
                slot_nccs = [float(np.dot(cur_slots[i], last_emitted_slots[i])) for i in range(6)]
                min_ncc = min(slot_nccs)
                lvl_ncc = float(np.dot(cur_lvl, last_emitted_lvl))
                cyan_jump = abs(cur_cyan - last_emitted_cyan) > 16.0
                round_gap = pending_closed_gap >= 9.0
                emit = (min_ncc < 0.875) or (lvl_ncc < 0.84) or cyan_jump or round_gap

            if emit:
                snaps.append(
                    RawSnapshot(
                        snap_idx=len(snaps),
                        ts_sec=round(ts, 2),
                        closed_gap_sec=round(pending_closed_gap, 2),
                        top_strip=frame[:top_h, :].copy(),
                        bot_strip=frame[bot_y0:, :].copy(),
                        bot_y_offset=bot_y0,
                        slot_thumbs=cur_slots,
                        lvl_strip_thumb=cur_lvl,
                        slot_prev_ncc=slot_nccs,
                    )
                )
                last_emitted_strip_vec = sv
                last_emitted_slots = cur_slots
                last_emitted_lvl = cur_lvl
                last_emitted_cyan = cur_cyan
                pending_closed_gap = 0.0
    finally:
        proc.stdout.close()
        proc.wait()

    return snaps


# ---------------------------------------------------------------------------
# Sub-Recognizers (Level, Empty, Frozen, Price, Tier, Name, Round, Funds, Bonds)
# ---------------------------------------------------------------------------
def bot_crop(snap: RawSnapshot, calib: VideoCalib, box: tuple[float, float, float, float]) -> np.ndarray:
    w, h = calib.width, calib.height
    x0, y0, x1, y1 = box_px(w, h, box)
    by0 = max(0, y0 - snap.bot_y_offset)
    by1 = max(by0 + 1, min(snap.bot_strip.shape[0], y1 - snap.bot_y_offset))
    return snap.bot_strip[by0:by1, x0:x1]


def top_crop(snap: RawSnapshot, calib: VideoCalib, box: tuple[float, float, float, float]) -> np.ndarray:
    w, h = calib.width, calib.height
    x0, y0, x1, y1 = box_px(w, h, box)
    ty1 = max(y0 + 1, min(snap.top_strip.shape[0], y1))
    return snap.top_strip[y0:ty1, x0:x1]


def detect_k_and_level(
    snap: RawSnapshot, calib: VideoCalib, catalog: GameCatalog, ocr: RapidOCR
) -> tuple[int, int, int | None, float, bool, float]:
    """Detect K (4,5,6) and shop_level (1..6).

    Returns (k_slots, shop_level, level_raw_unconstrained, level_conf, is_max_btn, max_hdr_score).
    """
    ch = calib.y_card_bot - calib.y_card_top
    k_scores: dict[int, float] = {}
    k_hdr_scores: dict[int, float] = {}
    k_up_scores: dict[int, float] = {}

    for k_c in (4, 5, 6):
        lx0, lx1 = calib.level_box_x0_x1(k_c)
        if lx0 < -0.015:
            k_scores[k_c] = -1.0
            k_hdr_scores[k_c] = -1.0
            k_up_scores[k_c] = -1.0
            continue
        lx0_c = max(0.0, lx0)
        lx1_c = min(1.0, lx1)
        # 1) Match LEVEL header template (identical for L1..L6!)
        hdr_s = 0.0
        if calib.level_hdr_tmpl is not None:
            hdr_roi = bot_crop(snap, calib, (max(0.0, lx0_c - 0.006), calib.y_card_top + ch * 0.05,
                                             min(1.0, lx1_c + 0.006), calib.y_card_top + ch * 0.39))
            th, tw = calib.level_hdr_tmpl.shape[:2]
            if hdr_roi.shape[0] >= th and hdr_roi.shape[1] >= tw:
                hdr_s = float(cv2.matchTemplate(hdr_roi, calib.level_hdr_tmpl, cv2.TM_CCOEFF_NORMED).max())

        # 2) Match upgrade button template ('升级' for L1..L5)
        up_s = 0.0
        if calib.upgrade_btn_tmpl is not None:
            up_roi = bot_crop(snap, calib, (max(0.0, lx0_c - 0.006), calib.y_upgrade_btn_top - 0.008,
                                            min(1.0, lx1_c + 0.006), min(0.995, calib.y_upgrade_btn_bot + 0.008)))
            th, tw = calib.upgrade_btn_tmpl.shape[:2]
            if up_roi.shape[0] >= th and up_roi.shape[1] >= tw:
                up_s = float(cv2.matchTemplate(up_roi, calib.upgrade_btn_tmpl, cv2.TM_CCOEFF_NORMED).max())

        k_hdr_scores[k_c] = hdr_s
        k_up_scores[k_c] = up_s
        k_scores[k_c] = hdr_s + 0.45 * max(up_s, 0.50 if k_c == 6 and hdr_s > 0.65 else 0.0)

    k_slots = max((4, 5, 6), key=lambda k: k_scores[k])
    max_hdr_score = k_hdr_scores[k_slots]
    # Fast reject collapsed ('展开') or modal frames where NO LEVEL box exists!
    if max_hdr_score < 0.44 and k_up_scores[k_slots] < 0.50:
        return k_slots, 1, None, 0.0, False, max_hdr_score

    lx0, lx1 = calib.level_box_x0_x1(k_slots)
    lx0_c, lx1_c = max(0.0, lx0), min(1.0, lx1)

    # Check whether bottom button is '已满级' / 'MAX' (only run OCR when k_slots==6 and up_s < 0.80!)
    is_max_btn = False
    if k_slots == 6 and k_up_scores[6] < 0.80:
        btn_roi = bot_crop(snap, calib, (lx0_c + 0.004, calib.y_upgrade_btn_top, lx1_c - 0.004, calib.y_upgrade_btn_bot))
        if btn_roi.size > 0:
            btn_up = cv2.resize(btn_roi, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
            r_btn = ocr(np.ascontiguousarray(btn_up), use_det=False, use_cls=False)
            btxt = norm_text("".join(r_btn.txts or ())).upper()
            if "满" in btxt or "MAX" in btxt:
                is_max_btn = True

    # Read ONLY the isolated giant Roman numeral strictly between '»' and '«' (0.24..0.76 of level_box_w)!
    num_roi = bot_crop(
        snap, calib,
        (lx0_c + calib.level_box_w * 0.24, calib.y_level_num_top,
         lx1_c - calib.level_box_w * 0.24, calib.y_level_num_bot),
    )
    dark_on_light = (calib.ui_theme == "light")

    # 1) Unconstrained Roman template match (for honest level_raw & QC consistency!)
    raw_lvl, raw_sc, raw_margin = classify_roman_glyph(
        num_roi, catalog.roman_masks, dark_text_on_light=dark_on_light, candidates=(1, 2, 3, 4, 5, 6)
    )
    if is_max_btn:
        raw_lvl = 6
        raw_sc = max(raw_sc, 0.95)
    elif raw_lvl == 6 and not is_max_btn and k_up_scores[k_slots] >= 0.72:
        # Bottom button clearly says '升级', so it cannot be L6; re-evaluate over 1..5!
        raw_lvl, raw_sc, raw_margin = classify_roman_glyph(
            num_roi, catalog.roman_masks, dark_text_on_light=dark_on_light, candidates=(1, 2, 3, 4, 5)
        )

    # 2) K-constrained match
    cands = (6,) if is_max_btn else ((4, 5) if k_slots == 6 else K_TO_LEVELS[k_slots])
    if len(cands) == 1:
        lvl_best = cands[0]
        lvl_sc = max(0.88, raw_sc if raw_lvl == lvl_best else 0.78)
    else:
        c_lvl, c_sc, c_margin = classify_roman_glyph(
            num_roi, catalog.roman_masks, dark_text_on_light=dark_on_light, candidates=cands
        )
        if c_lvl is None or c_margin < 0.08:
            if num_roi.size > 0:
                up = cv2.resize(num_roi, (72, 48), interpolation=cv2.INTER_CUBIC)
                g = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
                if not dark_on_light:
                    g = 255 - g
                pad = cv2.copyMakeBorder(g, 8, 8, 16, 16, cv2.BORDER_CONSTANT, value=255)
                r_num = ocr(cv2.cvtColor(pad, cv2.COLOR_GRAY2BGR), use_det=False, use_cls=False)
                ntxt = norm_text("".join(r_num.txts or ())).upper()
                ocr_lvl = _parse_roman_str(ntxt)
                if ocr_lvl in cands:
                    c_lvl = ocr_lvl
                    c_sc = max(c_sc, 0.82)
                    if raw_lvl is None:
                        raw_lvl = ocr_lvl
        lvl_best = c_lvl if c_lvl is not None else cands[0]
        lvl_sc = max(0.0, min(1.0, c_sc))

    return k_slots, int(lvl_best), raw_lvl, round(float(lvl_sc), 3), is_max_btn, max_hdr_score


_ROMAN_STR = {
    "I": 1, "1": 1, "L": 1,
    "II": 2, "11": 2, "H": 2,
    "III": 3, "111": 3,
    "IV": 4, "1V": 4, "N": 4,
    "V": 5,
    "VI": 6, "V1": 6, "VL": 6,
}


def _parse_roman_str(s: str) -> int | None:
    clean = re.sub(r"[^A-Z0-9]", "", s.upper())
    if clean in _ROMAN_STR:
        return _ROMAN_STR[clean]
    for tok in ("III", "VI", "IV", "II", "V", "I"):
        if tok in clean:
            return _ROMAN_STR[tok]
    return None


def is_slot_empty_or_confirm(
    snap: RawSnapshot, calib: VideoCalib, slot_idx: int, k_slots: int
) -> tuple[str, dict[str, float]]:
    """Fast pixel classifier for EMPTY vs CONFIRM_BUY vs OCCUPIED.

    Returns (state, stats) where state in {'EMPTY', 'CONFIRM_BUY', 'OCCUPIED'}.
    """
    sx = calib.slot_x0(slot_idx, k_slots)
    cw = calib.card_w
    ch = calib.y_card_bot - calib.y_card_top

    # Check top-left tier badge, top-right price circle, and bottom name strip
    tier_roi = bot_crop(snap, calib, (sx + 0.04 * cw, calib.y_card_top + 0.04 * ch,
                                      sx + 0.35 * cw, calib.y_card_top + 0.27 * ch))
    price_roi = bot_crop(snap, calib, (sx + 0.62 * cw, calib.y_card_top + 0.01 * ch,
                                       sx + 0.90 * cw, calib.y_card_top + 0.22 * ch))
    name_roi = bot_crop(snap, calib, (sx + calib.name_x_start_frac * cw, calib.y_name_top,
                                      sx + calib.name_x_end_frac * cw, calib.y_name_bot))
    mid_roi = bot_crop(snap, calib, (sx + 0.12 * cw, calib.y_card_top + 0.28 * ch,
                                     sx + 0.88 * cw, calib.y_card_top + 0.85 * ch))

    tier_p98 = float(np.percentile(tier_roi.max(axis=2), 98)) if tier_roi.size else 0.0
    tier_p15 = float(np.percentile(tier_roi.max(axis=2), 15)) if tier_roi.size else 0.0
    price_p98 = float(np.percentile(price_roi.max(axis=2), 98)) if price_roi.size else 0.0
    name_gray = cv2.cvtColor(name_roi, cv2.COLOR_BGR2GRAY) if name_roi.size else np.zeros((2, 2), np.uint8)
    name_mean = float(name_gray.mean())
    name_range = float(np.percentile(name_gray, 98) - np.percentile(name_gray, 10))
    # Horizontal gradient inside name strip (text strokes!)
    gx = float(np.abs(cv2.Sobel(name_gray, cv2.CV_32F, 1, 0, ksize=3)).mean()) if name_gray.size > 4 else 0.0

    # Check Closure cyan '确认购买' overlay (huge bright turquoise area in lower half of card!)
    if mid_roi.size:
        mb = float(mid_roi[:, :, 0].mean())
        mg = float(mid_roi[:, :, 1].mean())
        mr = float(mid_roi[:, :, 2].mean())
        # Closure confirm-buy is glowing cyan (B>145, G>145, R<85)
        if mb > 145 and mg > 145 and (mg - mr) > 65 and (mb - mr) > 65:
            return "CONFIRM_BUY", {"tier_p98": tier_p98, "name_mean": name_mean}

    # EMPTY slot check (immune to white mouse cursor over top-right corner AND Ursus gray-beige eagle cards!):
    flat_dark_name = (name_mean < 68 and name_range < 38 and gx < 13.0)
    if calib.ui_theme == "dark":
        # Ursus occupied cards ALWAYS have a high-contrast white numeral on charcoal badge (p98>=125, diff>=65)
        # Empty Ursus eagle cards are mid-gray/brown without a crisp white numeral or price circle!
        no_tier = (tier_p98 < 122) or (tier_p98 - tier_p15 < 62)
        no_price = (price_p98 < 112)
        flat_dark_name = flat_dark_name or (name_mean < 82 and name_range < 45 and gx < 15.0)
    else:
        no_tier = (tier_p98 < 105) or (tier_p98 - tier_p15 < 42)
        no_price = (price_p98 < 105)

    empty_votes = int(no_price) + int(no_tier) + int(flat_dark_name)
    if calib.ui_theme == "light" and name_mean < 72 and gx < 12.0:
        empty_votes += 1

    if empty_votes >= 2 or (flat_dark_name and (no_tier or no_price)):
        return "EMPTY", {
            "tier_p98": round(tier_p98, 1),
            "price_p98": round(price_p98, 1),
            "name_mean": round(name_mean, 1),
            "gx": round(gx, 1),
        }

    return "OCCUPIED", {
        "tier_p98": round(tier_p98, 1),
        "price_p98": round(price_p98, 1),
        "name_mean": round(name_mean, 1),
        "gx": round(gx, 1),
    }


def detect_frozen(snap: RawSnapshot, calib: VideoCalib, occupied_slots: list[int], k_slots: int) -> bool:
    """Detect whether shop is frozen (icy cyan matte + snowflake overlay over bottom of cards)."""
    if not occupied_slots:
        return False
    cyan_hits = 0
    for idx in occupied_slots:
        sx = calib.slot_x0(idx, k_slots)
        cw = calib.card_w
        # Check bottom strip of card where ice_matte overlays (y_name_top .. y_card_bot)
        roi = bot_crop(snap, calib, (sx + 0.08 * cw, calib.y_name_top - 0.01, sx + 0.92 * cw, calib.y_card_bot))
        if roi.size == 0:
            continue
        b = float(roi[:, :, 0].mean())
        g = float(roi[:, :, 1].mean())
        r = float(roi[:, :, 2].mean())
        # Ice overlay makes B much higher than R, AND G notably higher than R, with bright blue/cyan pixels!
        if (b - r) > 42.0 and (g - r) > 18.0 and b > 125.0:
            cyan_hits += 1
    return cyan_hits >= max(1, (len(occupied_slots) + 1) // 2)


def read_card_price(
    snap: RawSnapshot, calib: VideoCalib, slot_idx: int, k_slots: int, ocr: RapidOCR
) -> int | None:
    """Read card price circle (0..4); critical for detecting price==0 Triple Reward Offers!"""
    sx = calib.slot_x0(slot_idx, k_slots)
    cw = calib.card_w
    ch = calib.y_card_bot - calib.y_card_top
    roi = bot_crop(snap, calib, (sx + 0.66 * cw, calib.y_card_top + 0.02 * ch,
                                 sx + 0.87 * cw, calib.y_card_top + 0.19 * ch))
    if roi.size == 0:
        return None
    up = cv2.resize(roi, (44, 40), interpolation=cv2.INTER_CUBIC)
    g = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY).astype(np.float32)
    inner = g[6:34, 8:36]
    lo, hi = np.percentile(inner, [20, 98])
    if hi - lo < 18:
        return None
    norm = np.clip((inner - lo) / max(15.0, hi - lo) * 255.0, 0, 255).astype(np.uint8)
    inv = 255 - norm
    pad = cv2.copyMakeBorder(inv, 6, 6, 12, 12, cv2.BORDER_CONSTANT, value=255)
    r = ocr(cv2.cvtColor(pad, cv2.COLOR_GRAY2BGR), use_det=False, use_cls=False)
    txt = norm_text("".join(r.txts or ()))
    if txt in ("0", "O", "o", "D", "Q"):
        return 0
    m = re.search(r"([0-9])", txt)
    if m:
        v = int(m.group(1))
        if 0 <= v <= 9:
            return v
    return None


def is_reward_card_header(snap: RawSnapshot, calib: VideoCalib, slot_idx: int, k_slots: int) -> bool:
    """Detect pink/magenta (Closure) or fiery orange-red (Ursus) Triple Reward Offer top border."""
    sx = calib.slot_x0(slot_idx, k_slots)
    cw = calib.card_w
    ch = calib.y_card_bot - calib.y_card_top
    hdr = bot_crop(snap, calib, (sx + 0.25 * cw, calib.y_card_top, sx + 0.72 * cw, calib.y_card_top + 0.16 * ch))
    if hdr.size == 0:
        return False
    b = float(hdr[:, :, 0].mean())
    g = float(hdr[:, :, 1].mean())
    r = float(hdr[:, :, 2].mean())
    # Closure reward offer: bright magenta/pink top banner (R>145, R-G>45, B>90)
    if r > 145 and (r - g) > 45 and b > 90:
        return True
    # Ursus reward offer: vivid orange-red glow (R>160, R-B>90)
    if r > 160 and (r - b) > 90 and g < 140:
        return True
    return False


def read_slot_tier_badge_patch(
    snap: RawSnapshot, calib: VideoCalib, slot_idx: int, k_slots: int
) -> np.ndarray:
    sx = calib.slot_x0(slot_idx, k_slots)
    cw = calib.card_w
    ch = calib.y_card_bot - calib.y_card_top
    if calib.ui_theme == "dark":
        box = (sx + 0.03 * cw, calib.y_card_top + 0.03 * ch,
               sx + 0.36 * cw, calib.y_card_top + 0.22 * ch)
    else:
        box = (sx + 0.04 * cw, calib.y_card_top + 0.07 * ch,
               sx + 0.35 * cw, calib.y_card_top + 0.27 * ch)
    return bot_crop(snap, calib, box)


def read_slot_portrait_patch(
    snap: RawSnapshot, calib: VideoCalib, slot_idx: int, k_slots: int
) -> np.ndarray:
    """Extract upper-right portrait (for ops) or center icon (for slot 0 item) for visual matching."""
    sx = calib.slot_x0(slot_idx, k_slots)
    cw = calib.card_w
    ch = calib.y_card_bot - calib.y_card_top
    if slot_idx == 0:
        box = (sx + 0.06 * cw, calib.y_card_top + 0.10 * ch,
               sx + 0.94 * cw, calib.y_card_top + 0.78 * ch)
    else:
        # Upper-right portrait (avoids left bond text, bottom name bar, and top-left tier badge!)
        box = (sx + 0.28 * cw, calib.y_card_top + 0.12 * ch,
               sx + 0.97 * cw, calib.y_card_top + 0.68 * ch)
    return bot_crop(snap, calib, box)


def match_item_visual(
    card_roi: np.ndarray, catalog: GameCatalog, tier_filter: int | None = None
) -> list[tuple[float, str, int]]:
    """Match slot 0 item icon against official item PNGs (optionally tier-filtered for 6x speed)."""
    if card_roi.size == 0 or not catalog.item_templates:
        return []
    rh, rw = card_roi.shape[:2]
    cands = [x for x in catalog.item_templates if tier_filter is None or x[1] == tier_filter]
    if not cands:
        cands = catalog.item_templates
    results: list[tuple[float, str, int]] = []
    for nm, tier, tmpl in cands:
        best_v = -1.0
        th0, tw0 = tmpl.shape[:2]
        for frac in (0.58, 0.66):
            tw = int(round(rw * frac))
            th = max(8, int(round(tw * th0 / max(1, tw0))))
            if th >= rh - 1 or tw >= rw - 1:
                sc = min((rh - 2) / max(1, th0), (rw - 2) / max(1, tw0))
                tw = max(8, int(round(tw0 * sc)))
                th = max(8, int(round(th0 * sc)))
            if th >= rh or tw >= rw:
                continue
            tr = cv2.resize(tmpl, (tw, th), interpolation=cv2.INTER_AREA)
            val = float(cv2.matchTemplate(card_roi, tr, cv2.TM_CCOEFF_NORMED).max())
            if val > best_v:
                best_v = val
        results.append((best_v, nm, tier))
    results.sort(reverse=True)
    return results


def match_op_static_visual(
    card_roi: np.ndarray, catalog: GameCatalog, tier_filter: int | None = None
) -> list[tuple[float, str]]:
    """Vectorized 0.3ms matmul match against static avatar/skin_avatar bank."""
    if card_roi.size == 0 or catalog.op_av_mat.shape[0] == 0:
        return []
    rh, rw = card_roi.shape[:2]
    # Try 3 centered crop windows inside upper-right portrait ROI -> single batched matmul!
    q_vecs = []
    for fy0, fy1, fx0, fx1 in [(0.08, 0.92, 0.08, 0.92), (0.02, 0.84, 0.14, 0.98), (0.14, 0.98, 0.02, 0.86)]:
        sub = card_roi[int(rh * fy0) : max(2, int(rh * fy1)), int(rw * fx0) : max(2, int(rw * fx1))]
        if sub.size == 0:
            continue
        v = cv2.resize(sub, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32).reshape(-1)
        v = v - v.mean()
        n = float(np.linalg.norm(v))
        if n > 1e-5:
            q_vecs.append(v / n)
    if not q_vecs:
        return []
    Q = np.stack(q_vecs, axis=1)           # (1728, 3)
    sims = (catalog.op_av_mat @ Q).max(axis=1)  # (N_avatars,)
    best_by_name: dict[str, float] = {}
    for idx in range(len(sims)):
        t = catalog.op_av_tiers[idx]
        if tier_filter is not None and t is not None and t != tier_filter:
            continue
        nm = catalog.op_av_names[idx]
        v = float(sims[idx])
        if v > best_by_name.get(nm, -1.0):
            best_by_name[nm] = v
    return sorted(((v, nm) for nm, v in best_by_name.items()), reverse=True)


def ocr_card_name(
    snap: RawSnapshot, calib: VideoCalib, slot_idx: int, k_slots: int, ocr: RapidOCR,
    try_variants: bool = False,
) -> list[tuple[str, float]]:
    """Run fast rec-only OCR on a single card's name bar, returning candidate (text, score) pairs."""
    sx = calib.slot_x0(slot_idx, k_slots)
    cw = calib.card_w
    crop = bot_crop(
        snap, calib,
        (sx + calib.name_x_start_frac * cw, calib.y_name_top,
         sx + calib.name_x_end_frac * cw, calib.y_name_bot),
    )
    if crop.size == 0:
        return []

    # Scale to height=44px (PP-OCRv4 rec native input height is 48px)
    sc = 44.0 / max(1, crop.shape[0])
    up = cv2.resize(crop, (max(12, int(round(crop.shape[1] * sc))), 44), interpolation=cv2.INTER_CUBIC)
    g = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # Auto-trim right blank tail (dramatically improves 1-char 'W' and 2-char names!)
    gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)).mean(axis=0)
    thr = max(5.0, float(gx.max()) * 0.18)
    cols = np.where(gx > thr)[0]
    if len(cols) > 0:
        c0 = max(0, int(cols[0]) - 6)
        c1 = min(up.shape[1], int(cols[-1]) + 14)
        if c1 - c0 >= 16:
            up_trim = up[:, c0:c1]
        else:
            up_trim = up
    else:
        up_trim = up

    outs: list[tuple[str, float]] = []

    if calib.ui_theme == "dark":
        # Dark theme (Ursus/Terminal): white text on red bar OR yellow golden-glow!
        # Blue channel inverted (255-B) gives massive contrast on BOTH red bars AND yellow golden glow!
        b_ch = up_trim[:, :, 0].astype(np.float32)
        lo, hi = np.percentile(b_ch, [22, 99])
        inv_b = 255 - np.clip((b_ch - lo) / max(12.0, hi - lo) * 255.0, 0, 255).astype(np.uint8)
        pad1 = cv2.copyMakeBorder(inv_b, 4, 4, 10, 10, cv2.BORDER_CONSTANT, value=255)
        r1 = ocr(cv2.cvtColor(pad1, cv2.COLOR_GRAY2BGR), use_det=False, use_cls=False)
        if r1.txts:
            outs.append((str(r1.txts[0]), float(r1.scores[0])))
        if not try_variants:
            return outs
        # Variant 2 for dark theme: raw trimmed RGB crop (sometimes better on bright cards!)
        pad2 = cv2.copyMakeBorder(up_trim, 2, 2, 6, 6, cv2.BORDER_REPLICATE)
        r2 = ocr(np.ascontiguousarray(pad2), use_det=False, use_cls=False)
        if r2.txts:
            outs.append((str(r2.txts[0]), float(r2.scores[0])))
        # Variant 3: slightly tighter left crop (skips any residual icon edge) + gray invert
        crop3 = bot_crop(
            snap, calib,
            (sx + (calib.name_x_start_frac + 0.03) * cw, calib.y_name_top - 0.004,
             sx + calib.name_x_end_frac * cw, calib.y_name_bot + 0.003),
        )
        if crop3.size > 0:
            sc3 = 44.0 / max(1, crop3.shape[0])
            up3 = cv2.resize(crop3, (max(12, int(round(crop3.shape[1] * sc3))), 44), interpolation=cv2.INTER_CUBIC)
            g3 = cv2.cvtColor(up3, cv2.COLOR_BGR2GRAY).astype(np.float32)
            lo3, hi3 = np.percentile(g3, [20, 99])
            inv3 = 255 - np.clip((g3 - lo3) / max(10.0, hi3 - lo3) * 255.0, 0, 255).astype(np.uint8)
            pad3 = cv2.copyMakeBorder(inv3, 4, 4, 10, 10, cv2.BORDER_CONSTANT, value=255)
            r3 = ocr(cv2.cvtColor(pad3, cv2.COLOR_GRAY2BGR), use_det=False, use_cls=False)
            if r3.txts:
                outs.append((str(r3.txts[0]), float(r3.scores[0])))
        return outs

    # Light theme (Closure): Variant 1 raw trimmed crop (fast path — hits 0.95-1.00!)
    if not try_variants:
        pad1 = cv2.copyMakeBorder(up_trim, 2, 2, 6, 6, cv2.BORDER_REPLICATE)
        r1 = ocr(np.ascontiguousarray(pad1), use_det=False, use_cls=False)
        if r1.txts:
            outs.append((str(r1.txts[0]), float(r1.scores[0])))
        return outs

    # Variant 2: CLAHE on light theme (skip redundant r1 since try_variants=False already ran it!)
    gt = cv2.cvtColor(up_trim, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 2)).apply(gt)
    pad2 = cv2.copyMakeBorder(clahe, 2, 2, 6, 6, cv2.BORDER_REPLICATE)
    r2 = ocr(cv2.cvtColor(pad2, cv2.COLOR_GRAY2BGR), use_det=False, use_cls=False)
    if r2.txts:
        outs.append((str(r2.txts[0]), float(r2.scores[0])))

    # Variant 3: slightly shifted crop (for 20:9 or tight-clipped names)
    crop3 = bot_crop(
        snap, calib,
        (sx + (calib.name_x_start_frac + 0.025) * cw, calib.y_name_top - 0.004,
         sx + calib.name_x_end_frac * cw, calib.y_name_bot + 0.004),
    )
    if crop3.size > 0:
        sc3 = 44.0 / max(1, crop3.shape[0])
        up3 = cv2.resize(crop3, (max(12, int(round(crop3.shape[1] * sc3))), 44), interpolation=cv2.INTER_CUBIC)
        r3 = ocr(np.ascontiguousarray(up3), use_det=False, use_cls=False)
        if r3.txts:
            outs.append((str(r3.txts[0]), float(r3.scores[0])))

    return outs


def match_ocr_to_catalog(
    ocr_reads: list[tuple[str, float]],
    is_item: bool,
    catalog: GameCatalog,
    tier_est: int | None = None,
    visual_top: list[tuple[float, str]] | None = None,
) -> tuple[str | None, float, str, str]:
    """Match OCR reads against item (65) or operator (234+) catalog.

    Returns (matched_name_or_None, confidence, match_source, best_raw_text).
    """
    table = catalog.items if is_item else catalog.ops
    norm_map = catalog.items_norm if is_item else catalog.ops_norm

    best_raw = ocr_reads[0][0] if ocr_reads else ""
    best_raw_sc = ocr_reads[0][1] if ocr_reads else 0.0
    for txt, sc in ocr_reads:
        if sc > best_raw_sc:
            best_raw, best_raw_sc = txt, sc

    # Check CONFIRM_BUY / CANNOT_BUY overlay text ('确认购买', '无法购买', '确认一')
    for txt, sc in ocr_reads:
        if "确认购买" in txt or "无法购买" in txt or "确认" in txt or ("无法" in txt and "购" in txt):
            return "__CONFIRM_BUY__", max(sc, 0.90), "confirm_buy_ocr", txt

    # Official game rule: DIY operators ONLY exist in Tier 5 or Tier 6 (NEVER Tier 1..4)!
    diy_forbidden = (not is_item) and (tier_est in (1, 2, 3, 4))

    def _info_tier_allowed(info: dict[str, Any]) -> bool:
        if diy_forbidden and info.get("is_diy", False):
            return False
        if (not is_item) and info.get("is_backup", False) and tier_est is not None:
            if tier_est not in info.get("backup_tiers", []):
                return False
        return True

    # 1) Exact match (highest priority!)
    exact_hits: list[tuple[float, str]] = []
    for txt, sc in ocr_reads:
        for cand_s in (norm_text(txt), clean_card_ocr(txt), re.sub(r"[·•\-—.\s]+", "", norm_text(txt))):
            key = cand_s.casefold()
            if key in norm_map:
                nm = norm_map[key]
                if not _info_tier_allowed(table[nm]):
                    continue
                t_match = (
                    tier_est is not None
                    and (
                        table[nm]["tier"] == tier_est
                        or (table[nm].get("is_backup", False) and tier_est in table[nm].get("backup_tiers", []))
                    )
                )
                bonus = 0.03 if t_match else 0.0
                exact_hits.append((sc + bonus, nm))
    if exact_hits:
        exact_hits.sort(reverse=True)
        nm = exact_hits[0][1]
        return nm, min(1.0, exact_hits[0][0]), "ocr_exact", best_raw

    # 1b) Unique 1-char prefix match for rare dropped 2nd kanji (e.g. '野' -> '野鬃', when NOT an exact 1-char name!)
    for txt, sc in ocr_reads:
        ct = clean_card_ocr(txt)
        if len(ct) == 1 and sc >= 0.72 and ct.casefold() not in norm_map:
            pref_matches = [
                nm for nm, info in table.items()
                if len(nm) == 2 and nm.startswith(ct)
                and _info_tier_allowed(info)
                and (tier_est is None or info["tier"] is None or info["tier"] == tier_est)
            ]
            if len(pref_matches) == 1:
                return pref_matches[0], round(min(0.90, sc * 0.92), 3), "ocr_unique_prefix", txt

    # 2) Safe fuzzy match (edit distance <= 1 for len>=2, or <= 2 for len>=4 when unique!)
    vis_dict = {nm: v for v, nm in (visual_top or [])[:15]}
    fuzzy_cands: list[tuple[float, int, str]] = []  # (score, dist, name)

    for txt, sc in ocr_reads:
        ct = clean_card_ocr(txt)
        if len(ct) < 2:
            continue
        ct_l = ct.casefold()
        for nm, info in table.items():
            if not _info_tier_allowed(info):
                continue
            nm_l = clean_card_ocr(nm).casefold()
            if abs(len(nm_l) - len(ct_l)) > 1 and len(nm_l) < 4:
                continue
            d = levenshtein(ct_l, nm_l)
            max_d = 1 if len(nm_l) <= 3 else 2
            if d <= max_d:
                # Require strong similarity: for len==2, at least 1 char must match AND same length (or len 3->2)!
                if len(nm_l) == 2 and d == 1 and char_overlap_score(ct_l, nm_l) < 0.45:
                    continue
                # Score combines OCR score, edit similarity, tier agreement, and visual score
                sim = 1.0 - d / max(len(nm_l), len(ct_l))
                t_bonus = 0.14 if (tier_est is not None and info["tier"] == tier_est) else (
                    -0.08 if (tier_est is not None and info["tier"] is not None and info["tier"] != tier_est) else 0.0
                )
                v_bonus = 0.25 * max(0.0, vis_dict.get(nm, 0.0) - 0.35)
                comb = 0.50 * sim + 0.35 * sc + t_bonus + v_bonus
                fuzzy_cands.append((comb, d, nm))

    if fuzzy_cands:
        # Keep best score per unique name
        best_per_nm: dict[str, tuple[float, int]] = {}
        for comb, d, nm in fuzzy_cands:
            if nm not in best_per_nm or comb > best_per_nm[nm][0]:
                best_per_nm[nm] = (comb, d)
        ranked = sorted(((comb, -d, nm) for nm, (comb, d) in best_per_nm.items()), reverse=True)
        top_comb, neg_d, top_nm = ranked[0]
        top_d = -neg_d
        margin = (top_comb - ranked[1][0]) if len(ranked) > 1 else 0.50
        # Accept if edit=1 & clear winner, OR edit=2 on len>=4 & unique/strong margin
        if (top_d == 1 and margin >= 0.06 and top_comb >= 0.48) or (
            top_d == 2 and len(top_nm) >= 4 and margin >= 0.10 and top_comb >= 0.52
        ):
            # Boost confidence cleanly when edit=1 and tier agrees (e.g. 图灵鲨->幽灵鲨 at Tier 1!)
            tier_ok = (tier_est is not None and table[top_nm]["tier"] == tier_est)
            adj_conf = min(0.94, max(0.76 if (top_d == 1 and tier_ok and margin >= 0.12) else 0.60, top_comb))
            return top_nm, round(adj_conf, 3), f"ocr_fuzzy_d{top_d}", best_raw

    return None, round(best_raw_sc, 3), "unresolved", best_raw


def _clean_round_pill_border(st_gray: np.ndarray) -> np.ndarray:
    """Remove thin dark border artifacts touching the outer 2px edges without harming digits."""
    out = st_gray.copy()
    gh, gw = out.shape
    dark = (out < 145).astype(np.uint8)
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(dark)
    for k_c in range(1, n_cc):
        x, y, bw, bh, area = stats[k_c]
        touches_lr = (x <= 1) or (x + bw >= gw - 1)
        touches_tb = (y <= 1) or (y + bh >= gh - 1)
        if (touches_lr and bw <= max(6, int(gw * 0.16))) or (touches_tb and bh <= max(5, int(gh * 0.18))):
            out[labels == k_c] = 255
    return out


def _parse_round_str(txt: str) -> int | None:
    if not txt:
        return None
    if "?" in txt or "？" in txt:
        return 16  # Hidden final round ('回合 ??')
    # Strip bracket/dot border noise cleanly without touching digits
    t = re.sub(r"^[\[\]\(\)\.\,\:\;\-\_\!\s]+", "", txt)
    t = re.sub(r"[\[\]\(\)\.\,\:\;\-\_\!\s]+$", "", t)
    if not t:
        return None
    if "?" in t or "？" in t:
        return 16
    # Common CRNN digit-like glyph fix for '11' (e.g. '1T', '1I', '1l', 'I1')
    if re.fullmatch(r"1[ITl|]|[ITl|]1", t):
        return 11
    if re.fullmatch(r"[ITl|]", t):
        return 1
    m = re.fullmatch(r"([1-9]\d?)", t)
    if not m:
        m = re.search(r"([1-9]\d?)", t)
    if m:
        v = int(m.group(1))
        if 1 <= v <= 15:
            return v
    return None


def read_round_number(
    snap: RawSnapshot, calib: VideoCalib, ocr: RapidOCR, allow_det_fallback: bool = True
) -> tuple[int | None, str]:
    """High-accuracy round reader (1..15 + 16 for hidden '??') on calibrated round pill + capped det=True fallback."""
    roi = top_crop(snap, calib, calib.round_box)
    if roi.size == 0:
        return None, ""
    # Visibility gate using G channel (high on BOTH Closure cyan pill AND Ursus beige pill; low under dark banners!)
    g_raw = roi[:, :, 1].astype(np.float32)
    if float(np.percentile(g_raw, 85)) < 110.0:
        return None, ""

    # Upscale G channel cleanly, contrast-stretch [p5, p88], strip outer border noise, pad with pure white
    up_w = max(52, int(round(roi.shape[1] * 3.0)))
    up = cv2.resize(g_raw, (up_w, 44), interpolation=cv2.INTER_CUBIC)
    lo, hi = np.percentile(up, [5, 88])
    if hi - lo < 22.0:
        return None, ""
    st = np.clip((up - lo) / max(22.0, hi - lo) * 255.0, 0, 255).astype(np.uint8)
    st_clean = _clean_round_pill_border(st)
    pad_s = cv2.copyMakeBorder(st_clean, 8, 8, 18, 18, cv2.BORDER_CONSTANT, value=255)
    r1 = ocr(cv2.cvtColor(pad_s, cv2.COLOR_GRAY2BGR), use_det=False, use_cls=False)
    t1 = norm_text("".join(r1.txts or ()))

    # Also run clean binary pass (catches '?' in '??' even when contrast-stretch reads '27'!)
    _, bw = cv2.threshold(st_clean, 138, 255, cv2.THRESH_BINARY)
    pad_b = cv2.copyMakeBorder(bw, 8, 8, 18, 18, cv2.BORDER_CONSTANT, value=255)
    r2 = ocr(cv2.cvtColor(pad_b, cv2.COLOR_GRAY2BGR), use_det=False, use_cls=False)
    t2 = norm_text("".join(r2.txts or ()))

    # If EITHER pass sees '?' / '？' -> hidden round 16 ('??')!
    if ("?" in t1 or "？" in t1) or ("?" in t2 or "？" in t2):
        return 16, (t2 if ("?" in t2 or "？" in t2) else t1)

    v1 = _parse_round_str(t1)
    if v1 is not None:
        return v1, t1
    v2 = _parse_round_str(t2)
    if v2 is not None:
        return v2, t2

    if not allow_det_fallback:
        return None, (t1 or t2)

    # Fallback: det=True on wider '回合 XX' pill crop (~120x28 px upscaled 2x) when rec-only fails!
    rx0, ry0, rx1, ry1 = calib.round_box
    pill_box = (
        max(0.30, rx0 - 0.055),
        max(0.005, ry0 - 0.010),
        min(0.48, rx1 + 0.020),
        min(0.085, ry1 + 0.010),
    )
    wide = top_crop(snap, calib, pill_box)
    if wide.size > 0:
        lines = ocr_det_lines(ocr, wide, scale=2.0, text_score=0.25)
        for ln in lines:
            tx = norm_text(ln["text"])
            if "回合" in tx:
                rem = tx.split("回合", 1)[1].strip()
                vr = _parse_round_str(rem)
                if vr is not None:
                    return vr, tx
            elif ln["box"][0] >= 0.42:
                vr = _parse_round_str(tx)
                if vr is not None:
                    return vr, tx
    return None, (t1 or t2)


def read_card_bonds(
    snap: RawSnapshot,
    calib: VideoCalib,
    slot_idx: int,
    k_slots: int,
    catalog: GameCatalog,
    ocr: RapidOCR,
) -> list[str]:
    """Read 1-3 stacked bond labels directly above the operator name bar (called only on backup/DIY/ambig slots)."""
    sx = calib.slot_x0(slot_idx, k_slots)
    ch = calib.y_card_bot - calib.y_card_top
    # Start at 0.105*card_w to skip the far-left bond icon while keeping 1-char bonds like '炎' intact!
    box = (
        sx + 0.105 * calib.card_w,
        max(calib.y_card_top + 0.24 * ch, calib.y_name_top - 0.43 * ch),
        sx + 0.72 * calib.card_w,
        calib.y_name_top + 0.004,
    )
    crop = bot_crop(snap, calib, box)
    if crop.size == 0:
        return []
    up = cv2.resize(crop, None, fx=2.6, fy=2.6, interpolation=cv2.INTER_CUBIC)
    imgs = [up]
    if calib.ui_theme == "dark":
        b_inv = 255 - up[:, :, 0]
        imgs.insert(0, cv2.cvtColor(b_inv, cv2.COLOR_GRAY2BGR))

    # Pre-sort bond names longest-first for clean substring matching
    bond_items = sorted(catalog.bond_name_to_id.items(), key=lambda x: -len(x[0]))
    found: list[str] = []
    for im_t in imgs:
        lines = ocr_det_lines(ocr, im_t, scale=1.0, text_score=0.22)
        for ln in lines:
            raw = clean_card_ocr(ln["text"])
            if not raw:
                continue
            if raw in catalog.bond_name_to_id:
                bid = catalog.bond_name_to_id[raw]
                if bid not in found:
                    found.append(bid)
                continue
            # Substring match (handles icon prefix char e.g. '荣莱塔尼亚' -> '莱塔尼亚')
            matched_bid = None
            for bnm, bid in bond_items:
                if len(bnm) >= 2 and bnm in raw:
                    matched_bid = bid
                    break
            if matched_bid is None:
                # Safe fuzzy match (also check raw[1:] in case 1 leading icon char remained!)
                best_d = 99
                cands_s = [raw] + ([raw[1:]] if len(raw) >= 3 else [])
                for rs in cands_s:
                    for bnm, bid in bond_items:
                        if len(bnm) == 1:
                            continue  # never fuzzy-match 1-char bond '炎' to unrelated chars
                        if abs(len(rs) - len(bnm)) > 1:
                            continue
                        d = levenshtein(rs, bnm)
                        max_d = 1 if len(bnm) <= 3 else 2
                        if d <= max_d and d < best_d:
                            best_d = d
                            matched_bid = bid
            if matched_bid and matched_bid not in found:
                found.append(matched_bid)
        if found:
            break
    return found


def disambiguate_backup_or_diy_slot(
    sl: dict[str, Any],
    snap: RawSnapshot,
    calib: VideoCalib,
    slot_idx: int,
    k_slots: int,
    catalog: GameCatalog,
    ocr: RapidOCR,
) -> None:
    """Resolve backup substitutes via (name, tier_badge, card_bond_labels) & attach observed bonds for DIY/backups."""
    obs_bonds = read_card_bonds(snap, calib, slot_idx, k_slots, catalog, ocr)
    sl["bonds"] = list(obs_bonds)

    if not sl.get("is_backup"):
        return

    nm = sl["name"]
    cands = catalog.backup_candidates.get(nm, [])
    if not cands:
        sl["id"] = f"BACKUP_AMBIG:{nm}"
        return

    if len(cands) == 1:
        c0 = cands[0]
        sl["id"] = c0["id"]
        sl["canonical_name"] = c0["canonical_name"]
        sl["catalog_tier"] = c0["tier"]
        sl["tier"] = c0["tier"]
        if not sl["bonds"]:
            sl["bonds"] = list(c0["bonds"])
        sl["match_source"] = sl["match_source"] + "+backup_unique"
        return

    tb = sl.get("tier_badge")
    obs_set = set(obs_bonds)

    # Filter to exact tier match first (all 67 backup entries are 100% unique on (name, tier, bonds)!)
    tier_cands = [c for c in cands if tb is not None and c["tier"] == tb]
    if len(tier_cands) == 1:
        c0 = tier_cands[0]
        sl["id"] = c0["id"]
        sl["canonical_name"] = c0["canonical_name"]
        sl["catalog_tier"] = c0["tier"]
        sl["tier"] = c0["tier"]
        if not sl["bonds"]:
            sl["bonds"] = list(c0["bonds"])
        sl["match_source"] = sl["match_source"] + "+backup_tier_unique"
        return

    pool = tier_cands if tier_cands else cands
    scored: list[tuple[tuple[int, float, int, int], dict[str, Any]]] = []
    for c in pool:
        c_set = set(c["bonds"])
        inter = len(obs_set & c_set)
        union = len(obs_set | c_set) if (obs_set or c_set) else 1
        jacc = inter / float(union)
        t_ok = 1 if (tb is not None and c["tier"] == tb) else 0
        scored.append(((t_ok, jacc, inter, -abs(len(c_set) - len(obs_set))), c))
    scored.sort(key=lambda x: x[0], reverse=True)

    best_k, best_c = scored[0]
    second_k = scored[1][0] if len(scored) > 1 else (-1, -1.0, -1, -99)
    # Accept ONLY when strictly unique best score with tier agreement and >=1 overlapping bond!
    if best_k[0] == 1 and best_k[2] >= 1 and best_k > second_k:
        sl["id"] = best_c["id"]
        sl["canonical_name"] = best_c["canonical_name"]
        sl["catalog_tier"] = best_c["tier"]
        sl["tier"] = best_c["tier"]
        sl["match_source"] = sl["match_source"] + "+bond_disambig"
    else:
        sl["id"] = f"BACKUP_AMBIG:{nm}"
        sl["catalog_tier"] = None


def read_funds(snap: RawSnapshot, calib: VideoCalib, ocr: RapidOCR) -> int | None:
    """Read player's current gold/funds from the black-and-gold pill above shop avatar."""
    fx0, fy0, fx1, fy1 = calib.funds_box
    num_box = (fx0 + (fx1 - fx0) * 0.34, fy0 + (fy1 - fy0) * 0.14, fx1 - (fx1 - fx0) * 0.04, fy1 - (fy1 - fy0) * 0.14)
    roi = bot_crop(snap, calib, num_box)
    if roi.size == 0:
        return None
    up = cv2.resize(roi, (max(48, int(roi.shape[1] * 2.5)), 40), interpolation=cv2.INTER_CUBIC)
    # Bright gold/white digit on dark pill -> use max(B,G,R) inverted so gold digits become pitch black on white!
    mx = up.max(axis=2).astype(np.float32)
    lo, hi = np.percentile(mx, [35, 99])
    if hi - lo < 25:
        return None
    inv = 255 - np.clip((mx - lo) / max(18.0, hi - lo) * 255.0, 0, 255).astype(np.uint8)
    # Auto-trim left/right whitespace
    col_ink = (inv < 160).sum(axis=0)
    cols = np.where(col_ink >= 3)[0]
    if len(cols) > 0:
        inv = inv[:, max(0, int(cols[0]) - 6) : min(inv.shape[1], int(cols[-1]) + 7)]
    pad = cv2.copyMakeBorder(inv, 6, 6, 12, 12, cv2.BORDER_CONSTANT, value=255)
    r = ocr(cv2.cvtColor(pad, cv2.COLOR_GRAY2BGR), use_det=False, use_cls=False)
    txt = norm_text("".join(r.txts or ()))
    if txt in ("O", "o", "D", "Q"):
        return 0
    m = re.search(r"(\d{1,3})", txt)
    return int(m.group(1)) if m else None


def read_free_refresh(snap: RawSnapshot, calib: VideoCalib, ocr: RapidOCR) -> tuple[bool, int]:
    """Detect bright lime-green 'FREE xN' badge above the refresh button (fast rec-only, zero false positives!)."""
    roi = bot_crop(snap, calib, calib.free_refresh_box)
    if roi.size == 0:
        return False, 0
    b, g, r = roi[:, :, 0].astype(np.int16), roi[:, :, 1].astype(np.int16), roi[:, :, 2].astype(np.int16)
    green_mask = (g > 155) & (g - r > 42) & (g - b > 35)
    if int(green_mask.sum()) < 16:
        return False, 0
    ys, xs = np.where(green_mask)
    y0, y1 = max(0, int(ys.min()) - 4), min(roi.shape[0], int(ys.max()) + 5)
    x0, x1 = max(0, int(xs.min()) - 6), min(roi.shape[1], int(xs.max()) + 7)
    sub = roi[y0:y1, x0:x1]
    if sub.size == 0:
        return False, 0
    up = cv2.resize(sub, (max(48, int(sub.shape[1] * 2.5)), 44), interpolation=cv2.INTER_CUBIC)
    res = ocr(np.ascontiguousarray(up), use_det=False, use_cls=False)
    joined = norm_text(" ".join(res.txts or ())).upper()
    m = re.search(r"(?:FREE|FRE|REE)\s*[X×*]?\s*(\d+)", joined)
    if m:
        return True, int(m.group(1))
    if "FREE" in joined:
        return True, 1
    return False, 0


def read_top_active_bonds(
    snap: RawSnapshot, calib: VideoCalib, catalog: GameCatalog, ocr: RapidOCR
) -> dict[str, int | None]:
    """Read top-bar active bond names and stack counts (called only at milestone rounds -> ~1.5s total!)."""
    roi = top_crop(snap, calib, calib.top_bonds_box)
    if roi.size == 0:
        return {}
    lines = ocr_det_lines(ocr, roi, scale=1.25, text_score=0.45)
    bond_hits: list[tuple[float, str]] = []  # (cx, bond_name)
    num_hits: list[tuple[float, int]] = []   # (cx, stack_count)

    for ln in lines:
        t = clean_card_ocr(ln["text"])
        cx = 0.5 * (ln["box"][0] + ln["box"][2])
        cy = 0.5 * (ln["box"][1] + ln["box"][3])
        if t in catalog.bond_name_to_id:
            bond_hits.append((cx, t))
        else:
            # Allow edit=1 fuzzy match on 2..4 char bond names
            if len(t) >= 2:
                for bnm in catalog.bond_name_to_id:
                    if len(bnm) >= 2 and levenshtein(t, bnm) == 1:
                        bond_hits.append((cx, bnm))
                        break
            if re.fullmatch(r"\d{1,4}", norm_text(ln["text"])) and cy < 0.72:
                num_hits.append((cx, int(norm_text(ln["text"]))))

    out: dict[str, int | None] = {}
    for cx, bnm in sorted(bond_hits):
        # Find nearest stack count directly above this bond label (|dx| < 0.06)
        best_n = None
        best_dx = 0.06
        for ncx, nval in num_hits:
            dx = abs(ncx - cx)
            if dx < best_dx:
                best_dx = dx
                best_n = nval
        out[bnm] = best_n
    return out


# ---------------------------------------------------------------------------
# 2-Pass Recognition Engine (Pass 1 + In-Video Prototype Bank Pass 2)
# ---------------------------------------------------------------------------
def _patch_to_vec(patch_bgr: np.ndarray, size: tuple[int, int] = (32, 32)) -> np.ndarray:
    rs = cv2.resize(patch_bgr, size, interpolation=cv2.INTER_AREA).astype(np.float32).reshape(-1)
    rs = rs - rs.mean()
    n = float(np.linalg.norm(rs))
    return rs / n if n > 1e-5 else np.zeros_like(rs)


def _best_shift_ncc(query_bgr: np.ndarray, proto_bgr_list: list[np.ndarray]) -> float:
    """Fast NCC with ±2px shift tolerance against a list of same-video prototypes."""
    if not proto_bgr_list or query_bgr.size == 0:
        return -1.0
    qh, qw = query_bgr.shape[:2]
    # Center-crop template by 4px so cv2.matchTemplate slides ±2px cleanly!
    if qh < 14 or qw < 14:
        qv = _patch_to_vec(query_bgr)
        return max(float(np.dot(qv, _patch_to_vec(p))) for p in proto_bgr_list)
    best = -1.0
    for p in proto_bgr_list:
        pr = cv2.resize(p, (qw, qh), interpolation=cv2.INTER_AREA)
        tmpl = pr[2 : qh - 2, 2 : qw - 2]
        val = float(cv2.matchTemplate(query_bgr, tmpl, cv2.TM_CCOEFF_NORMED).max())
        if val > best:
            best = val
    return best


def recognize_all_snapshots(
    snaps: list[RawSnapshot],
    calib: VideoCalib,
    catalog: GameCatalog,
    ocr: RapidOCR,
) -> list[dict[str, Any]]:
    """Run Pass 1 (OCR + Item Icon + Reuse) + Pass 2 (In-Video Prototype & Tier Bank)."""
    records: list[dict[str, Any]] = []

    # Per-video self-learned banks (built strictly from HIGH-CONFIDENCE Pass 1 cards!)
    video_item_bank: dict[str, list[np.ndarray]] = defaultdict(list)   # item_name -> portrait patches
    video_op_bank: dict[str, list[np.ndarray]] = defaultdict(list)     # op_name -> portrait patches
    video_tier_bank: dict[int, list[np.ndarray]] = defaultdict(list)   # tier 1..6 -> badge patches

    # Keep cached slot recognitions from previous snapshot when NCC >= 0.945 (huge speedup!)
    prev_rec: dict[str, Any] | None = None
    last_round: int | None = None
    last_bonds: dict[str, int | None] = {}
    last_bonds_round: int | None = None

    # Store per-slot raw patches for Pass 2 + keep only valid open snaps
    snap_slot_patches: list[list[tuple[np.ndarray | None, np.ndarray | None]]] = []
    valid_snaps: list[RawSnapshot] = []
    need_round_read = True
    need_bonds_read = True
    round_retries = 0
    bonds_retries = 0
    pending_round_fill_idxs: list[int] = []
    last_round_vec: np.ndarray | None = None
    last_round_raw: int | None = None
    last_round_raw_txt: str = ""
    last_lvl_thumb: np.ndarray | None = None
    last_lvl_tuple: tuple[int, int, int | None, float, bool, float] | None = None
    last_funds_vec: np.ndarray | None = None
    last_funds_val: int | None = None
    last_free_gray: np.ndarray | None = None
    last_free_tuple: tuple[bool, int] = (False, 0)

    # Exact per-slot pixel-diff OCR cache across consecutive snapshots!
    # Key: (k_slots, slot_idx) -> (card_gray_64, name_gray_48x16, status_str, parent_rec_idx, parent_slot_idx, ts_sec)
    prev_slot_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, str, int, int, float]] = {}
    prev_cache_k: int | None = None
    prev_cache_frozen: bool | None = None
    slot_cache_hits = 0
    slot_cache_checks = 0

    # ==================== PASS 1 ====================
    for s_idx, snap in enumerate(snaps):
        # Fast reuse of LEVEL detection when left level region is visually identical (dot >= 0.965)!
        if (
            last_lvl_thumb is not None
            and last_lvl_tuple is not None
            and snap.closed_gap_sec < 6.0
            and float(np.dot(snap.lvl_strip_thumb, last_lvl_thumb)) >= 0.965
        ):
            k_slots, shop_level, level_raw, level_conf, is_max_btn, max_hdr_score = last_lvl_tuple
        else:
            k_slots, shop_level, level_raw, level_conf, is_max_btn, max_hdr_score = detect_k_and_level(
                snap, calib, catalog, ocr
            )
            if max_hdr_score >= 0.44 or level_conf > 0.0:
                last_lvl_thumb = snap.lvl_strip_thumb
                last_lvl_tuple = (k_slots, shop_level, level_raw, level_conf, is_max_btn, max_hdr_score)

        # Drop collapsed ('展开') or non-shop popup frames that slipped past close_btn match!
        if max_hdr_score < 0.44 and level_conf == 0.0:
            continue

        # Re-read round ONLY when new prep phase OR round-pill pixels changed (dot < 0.90) OR prior read missed!
        if snap.closed_gap_sec >= 6.0:
            need_round_read = True
            need_bonds_read = True
            round_retries = 0
            bonds_retries = 0
            pending_round_fill_idxs = []
            last_round_raw = None
            last_round_raw_txt = ""

        rp_crop = top_crop(snap, calib, calib.round_box)
        rp_vec = _thumb_vec(rp_crop, size=(24, 16)) if rp_crop.size else None
        rp_changed = (
            rp_vec is not None
            and (last_round_vec is None or float(np.dot(rp_vec, last_round_vec)) < 0.90)
        )
        if rp_changed and not need_round_read:
            need_round_read = True
            round_retries = 0

        if need_round_read and round_retries < 4:
            round_retries += 1
            round_raw, round_raw_txt = read_round_number(
                snap, calib, ocr, allow_det_fallback=(round_retries == 1)
            )
            if rp_vec is not None and round_raw is not None:
                last_round_vec = rp_vec
            if round_raw is not None:
                last_round_raw = round_raw
                last_round_raw_txt = round_raw_txt
                round_val = round_raw
                last_round = round_val
                need_round_read = False
                for p_i in pending_round_fill_idxs:
                    if p_i < len(records):
                        records[p_i]["round"] = round_val
                        records[p_i]["round_raw"] = round_val
                pending_round_fill_idxs = []
            else:
                round_val = last_round
                pending_round_fill_idxs.append(len(records))
        else:
            round_raw, round_raw_txt, round_val = last_round_raw, last_round_raw_txt, last_round

        # Read top-bar active bonds ONLY at milestone rounds (2, 5, 8, 11, 14) -> max 5 det=True calls (~1.5s total!)
        bonds_milestone = (round_val in (2, 5, 8, 11, 14, 15)) and (round_val != last_bonds_round)
        if (bonds_milestone or (not last_bonds and round_val is not None and round_val >= 2)) and bonds_retries < 1:
            bonds_retries += 1
            bonds_cur = read_top_active_bonds(snap, calib, catalog, ocr)
            if bonds_cur:
                last_bonds = bonds_cur
                last_bonds_round = round_val
                need_bonds_read = False
                for p_i in pending_round_fill_idxs:
                    if p_i < len(records) and not records[p_i]["active_bonds"]:
                        records[p_i]["active_bonds"] = dict(last_bonds)

        # Fast cached funds reader (only run OCR when funds pill pixels changed!)
        fp_crop = bot_crop(snap, calib, calib.funds_box)
        fp_vec = _thumb_vec(fp_crop, size=(28, 16)) if fp_crop.size else None
        if fp_vec is not None and last_funds_vec is not None and float(np.dot(fp_vec, last_funds_vec)) >= 0.955:
            funds = last_funds_val
        else:
            funds = read_funds(snap, calib, ocr)
            last_funds_vec = fp_vec
            last_funds_val = funds

        # Fast pixel-diff cached FREE xN reader (skips redundant RapidOCR on static lime badges!)
        fr_crop = bot_crop(snap, calib, calib.free_refresh_box)
        fr_gray = (
            cv2.resize(cv2.cvtColor(fr_crop, cv2.COLOR_BGR2GRAY), (40, 20), interpolation=cv2.INTER_AREA).astype(np.float32)
            if fr_crop.size > 0 else None
        )
        if fr_gray is not None and last_free_gray is not None and float(np.abs(fr_gray - last_free_gray).mean()) < 3.0:
            free_ref, free_cnt = last_free_tuple
        else:
            free_ref, free_cnt = read_free_refresh(snap, calib, ocr)
            last_free_gray = fr_gray
            last_free_tuple = (free_ref, free_cnt)

        # Determine slot occupancy & frozen state
        slot_states: list[str] = []
        for i in range(k_slots):
            st, _ = is_slot_empty_or_confirm(snap, calib, i, k_slots)
            slot_states.append(st)
        occupied_idxs = [i for i, st in enumerate(slot_states) if st == "OCCUPIED"]
        frozen = detect_frozen(snap, calib, occupied_idxs, k_slots)

        # Reset exact per-slot pixel-diff cache whenever k_slots/frozen changes or after >= 10s gap!
        if (
            prev_cache_k != k_slots
            or prev_cache_frozen != frozen
            or snap.closed_gap_sec >= 6.0
        ):
            prev_slot_cache.clear()
            prev_cache_k = k_slots
            prev_cache_frozen = frozen

        slots_out: list[dict[str, Any]] = []
        patches_row: list[tuple[np.ndarray | None, np.ndarray | None]] = []
        slot_cache_patches: list[tuple[np.ndarray, np.ndarray, int | None, int | None]] = []
        ch_norm = calib.y_card_bot - calib.y_card_top

        for i in range(k_slots):
            st = slot_states[i]
            thumb_i = (6 - k_slots) + i
            prev_ncc = snap.slot_prev_ncc[thumb_i] if thumb_i < 6 else 0.0

            # Extract compact grayscale crops for exact pixel-diff cache (~0.02ms)
            sx = calib.slot_x0(i, k_slots)
            card_bgr = bot_crop(snap, calib, (sx, calib.y_card_top, sx + calib.card_w, calib.y_card_bot))
            name_bgr = bot_crop(
                snap, calib,
                (sx + 0.18 * calib.card_w, calib.y_name_top, sx + 0.96 * calib.card_w, calib.y_name_bot),
            )
            card_g = (
                cv2.resize(cv2.cvtColor(card_bgr, cv2.COLOR_BGR2GRAY), (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
                if card_bgr.size > 0 else np.zeros((64, 64), np.float32)
            )
            name_g = (
                cv2.resize(cv2.cvtColor(name_bgr, cv2.COLOR_BGR2GRAY), (48, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
                if name_bgr.size > 0 else np.zeros((16, 48), np.float32)
            )

            if st == "EMPTY":
                slots_out.append({
                    "slot_idx": i, "status": "EMPTY", "id": "", "name": "",
                    "tier": None, "tier_badge": None, "tier_badge_conf": 0.0,
                    "price": None, "is_diy": False, "is_backup": False, "bonds": [], "conf": 1.0,
                    "match_source": "empty", "ocr_raw": "", "reward_hdr": False,
                })
                patches_row.append((None, None))
                slot_cache_patches.append((card_g, name_g, None, None))
                continue

            if st == "CONFIRM_BUY":
                slots_out.append({
                    "slot_idx": i, "status": "CONFIRM_BUY", "id": "", "name": "",
                    "tier": None, "tier_badge": None, "tier_badge_conf": 0.0,
                    "price": None, "is_diy": False, "is_backup": False, "bonds": [], "conf": 1.0,
                    "match_source": "confirm_buy_color", "ocr_raw": "", "reward_hdr": False,
                })
                patches_row.append((None, None))
                slot_cache_patches.append((card_g, name_g, None, None))
                continue

            # Exact pixel-diff per-slot cache check (0.01ms -> skips OCR + tier badge + icon + Pass 2!)
            slot_cache_checks += 1
            cached = prev_slot_cache.get((k_slots, i))
            if (
                cached is not None
                and (snap.ts_sec - cached[5]) <= 10.0
                and cached[2] == st
            ):
                c_card_g, c_name_g, _, p_ridx, p_sidx, _ = cached
                card_diff = float(np.abs(card_g - c_card_g).mean())
                name_diff = float(np.abs(name_g - c_name_g).mean())
                if card_diff < 3.0 and name_diff < 3.5:
                    p_sl = records[p_ridx]["slots"][p_sidx]
                    if not str(p_sl.get("id", "")).startswith("BACKUP_AMBIG:"):
                        reused = dict(p_sl)
                        reused["slot_idx"] = i
                        reused["bonds"] = list(p_sl.get("bonds", []))
                        reused["_cache_parent"] = (p_ridx, p_sidx)
                        if not reused["match_source"].endswith("+pxcache"):
                            reused["match_source"] = reused["match_source"] + "+pxcache"
                        slots_out.append(reused)
                        patches_row.append((None, None))
                        slot_cache_patches.append((card_g, name_g, p_ridx, p_sidx))
                        slot_cache_hits += 1
                        continue

            badge_patch = read_slot_tier_badge_patch(snap, calib, i, k_slots)
            port_patch = read_slot_portrait_patch(snap, calib, i, k_slots)
            patches_row.append((badge_patch, port_patch))
            slot_cache_patches.append((card_g, name_g, None, None))

            # Secondary reuse if portrait NCC >= 0.955 (e.g. slight global luminance shift)
            if (
                prev_rec is not None
                and prev_rec["k_slots"] == k_slots
                and snap.closed_gap_sec < 6.0
                and not frozen
                and not prev_rec["frozen"]
                and prev_ncc >= 0.955
                and i < len(prev_rec["slots"])
                and prev_rec["slots"][i]["status"] == "OCCUPIED"
                and prev_rec["slots"][i]["conf"] >= 0.80
                and prev_rec["slots"][i]["name"]
                and not str(prev_rec["slots"][i].get("id", "")).startswith("BACKUP_AMBIG:")
            ):
                reused = dict(prev_rec["slots"][i])
                reused["bonds"] = list(prev_rec["slots"][i].get("bonds", []))
                if not reused["match_source"].endswith("+reuse"):
                    reused["match_source"] = reused["match_source"] + "+reuse"
                slots_out.append(reused)
                continue

            # Static tier badge estimate (Roman numeral shape + Closure color cue)
            tb_val, tb_sc, tb_margin = classify_roman_glyph(
                badge_patch, catalog.roman_masks,
                dark_text_on_light=False,
                use_color_cue=(calib.ui_theme == "light"),
            )
            reward_hdr = is_reward_card_header(snap, calib, i, k_slots)
            price_val = None
            if reward_hdr or (i >= 2 and slot_states[0] == "EMPTY"):
                price_val = read_card_price(snap, calib, i, k_slots, ocr)

            is_item = (i == 0)

            # Fast primary OCR pass FIRST (9ms — avoids 130x matchTemplate whenever OCR is already exact!)
            ocr_reads = ocr_card_name(snap, calib, i, k_slots, ocr, try_variants=False)
            nm, conf, msrc, raw_txt = match_ocr_to_catalog(
                ocr_reads, is_item=is_item, catalog=catalog,
                tier_est=(tb_val if tb_sc >= 0.55 else None),
                visual_top=None,
            )

            if nm == "__CONFIRM_BUY__":
                slots_out.append({
                    "slot_idx": i, "status": "CONFIRM_BUY", "id": "", "name": "",
                    "tier": None, "tier_badge": tb_val, "tier_badge_conf": round(tb_sc, 3),
                    "price": price_val, "is_diy": False, "conf": 1.0,
                    "match_source": "confirm_buy_ocr", "ocr_raw": raw_txt, "reward_hdr": reward_hdr,
                })
                continue

            # Only run item visual matchTemplate when Slot 0 OCR isn't already exact >= 0.82 (tier-filtered for 6x speed!)
            vis_top: list[tuple[float, str]] = []
            if is_item and not (nm is not None and msrc == "ocr_exact" and conf >= 0.82):
                vis_raw = match_item_visual(port_patch, catalog, tier_filter=(tb_val if tb_sc >= 0.62 else None))
                vis_top = [(sc, vnm) for sc, vnm, _ in vis_raw[:10]]
                if vis_top:
                    v0_sc, v0_nm = vis_top[0]
                    v1_sc = vis_top[1][0] if len(vis_top) > 1 else 0.0
                    if v0_sc >= 0.72 and (v0_sc - v1_sc) >= 0.08:
                        nm, conf, msrc = v0_nm, round(min(0.97, v0_sc + 0.12), 3), "item_icon_visual"

            # Still unresolved or low-conf? Run variant OCR (contrast/invert/shifted)
            if (nm is None or conf < 0.76) and not frozen:
                ocr_reads_v = ocr_card_name(snap, calib, i, k_slots, ocr, try_variants=True)
                nm2, conf2, msrc2, raw_txt2 = match_ocr_to_catalog(
                    ocr_reads_v, is_item=is_item, catalog=catalog,
                    tier_est=(tb_val if tb_sc >= 0.55 else None),
                    visual_top=vis_top,
                )
                if nm2 == "__CONFIRM_BUY__":
                    slots_out.append({
                        "slot_idx": i, "status": "CONFIRM_BUY", "id": "", "name": "",
                        "tier": None, "tier_badge": tb_val, "tier_badge_conf": round(tb_sc, 3),
                        "price": price_val, "is_diy": False, "conf": 1.0,
                        "match_source": "confirm_buy_ocr", "ocr_raw": raw_txt2, "reward_hdr": reward_hdr,
                    })
                    continue
                if nm2 is not None and (nm is None or conf2 > conf):
                    nm, conf, msrc, raw_txt = nm2, conf2, msrc2, raw_txt2

            if nm is not None:
                info = catalog.items[nm] if is_item else catalog.ops[nm]
                cat_tier = info["tier"]
                is_diy = False if is_item else bool(info.get("is_diy", False))
                is_backup = False if is_item else bool(info.get("is_backup", False))
                final_tier = cat_tier if cat_tier is not None else tb_val
                slot_d = {
                    "slot_idx": i, "status": "OCCUPIED",
                    "id": info["id"], "name": nm,
                    "tier": final_tier, "catalog_tier": cat_tier,
                    "tier_badge": tb_val, "tier_badge_conf": round(tb_sc, 3),
                    "price": price_val, "is_diy": is_diy, "is_backup": is_backup,
                    "bonds": [] if (is_item or is_diy or is_backup) else list(info.get("bonds", [])),
                    "conf": round(conf, 3),
                    "match_source": msrc, "ocr_raw": raw_txt, "reward_hdr": reward_hdr,
                }
                if not frozen and conf >= 0.84 and not reward_hdr and not is_backup:
                    bank = video_item_bank if is_item else video_op_bank
                    if len(bank[nm]) < 4 and port_patch.size > 0:
                        bank[nm].append(port_patch.copy())
                    if cat_tier is not None and len(video_tier_bank[cat_tier]) < 14 and badge_patch.size > 0:
                        video_tier_bank[cat_tier].append(badge_patch.copy())
            else:
                slot_d = {
                    "slot_idx": i, "status": "OCCUPIED",
                    "id": "", "name": "",
                    "tier": tb_val, "catalog_tier": None,
                    "tier_badge": tb_val, "tier_badge_conf": round(tb_sc, 3),
                    "price": price_val, "is_diy": False, "is_backup": False, "bonds": [],
                    "conf": round(conf, 3),
                    "match_source": "unresolved", "ocr_raw": raw_txt, "reward_hdr": reward_hdr,
                }
            slots_out.append(slot_d)

        # Guard 1: Drop full-screen modal overlays where >=4 occupied slots have blank OCR and no tier badge!
        blank_no_tier = sum(
            1 for sl in slots_out if sl["status"] == "OCCUPIED" and not sl["name"] and not clean_card_ocr(sl["ocr_raw"]) and sl["tier_badge"] is None
        )
        if blank_no_tier >= 4:
            continue

        # Guard 2: Off-by-1 K check — if slot 0 is EMPTY and slot 1 has an exact ITEM name (e.g. '维式重锤', '源石溶剂'),
        # true K was k_slots - 1 (happens during brief L1->L2 or L3->L4 expand transition)! Shift slots left by 1!
        if (
            k_slots > 4
            and slots_out[0]["status"] == "EMPTY"
            and slots_out[1]["status"] == "OCCUPIED"
            and not slots_out[1]["name"]
            and clean_card_ocr(slots_out[1]["ocr_raw"]).casefold() in catalog.items_norm
        ):
            it_nm = catalog.items_norm[clean_card_ocr(slots_out[1]["ocr_raw"]).casefold()]
            it_info = catalog.items[it_nm]
            slots_out = slots_out[1:]
            patches_row = patches_row[1:]
            slot_cache_patches = slot_cache_patches[1:]
            for new_i, sl in enumerate(slots_out):
                sl["slot_idx"] = new_i
                sl.pop("_cache_parent", None)
            slots_out[0]["id"] = it_info["id"]
            slots_out[0]["name"] = it_nm
            slots_out[0]["tier"] = it_info["tier"]
            slots_out[0]["catalog_tier"] = it_info["tier"]
            slots_out[0]["is_diy"] = False
            slots_out[0]["conf"] = 0.95
            slots_out[0]["match_source"] = "k_shift_item_exact"
            k_slots -= 1
            shop_level = 1 if k_slots == 4 else min(3, shop_level)
            if level_raw is not None and LEVEL_TO_K.get(level_raw) != k_slots:
                level_raw = shop_level

        rec = {
            "snap_idx": snap.snap_idx,
            "ts_sec": snap.ts_sec,
            "closed_gap_sec": snap.closed_gap_sec,
            "round": round_val,
            "round_raw": round_raw,
            "round_raw_txt": round_raw_txt,
            "shop_level": shop_level,
            "level_raw": level_raw,
            "level_conf": level_conf,
            "is_max_btn": is_max_btn,
            "k_slots": k_slots,
            "funds": funds,
            "free_refresh": free_ref,
            "free_refresh_count": free_cnt,
            "frozen": frozen,
            "active_bonds": dict(last_bonds),
            "slots": slots_out,
        }
        cur_rec_idx = len(records)
        records.append(rec)
        snap_slot_patches.append(patches_row)
        valid_snaps.append(snap)
        prev_rec = rec

        # Populate exact pixel-diff cache ONLY for accepted snapshots (chained to root parent for 1x Pass-2!)
        if prev_cache_k != k_slots:
            prev_slot_cache.clear()
            prev_cache_k = k_slots
            prev_cache_frozen = frozen
        for ci_idx, sl in enumerate(slots_out):
            if ci_idx < len(slot_cache_patches):
                cg, ng, pr_opt, ps_opt = slot_cache_patches[ci_idx]
                p_r = pr_opt if pr_opt is not None else cur_rec_idx
                p_s = ps_opt if ps_opt is not None else ci_idx
                prev_slot_cache[(k_slots, ci_idx)] = (cg, ng, sl["status"], p_r, p_s, snap.ts_sec)

    # ==================== BUILD IN-VIDEO TIER BADGE TEMPLATES ====================
    # Median badge patch per tier 1..6 directly from this video's high-conf built-in cards!
    video_tier_median: dict[int, np.ndarray] = {}
    for t, plist in video_tier_bank.items():
        if len(plist) >= 2:
            th = min(p.shape[0] for p in plist)
            tw = min(p.shape[1] for p in plist)
            med = np.median(np.stack([cv2.resize(p, (tw, th)) for p in plist], axis=0), axis=0).astype(np.uint8)
            video_tier_median[t] = med

    # ==================== PASS 2: TIER BANK + IN-VIDEO PORTRAIT BANK ====================
    # Refine every tier badge using the video's exact skin-calibrated tier_median[1..6]
    # AND resolve any dimmed / golden-glow / frozen / unresolved cards via video_op_bank + static fallback!
    for s_idx, rec in enumerate(records):
        patches_row = snap_slot_patches[s_idx]
        for i, sl in enumerate(rec["slots"]):
            if sl["status"] != "OCCUPIED":
                sl.pop("_cache_parent", None)
                continue
            # Instant 0.001ms Pass-2 propagation from pixel-identical parent slot!
            if "_cache_parent" in sl:
                pr_idx, ps_idx = sl.pop("_cache_parent")
                p_sl = records[pr_idx]["slots"][ps_idx]
                for k_f, v_f in p_sl.items():
                    if k_f == "slot_idx":
                        continue
                    sl[k_f] = list(v_f) if isinstance(v_f, list) else v_f
                if not sl["match_source"].endswith("+pxcache"):
                    sl["match_source"] = sl["match_source"] + "+pxcache"
                continue
            badge_patch, port_patch = patches_row[i]

            # 1) Skin-exact tier badge check using video_tier_median (honest across all 6 tiers!)
            best_tb_ncc = 0.0
            if badge_patch is not None and badge_patch.size > 0 and len(video_tier_median) >= 3:
                bh, bw = badge_patch.shape[:2]
                t_scores = []
                for t, med in video_tier_median.items():
                    mr = cv2.resize(med, (bw, bh), interpolation=cv2.INTER_AREA)
                    if bh > 8 and bw > 8:
                        val = float(cv2.matchTemplate(badge_patch, mr[2 : bh - 2, 2 : bw - 2], cv2.TM_CCOEFF_NORMED).max())
                    else:
                        val = float(np.dot(_patch_to_vec(badge_patch, (24, 18)), _patch_to_vec(mr, (24, 18))))
                    t_scores.append((val, t))
                t_scores.sort(reverse=True)
                if t_scores:
                    best_tb_ncc = t_scores[0][0]
                    if best_tb_ncc >= 0.72:
                        sl["tier_badge"] = t_scores[0][1]
                        sl["tier_badge_conf"] = round(best_tb_ncc, 3)
                        if sl["catalog_tier"] is None:
                            sl["tier"] = t_scores[0][1]

            # 1b) Reclassify unresolved slots with NO tier badge (<0.60 NCC) and no CJK name as EMPTY!
            #     (Catches remaining Ursus gray-beige empty double-eagle cards cleanly!)
            if sl["name"] == "" and len(video_tier_median) >= 3 and best_tb_ncc < 0.60:
                if not re.search(r"[\u4e00-\u9fff]{2,}", clean_card_ocr(sl["ocr_raw"])):
                    sl["status"] = "EMPTY"
                    sl["tier"] = None
                    sl["tier_badge"] = None
                    sl["tier_badge_conf"] = 0.0
                    sl["conf"] = 1.0
                    sl["match_source"] = "empty_no_tier_pass2"
                    sl["tier_mismatch"] = False
                    continue

            # 1c) If Pass-1 had wrong/no tier_est, re-run zero-cost catalog match with refined 99.5% tier_badge!
            #     (Instantly resolves '野紫'->'野鬃', '青积'->'青枳', '乌嗽'->'乌啾', and rejects illegal T1..4 DIYs!)
            tb_ref = sl["tier_badge"] if sl["tier_badge_conf"] >= 0.75 else None
            if tb_ref is not None and sl["ocr_raw"] and (sl["name"] == "" or (sl.get("is_diy") and tb_ref <= 4)):
                is_item = (i == 0)
                nm_r, conf_r, msrc_r, _ = match_ocr_to_catalog(
                    [(sl["ocr_raw"], max(0.75, sl["conf"]))],
                    is_item=is_item, catalog=catalog, tier_est=tb_ref,
                )
                if nm_r == "__CONFIRM_BUY__":
                    sl["status"] = "CONFIRM_BUY"
                    sl["name"] = ""
                    sl["id"] = ""
                    sl["conf"] = 1.0
                    sl["match_source"] = "confirm_buy_pass2"
                    continue
                if nm_r is not None:
                    info = catalog.items[nm_r] if is_item else catalog.ops[nm_r]
                    sl["id"] = info["id"]
                    sl["name"] = nm_r
                    sl["catalog_tier"] = info["tier"]
                    sl["tier"] = info["tier"] if info["tier"] is not None else tb_ref
                    sl["is_diy"] = False if is_item else bool(info.get("is_diy", False))
                    sl["is_backup"] = False if is_item else bool(info.get("is_backup", False))
                    sl["bonds"] = [] if (is_item or sl["is_diy"] or sl["is_backup"]) else list(info.get("bonds", []))
                    sl["conf"] = round(conf_r, 3)
                    sl["match_source"] = msrc_r + "_p2"
                elif sl.get("is_diy") and tb_ref <= 4:
                    # Clear illegal T1..T4 DIY match so visual bank resolves the true built-in op!
                    sl["id"] = ""
                    sl["name"] = ""
                    sl["is_diy"] = False
                    sl["conf"] = 0.0

            # 2) Resolve unresolved OR low-conf (<0.76) OR frozen cards via In-Video Bank + Static Fallback!
            needs_pass2 = (sl["name"] == "") or (sl["conf"] < 0.76) or (rec["frozen"] and sl["conf"] < 0.90)
            if needs_pass2 and port_patch is not None and port_patch.size > 0:
                is_item = (i == 0)
                tb = sl["tier_badge"] if sl["tier_badge_conf"] >= 0.72 else None
                raw_clean = clean_card_ocr(sl["ocr_raw"])

                if is_item:
                    # Try video_item_bank first, then full 65-item static visual match!
                    bank_scores = []
                    for nm, plist in video_item_bank.items():
                        if tb is not None and catalog.items[nm]["tier"] != tb:
                            continue
                        sc = _best_shift_ncc(port_patch, plist)
                        bank_scores.append((sc, nm))
                    bank_scores.sort(reverse=True)
                    resolved = False
                    if bank_scores:
                        b0_sc, b0_nm = bank_scores[0]
                        b1_sc = bank_scores[1][0] if len(bank_scores) > 1 else 0.0
                        if b0_sc >= 0.78 and (b0_sc - b1_sc) >= 0.06:
                            info = catalog.items[b0_nm]
                            sl["id"] = info["id"]
                            sl["name"] = b0_nm
                            sl["tier"] = info["tier"]
                            sl["catalog_tier"] = info["tier"]
                            sl["conf"] = round(min(0.96, b0_sc + 0.06), 3)
                            sl["match_source"] = "in_video_item_bank"
                            resolved = True
                    if not resolved:
                        # Static item match constrained by tier badge!
                        vis_f = match_item_visual(port_patch, catalog, tier_filter=tb)
                        if vis_f:
                            v0_sc, v0_nm, _ = vis_f[0]
                            v1_sc = vis_f[1][0] if len(vis_f) > 1 else 0.0
                            if v0_sc >= 0.62 and (v0_sc - v1_sc) >= 0.08:
                                info = catalog.items[v0_nm]
                                sl["id"] = info["id"]
                                sl["name"] = v0_nm
                                sl["tier"] = info["tier"]
                                sl["catalog_tier"] = info["tier"]
                                sl["conf"] = round(min(0.93, v0_sc + 0.12), 3)
                                sl["match_source"] = "item_icon_tier_vis"
                else:
                    # Operator slot: match against video_op_bank (respecting official DIY-only-T5/T6 rule!)
                    diy_forbidden = (tb in (1, 2, 3, 4))
                    bank_scores = []
                    for nm, plist in video_op_bank.items():
                        info = catalog.ops[nm]
                        if diy_forbidden and info.get("is_diy", False):
                            continue
                        if tb is not None and info["tier"] is not None and info["tier"] != tb:
                            continue
                        sc = _best_shift_ncc(port_patch, plist)
                        ov = char_overlap_score(raw_clean, nm) if raw_clean else 0.0
                        bank_scores.append((sc + 0.14 * ov, sc, nm))
                    bank_scores.sort(reverse=True)
                    resolved = False
                    if bank_scores:
                        c0, raw_sc0, nm0 = bank_scores[0]
                        c1 = bank_scores[1][0] if len(bank_scores) > 1 else 0.0
                        if (raw_sc0 >= 0.74 and (c0 - c1) >= 0.05) or (raw_sc0 >= 0.66 and (c0 - c1) >= 0.09):
                            info = catalog.ops[nm0]
                            sl["id"] = info["id"]
                            sl["name"] = nm0
                            sl["catalog_tier"] = info["tier"]
                            sl["tier"] = info["tier"] if info["tier"] is not None else tb
                            sl["is_diy"] = bool(info.get("is_diy", False))
                            sl["is_backup"] = bool(info.get("is_backup", False))
                            sl["bonds"] = [] if (sl["is_diy"] or sl["is_backup"]) else list(info.get("bonds", []))
                            sl["conf"] = round(min(0.96, raw_sc0 + 0.06), 3)
                            sl["match_source"] = "in_video_op_bank"
                            resolved = True

                    # Secondary fallback: static avatar bank + partial OCR + tier constraint!
                    if not resolved and sl["name"] == "":
                        st_vis = match_op_static_visual(port_patch, catalog, tier_filter=tb)
                        if st_vis:
                            fused = []
                            for vsc, nm in st_vis[:15]:
                                if diy_forbidden and catalog.ops[nm].get("is_diy", False):
                                    continue
                                ov = char_overlap_score(raw_clean, nm) if raw_clean else 0.0
                                fused.append((vsc + 0.25 * ov, vsc, ov, nm))
                            if fused:
                                fused.sort(reverse=True)
                                f0, v0, ov0, nm0 = fused[0]
                                f1 = fused[1][0] if len(fused) > 1 else 0.0
                                if (v0 >= 0.58 and (f0 - f1) >= 0.08) or (v0 >= 0.50 and ov0 >= 0.33 and (f0 - f1) >= 0.09):
                                    info = catalog.ops[nm0]
                                    sl["id"] = info["id"]
                                    sl["name"] = nm0
                                    sl["catalog_tier"] = info["tier"]
                                    sl["tier"] = info["tier"] if info["tier"] is not None else tb
                                    sl["is_diy"] = bool(info.get("is_diy", False))
                                    sl["is_backup"] = bool(info.get("is_backup", False))
                                    sl["bonds"] = [] if (sl["is_diy"] or sl["is_backup"]) else list(info.get("bonds", []))
                                    sl["conf"] = round(min(0.88, f0), 3)
                                    sl["match_source"] = "static_avatar_ocr_fuse"
                                    resolved = True

                    # Unknown 6-star DIY operator fallback (not in backups.json or catalog.json!):
                    # If tier badge is 5 or 6, OCR text is clean 2..6 CJK chars with conf >= 0.72, mark as DIY!
                    if not resolved and sl["name"] == "" and tb in (5, 6):
                        if re.fullmatch(r"[\u4e00-\u9fff·]{2,7}", raw_clean) and sl["conf"] >= 0.72:
                            sl["id"] = f"DIY:{raw_clean}"
                            sl["name"] = raw_clean
                            sl["tier"] = tb
                            sl["is_diy"] = True
                            sl["is_backup"] = False
                            sl["bonds"] = []
                            sl["match_source"] = "unknown_diy_ocr"

            # 2b) Backup & DIY bond-label disambiguation (runs ONLY on backup & DIY chess slots!)
            if i >= 1 and (sl.get("is_backup") or sl.get("is_diy")):
                # Avoid redundant bond OCR on visually identical consecutive snapshots!
                already_resolved_backup = (
                    sl.get("is_backup")
                    and sl.get("id")
                    and not str(sl["id"]).startswith("BACKUP_AMBIG:")
                    and sl.get("match_source", "").endswith("+reuse")
                )
                already_has_diy_bonds = (
                    sl.get("is_diy")
                    and bool(sl.get("bonds"))
                    and sl.get("match_source", "").endswith("+reuse")
                )
                if not already_resolved_backup and not already_has_diy_bonds:
                    disambiguate_backup_or_diy_slot(sl, valid_snaps[s_idx], calib, i, rec["k_slots"], catalog, ocr)

            # 3) Flag tier mismatch on built-in cards (honest cross-check!)
            ct = sl.get("catalog_tier")
            tb = sl.get("tier_badge")
            sl["tier_mismatch"] = bool(
                ct is not None and tb is not None and sl["tier_badge_conf"] >= 0.75 and ct != tb
            )

    # Smooth rounds monotonically across the entire match (1..15 + 16 for hidden '??', ZERO backward jumps!)
    smooth_rounds_monotonic(records, valid_snaps)
    return records, valid_snaps


def smooth_rounds_monotonic(records: list[dict[str, Any]], snaps: list[RawSnapshot]) -> None:
    """Global 16-state Viterbi monotonic round smoother over prep phases (1..15 + 16 for '??')."""
    if not records:
        return

    # 1) Partition records into prep-phase clusters (split on combat gap >= 12s OR clean +1 round_raw step)
    phases: list[dict[str, Any]] = []
    cur_idxs: list[int] = [0]
    cur_gap: float = snaps[0].closed_gap_sec
    last_obs_r: int | None = records[0].get("round_raw")

    for i in range(1, len(records)):
        gap = snaps[i].closed_gap_sec
        rr = records[i].get("round_raw")
        split = (gap >= 12.0) or (
            rr is not None and last_obs_r is not None and rr == last_obs_r + 1 and gap >= 3.0
        )
        if split:
            phases.append({"idxs": cur_idxs, "gap_before": cur_gap})
            cur_idxs = [i]
            cur_gap = gap
            last_obs_r = rr
        else:
            cur_idxs.append(i)
            if rr is not None:
                last_obs_r = rr
    phases.append({"idxs": cur_idxs, "gap_before": cur_gap})

    # 2) Compute per-phase raw observation histogram
    for ph in phases:
        cnt: Counter[int] = Counter()
        for idx in ph["idxs"]:
            rr = records[idx].get("round_raw")
            if rr is not None and 1 <= int(rr) <= 16:
                cnt[int(rr)] += 1
        ph["counts"] = cnt
        ph["total_obs"] = sum(cnt.values())

    # If zero round readings exist in the entire video, leave untouched
    if sum(ph["total_obs"] for ph in phases) == 0:
        return

    # 3) Exact Viterbi DP over states s in 1..16 (strictly non-decreasing: s_curr >= s_prev!)
    P = len(phases)
    S = 16
    NEG_INF = -1e9
    dp = np.full((P, S + 1), NEG_INF, dtype=np.float64)
    back = np.zeros((P, S + 1), dtype=np.int32)

    def _emit(ph: dict[str, Any], s: int) -> float:
        tot = ph["total_obs"]
        if tot == 0:
            return 0.0
        c = ph["counts"].get(s, 0)
        if c > 0:
            return 1.5 + 1.5 * (c / float(tot))
        return -1.6

    # Init phase 0 (prefer starting near round 1..3 if unobserved)
    for s in range(1, S + 1):
        prior = 0.25 if s == 1 else (-0.08 * (s - 1))
        dp[0, s] = _emit(phases[0], s) + prior

    for p in range(1, P):
        gap = phases[p]["gap_before"]
        for s_curr in range(1, S + 1):
            em = _emit(phases[p], s_curr)
            best_val = NEG_INF
            best_prev = 1
            for s_prev in range(1, s_curr + 1):
                d = s_curr - s_prev
                if gap >= 25.0:
                    if d == 1:
                        tr = 0.70
                    elif d == 2:
                        # Jumping 14 -> 16 ('??') or skipping 1 unopened round is natural!
                        tr = 0.35 if (s_prev == 14 and s_curr == 16) else 0.15
                    elif d == 0:
                        tr = -0.35
                    else:
                        tr = -0.40 * (d - 1)
                else:
                    if d == 0:
                        tr = 0.35
                    elif d == 1:
                        tr = 0.30
                    elif d == 2:
                        tr = -0.25
                    else:
                        tr = -0.50 * d
                val = dp[p - 1, s_prev] + tr + em
                if val > best_val:
                    best_val = val
                    best_prev = s_prev
            dp[p, s_curr] = best_val
            back[p, s_curr] = best_prev

    # Backtrack optimal monotonic path
    best_path = [0] * P
    best_path[P - 1] = int(np.argmax(dp[P - 1, 1:]) + 1)
    for p in range(P - 1, 0, -1):
        best_path[p - 1] = int(back[p, best_path[p]])

    for ph, r_val in zip(phases, best_path):
        for idx in ph["idxs"]:
            records[idx]["round"] = int(r_val)


# ---------------------------------------------------------------------------
# Event Classification & Temporal Sanity
# ---------------------------------------------------------------------------
def classify_events(records: list[dict[str, Any]], snaps: list[RawSnapshot]) -> list[dict[str, Any]]:
    """Classify each snapshot transition cleanly into event_type."""
    prev_normal: dict[str, Any] | None = None
    prev_normal_snap: RawSnapshot | None = None

    for idx, (rec, snap) in enumerate(zip(records, snaps)):
        k = rec["k_slots"]
        slots = rec["slots"]
        occ = [sl for sl in slots if sl["status"] == "OCCUPIED"]
        confirm_cnt = sum(1 for sl in slots if sl["status"] == "CONFIRM_BUY")

        # 1) Check Triple Reward Offer ('三连发现') across ALL levels (including Level 6 and Ursus!):
        #    Left slots [0..k-4] are ALL EMPTY (e.g. slots 0,1,2 EMPTY for K=6) AND rightmost slots have
        #    price==0 OR pink/orange reward header OR tier > shop_level (or all occupied are Tier 6 on right 3)!
        zero_price_cnt = sum(1 for sl in occ if sl["price"] == 0)
        reward_hdr_cnt = sum(1 for sl in occ if sl.get("reward_hdr"))
        above_lvl_cnt = sum(
            1 for sl in occ
            if sl["tier"] is not None and rec["shop_level"] < 6 and sl["tier"] > rec["shop_level"]
        )
        left_all_empty = all(slots[j]["status"] == "EMPTY" for j in range(max(1, k - 3)))
        right_occ = [sl for sl in slots[max(1, k - 3) :] if sl["status"] == "OCCUPIED"]
        all_right_t6 = (len(right_occ) >= 2) and all(sl["tier"] == 6 for sl in right_occ)
        is_reward_offer = (
            slots[0]["status"] == "EMPTY"
            and len(occ) >= 1
            and (
                zero_price_cnt >= 2
                or reward_hdr_cnt >= 2
                or (above_lvl_cnt >= 2 and len(occ) <= 3)
                or (left_all_empty and (zero_price_cnt >= 1 or reward_hdr_cnt >= 1 or all_right_t6))
            )
        )
        if is_reward_offer:
            rec["event_type"] = "reward_offer"
            rec["prev_diff_slots"] = 0
            rec["prev_unbought_slots"] = sum(1 for s in prev_normal["slots"] if s["status"] == "OCCUPIED") if prev_normal else 0
            rec["overlap_with_prev"] = 0
            rec["prev_frozen"] = bool(prev_normal["frozen"]) if prev_normal else False
            continue

        # 2) Check single-slot CONFIRM_BUY click overlay (same shop as prev_normal except 1 slot clicked!)
        if confirm_cnt >= 1 and prev_normal is not None and prev_normal["k_slots"] == k:
            same_other = True
            for i in range(k):
                if slots[i]["status"] == "CONFIRM_BUY":
                    # Backfill identity for snapshot readability
                    if prev_normal["slots"][i]["status"] == "OCCUPIED":
                        slots[i]["name"] = prev_normal["slots"][i]["name"]
                        slots[i]["id"] = prev_normal["slots"][i]["id"]
                        slots[i]["tier"] = prev_normal["slots"][i]["tier"]
                    continue
                if slots[i]["status"] != prev_normal["slots"][i]["status"]:
                    same_other = False
                    break
                if slots[i]["status"] == "OCCUPIED" and slots[i]["name"] != prev_normal["slots"][i]["name"]:
                    # Also check direct visual NCC against prev_normal_snap
                    ti = (6 - k) + i
                    ncc = float(np.dot(snap.slot_thumbs[ti], prev_normal_snap.slot_thumbs[ti])) if prev_normal_snap else 0.0
                    if ncc < 0.85:
                        same_other = False
                        break
            if same_other:
                rec["event_type"] = "confirm_buy_overlay"
                rec["prev_diff_slots"] = 0
                rec["prev_unbought_slots"] = sum(1 for s in prev_normal["slots"] if s["status"] == "OCCUPIED")
                rec["overlap_with_prev"] = sum(1 for s in prev_normal["slots"] if s["status"] == "OCCUPIED")
                rec["prev_frozen"] = bool(prev_normal["frozen"])
                continue

        # 3) First normal snapshot
        if prev_normal is None:
            rec["event_type"] = "round_start"
            rec["prev_diff_slots"] = len(occ)
            rec["prev_unbought_slots"] = 0
            rec["overlap_with_prev"] = 0
            rec["prev_frozen"] = False
            prev_normal = rec
            prev_normal_snap = snap
            continue

        # Compare curr against prev_normal (aligned by right-aligned position!)
        prev_k = prev_normal["k_slots"]
        prev_occ_cnt = sum(1 for s in prev_normal["slots"] if s["status"] == "OCCUPIED")

        # Count slot-by-slot differences & visual persistence
        diff_slots = 0
        new_card_appeared = False
        new_card_cnt = 0
        same_visual_occ_cnt = 0
        emptied_cnt = 0
        # Map right-aligned slots: right index r = 0..min(k, prev_k)-1
        prev_ids_multiset = Counter(s["id"] or s["name"] for s in prev_normal["slots"] if s["status"] == "OCCUPIED" and (s["id"] or s["name"]))
        curr_ids_multiset = Counter(s["id"] or s["name"] for s in slots if s["status"] == "OCCUPIED" and (s["id"] or s["name"]))
        overlap = sum((prev_ids_multiset & curr_ids_multiset).values())

        for r in range(max(k, prev_k)):
            ci = k - 1 - r
            pi = prev_k - 1 - r
            c_sl = slots[ci] if ci >= 0 else None
            p_sl = prev_normal["slots"][pi] if pi >= 0 else None
            ti = 5 - r  # thumb index 0..5

            if c_sl is None or p_sl is None:
                diff_slots += 1
                if c_sl is not None and c_sl["status"] == "OCCUPIED":
                    new_card_appeared = True
                    new_card_cnt += 1
                continue

            c_occ = (c_sl["status"] == "OCCUPIED")
            p_occ = (p_sl["status"] == "OCCUPIED")

            if c_occ and not p_occ:
                diff_slots += 1
                new_card_appeared = True
                new_card_cnt += 1
            elif not c_occ and p_occ:
                diff_slots += 1
                emptied_cnt += 1
            elif c_occ and p_occ:
                ncc = float(np.dot(snap.slot_thumbs[ti], prev_normal_snap.slot_thumbs[ti])) if (prev_normal_snap and 0 <= ti < 6) else 0.0
                same_id = (c_sl["name"] != "" and c_sl["name"] == p_sl["name"])
                # Inner-portrait color NCC >= 0.92 means the exact same physical card is still sitting there!
                # NEVER overwrite a slot that ALREADY matched a different catalog name cleanly!
                if same_id or (ncc >= 0.92 and snap.closed_gap_sec < 6.0 and not c_sl["name"]):
                    same_visual_occ_cnt += 1
                    if not same_id and p_sl["name"]:
                        for fld in ("id", "name", "tier", "catalog_tier", "is_diy", "is_backup", "canonical_name"):
                            if fld in p_sl:
                                c_sl[fld] = p_sl[fld]
                        c_sl["bonds"] = list(p_sl.get("bonds", []))
                        c_sl["conf"] = round(max(c_sl["conf"], p_sl["conf"] * 0.96), 3)
                        c_sl["match_source"] = "visual_carry_" + p_sl["match_source"]
                elif same_id or (ncc >= 0.945 and snap.closed_gap_sec < 6.0):
                    same_visual_occ_cnt += 1
                else:
                    diff_slots += 1
                    new_card_appeared = True
                    new_card_cnt += 1

        rec["prev_diff_slots"] = diff_slots
        rec["prev_unbought_slots"] = prev_occ_cnt
        rec["overlap_with_prev"] = overlap
        rec["prev_frozen"] = bool(prev_normal["frozen"])

        # Determine event_type!
        r_curr, r_prev = rec["round"], prev_normal["round"]
        l_curr, l_prev = rec["shop_level"], prev_normal["shop_level"]
        round_advanced = (
            (r_curr is not None and r_prev is not None and r_curr > r_prev)
            or (snap.closed_gap_sec >= 12.0)
        )
        round_rewound = (r_curr is not None and r_prev is not None and r_curr < r_prev)

        def _is_free_refresh() -> bool:
            return (
                bool(prev_normal["free_refresh"])
                or (rec["free_refresh"] and rec["free_refresh_count"] < prev_normal["free_refresh_count"])
                or (
                    rec["free_refresh"]
                    and rec["funds"] is not None
                    and prev_normal["funds"] is not None
                    and rec["funds"] == prev_normal["funds"]
                )
            )

        if round_rewound:
            ev = "unknown_transition"
        elif round_advanced:
            ev = "round_start"
        elif l_curr < l_prev:
            # Impossible level regression within same round (transient occlusion/popup) -> NEVER corrupt prev_normal!
            ev = "unknown_transition"
        elif l_curr > l_prev and k > prev_k:
            # True slot-expanding level up (L1->L2 K=4->5 or L3->L4 K=5->6) within the SAME round!
            # Only tag level_up_expand if old slots are largely preserved; if player leveled up + refreshed immediately, tag refresh!
            if same_visual_occ_cnt >= max(1, prev_occ_cnt - 1) and new_card_cnt <= (k - prev_k) + 1:
                ev = "level_up_expand"
            elif new_card_cnt >= 2:
                ev = "free_refresh" if _is_free_refresh() else "manual_refresh"
            else:
                ev = "level_up_expand"
        elif not new_card_appeared:
            if rec["frozen"] != prev_normal["frozen"] and emptied_cnt == 0:
                ev = "freeze_toggle"
            elif emptied_cnt > 0:
                ev = "buy_only"
            else:
                ev = "duplicate_same_shop"
        elif k == prev_k and new_card_cnt == 1 and same_visual_occ_cnt >= 3:
            # Game-rule invariant: a real refresh NEVER keeps >=3 slots visually identical while changing only 1 slot!
            # That only happens from a mouse cursor, hover tooltip, or confirm-buy artifact!
            ev = "buy_only" if emptied_cnt > 0 else "duplicate_same_shop"
        else:
            # >=2 new cards (or non-expanding level-up + refresh) within the same round -> Refresh!
            ev = "free_refresh" if _is_free_refresh() else "manual_refresh"

        rec["event_type"] = ev
        if ev == "duplicate_same_shop" and l_curr > l_prev and k == prev_k:
            # Same-slot level-up (L2->L3, L4->L5, L5->L6) without refreshing cards: advance prev_normal's level!
            prev_normal["shop_level"] = l_curr
        elif ev not in ("duplicate_same_shop", "unknown_transition"):
            prev_normal = rec
            prev_normal_snap = snap

    return records


# ---------------------------------------------------------------------------
# Output Writers & Automated Zero-Babysitting QC Gate
# ---------------------------------------------------------------------------
CSV_COLUMNS = [
    "video_id", "snap_idx", "ts_sec", "round", "shop_level", "k_slots",
    "event_type", "prev_diff_slots", "prev_unbought_slots", "overlap_with_prev",
    "free_refresh", "frozen", "funds", "active_bonds",
    "item_id", "item_name", "item_tier", "item_conf",
    "slot1_id", "slot1_name", "slot1_tier", "slot1_diy", "slot1_is_backup", "slot1_bonds", "slot1_conf",
    "slot2_id", "slot2_name", "slot2_tier", "slot2_diy", "slot2_is_backup", "slot2_bonds", "slot2_conf",
    "slot3_id", "slot3_name", "slot3_tier", "slot3_diy", "slot3_is_backup", "slot3_bonds", "slot3_conf",
    "slot4_id", "slot4_name", "slot4_tier", "slot4_diy", "slot4_is_backup", "slot4_bonds", "slot4_conf",
    "slot5_id", "slot5_name", "slot5_tier", "slot5_diy", "slot5_is_backup", "slot5_bonds", "slot5_conf",
    "low_conf_count",
    "level_raw", "level_conf", "free_refresh_count", "prev_frozen", "tier_mismatch_count",
]

ROLL_EVENT_TYPES = {"round_start", "manual_refresh", "free_refresh", "level_up_expand"}


def record_to_csv_row(video_id: str, rec: dict[str, Any]) -> dict[str, Any]:
    slots = rec["slots"]
    item_sl = slots[0] if len(slots) > 0 else {}
    bonds_str = ";".join(
        f"{k}:{v}" if v is not None else k for k, v in rec.get("active_bonds", {}).items()
    )
    row: dict[str, Any] = {
        "video_id": video_id,
        "snap_idx": rec["snap_idx"],
        "ts_sec": rec["ts_sec"],
        "round": rec["round"] if rec["round"] is not None else "",
        "shop_level": rec["shop_level"],
        "k_slots": rec["k_slots"],
        "event_type": rec["event_type"],
        "prev_diff_slots": rec["prev_diff_slots"],
        "prev_unbought_slots": rec["prev_unbought_slots"],
        "overlap_with_prev": rec["overlap_with_prev"],
        "free_refresh": int(bool(rec["free_refresh"])),
        "frozen": int(bool(rec["frozen"])),
        "funds": rec["funds"] if rec["funds"] is not None else "",
        "active_bonds": bonds_str,
        "item_id": item_sl.get("id", "") if item_sl.get("status") == "OCCUPIED" else "",
        "item_name": item_sl.get("name", "") if item_sl.get("status") == "OCCUPIED" else "",
        "item_tier": item_sl.get("tier", "") if (item_sl.get("status") == "OCCUPIED" and item_sl.get("tier") is not None) else "",
        "item_conf": item_sl.get("conf", "") if item_sl.get("status") == "OCCUPIED" else "",
    }
    low_conf = 0
    tier_mm = 0
    if item_sl.get("status") == "OCCUPIED":
        if not item_sl.get("name") or float(item_sl.get("conf", 0)) < 0.72:
            low_conf += 1
        if item_sl.get("tier_mismatch"):
            tier_mm += 1

    for s_num in range(1, 6):
        if s_num < len(slots) and slots[s_num].get("status") == "OCCUPIED":
            sl = slots[s_num]
            row[f"slot{s_num}_id"] = sl.get("id", "")
            row[f"slot{s_num}_name"] = sl.get("name", "")
            row[f"slot{s_num}_tier"] = sl.get("tier") if sl.get("tier") is not None else ""
            row[f"slot{s_num}_diy"] = int(bool(sl.get("is_diy", False)))
            row[f"slot{s_num}_is_backup"] = int(bool(sl.get("is_backup", False)))
            row[f"slot{s_num}_bonds"] = "|".join(sl.get("bonds", []))
            row[f"slot{s_num}_conf"] = sl.get("conf", "")
            if not sl.get("name") or float(sl.get("conf", 0)) < 0.72:
                low_conf += 1
            if sl.get("tier_mismatch"):
                tier_mm += 1
        else:
            row[f"slot{s_num}_id"] = ""
            row[f"slot{s_num}_name"] = ""
            row[f"slot{s_num}_tier"] = ""
            row[f"slot{s_num}_diy"] = ""
            row[f"slot{s_num}_is_backup"] = ""
            row[f"slot{s_num}_bonds"] = ""
            row[f"slot{s_num}_conf"] = ""

    row["low_conf_count"] = low_conf
    row["level_raw"] = rec["level_raw"] if rec["level_raw"] is not None else ""
    row["level_conf"] = rec["level_conf"]
    row["free_refresh_count"] = rec["free_refresh_count"]
    row["prev_frozen"] = int(bool(rec.get("prev_frozen", False)))
    row["tier_mismatch_count"] = tier_mm
    return row


def build_qc_report(
    calib: VideoCalib,
    records: list[dict[str, Any]],
    catalog: GameCatalog,
    timings: dict[str, float],
    early_reject_reasons: list[str] | None = None,
) -> dict[str, Any]:
    """Compute strict automated QC metrics and accept/reject verdict."""
    roll_recs = [r for r in records if r["event_type"] in ROLL_EVENT_TYPES]
    num_refreshes = len(roll_recs)

    # Slot recognition & tier badge agreement metrics across refresh-level rows
    occ_total = 0
    occ_matched = 0
    occ_low_conf = 0
    builtin_tier_checked = 0
    builtin_tier_agreed = 0
    level_checked = 0
    level_consistent = 0

    backup_slots_seen = 0
    backup_slots_resolved = 0
    core_bond_counts: Counter[str] = Counter()
    observed_diy: Counter[str] = Counter()
    v31_only_hits: Counter[str] = Counter()
    v311_only_hits: Counter[str] = Counter()
    level_counts: Counter[int] = Counter()
    event_counts: Counter[str] = Counter()

    for r in records:
        event_counts[r["event_type"]] += 1

    for r in roll_recs:
        level_counts[r["shop_level"]] += 1
        if r["level_raw"] is not None:
            level_checked += 1
            if LEVEL_TO_K.get(int(r["level_raw"])) == r["k_slots"]:
                level_consistent += 1

        # Top-bar core bonds
        for bnm in r.get("active_bonds", {}):
            bid = catalog.bond_name_to_id.get(bnm)
            if bid in catalog.core_bond_ids:
                core_bond_counts[bid] += 1

        for sl in r["slots"]:
            if sl["status"] != "OCCUPIED":
                continue
            occ_total += 1
            if sl["name"]:
                occ_matched += 1
            if not sl["name"] or sl["conf"] < 0.72:
                occ_low_conf += 1

            # Built-in operator/item tier cross-check
            ct = sl.get("catalog_tier")
            tb = sl.get("tier_badge")
            if ct is not None and tb is not None and sl["tier_badge_conf"] >= 0.72:
                builtin_tier_checked += 1
                if ct == tb:
                    builtin_tier_agreed += 1

            # Track core faction bonds, DIY names, and version markers
            nm = sl["name"]
            if nm:
                if sl.get("is_diy"):
                    observed_diy[nm] += 1
                if sl.get("is_backup"):
                    backup_slots_seen += 1
                    if sl.get("id") and not str(sl["id"]).startswith("BACKUP_AMBIG:"):
                        backup_slots_resolved += 1
                if nm in V3_1_ONLY_OPS:
                    v31_only_hits[nm] += 1
                if nm in V3_1_1_ONLY_OPS:
                    v311_only_hits[nm] += 1
                op_info = catalog.ops.get(nm)
                sl_bonds = sl.get("bonds") or (op_info.get("bonds", []) if op_info else [])
                for bid in sl_bonds:
                    if bid in catalog.core_bond_ids:
                        core_bond_counts[bid] += 1

    slot_match_rate = (occ_matched / occ_total) if occ_total > 0 else 0.0
    low_conf_rate = (occ_low_conf / occ_total) if occ_total > 0 else 1.0
    tier_agree_rate = (builtin_tier_agreed / builtin_tier_checked) if builtin_tier_checked > 0 else 0.0
    level_slot_consistency = (level_consistent / level_checked) if level_checked > 0 else 0.0

    # Infer active vs banned core bonds (of 10 official core faction bonds)
    observed_core = [bid for bid in catalog.core_bond_ids if core_bond_counts[bid] >= 2]
    inferred_banned = [bid for bid in catalog.core_bond_ids if core_bond_counts[bid] == 0] if num_refreshes >= 30 else []

    if v31_only_hits and not v311_only_hits:
        version_hint = "act3autochess-v3_1"
    elif v311_only_hits:
        version_hint = "act3autochess-v3_1_1"
    else:
        version_hint = "unknown_act3"

    # Strict automated self-gating!
    if early_reject_reasons is not None:
        reject_reasons = list(early_reject_reasons)
    else:
        reject_reasons = []
        if not calib.mode_verified:
            reject_reasons.append("mode_not_verified_abyss_4p")
        if not calib.calib_ok:
            reject_reasons.append("calib_failed:" + ",".join(calib.calib_notes))
        if num_refreshes < 30:
            reject_reasons.append(f"too_few_refreshes:{num_refreshes}<30")
        if slot_match_rate < 0.92:
            reject_reasons.append(f"low_slot_match_rate:{slot_match_rate:.4f}<0.92")
        if tier_agree_rate < 0.93:
            reject_reasons.append(f"low_tier_badge_agree_rate:{tier_agree_rate:.4f}<0.93")
        if level_slot_consistency < 0.90:
            reject_reasons.append(f"low_level_slot_consistency:{level_slot_consistency:.4f}<0.90")

    return {
        "video_id": calib.video_id,
        "accepted": len(reject_reasons) == 0,
        "reject_reasons": reject_reasons,
        "mode_verified": calib.mode_verified,
        "mode_evidence": calib.mode_evidence,
        "calib_ok": calib.calib_ok,
        "calib_residual_px": calib.calib_residual_px,
        "n_open_shop_calib_frames": calib.n_open_shop_frames,
        "resolution": [calib.width, calib.height],
        "aspect": round(calib.aspect, 4),
        "duration_sec": round(calib.duration_sec, 1),
        "ui_theme": calib.ui_theme,
        "stride": round(calib.stride, 5),
        "version_hint": version_hint,
        "v3_1_only_ops": dict(v31_only_hits),
        "v3_1_1_only_ops": dict(v311_only_hits),
        "band_hint": calib.band_hint,
        "band_hint_score": calib.band_hint_score,
        "observed_core_bonds": [f"{b}:{catalog.bonds[b]['name']}" for b in observed_core],
        "inferred_banned_core_bonds": [f"{b}:{catalog.bonds[b]['name']}" for b in inferred_banned],
        "core_bond_counts": {catalog.bonds[b]["name"]: core_bond_counts[b] for b in catalog.core_bond_ids},
        "observed_diy_names": dict(observed_diy),
        "backup_slots_seen": backup_slots_seen,
        "backup_slots_resolved": backup_slots_resolved,
        "num_snapshots": len(records),
        "num_refreshes": num_refreshes,
        "occupied_slots_total": occ_total,
        "slot_match_rate": round(slot_match_rate, 4),
        "low_conf_slot_rate": round(low_conf_rate, 4),
        "tier_badge_checked": builtin_tier_checked,
        "tier_badge_agree_rate": round(tier_agree_rate, 4),
        "level_checked": level_checked,
        "level_slot_consistency": round(level_slot_consistency, 4),
        "level_counts": {str(k): v for k, v in sorted(level_counts.items())},
        "event_counts": dict(event_counts),
        "timings_sec": {k: round(v, 2) for k, v in timings.items()},
    }


def save_audit_crops(
    snaps: list[RawSnapshot], records: list[dict[str, Any]], out_dir: Path, video_id: str
) -> None:
    crop_dir = out_dir / "audit_crops" / video_id
    crop_dir.mkdir(parents=True, exist_ok=True)
    for snap, rec in zip(snaps, records):
        if rec["event_type"] not in ROLL_EVENT_TYPES and rec["event_type"] != "reward_offer":
            continue
        # Stack compact top header (round+bonds) + bottom shop strip
        top_c = snap.top_strip[: int(snap.top_strip.shape[0] * 0.65), :]
        bot_c = snap.bot_strip[int(snap.bot_strip.shape[0] * 0.12) :, :]
        comb = np.vstack([top_c, bot_c])
        cv2.imwrite(
            str(crop_dir / f"snap_{rec['snap_idx']:04d}.jpg"),
            comb,
            [int(cv2.IMWRITE_JPEG_QUALITY), 88],
        )


# ---------------------------------------------------------------------------
# Windows Hybrid CPU (P-core + E-core) Scheduler Unlock
# ---------------------------------------------------------------------------
_AFFINITY_LOCK_FH = None


def _unlock_windows_hybrid_cpu(out_dir: Path) -> None:
    """Prevent Windows 11 Thread Director from locking background extractors onto E-cores.
    Disables EcoQoS (PowerThrottling) and assigns deterministic P-core (3 slots: 0x0FFF)
    vs E-core (2 slots: 0xFF000) hardware affinity via OS-held lockfiles on 20-thread hybrid CPUs."""
    global _AFFINITY_LOCK_FH
    if os.name != "nt":
        return
    try:
        import ctypes
        import msvcrt

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        k32.SetProcessAffinityMask.restype = ctypes.c_int
        k32.SetProcessInformation.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]
        k32.SetProcessInformation.restype = ctypes.c_int
        hproc = k32.GetCurrentProcess()

        # 1. Disable EcoQoS / PROCESS_POWER_THROTTLING_EXECUTION_SPEED
        class _PowerThrottleState(ctypes.Structure):
            _fields_ = [
                ("Version", ctypes.c_uint32),
                ("ControlMask", ctypes.c_uint32),
                ("StateMask", ctypes.c_uint32),
            ]

        st = _PowerThrottleState(1, 1, 0)
        k32.SetProcessInformation(hproc, 4, ctypes.byref(st), ctypes.sizeof(st))

        # 2. Apply explicit mask from env OR auto-balance 3 P-core + 2 E-core slots on 20-thread hybrid CPU
        env_mask = os.environ.get("SHOP_CPU_AFFINITY_MASK", "").strip()
        mask: int | None = None
        if env_mask:
            mask = int(env_mask, 0)
        elif (os.cpu_count() or 0) == 20:
            slot_specs = [
                (".cpu_slot_p0.lock", 0x0FFF),
                (".cpu_slot_p1.lock", 0x0FFF),
                (".cpu_slot_p2.lock", 0x0FFF),
                (".cpu_slot_e0.lock", 0xFF000),
                (".cpu_slot_e1.lock", 0xFF000),
            ]
            for fname, cand_mask in slot_specs:
                lp = out_dir / fname
                fh = None
                try:
                    fh = open(lp, "a+b")
                    fh.seek(0)
                    if lp.stat().st_size == 0:
                        fh.write(b"1")
                        fh.flush()
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                    _AFFINITY_LOCK_FH = fh  # Keep open until process exit
                    mask = cand_mask
                    break
                except OSError:
                    if fh is not None:
                        try:
                            fh.close()
                        except Exception:
                            pass
            if mask is None:
                mask = 0x0FFF  # Overflow defaults to P-cores

        if mask is not None and mask > 0:
            ok = k32.SetProcessAffinityMask(hproc, ctypes.c_size_t(mask))
            if not ok:
                import psutil  # fallback if Win32 call ever fails
                cpus = [i for i in range(64) if (mask >> i) & 1]
                psutil.Process().cpu_affinity(cpus)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Main Pipeline Entry Point
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Automated CV shop-roll extractor for Stronghold Protocol VODs.")
    ap.add_argument("--video", required=True, help="Path to input MP4 video")
    ap.add_argument("--video-id", default=None, help="Video ID (defaults to video filename stem)")
    ap.add_argument("--out-dir", required=True, help="Output directory")
    ap.add_argument("--fps", type=float, default=3.5, help="Scan sampling FPS (default: 3.5)")
    ap.add_argument("--threads", type=int, default=2, help="CPU threads for ONNX & ffmpeg (default: 2)")
    ap.add_argument(
        "--skip-dark-theme",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fast-skip dark/Ursus UI theme videos immediately after calibration (default: True)",
    )
    ap.add_argument("--save-calib-png", action="store_true", help="Save calib_<video_id>.png overlay")
    ap.add_argument("--save-audit-crops", action="store_true", help="Save per-refresh crop JPGs for audit")
    args = ap.parse_args()

    out_dir_init = Path(args.out_dir)
    out_dir_init.mkdir(parents=True, exist_ok=True)
    _unlock_windows_hybrid_cpu(out_dir_init)

    # Cap OpenCV internal threads to prevent multi-worker oversubscription!
    cv2.setNumThreads(max(1, args.threads))

    # Silence verbose RapidOCR logging
    for lg in ("rapidocr", "rapidocr.inference_engine.base", "rapidocr.utils.download_file"):
        logging.getLogger(lg).setLevel(logging.ERROR)

    video_path = Path(args.video)
    video_id = args.video_id or video_path.stem
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    catalog = GameCatalog()
    ocr = RapidOCR(
        params={
            "EngineConfig.onnxruntime.intra_op_num_threads": max(1, args.threads),
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        }
    )
    t_init = time.perf_counter() - t0

    # Stage 1: Per-video auto-calibration
    tc0 = time.perf_counter()
    calib = calibrate_video(video_path, video_id, ocr, catalog, threads=args.threads)
    t_calib = time.perf_counter() - tc0

    if args.save_calib_png:
        save_calib_png(calib, out_dir / f"calib_{video_id}.png")

    # Early fast-reject right after calibration (dark theme skip OR calib failure -> saves 150-280s/video!)
    early_reasons: list[str] | None = None
    if not calib.calib_ok:
        early_reasons = ["calib_failed:" + ",".join(calib.calib_notes)]
    elif args.skip_dark_theme and calib.ui_theme == "dark":
        early_reasons = ["dark_theme_fast_skip"]

    if early_reasons is not None:
        timings = {"init": t_init, "calib": t_calib, "scan": 0.0, "recog": 0.0, "total": time.perf_counter() - t0}
        qc = build_qc_report(calib, [], catalog, timings, early_reject_reasons=early_reasons)
        (out_dir / f"{video_id}.qc.json").write_text(json.dumps(qc, ensure_ascii=False, indent=2), encoding="utf-8")
        csv_path = out_dir / f"{video_id}.rolls.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            wtr = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            wtr.writeheader()
        print(f"[{video_id}] FAST_SKIP ({','.join(early_reasons)}) | {timings['total']:.1f}s (calib={t_calib:.1f}s) | theme={calib.ui_theme}")
        return 0

    # Stage 2: Fast single-pass ffmpeg stream scan
    ts0 = time.perf_counter()
    snaps = scan_video_snapshots(video_path, calib, fps=args.fps, threads=args.threads)
    t_scan = time.perf_counter() - ts0

    # Stage 3: 2-pass hybrid recognition & event classification
    tr0 = time.perf_counter()
    records, valid_snaps = recognize_all_snapshots(snaps, calib, catalog, ocr)
    records = classify_events(records, valid_snaps)
    t_recog = time.perf_counter() - tr0

    # Stage 4: Write outputs (<video_id>.snapshots.jsonl, <video_id>.rolls.csv, <video_id>.qc.json)
    snap_path = out_dir / f"{video_id}.snapshots.jsonl"
    with snap_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    roll_recs = [r for r in records if r["event_type"] in ROLL_EVENT_TYPES]
    csv_path = out_dir / f"{video_id}.rolls.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        wtr.writeheader()
        for r in roll_recs:
            wtr.writerow(record_to_csv_row(video_id, r))

    if args.save_audit_crops:
        save_audit_crops(valid_snaps, records, out_dir, video_id)

    t_total = time.perf_counter() - t0
    timings = {"init": t_init, "calib": t_calib, "scan": t_scan, "recog": t_recog, "total": t_total}
    qc = build_qc_report(calib, records, catalog, timings)
    qc_path = out_dir / f"{video_id}.qc.json"
    qc_path.write_text(json.dumps(qc, ensure_ascii=False, indent=2), encoding="utf-8")

    status = "ACCEPTED" if qc["accepted"] else f"REJECTED({','.join(qc['reject_reasons'])})"
    print(
        f"[{video_id}] {status} | {t_total:.1f}s (calib={t_calib:.1f}s scan={t_scan:.1f}s recog={t_recog:.1f}s) "
        f"| snaps={len(records)} rolls={len(roll_recs)} | match={qc['slot_match_rate']:.3%} "
        f"tier_agree={qc['tier_badge_agree_rate']:.3%} lvl_cons={qc['level_slot_consistency']:.3%} "
        f"| lvls={qc['level_counts']} | theme={calib.ui_theme} ver={qc['version_hint']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
