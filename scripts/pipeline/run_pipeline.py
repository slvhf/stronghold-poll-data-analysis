#!/usr/bin/env python3
"""
Unattended, resumable, parallel streaming producer-consumer orchestrator for
extracting Arknights Stronghold Protocol (v3_1_1 / 2.8.01) 4-player Abyss
shop-roll records from Bilibili VODs.

Features:
- SQLite (WAL) resumable state tracking across crashes / restarts:
  pending -> downloading -> downloaded -> extracting ->
  done_accepted | done_rejected | failed_dl | failed_extract
- Consumes pre-existing local videos in `videos/` first (never deletes them).
- Bounded temporary disk queue (`--max-queued-videos`) so peak disk usage stays
  small (<1.5 GB) across 100-200+ videos, auto-deleting temp `.mp4` files after
  extraction unless `--keep-videos` is set.
- Direct Bilibili download via yt-dlp with proxy env vars stripped and `--proxy ""`
  (defaults to `30032/30033/bv[height>=360][height<=720]/bv` because local ffmpeg
  benchmark showed 480p AVC `30032` decodes ~1.66x faster than HEVC `30033`).
- Concise 1-line live progress ticker + atomic `progress.json`.
- Clean auto-stop once `total_accepted_refreshes >= --target-refreshes`.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import queue
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent

# Empirically benchmarked on this Windows host (120s 480p @ fps=3.5 rawvideo pipe):
#   AVC 30032 (avc1): 1.257s (2t) / 0.521s (4t)
#   HEVC 30033 (hvc1): 2.090s (2t) / 0.825s (4t) -> ~1.66x slower decode
# Therefore prefer 30032 (AVC 480p) then 30033 (HEVC 480p) then bounded fallback.
DEFAULT_YT_FORMAT = "30032/30033/bv[height>=360][height<=720]/bv"
DEFAULT_YT_FORMAT_720P = "30066/30064/bv[height<=720][height>=700]/bv[height<=720]"

VIDEO_EXTS = (".mp4", ".mkv", ".webm", ".flv", ".mov", ".m4v")
TERMINAL_STATES = (
    "done_accepted",
    "done_rejected",
    "done_skipped_bad_uploader",
    "failed_dl",
    "failed_extract",
)
BUDGET_TERMINAL_STATES = ("done_accepted", "done_rejected", "failed_dl", "failed_extract")
DONE_STATES = ("done_accepted", "done_rejected", "done_skipped_bad_uploader")


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def safe_filename(stem: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(stem).strip())
    return cleaned or "video"


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{threading.get_ident()}")
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def make_clean_bilibili_env() -> dict[str, str]:
    """Strip proxy variables so Bilibili downloads go direct without local proxy interference."""
    blocked = {"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "FTP_PROXY", "NO_PROXY"}
    env = {k: v for k, v in os.environ.items() if k.upper() not in blocked}
    env["NO_PROXY"] = "*"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env


def make_extractor_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env


def is_path_inside(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return False
    if isinstance(val, (int, float)):
        return bool(val)
    return str(val).strip().lower() in ("1", "true", "yes", "y", "t")


def is_valid_uploader_key(uploader: str | None) -> bool:
    s = str(uploader or "").strip()
    return bool(s) and s.lower() not in ("unknown", "none", "null", "n/a", "nan")


def format_qc_resolution(qc: dict[str, Any] | None) -> str:
    if not isinstance(qc, dict):
        return ""
    res = qc.get("resolution")
    if isinstance(res, (list, tuple)) and len(res) >= 2:
        try:
            w = int(round(float(res[0])))
            h = int(round(float(res[1])))
            if w > 0 and h > 0:
                return f"{w}x{h}"
        except (TypeError, ValueError):
            pass
    elif isinstance(res, str) and "x" in res.lower():
        return res.strip().lower()
    return ""


def qc_video_height(qc: dict[str, Any] | None, fallback_res: str | None = None) -> int:
    if isinstance(qc, dict):
        res = qc.get("resolution")
        if isinstance(res, (list, tuple)) and len(res) >= 2:
            try:
                return int(round(float(res[1])))
            except (TypeError, ValueError):
                pass
        elif isinstance(res, str) and "x" in res.lower():
            try:
                return int(res.lower().split("x", 1)[1].strip())
            except (TypeError, ValueError):
                pass
    if fallback_res and "x" in str(fallback_res).lower():
        try:
            return int(str(fallback_res).lower().split("x", 1)[1].strip())
        except (TypeError, ValueError):
            pass
    return 0


def parse_reject_reasons(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(x) for x in raw if str(x).strip()]
    s = str(raw).strip()
    if not s:
        return []
    if s.startswith("["):
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                return [str(x) for x in parsed if str(x).strip()]
        except json.JSONDecodeError:
            pass
    return [s]


def is_720p_retryable_qc(qc: dict[str, Any] | None, reject_reasons: list[str]) -> tuple[bool, str]:
    """Determine whether a 480p rejection should be retried once at 720p with --no-skip-dark-theme.

    Matches:
    1) Rejected ONLY because `dark_theme_fast_skip`.
    2) Rejected for `low_slot_match_rate` (optionally alongside tier/level OCR consistency
       drops) when `calib_ok == True`, `mode_verified == True`, and `num_refreshes >= 30`,
       with zero non-resolution blockers (`calib_failed`, `mode_not_verified`, `too_few_refreshes`).
    """
    rr = [str(x).strip() for x in (reject_reasons or []) if str(x).strip()]
    if not rr:
        return False, ""

    if any("dark_theme_fast_skip" in r for r in rr):
        non_dark = [r for r in rr if "dark_theme_fast_skip" not in r]
        if not non_dark:
            return True, "dark_theme_fast_skip"
        return False, ""

    has_low_match = any("low_slot_match_rate" in r for r in rr)
    if not has_low_match:
        return False, ""

    if not isinstance(qc, dict) or not qc:
        return False, ""
    calib_ok = bool(qc.get("calib_ok", False))
    mode_ok = bool(qc.get("mode_verified", False))
    try:
        num_refreshes = int(qc.get("num_refreshes", 0) or 0)
    except (TypeError, ValueError):
        num_refreshes = 0
    if not (calib_ok and mode_ok and num_refreshes >= 30):
        return False, ""

    allowed_prefixes = (
        "low_slot_match_rate",
        "low_tier_badge_agree_rate",
        "low_level_slot_consistency",
    )
    if all(any(r.startswith(p) for p in allowed_prefixes) for r in rr):
        return True, "low_slot_match_rate"
    return False, ""


def should_route_uploader_to_720p(profile: dict[str, Any] | None) -> bool:
    """Uploader theme continuity rule: go straight to 720p + --no-skip-dark-theme when
    uploader has dark_cnt >= 1, OR (ok_720_cnt >= 1 and light_ok_cnt == 0), OR
    (low_match_480_cnt >= 1 and light_ok_cnt == 0)."""
    if not profile:
        return False
    dark_cnt = int(profile.get("dark_cnt", 0) or 0)
    ok_720_cnt = int(profile.get("ok_720_cnt", 0) or 0)
    light_ok_cnt = int(profile.get("light_ok_cnt", 0) or 0)
    low_match_480_cnt = int(profile.get("low_match_480_cnt", 0) or 0)
    if dark_cnt >= 1:
        return True
    if ok_720_cnt >= 1 and light_ok_cnt == 0:
        return True
    if low_match_480_cnt >= 1 and light_ok_cnt == 0:
        return True
    return False


def should_skip_bad_uploader(profile: dict[str, Any] | None) -> bool:
    """Skip remaining videos of uploaders with >=3 calibration failures and 0 accepted matches."""
    if not profile:
        return False
    calib_fail_cnt = int(profile.get("calib_fail_cnt", 0) or 0)
    ok_total = int(profile.get("light_ok_cnt", 0) or 0) + int(profile.get("ok_720_cnt", 0) or 0)
    return calib_fail_cnt >= 3 and ok_total == 0


def normalize_manifest_entry(raw: dict[str, Any], rank_idx: int) -> dict[str, Any]:
    """Support both prompt schema (`video_id`, `part_title`, `band_hint`) and
    `discover_vods.py` schema (`match_id`, `part_name`, `band_hint_id`/`band_hint_name`)."""
    bvid = str(raw.get("bvid") or "").strip()
    page_raw = raw.get("page")
    try:
        page = int(page_raw) if page_raw not in (None, "") else 1
    except (TypeError, ValueError):
        page = 1
    total_pages_raw = raw.get("total_pages")
    try:
        total_pages = int(total_pages_raw) if total_pages_raw not in (None, "") else (page if page > 1 else 1)
    except (TypeError, ValueError):
        total_pages = 1

    video_id = str(raw.get("video_id") or raw.get("match_id") or "").strip()
    if not video_id:
        if bvid:
            video_id = f"{bvid}_p{page:02d}" if total_pages > 1 or page > 1 else bvid
        else:
            video_id = f"vid_{rank_idx:05d}"

    url = str(raw.get("url") or "").strip()
    if not url and bvid:
        url = f"https://www.bilibili.com/video/{bvid}"
        if page > 1 or total_pages > 1:
            url = f"{url}?p={page}"

    part_title = str(raw.get("part_title") or raw.get("part_name") or "").strip()
    band_hint_id = str(raw.get("band_hint_id") or raw.get("band_hint") or "").strip()
    band_hint_name = str(raw.get("band_hint_name") or raw.get("band_hint") or band_hint_id).strip()
    band_modifies_shop = parse_bool(raw.get("band_modifies_shop", False))

    try:
        manifest_rank = int(raw.get("manifest_rank") or rank_idx)
    except (TypeError, ValueError):
        manifest_rank = rank_idx

    try:
        pubdate = int(raw.get("pubdate") or 0)
    except (TypeError, ValueError):
        pubdate = 0

    try:
        duration_sec = float(raw.get("duration_sec") or 0.0)
    except (TypeError, ValueError):
        duration_sec = 0.0

    local_path = str(raw.get("local_path") or "").strip()

    merged = dict(raw)
    merged["video_id"] = video_id
    merged.setdefault("match_id", video_id)
    merged["bvid"] = bvid
    merged["page"] = page
    merged["url"] = url
    merged["uploader"] = str(raw.get("uploader") or "").strip()
    merged["title"] = str(raw.get("title") or "").strip()
    merged["part_title"] = part_title
    merged.setdefault("part_name", part_title)
    merged["upload_date"] = str(raw.get("upload_date") or "").strip()
    merged["pubdate"] = pubdate
    merged["duration_sec"] = duration_sec
    merged["band_hint"] = band_hint_id or band_hint_name
    merged["band_hint_id"] = band_hint_id
    merged["band_hint_name"] = band_hint_name
    merged["band_modifies_shop"] = band_modifies_shop
    merged["local_path"] = local_path or None
    merged["manifest_rank"] = manifest_rank
    return merged


def resolve_existing_local_video(
    entry: dict[str, Any],
    videos_dirs: list[Path],
    tmp_videos_dir: Path,
) -> Path | None:
    """Locate a pre-existing (non-temp) video matching this manifest entry."""
    candidates: list[Path] = []
    lp = entry.get("local_path")
    if lp:
        candidates.append(Path(str(lp)))

    video_id = entry["video_id"]
    bvid = entry.get("bvid") or ""
    page = int(entry.get("page") or 1)
    total_pages = int(entry.get("total_pages") or 1)

    stems: list[str] = [video_id]
    if bvid:
        stems.append(f"{bvid}_p{page:02d}")
        stems.append(f"{bvid}_p{page}")
        if page == 1 and total_pages <= 1:
            stems.append(bvid)
        elif page == 1:
            stems.append(bvid)

    seen_stems: set[str] = set()
    uniq_stems: list[str] = []
    for s in stems:
        if s and s not in seen_stems:
            seen_stems.add(s)
            uniq_stems.append(s)

    for vdir in videos_dirs:
        if not vdir or not vdir.exists():
            continue
        for stem in uniq_stems:
            for ext in VIDEO_EXTS:
                candidates.append(vdir / f"{stem}{ext}")

    for cand in candidates:
        try:
            if cand.exists() and cand.is_file() and cand.stat().st_size > 0:
                if not is_path_inside(cand, tmp_videos_dir):
                    return cand.resolve()
        except OSError:
            continue
    return None


def cleanup_temp_files_for_id(tmp_videos_dir: Path, video_id: str) -> None:
    """Remove any leftover temp/partial files for `video_id` strictly inside `tmp_videos_dir`."""
    if not tmp_videos_dir.exists():
        return
    prefix = safe_filename(video_id)
    for p in tmp_videos_dir.glob(f"{prefix}.*"):
        if p.is_file() and is_path_inside(p, tmp_videos_dir):
            try:
                p.unlink()
            except OSError:
                pass


def safe_unlink_temp_video(video_path: str | Path | None, is_temp_video: bool, tmp_videos_dir: Path) -> bool:
    """Unlink a temporary downloaded video ONLY if `is_temp_video` is True AND path is inside `tmp_videos_dir`."""
    if not is_temp_video or not video_path:
        return False
    p = Path(video_path)
    if not is_path_inside(p, tmp_videos_dir):
        return False
    try:
        if p.exists() and p.is_file():
            p.unlink()
            return True
    except OSError:
        pass
    return False


class DiskSlotLimiter:
    """Thread-safe bounded slot limiter for `tmp_videos/` with interruptible acquire."""

    def __init__(self, max_slots: int, initial_in_use: int = 0) -> None:
        self.max_slots = max(1, int(max_slots))
        self._in_use = max(0, int(initial_in_use))
        self._cond = threading.Condition()

    def acquire(self, stop_event: threading.Event, poll_sec: float = 0.25) -> bool:
        with self._cond:
            while self._in_use >= self.max_slots:
                if stop_event.is_set():
                    return False
                self._cond.wait(timeout=poll_sec)
            if stop_event.is_set():
                return False
            self._in_use += 1
            return True

    def release(self) -> None:
        with self._cond:
            if self._in_use > 0:
                self._in_use -= 1
            self._cond.notify_all()

    def notify_all(self) -> None:
        with self._cond:
            self._cond.notify_all()

    @property
    def in_use(self) -> int:
        with self._cond:
            return self._in_use


class StateDB:
    """Thread-safe SQLite WAL state store for resumable pipeline execution."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(db_path), timeout=30.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute("PRAGMA busy_timeout=15000;")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS videos (
                    video_id TEXT PRIMARY KEY,
                    manifest_rank INTEGER DEFAULT 0,
                    bvid TEXT,
                    page INTEGER DEFAULT 1,
                    url TEXT,
                    uploader TEXT,
                    title TEXT,
                    part_title TEXT,
                    upload_date TEXT,
                    pubdate INTEGER DEFAULT 0,
                    duration_sec REAL DEFAULT 0.0,
                    band_hint TEXT,
                    band_hint_name TEXT,
                    band_modifies_shop INTEGER DEFAULT 0,
                    source_kind TEXT DEFAULT 'remote',
                    local_path TEXT,
                    is_temp_video INTEGER DEFAULT 0,
                    state TEXT NOT NULL DEFAULT 'pending',
                    num_refreshes INTEGER DEFAULT 0,
                    num_card_draws INTEGER DEFAULT 0,
                    dl_elapsed_sec REAL DEFAULT 0.0,
                    extract_elapsed_sec REAL DEFAULT 0.0,
                    elapsed_sec REAL DEFAULT 0.0,
                    reject_reasons TEXT,
                    error TEXT,
                    manifest_json TEXT,
                    created_at TEXT,
                    updated_at TEXT,
                    force_720p INTEGER DEFAULT 0,
                    retry_720_done INTEGER DEFAULT 0,
                    dl_profile TEXT DEFAULT '480p',
                    ui_theme TEXT,
                    video_resolution TEXT
                );
                """
            )
            # Backward-compatible migrations for existing state.sqlite databases
            existing_cols = {
                r["name"] for r in cur.execute("PRAGMA table_info(videos)").fetchall()
            }
            migrations = [
                ("force_720p", "INTEGER DEFAULT 0"),
                ("retry_720_done", "INTEGER DEFAULT 0"),
                ("dl_profile", "TEXT DEFAULT '480p'"),
                ("ui_theme", "TEXT"),
                ("video_resolution", "TEXT"),
            ]
            for col_name, col_def in migrations:
                if col_name not in existing_cols:
                    cur.execute(f"ALTER TABLE videos ADD COLUMN {col_name} {col_def};")

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS uploader_profiles (
                    uploader TEXT PRIMARY KEY,
                    light_ok_cnt INTEGER DEFAULT 0,
                    dark_cnt INTEGER DEFAULT 0,
                    calib_fail_cnt INTEGER DEFAULT 0,
                    low_match_480_cnt INTEGER DEFAULT 0,
                    ok_720_cnt INTEGER DEFAULT 0,
                    last_theme TEXT DEFAULT 'unknown',
                    updated_at TEXT
                );
                """
            )
            cur.execute("CREATE INDEX IF NOT EXISTS idx_videos_state ON videos(state);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_videos_rank ON videos(manifest_rank);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_videos_uploader ON videos(uploader);")
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.commit()
                self._conn.close()
            except Exception:
                pass

    def sync_manifest_and_recover(
        self,
        entries: list[dict[str, Any]],
        videos_dirs: list[Path],
        tmp_videos_dir: Path,
        retry_failed: bool = False,
    ) -> dict[str, int]:
        """Insert new manifest entries, recover unclean states from prior runs,
        and map pre-existing local pilot videos directly to `downloaded`."""
        now = utc_now_iso()
        stats = {
            "inserted": 0,
            "recovered_downloading": 0,
            "recovered_extracting": 0,
            "recovered_missing_downloaded": 0,
            "retried_failed": 0,
            "local_pilots_ready": 0,
        }
        with self._lock:
            cur = self._conn.cursor()

            # 1. Recover interrupted in-flight states from previous run
            rows = cur.execute(
                "SELECT video_id, state, local_path, is_temp_video, source_kind FROM videos "
                "WHERE state IN ('downloading', 'extracting', 'downloaded', 'failed_dl', 'failed_extract')"
            ).fetchall()
            for r in rows:
                vid = r["video_id"]
                st = r["state"]
                lp = r["local_path"]
                is_tmp = bool(r["is_temp_video"])
                exists = bool(lp and Path(lp).exists() and Path(lp).stat().st_size > 0)

                if st == "downloading":
                    cleanup_temp_files_for_id(tmp_videos_dir, vid)
                    cur.execute(
                        "UPDATE videos SET state='pending', local_path=NULL, is_temp_video=0, updated_at=? WHERE video_id=?",
                        (now, vid),
                    )
                    stats["recovered_downloading"] += 1
                elif st == "extracting":
                    if exists:
                        cur.execute(
                            "UPDATE videos SET state='downloaded', updated_at=? WHERE video_id=?",
                            (now, vid),
                        )
                    else:
                        if is_tmp:
                            cleanup_temp_files_for_id(tmp_videos_dir, vid)
                        cur.execute(
                            "UPDATE videos SET state='pending', local_path=NULL, is_temp_video=0, updated_at=? WHERE video_id=?",
                            (now, vid),
                        )
                    stats["recovered_extracting"] += 1
                elif st == "downloaded":
                    if not exists:
                        if is_tmp:
                            cleanup_temp_files_for_id(tmp_videos_dir, vid)
                        cur.execute(
                            "UPDATE videos SET state='pending', local_path=NULL, is_temp_video=0, updated_at=? WHERE video_id=?",
                            (now, vid),
                        )
                        stats["recovered_missing_downloaded"] += 1
                elif st in ("failed_dl", "failed_extract") and retry_failed:
                    if is_tmp:
                        cleanup_temp_files_for_id(tmp_videos_dir, vid)
                    cur.execute(
                        "UPDATE videos SET state='pending', local_path=NULL, is_temp_video=0, error=NULL, updated_at=? WHERE video_id=?",
                        (now, vid),
                    )
                    stats["retried_failed"] += 1

            # 2. Upsert manifest entries without clobbering completed/active progress
            existing_map = {
                r["video_id"]: dict(r)
                for r in cur.execute(
                    "SELECT video_id, state, local_path, source_kind, COALESCE(force_720p, 0) AS force_720p FROM videos"
                ).fetchall()
            }

            for entry in entries:
                vid = entry["video_id"]
                existing_local = resolve_existing_local_video(entry, videos_dirs, tmp_videos_dir)
                manifest_json = json.dumps(entry, ensure_ascii=False)

                if vid not in existing_map:
                    if existing_local is not None:
                        state = "downloaded"
                        source_kind = "local_pilot"
                        local_path = str(existing_local)
                        is_tmp = 0
                        dl_profile = "local"
                        stats["local_pilots_ready"] += 1
                    else:
                        state = "pending"
                        source_kind = "remote"
                        local_path = None
                        is_tmp = 0
                        dl_profile = "480p"
                    cur.execute(
                        """
                        INSERT INTO videos (
                            video_id, manifest_rank, bvid, page, url, uploader, title, part_title,
                            upload_date, pubdate, duration_sec, band_hint, band_hint_name,
                            band_modifies_shop, source_kind, local_path, is_temp_video, state,
                            manifest_json, created_at, updated_at, dl_profile
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            vid,
                            entry["manifest_rank"],
                            entry["bvid"],
                            entry["page"],
                            entry["url"],
                            entry["uploader"],
                            entry["title"],
                            entry["part_title"],
                            entry["upload_date"],
                            entry["pubdate"],
                            entry["duration_sec"],
                            entry["band_hint"],
                            entry["band_hint_name"],
                            1 if entry["band_modifies_shop"] else 0,
                            source_kind,
                            local_path,
                            is_tmp,
                            state,
                            manifest_json,
                            now,
                            now,
                            dl_profile,
                        ),
                    )
                    stats["inserted"] += 1
                else:
                    # Keep state intact; refresh manifest_json & rank; upgrade pending->downloaded
                    # ONLY if force_720p == 0 (never revert a 720p retry back to an old 480p local pilot!)
                    cur_row = existing_map[vid]
                    if (
                        cur_row["state"] == "pending"
                        and not bool(cur_row.get("force_720p", 0))
                        and existing_local is not None
                    ):
                        cur.execute(
                            """
                            UPDATE videos
                            SET state='downloaded', source_kind='local_pilot', local_path=?, is_temp_video=0,
                                dl_profile='local', manifest_rank=?, manifest_json=?, updated_at=?
                            WHERE video_id=?
                            """,
                            (str(existing_local), entry["manifest_rank"], manifest_json, now, vid),
                        )
                        stats["local_pilots_ready"] += 1
                    else:
                        cur.execute(
                            "UPDATE videos SET manifest_rank=?, manifest_json=?, updated_at=? WHERE video_id=?",
                            (entry["manifest_rank"], manifest_json, now, vid),
                        )

            self._conn.commit()
        return stats

    def seed_uploader_profiles(self, extracted_dir: Path) -> dict[str, int]:
        """Idempotently rebuild `uploader_profiles` from existing `videos` rows + `extracted/*.qc.json`."""
        now = utc_now_iso()
        profiles: dict[str, dict[str, Any]] = {}

        def _get_bucket(up: str) -> dict[str, Any]:
            b = profiles.get(up)
            if b is None:
                b = {
                    "uploader": up,
                    "light_ok_cnt": 0,
                    "dark_cnt": 0,
                    "calib_fail_cnt": 0,
                    "low_match_480_cnt": 0,
                    "ok_720_cnt": 0,
                    "last_theme": "unknown",
                }
                profiles[up] = b
            return b

        with self._lock:
            cur = self._conn.cursor()
            rows = cur.execute(
                """
                SELECT video_id, uploader, state, reject_reasons, dl_profile, ui_theme,
                       video_resolution, COALESCE(force_720p, 0) AS force_720p
                FROM videos
                WHERE state IN ('done_accepted', 'done_rejected')
                   OR (state = 'pending' AND COALESCE(force_720p, 0) = 1)
                ORDER BY COALESCE(updated_at, '') ASC, video_id ASC
                """
            ).fetchall()

            for r in rows:
                up = str(r["uploader"] or "").strip()
                if not is_valid_uploader_key(up):
                    continue
                vid = r["video_id"]
                st = r["state"]
                qc_path = extracted_dir / f"{vid}.qc.json"
                qc: dict[str, Any] = {}
                if qc_path.exists():
                    try:
                        qc = json.loads(qc_path.read_text(encoding="utf-8"))
                    except Exception:
                        qc = {}

                # For pending force_720p rows, only incorporate if prior 480p qc.json exists
                if st == "pending" and not qc:
                    continue

                b = _get_bucket(up)
                theme = str(qc.get("ui_theme") or r["ui_theme"] or "unknown").strip().lower()
                if theme in ("light", "dark"):
                    b["last_theme"] = theme

                h = qc_video_height(qc, r["video_resolution"])
                if h == 0 and str(r["dl_profile"] or "") == "720p":
                    h = 720

                rr = parse_reject_reasons(qc.get("reject_reasons") if qc else r["reject_reasons"])
                rr_str = " ".join(rr)

                if st == "done_accepted":
                    if h >= 700:
                        b["ok_720_cnt"] += 1
                    else:
                        b["light_ok_cnt"] += 1
                    if theme == "dark":
                        b["dark_cnt"] += 1
                else:
                    has_dark = ("dark_theme_fast_skip" in rr_str) or (theme == "dark")
                    calib_ok = bool(qc.get("calib_ok", "calib_failed" not in rr_str))
                    has_calib_fail = ("calib_failed" in rr_str) or (bool(qc) and not calib_ok)
                    has_low_match = "low_slot_match_rate" in rr_str
                    if has_dark:
                        b["dark_cnt"] += 1
                    elif has_calib_fail:
                        b["calib_fail_cnt"] += 1
                    elif has_low_match and calib_ok and h < 700:
                        b["low_match_480_cnt"] += 1

            cur.execute("DELETE FROM uploader_profiles;")
            for b in profiles.values():
                cur.execute(
                    """
                    INSERT INTO uploader_profiles (
                        uploader, light_ok_cnt, dark_cnt, calib_fail_cnt,
                        low_match_480_cnt, ok_720_cnt, last_theme, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        b["uploader"],
                        b["light_ok_cnt"],
                        b["dark_cnt"],
                        b["calib_fail_cnt"],
                        b["low_match_480_cnt"],
                        b["ok_720_cnt"],
                        b["last_theme"],
                        now,
                    ),
                )
            self._conn.commit()

        dark_ups = sum(1 for b in profiles.values() if should_route_uploader_to_720p(b))
        bad_ups = sum(1 for b in profiles.values() if should_skip_bad_uploader(b))
        return {
            "uploaders": len(profiles),
            "route_720p_uploaders": dark_ups,
            "bad_uploaders": bad_ups,
        }

    def get_uploader_profile(self, uploader: str | None) -> dict[str, Any] | None:
        up = str(uploader or "").strip()
        if not is_valid_uploader_key(up):
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM uploader_profiles WHERE uploader = ?",
                (up,),
            ).fetchone()
            return dict(row) if row is not None else None

    def record_uploader_outcome(
        self,
        uploader: str | None,
        *,
        accepted: bool,
        qc: dict[str, Any],
        reject_reasons: list[str],
        used_720p: bool,
    ) -> dict[str, Any] | None:
        """Increment `uploader_profiles` live after a video finishes extraction."""
        up = str(uploader or "").strip()
        if not is_valid_uploader_key(up):
            return None

        theme = str(qc.get("ui_theme") or "unknown").strip().lower()
        h = qc_video_height(qc)
        if h == 0 and used_720p:
            h = 720
        rr = [str(x) for x in (reject_reasons or [])]
        rr_str = " ".join(rr)

        d_light = 0
        d_dark = 0
        d_calib = 0
        d_low480 = 0
        d_ok720 = 0

        if accepted:
            if used_720p or h >= 700:
                d_ok720 = 1
            else:
                d_light = 1
            if theme == "dark":
                d_dark = 1
        else:
            has_dark = ("dark_theme_fast_skip" in rr_str) or (theme == "dark")
            calib_ok = bool(qc.get("calib_ok", "calib_failed" not in rr_str))
            has_calib_fail = ("calib_failed" in rr_str) or (bool(qc) and not calib_ok)
            has_low_match = "low_slot_match_rate" in rr_str
            if has_dark:
                d_dark = 1
            elif has_calib_fail:
                d_calib = 1
            elif has_low_match and calib_ok and (not used_720p) and h < 700:
                d_low480 = 1

        now = utc_now_iso()
        with self._lock:
            cur = self._conn.cursor()
            row = cur.execute(
                "SELECT * FROM uploader_profiles WHERE uploader = ?",
                (up,),
            ).fetchone()
            if row is None:
                last_theme = theme if theme in ("light", "dark") else "unknown"
                cur.execute(
                    """
                    INSERT INTO uploader_profiles (
                        uploader, light_ok_cnt, dark_cnt, calib_fail_cnt,
                        low_match_480_cnt, ok_720_cnt, last_theme, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (up, d_light, d_dark, d_calib, d_low480, d_ok720, last_theme, now),
                )
            else:
                last_theme = theme if theme in ("light", "dark") else (row["last_theme"] or "unknown")
                cur.execute(
                    """
                    UPDATE uploader_profiles
                    SET light_ok_cnt = light_ok_cnt + ?,
                        dark_cnt = dark_cnt + ?,
                        calib_fail_cnt = calib_fail_cnt + ?,
                        low_match_480_cnt = low_match_480_cnt + ?,
                        ok_720_cnt = ok_720_cnt + ?,
                        last_theme = ?,
                        updated_at = ?
                    WHERE uploader = ?
                    """,
                    (d_light, d_dark, d_calib, d_low480, d_ok720, last_theme, now, up),
                )
            self._conn.commit()
            updated = cur.execute(
                "SELECT * FROM uploader_profiles WHERE uploader = ?",
                (up,),
            ).fetchone()
            return dict(updated) if updated is not None else None

    def reset_dark_and_low_match_for_720p(self, extracted_dir: Path) -> dict[str, int]:
        """Reset previously rejected `dark_theme_fast_skip` or calib-ok `low_slot_match_rate`
        480p videos back to `pending` with `force_720p=1` (one-time rescue)."""
        now = utc_now_iso()
        stats = {"reset_dark": 0, "reset_low_match": 0, "reset_total": 0}
        with self._lock:
            cur = self._conn.cursor()
            rows = cur.execute(
                """
                SELECT video_id, url, reject_reasons, dl_profile, video_resolution,
                       COALESCE(retry_720_done, 0) AS retry_720_done
                FROM videos
                WHERE state = 'done_rejected' AND COALESCE(retry_720_done, 0) = 0
                """
            ).fetchall()
            for r in rows:
                if not str(r["url"] or "").strip():
                    continue
                if str(r["dl_profile"] or "") == "720p":
                    continue
                vid = r["video_id"]
                qc_path = extracted_dir / f"{vid}.qc.json"
                qc: dict[str, Any] = {}
                if qc_path.exists():
                    try:
                        qc = json.loads(qc_path.read_text(encoding="utf-8"))
                    except Exception:
                        qc = {}
                if qc_video_height(qc, r["video_resolution"]) >= 700:
                    continue

                rr = parse_reject_reasons(qc.get("reject_reasons") if qc else r["reject_reasons"])
                if qc:
                    retryable, reason = is_720p_retryable_qc(qc, rr)
                else:
                    # Fallback if qc.json absent (e.g. synthetic DB): rescue dark_theme_fast_skip
                    if any("dark_theme_fast_skip" in x for x in rr):
                        retryable, reason = True, "dark_theme_fast_skip"
                    else:
                        retryable, reason = False, ""

                if not retryable:
                    continue

                cur.execute(
                    """
                    UPDATE videos
                    SET state = 'pending',
                        source_kind = 'remote',
                        local_path = NULL,
                        is_temp_video = 0,
                        force_720p = 1,
                        dl_profile = '720p',
                        error = NULL,
                        updated_at = ?
                    WHERE video_id = ?
                    """,
                    (now, vid),
                )
                if reason == "dark_theme_fast_skip":
                    stats["reset_dark"] += 1
                else:
                    stats["reset_low_match"] += 1
                stats["reset_total"] += 1
            self._conn.commit()
        return stats

    def skip_known_bad_uploaders(self) -> int:
        """Mark remaining non-forced pending videos from bad uploaders (`calib_fail_cnt >= 3`
        and `light_ok_cnt + ok_720_cnt == 0`) as `done_skipped_bad_uploader`."""
        now = utc_now_iso()
        skipped = 0
        with self._lock:
            cur = self._conn.cursor()
            bad_ups = {
                r["uploader"]
                for r in cur.execute(
                    """
                    SELECT uploader FROM uploader_profiles
                    WHERE calib_fail_cnt >= 3 AND (light_ok_cnt + ok_720_cnt) = 0
                    """
                ).fetchall()
                if is_valid_uploader_key(r["uploader"])
            }
            if not bad_ups:
                return 0
            pending_rows = cur.execute(
                """
                SELECT video_id, uploader FROM videos
                WHERE state = 'pending' AND COALESCE(force_720p, 0) = 0
                """
            ).fetchall()
            reason_json = json.dumps(["skipped_bad_uploader:calib_fail>=3"], ensure_ascii=False)
            for r in pending_rows:
                up = str(r["uploader"] or "").strip()
                if up in bad_ups:
                    cur.execute(
                        """
                        UPDATE videos
                        SET state = 'done_skipped_bad_uploader',
                            reject_reasons = ?,
                            error = NULL,
                            updated_at = ?
                        WHERE video_id = ?
                        """,
                        (reason_json, now, r["video_id"]),
                    )
                    skipped += 1
            self._conn.commit()
        return skipped

    def get_work_plan(self, max_videos: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Return `(ready_downloaded_rows, pending_remote_rows)` capped so total
        terminal + scheduled videos <= max_videos (when max_videos > 0).
        Pre-existing `local_pilot` videos are always prioritized first."""
        with self._lock:
            cur = self._conn.cursor()
            terminal_cnt = cur.execute(
                "SELECT COUNT(*) FROM videos WHERE state IN ('done_accepted','done_rejected','failed_dl','failed_extract')"
            ).fetchone()[0]

            if max_videos > 0:
                budget = max(0, max_videos - int(terminal_cnt))
            else:
                budget = 10**9

            if budget == 0:
                return [], []

            ready_rows = [
                dict(r)
                for r in cur.execute(
                    """
                    SELECT * FROM videos
                    WHERE state = 'downloaded'
                    ORDER BY
                        CASE WHEN source_kind = 'local_pilot' THEN 0 ELSE 1 END,
                        manifest_rank ASC,
                        video_id ASC
                    """
                ).fetchall()
            ]
            pending_rows = [
                dict(r)
                for r in cur.execute(
                    """
                    SELECT * FROM videos
                    WHERE state = 'pending'
                    ORDER BY manifest_rank ASC, video_id ASC
                    """
                ).fetchall()
            ]

            selected_ready = ready_rows[:budget]
            rem = max(0, budget - len(selected_ready))
            selected_pending = pending_rows[:rem]
            return selected_ready, selected_pending

    def update_state(
        self,
        video_id: str,
        state: str,
        *,
        source_kind: str | None = None,
        local_path: str | None = None,
        set_local_path: bool = False,
        is_temp_video: int | None = None,
        num_refreshes: int | None = None,
        num_card_draws: int | None = None,
        dl_elapsed_sec: float | None = None,
        extract_elapsed_sec: float | None = None,
        elapsed_sec: float | None = None,
        reject_reasons: list[str] | None = None,
        error: str | None = None,
        clear_error: bool = False,
        force_720p: int | None = None,
        retry_720_done: int | None = None,
        dl_profile: str | None = None,
        ui_theme: str | None = None,
        video_resolution: str | None = None,
    ) -> None:
        fields = ["state = ?", "updated_at = ?"]
        params: list[Any] = [state, utc_now_iso()]

        if source_kind is not None:
            fields.append("source_kind = ?")
            params.append(source_kind)
        if set_local_path:
            fields.append("local_path = ?")
            params.append(local_path)
        if is_temp_video is not None:
            fields.append("is_temp_video = ?")
            params.append(int(is_temp_video))
        if num_refreshes is not None:
            fields.append("num_refreshes = ?")
            params.append(int(num_refreshes))
        if num_card_draws is not None:
            fields.append("num_card_draws = ?")
            params.append(int(num_card_draws))
        if dl_elapsed_sec is not None:
            fields.append("dl_elapsed_sec = ?")
            params.append(float(dl_elapsed_sec))
        if extract_elapsed_sec is not None:
            fields.append("extract_elapsed_sec = ?")
            params.append(float(extract_elapsed_sec))
        if elapsed_sec is not None:
            fields.append("elapsed_sec = ?")
            params.append(float(elapsed_sec))
        if reject_reasons is not None:
            fields.append("reject_reasons = ?")
            params.append(json.dumps(reject_reasons, ensure_ascii=False))
        if error is not None:
            fields.append("error = ?")
            params.append(str(error)[:2000])
        elif clear_error:
            fields.append("error = NULL")
        if force_720p is not None:
            fields.append("force_720p = ?")
            params.append(int(force_720p))
        if retry_720_done is not None:
            fields.append("retry_720_done = ?")
            params.append(int(retry_720_done))
        if dl_profile is not None:
            fields.append("dl_profile = ?")
            params.append(str(dl_profile))
        if ui_theme is not None:
            fields.append("ui_theme = ?")
            params.append(str(ui_theme))
        if video_resolution is not None:
            fields.append("video_resolution = ?")
            params.append(str(video_resolution))

        params.append(video_id)
        sql = f"UPDATE videos SET {', '.join(fields)} WHERE video_id = ?"
        with self._lock:
            self._conn.execute(sql, params)
            self._conn.commit()

    def get_summary_counts(self) -> dict[str, Any]:
        with self._lock:
            cur = self._conn.cursor()
            state_counts = {
                r["state"]: int(r["cnt"])
                for r in cur.execute("SELECT state, COUNT(*) AS cnt FROM videos GROUP BY state").fetchall()
            }
            agg = cur.execute(
                """
                SELECT
                    COALESCE(SUM(CASE WHEN state='done_accepted' THEN num_refreshes ELSE 0 END), 0) AS total_refreshes,
                    COALESCE(SUM(CASE WHEN state='done_accepted' THEN num_card_draws ELSE 0 END), 0) AS total_card_draws,
                    COALESCE(SUM(CASE WHEN state IN ('done_accepted','done_rejected') THEN elapsed_sec ELSE 0.0 END), 0.0) AS sum_elapsed_sec,
                    COALESCE(COUNT(CASE WHEN state IN ('done_accepted','done_rejected') THEN 1 END), 0) AS finished_extracted,
                    COALESCE(COUNT(CASE WHEN state='done_accepted' AND (dl_profile='720p' OR video_resolution LIKE '%x720%') THEN 1 END), 0) AS accepted_720p_videos
                FROM videos
                """
            ).fetchone()
            return {
                "state_counts": state_counts,
                "accepted_videos": state_counts.get("done_accepted", 0),
                "accepted_720p_videos": int(agg["accepted_720p_videos"]),
                "rejected_videos": state_counts.get("done_rejected", 0),
                "skipped_bad_uploader_videos": state_counts.get("done_skipped_bad_uploader", 0),
                "failed_dl_videos": state_counts.get("failed_dl", 0),
                "failed_extract_videos": state_counts.get("failed_extract", 0),
                "pending_videos": state_counts.get("pending", 0),
                "downloading_videos": state_counts.get("downloading", 0),
                "downloaded_videos": state_counts.get("downloaded", 0),
                "extracting_videos": state_counts.get("extracting", 0),
                "total_refreshes": int(agg["total_refreshes"]),
                "total_card_draws": int(agg["total_card_draws"]),
                "sum_elapsed_sec": float(agg["sum_elapsed_sec"]),
                "finished_extracted": int(agg["finished_extracted"]),
            }


class PipelineOrchestrator:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.manifest_path = Path(args.manifest).resolve()
        self.work_dir = Path(args.work_dir).resolve()
        self.tmp_videos_dir = self.work_dir / "tmp_videos"
        self.extracted_dir = self.work_dir / "extracted"
        self.logs_dir = self.work_dir / "logs"
        self.db_path = self.work_dir / "state.sqlite"
        self.progress_path = self.work_dir / "progress.json"
        self.pipeline_log_path = self.work_dir / "pipeline.log"
        self.manifest_snapshot_path = self.work_dir / "manifest_snapshot.jsonl"
        self.cookies_path = self.work_dir / "bili_cookies.txt"
        self.master_cookies_path: Path | None = None
        self.worker_cookie_files: dict[int, Path] = {}
        self.archive_videos_dir: Path | None = (
            Path(args.archive_videos_dir) if getattr(args, "archive_videos_dir", "") else None
        )
        if self.archive_videos_dir is not None:
            self.archive_videos_dir.mkdir(parents=True, exist_ok=True)

        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_videos_dir.mkdir(parents=True, exist_ok=True)
        self.extracted_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

        self.extractor_script = Path(args.extractor_script).resolve()
        self.videos_dirs: list[Path] = []
        for cand in [
            Path(args.videos_dir) if args.videos_dir else None,
            self.manifest_path.parent / "videos",
            SCRIPT_DIR / "videos",
        ]:
            if cand is not None:
                rc = cand.resolve()
                if rc not in self.videos_dirs:
                    self.videos_dirs.append(rc)

        self.db = StateDB(self.db_path)
        self.stop_event = threading.Event()  # set when target reached OR interrupted
        self.interrupt_event = threading.Event()  # set ONLY on SIGINT/SIGTERM
        self.print_lock = threading.Lock()
        self.run_stats_lock = threading.Lock()

        self.run_started_mono = time.monotonic()
        self.run_completed_videos = 0
        self.run_accepted_refreshes = 0
        self.run_retried_720p = 0
        self.run_skipped_bad_uploaders = 0
        self.run_video_durations: list[float] = []
        self.status = "running"

        self.slot_limiter = DiskSlotLimiter(args.max_queued_videos, initial_in_use=0)
        self.dl_queue: queue.Queue[dict[str, Any] | None] = queue.Queue()
        # PriorityQueue items: (priority, seq, payload_or_None)
        self.extract_queue: queue.PriorityQueue[tuple[int, int, dict[str, Any] | None]] = queue.PriorityQueue()
        self._seq_counter = 0
        self._seq_lock = threading.Lock()
        self._inflight_lock = threading.Lock()
        self._inflight_cond = threading.Condition(self._inflight_lock)
        self._inflight_count = 0
        self._dl_workers_active = 0

    def _finish_inflight(self) -> None:
        with self._inflight_cond:
            if self._inflight_count > 0:
                self._inflight_count -= 1
            if self._inflight_count == 0:
                self._inflight_cond.notify_all()

    def _next_seq(self) -> int:
        with self._seq_lock:
            self._seq_counter += 1
            return self._seq_counter

    def _log_line(self, msg: str) -> None:
        with self.print_lock:
            print(msg, flush=True)
            try:
                with self.pipeline_log_path.open("a", encoding="utf-8") as f:
                    f.write(f"[{utc_now_iso()}] {msg}\n")
            except OSError:
                pass

    def _yt_dlp_base_cmd(self) -> list[str]:
        yt_bin = self.args.yt_dlp_bin
        yt_path = Path(yt_bin)
        if yt_path.exists() and yt_path.suffix.lower() == ".py":
            return [self.args.python_bin, str(yt_path.resolve())]
        elif shutil.which(yt_bin):
            return [yt_bin]
        elif yt_path.exists():
            return [str(yt_path.resolve())]
        return [self.args.python_bin, "-m", "yt_dlp"]

    def _count_cookie_stats(self, path: Path) -> tuple[int, int]:
        """Count total non-comment entries and bilibili entries without ever printing values."""
        total = 0
        bili = 0
        try:
            with path.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    s = line.strip()
                    if not s or s.startswith("#"):
                        continue
                    total += 1
                    domain = s.split("\t", 1)[0].lower()
                    if "bilibili" in domain or "hdslb" in domain or "bilivideo" in domain:
                        bili += 1
        except OSError:
            pass
        return total, bili

    def _prepare_cookies(self, entries: list[dict[str, Any]]) -> None:
        """Prepare master cookie file ONCE at startup (never read browser SQLite from worker threads
        and never log cookie values)."""
        explicit_cookies = str(getattr(self.args, "cookies", "") or "").strip()
        browser = str(getattr(self.args, "cookies_from_browser", "") or "").strip()

        if explicit_cookies:
            p = Path(explicit_cookies).resolve()
            if p.exists() and p.is_file() and p.stat().st_size > 0:
                self.master_cookies_path = p
                tot, bili = self._count_cookie_stats(p)
                self._log_line(
                    f"[COOKIES] using provided cookie file {p.name} ({tot} entries, {bili} bilibili)"
                )
            else:
                self._log_line(f"[COOKIES-WARN] provided --cookies path missing or empty: {p}")
            return

        if not browser:
            return

        probe_url = "https://www.bilibili.com/video/BV1FakWzZEaZ"
        for e in entries:
            u = str(e.get("url") or "").strip()
            if u.startswith("http://") or u.startswith("https://"):
                probe_url = u
                break

        tmp_ck = self.work_dir / f".bili_cookies_export_{os.getpid()}.txt"
        try:
            if tmp_ck.exists():
                tmp_ck.unlink()
        except OSError:
            pass

        cmd = self._yt_dlp_base_cmd() + [
            "--proxy",
            "",
            "--no-warnings",
            "--no-update",
            "--no-playlist",
            "--cookies-from-browser",
            browser,
            "--cookies",
            str(tmp_ck),
            "--skip-download",
            "--print",
            "id",
            probe_url,
        ]
        dl_env = make_clean_bilibili_env()
        try:
            proc = subprocess.run(
                cmd,
                env=dl_env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=90,
            )
            rc = int(proc.returncode)
        except Exception as exc:
            rc = -3
            self._log_line(f"[COOKIES-WARN] browser cookie export error ({browser}): {exc}")

        if rc == 0 and tmp_ck.exists() and tmp_ck.stat().st_size > 0:
            os.replace(tmp_ck, self.cookies_path)
            self.master_cookies_path = self.cookies_path
            tot, bili = self._count_cookie_stats(self.cookies_path)
            self._log_line(
                f"[COOKIES] exported once from {browser} -> {self.cookies_path.name} "
                f"({tot} entries, {bili} bilibili)"
            )
        else:
            try:
                if tmp_ck.exists():
                    tmp_ck.unlink()
            except OSError:
                pass
            if self.cookies_path.exists() and self.cookies_path.stat().st_size > 0:
                self.master_cookies_path = self.cookies_path
                tot, bili = self._count_cookie_stats(self.cookies_path)
                self._log_line(
                    f"[COOKIES-WARN] export from {browser} failed (rc={rc}); "
                    f"reusing existing {self.cookies_path.name} ({tot} entries, {bili} bilibili)"
                )
            else:
                self._log_line(
                    f"[COOKIES-WARN] export from {browser} failed (rc={rc}); continuing without cookies"
                )

    def _materialize_worker_cookies(self, dl_workers_n: int) -> None:
        """Create per-worker copies of `bili_cookies.txt` so concurrent yt-dlp `save_cookies()`
        calls never race or truncate the shared cookie file on Windows."""
        self.worker_cookie_files.clear()
        if self.master_cookies_path is None or not self.master_cookies_path.exists():
            return
        for i in range(dl_workers_n):
            dst = self.work_dir / f".bili_cookies_w{i}.txt"
            shutil.copyfile(self.master_cookies_path, dst)
            self.worker_cookie_files[i] = dst

    def _cleanup_worker_cookies(self) -> None:
        for p in list(self.worker_cookie_files.values()):
            try:
                if p.exists() and is_path_inside(p, self.work_dir):
                    p.unlink()
            except OSError:
                pass
        self.worker_cookie_files.clear()

    def _build_yt_dlp_cmd(
        self,
        url: str,
        out_template: Path,
        *,
        use_720p: bool = False,
        cookie_file: Path | None = None,
    ) -> list[str]:
        fmt = self.args.format_720p if use_720p else self.args.format
        cmd = self._yt_dlp_base_cmd() + [
            "--proxy",
            "",
            "--no-warnings",
            "--no-update",
            "-f",
            fmt,
            "--retries",
            "3",
            "--fragment-retries",
            "3",
            "--no-playlist",
        ]
        if cookie_file is not None and cookie_file.exists():
            cmd.extend(["--cookies", str(cookie_file)])
        limit_rate = str(getattr(self.args, "limit_rate", "") or "").strip()
        if limit_rate:
            cmd.extend(["--limit-rate", limit_rate])
        cmd.extend(["-o", str(out_template), url])
        return cmd

    def _build_extract_cmd(
        self,
        video_path: Path,
        video_id: str,
        *,
        no_skip_dark_theme: bool = False,
    ) -> list[str]:
        cmd = [
            self.args.python_bin,
            str(self.extractor_script),
            "--video",
            str(video_path),
            "--video-id",
            str(video_id),
            "--out-dir",
            str(self.extracted_dir),
            "--fps",
            str(self.args.fps),
            "--threads",
            str(self.args.extract_threads),
        ]
        if no_skip_dark_theme:
            cmd.append("--no-skip-dark-theme")
        if self.args.save_calib_png:
            cmd.append("--save-calib-png")
        if self.args.save_audit_crops:
            cmd.append("--save-audit-crops")
        return cmd

    def _run_cancellable_subprocess(
        self,
        cmd: list[str],
        env: dict[str, str],
        timeout_sec: float,
        cancel_event: threading.Event,
        log_file: Path | None = None,
    ) -> tuple[int, str, bool]:
        """Run subprocess cleanly, terminating if `cancel_event` fires or timeout expires.
        Returns `(returncode, tail_output, was_cancelled)`."""
        t0 = time.monotonic()
        stdout_f = None
        try:
            if log_file is not None:
                log_file.parent.mkdir(parents=True, exist_ok=True)
                stdout_f = log_file.open("w", encoding="utf-8", errors="replace")
                proc = subprocess.Popen(
                    cmd,
                    stdout=stdout_f,
                    stderr=subprocess.STDOUT,
                    env=env,
                )
            else:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    env=env,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )

            captured_out = ""
            if log_file is None:
                # Drain pipe via communicate loop with short timeout to avoid pipe deadlock
                while True:
                    if cancel_event.is_set():
                        proc.terminate()
                        try:
                            out_part, _ = proc.communicate(timeout=5)
                            captured_out += out_part or ""
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            out_part, _ = proc.communicate()
                            captured_out += out_part or ""
                        return -1, captured_out[-600:], True
                    if timeout_sec > 0 and (time.monotonic() - t0) > timeout_sec:
                        proc.terminate()
                        try:
                            out_part, _ = proc.communicate(timeout=5)
                            captured_out += out_part or ""
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            out_part, _ = proc.communicate()
                            captured_out += out_part or ""
                        return -2, f"TIMEOUT after {timeout_sec:.0f}s | {captured_out[-400:]}", False
                    try:
                        out_part, _ = proc.communicate(timeout=0.5)
                        captured_out += out_part or ""
                        return int(proc.returncode), captured_out[-600:], False
                    except subprocess.TimeoutExpired:
                        continue
            else:
                while True:
                    rc = proc.poll()
                    if rc is not None:
                        break
                    if cancel_event.is_set():
                        proc.terminate()
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
                        stdout_f.close()
                        stdout_f = None
                        tail = log_file.read_text(encoding="utf-8", errors="replace")[-600:]
                        return -1, tail, True
                    if timeout_sec > 0 and (time.monotonic() - t0) > timeout_sec:
                        proc.terminate()
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait()
                        stdout_f.close()
                        stdout_f = None
                        tail = log_file.read_text(encoding="utf-8", errors="replace")[-400:]
                        return -2, f"TIMEOUT after {timeout_sec:.0f}s | {tail}", False
                    time.sleep(0.25)

                stdout_f.close()
                stdout_f = None
                tail = log_file.read_text(encoding="utf-8", errors="replace")[-600:]
                return int(rc), tail, False
        except Exception as exc:
            return -3, f"Subprocess spawn error: {exc}", False
        finally:
            if stdout_f is not None:
                try:
                    stdout_f.close()
                except Exception:
                    pass

    def _find_downloaded_file(self, video_id: str) -> Path | None:
        prefix = safe_filename(video_id)
        matches = []
        for p in self.tmp_videos_dir.glob(f"{prefix}.*"):
            if not p.is_file():
                continue
            suf = p.suffix.lower()
            if suf in (".part", ".ytdl", ".tmp", ".aria2"):
                continue
            if p.name.endswith(".part"):
                continue
            try:
                if p.stat().st_size > 0:
                    matches.append(p)
            except OSError:
                continue
        if not matches:
            return None
        matches.sort(key=lambda x: x.stat().st_size, reverse=True)
        return matches[0].resolve()

    def _download_worker(self, worker_idx: int) -> None:
        dl_env = make_clean_bilibili_env()
        worker_cookie_file = self.worker_cookie_files.get(worker_idx)
        while True:
            item = self.dl_queue.get()
            forwarded_to_extract = False
            try:
                if item is None:
                    return
                if self.stop_event.is_set():
                    continue

                vid = item["video_id"]
                url = item.get("url") or ""
                uploader = str(item.get("uploader") or "").strip()
                force_720p = bool(item.get("force_720p", 0))

                if not url:
                    self.db.update_state(vid, "failed_dl", error="Missing URL in manifest")
                    self._log_line(f"[DL-ERR] {vid} | missing URL")
                    self.write_progress()
                    continue

                # Live uploader profile check (continuity + bad-uploader skip)
                use_720p = force_720p
                route_reason = "force_720p" if force_720p else "default_480p"
                if self.args.adaptive_720p:
                    profile = self.db.get_uploader_profile(uploader)
                    if (not force_720p) and should_skip_bad_uploader(profile):
                        self.db.update_state(
                            vid,
                            "done_skipped_bad_uploader",
                            reject_reasons=["skipped_bad_uploader:calib_fail>=3"],
                            clear_error=True,
                        )
                        with self.run_stats_lock:
                            self.run_skipped_bad_uploaders += 1
                        self._log_line(
                            f"[SKIP-BAD-UP] {vid} ({uploader}) | "
                            f"calib_fail={profile['calib_fail_cnt']} ok=0"
                        )
                        self.write_progress()
                        continue
                    if (not force_720p) and should_route_uploader_to_720p(profile):
                        use_720p = True
                        route_reason = "uploader_continuity"

                # Wait for bounded disk slot
                acquired = self.slot_limiter.acquire(self.stop_event)
                if not acquired:
                    continue

                slot_transferred = False
                try:
                    if self.stop_event.is_set():
                        continue

                    # Re-check live uploader profile AFTER acquiring the disk slot so any
                    # extractions that completed while we waited immediately take effect!
                    if self.args.adaptive_720p:
                        profile = self.db.get_uploader_profile(uploader)
                        if (not force_720p) and should_skip_bad_uploader(profile):
                            self.db.update_state(
                                vid,
                                "done_skipped_bad_uploader",
                                reject_reasons=["skipped_bad_uploader:calib_fail>=3"],
                                clear_error=True,
                            )
                            with self.run_stats_lock:
                                self.run_skipped_bad_uploaders += 1
                            self._log_line(
                                f"[SKIP-BAD-UP] {vid} ({uploader}) | "
                                f"calib_fail={profile['calib_fail_cnt']} ok=0"
                            )
                            self.write_progress()
                            continue
                        if (not force_720p) and should_route_uploader_to_720p(profile):
                            use_720p = True
                            route_reason = "uploader_continuity"

                    dl_profile = "720p" if use_720p else "480p"
                    cleanup_temp_files_for_id(self.tmp_videos_dir, vid)
                    self.db.update_state(
                        vid,
                        "downloading",
                        dl_profile=dl_profile,
                        clear_error=True,
                    )

                    t0 = time.monotonic()
                    out_tmpl = self.tmp_videos_dir / f"{safe_filename(vid)}.%(ext)s"
                    cmd = self._build_yt_dlp_cmd(
                        url,
                        out_tmpl,
                        use_720p=use_720p,
                        cookie_file=worker_cookie_file,
                    )
                    log_path = self.logs_dir / f"{safe_filename(vid)}.dl.log"

                    rc, tail, cancelled = self._run_cancellable_subprocess(
                        cmd=cmd,
                        env=dl_env,
                        timeout_sec=self.args.dl_timeout,
                        cancel_event=self.stop_event,
                        log_file=log_path,
                    )
                    dl_dt = time.monotonic() - t0

                    if cancelled:
                        cleanup_temp_files_for_id(self.tmp_videos_dir, vid)
                        self.db.update_state(
                            vid,
                            "pending",
                            local_path=None,
                            set_local_path=True,
                            is_temp_video=0,
                            clear_error=True,
                        )
                        continue

                    dl_file = self._find_downloaded_file(vid) if rc == 0 else None
                    if rc != 0 or dl_file is None:
                        cleanup_temp_files_for_id(self.tmp_videos_dir, vid)
                        err_msg = f"yt-dlp rc={rc}: {tail.strip().splitlines()[-1] if tail.strip() else 'no output'}"
                        self.db.update_state(
                            vid,
                            "failed_dl",
                            dl_elapsed_sec=dl_dt,
                            elapsed_sec=dl_dt,
                            dl_profile=dl_profile,
                            error=err_msg,
                        )
                        self._log_line(
                            f"[DL-FAIL] {vid} ({dl_profile}:{route_reason}) | {dl_dt:.1f}s | {err_msg[:140]}"
                        )
                        self.write_progress()
                        continue

                    self.db.update_state(
                        vid,
                        "downloaded",
                        local_path=str(dl_file),
                        set_local_path=True,
                        is_temp_video=1,
                        dl_elapsed_sec=dl_dt,
                        dl_profile=dl_profile,
                        clear_error=True,
                    )
                    payload = dict(item)
                    payload["local_path"] = str(dl_file)
                    payload["is_temp_video"] = 1
                    payload["dl_elapsed_sec"] = dl_dt
                    payload["dl_profile"] = dl_profile
                    payload["use_720p"] = use_720p
                    payload["no_skip_dark_theme"] = use_720p
                    self.extract_queue.put((2, self._next_seq(), payload))
                    slot_transferred = True
                    forwarded_to_extract = True
                finally:
                    if not slot_transferred:
                        self.slot_limiter.release()
            finally:
                if item is not None and not forwarded_to_extract:
                    self._finish_inflight()
                self.dl_queue.task_done()

    def _extract_worker(self, worker_idx: int) -> None:
        ext_env = make_extractor_env()
        while True:
            _prio, _seq, item = self.extract_queue.get()
            requeued_to_dl = False
            try:
                if item is None:
                    return

                vid = item["video_id"]
                uploader = str(item.get("uploader") or "").strip()
                is_temp = bool(item.get("is_temp_video", 0))
                vpath_str = item.get("local_path") or ""
                vpath = Path(vpath_str) if vpath_str else None
                dl_dt = float(item.get("dl_elapsed_sec") or 0.0)
                used_720p = bool(
                    item.get("use_720p")
                    or item.get("no_skip_dark_theme")
                    or item.get("force_720p")
                    or str(item.get("dl_profile") or "") == "720p"
                )
                retry_720_done = bool(item.get("retry_720_done", 0))
                slot_released = False
                archive_bucket = "failed"
                archive_profile = "720p" if used_720p else "480p"

                try:
                    if self.stop_event.is_set():
                        # Target already hit or Ctrl+C: leave cleanly resumable
                        if is_temp and not self.args.keep_videos:
                            safe_unlink_temp_video(vpath, True, self.tmp_videos_dir)
                            self.db.update_state(
                                vid,
                                "pending",
                                local_path=None,
                                set_local_path=True,
                                is_temp_video=0,
                            )
                        continue

                    if vpath is None or not vpath.exists():
                        self.db.update_state(
                            vid,
                            "failed_extract",
                            error=f"Video file missing before extract: {vpath_str}",
                        )
                        self._log_line(f"[EXT-FAIL] {vid} | missing file: {vpath_str}")
                        self.write_progress()
                        continue

                    self.db.update_state(vid, "extracting", clear_error=True)
                    t0 = time.monotonic()
                    cmd = self._build_extract_cmd(
                        vpath,
                        vid,
                        no_skip_dark_theme=used_720p,
                    )
                    log_path = self.logs_dir / f"{safe_filename(vid)}.extract.log"

                    # Only kill mid-extraction on SIGINT/SIGTERM, not on target_refreshes
                    rc, tail, cancelled = self._run_cancellable_subprocess(
                        cmd=cmd,
                        env=ext_env,
                        timeout_sec=self.args.extract_timeout,
                        cancel_event=self.interrupt_event,
                        log_file=log_path,
                    )
                    ext_dt = time.monotonic() - t0
                    tot_dt = dl_dt + ext_dt

                    if cancelled:
                        # Interrupted cleanly; keep file (if present) in downloaded state for instant resume
                        if vpath.exists():
                            self.db.update_state(vid, "downloaded", clear_error=True)
                        else:
                            self.db.update_state(
                                vid,
                                "pending",
                                local_path=None,
                                set_local_path=True,
                                is_temp_video=0,
                            )
                        continue

                    qc_path = self.extracted_dir / f"{vid}.qc.json"
                    if rc != 0 or not qc_path.exists():
                        last_line = tail.strip().splitlines()[-1] if tail.strip() else "no output"
                        err_msg = (
                            f"extract rc={rc}, qc_exists={qc_path.exists()}: {last_line}"
                        )
                        self.db.update_state(
                            vid,
                            "failed_extract",
                            extract_elapsed_sec=ext_dt,
                            elapsed_sec=tot_dt,
                            error=err_msg,
                        )
                        self._log_line(f"[EXT-FAIL] {vid} | {ext_dt:.1f}s | {err_msg[:140]}")
                        self.write_progress()
                        continue

                    try:
                        qc = json.loads(qc_path.read_text(encoding="utf-8"))
                    except Exception as exc:
                        err_msg = f"Invalid qc.json: {exc}"
                        self.db.update_state(
                            vid,
                            "failed_extract",
                            extract_elapsed_sec=ext_dt,
                            elapsed_sec=tot_dt,
                            error=err_msg,
                        )
                        self._log_line(f"[EXT-FAIL] {vid} | {ext_dt:.1f}s | {err_msg}")
                        self.write_progress()
                        continue

                    accepted = bool(qc.get("accepted", False))
                    archive_bucket = "accepted" if accepted else "rejected"
                    num_refreshes = int(qc.get("num_refreshes", 0) or 0)
                    num_card_draws = int(
                        qc.get("num_card_draws")
                        or qc.get("occupied_slots_total")
                        or 0
                    )
                    reject_reasons = parse_reject_reasons(qc.get("reject_reasons"))
                    ui_theme = str(qc.get("ui_theme") or "unknown").strip().lower()
                    video_res = format_qc_resolution(qc)
                    qc_h = qc_video_height(qc)
                    effective_720p = used_720p or (qc_h >= 700)
                    final_dl_profile = (
                        "720p"
                        if effective_720p
                        else (str(item.get("dl_profile") or ("480p" if is_temp else "local")))
                    )

                    # Always update uploader_profiles immediately so subsequent queued videos adapt live
                    self.db.record_uploader_outcome(
                        uploader,
                        accepted=accepted,
                        qc=qc,
                        reject_reasons=reject_reasons,
                        used_720p=effective_720p,
                    )

                    # Adaptive 480p -> 720p one-time automatic retry
                    if (
                        (not accepted)
                        and self.args.adaptive_720p
                        and (not effective_720p)
                        and (not retry_720_done)
                        and (not self.stop_event.is_set())
                        and bool(str(item.get("url") or "").strip())
                    ):
                        can_retry, retry_reason = is_720p_retryable_qc(qc, reject_reasons)
                        if can_retry:
                            # Release 480p temp file & slot BEFORE pushing retry to dl_queue
                            # so a fast downloader cannot race with our unlink!
                            if is_temp:
                                if not self.args.keep_videos and not self.interrupt_event.is_set():
                                    safe_unlink_temp_video(vpath, True, self.tmp_videos_dir)
                                self.slot_limiter.release()
                                slot_released = True

                            if self._dl_workers_active > 0:
                                self.db.update_state(
                                    vid,
                                    "pending",
                                    source_kind="remote",
                                    local_path=None,
                                    set_local_path=True,
                                    is_temp_video=0,
                                    force_720p=1,
                                    retry_720_done=1,
                                    dl_profile="720p",
                                    ui_theme=ui_theme,
                                    video_resolution=video_res,
                                    reject_reasons=reject_reasons,
                                    clear_error=True,
                                )
                                retry_payload = dict(item)
                                retry_payload["source_kind"] = "remote"
                                retry_payload["local_path"] = None
                                retry_payload["is_temp_video"] = 0
                                retry_payload["dl_elapsed_sec"] = 0.0
                                retry_payload["force_720p"] = 1
                                retry_payload["retry_720_done"] = 1
                                retry_payload["dl_profile"] = "720p"
                                retry_payload["use_720p"] = True
                                retry_payload["no_skip_dark_theme"] = True
                                self.dl_queue.put(retry_payload)
                                requeued_to_dl = True
                            else:
                                self.db.update_state(
                                    vid,
                                    "pending",
                                    source_kind="remote",
                                    local_path=None,
                                    set_local_path=True,
                                    is_temp_video=0,
                                    force_720p=1,
                                    retry_720_done=0,
                                    dl_profile="720p",
                                    ui_theme=ui_theme,
                                    video_resolution=video_res,
                                    reject_reasons=reject_reasons,
                                    clear_error=True,
                                )

                            with self.run_stats_lock:
                                self.run_retried_720p += 1
                            self._log_line(
                                f"[RETRY-720P] {vid} ({uploader or 'unknown'}) | reason={retry_reason} "
                                f"({ext_dt:.1f}s) -> requeuing at 720p + --no-skip-dark-theme"
                            )
                            self.write_progress()
                            continue

                    new_state = "done_accepted" if accepted else "done_rejected"
                    self.db.update_state(
                        vid,
                        new_state,
                        num_refreshes=num_refreshes,
                        num_card_draws=num_card_draws,
                        extract_elapsed_sec=ext_dt,
                        elapsed_sec=tot_dt,
                        reject_reasons=list(reject_reasons),
                        retry_720_done=(1 if effective_720p else int(retry_720_done)),
                        dl_profile=final_dl_profile,
                        ui_theme=ui_theme,
                        video_resolution=video_res,
                        clear_error=True,
                    )

                    archive_profile = final_dl_profile
                    with self.run_stats_lock:
                        self.run_completed_videos += 1
                        self.run_video_durations.append(ext_dt)
                        if accepted:
                            self.run_accepted_refreshes += num_refreshes

                    prog = self.write_progress()
                    tot_ref = prog["total_refreshes"]
                    tgt = self.args.target_refreshes
                    pct_str = f" ({100.0 * tot_ref / tgt:.1f}%)" if tgt > 0 else ""
                    done_v = prog["accepted_videos"] + prog["rejected_videos"]
                    eta_s = f"{prog['eta_min']:.1f}m" if prog["eta_min"] is not None else "n/a"
                    tag = "ACCEPTED" if accepted else f"REJECTED({','.join(str(x) for x in reject_reasons[:2])})"
                    src_tag = "local" if not is_temp else f"dl:{final_dl_profile}"
                    self._log_line(
                        f"[{done_v}/{self.args.max_videos}] {vid} ({src_tag}) | {tag} | "
                        f"+{num_refreshes} rolls ({num_card_draws} draws) | {ext_dt:.1f}s | "
                        f"total={tot_ref:,}/{tgt:,}{pct_str} | eta={eta_s} | tmp_q={self.slot_limiter.in_use}/{self.slot_limiter.max_slots}"
                    )

                    if tgt > 0 and tot_ref >= tgt and not self.stop_event.is_set():
                        self.status = "completed_target"
                        self.stop_event.set()
                        self.slot_limiter.notify_all()
                        self._log_line(
                            f"[TARGET-REACHED] total_refreshes={tot_ref:,} >= target={tgt:,}; draining cleanly..."
                        )
                finally:
                    # Archive to cold HDD enclosure (--archive-videos-dir) or auto-delete temp video AFTER extraction
                    if is_temp and not slot_released:
                        if not self.args.keep_videos and not self.interrupt_event.is_set():
                            archived_ok = False
                            if (
                                self.archive_videos_dir is not None
                                and vpath is not None
                                and vpath.exists()
                            ):
                                try:
                                    dst_dir = self.archive_videos_dir / archive_bucket / archive_profile
                                    dst_dir.mkdir(parents=True, exist_ok=True)
                                    dst_file = dst_dir / vpath.name
                                    if dst_file.exists():
                                        dst_file.unlink()
                                    shutil.move(str(vpath), str(dst_file))
                                    archived_ok = True
                                except Exception as arch_exc:
                                    self._log_line(f"[ARCHIVE-WARN] {vid} | {arch_exc}")
                            if not archived_ok:
                                safe_unlink_temp_video(vpath, True, self.tmp_videos_dir)
                        self.slot_limiter.release()
            finally:
                if item is not None and not requeued_to_dl:
                    self._finish_inflight()
                self.extract_queue.task_done()

    def write_progress(self) -> dict[str, Any]:
        counts = self.db.get_summary_counts()
        wall_sec = max(0.001, time.monotonic() - self.run_started_mono)
        avg_sec = (
            counts["sum_elapsed_sec"] / counts["finished_extracted"]
            if counts["finished_extracted"] > 0
            else 0.0
        )

        with self.run_stats_lock:
            run_refs = self.run_accepted_refreshes
            run_vids = self.run_completed_videos
            run_retried = self.run_retried_720p
            run_skipped_bad = self.run_skipped_bad_uploaders

        # Estimate ETA using observed wall-clock refresh rate in this session (or avg rolls/video fallback)
        eta_min: float | None = None
        tgt = int(self.args.target_refreshes)
        rem_refs = max(0, tgt - counts["total_refreshes"]) if tgt > 0 else 0
        if tgt > 0 and rem_refs == 0:
            eta_min = 0.0
        elif tgt > 0 and run_refs > 0 and wall_sec > 1.0:
            refs_per_min = run_refs / (wall_sec / 60.0)
            if refs_per_min > 0:
                eta_min = round(rem_refs / refs_per_min, 2)
        elif counts["pending_videos"] > 0 and run_vids > 0 and wall_sec > 1.0:
            vids_per_min = run_vids / (wall_sec / 60.0)
            if vids_per_min > 0:
                eta_min = round(counts["pending_videos"] / vids_per_min, 2)

        payload = {
            "updated_at": utc_now_iso(),
            "status": self.status,
            "target_refreshes": tgt,
            "max_videos": int(self.args.max_videos),
            "accepted_videos": counts["accepted_videos"],
            "accepted_720p_videos": counts["accepted_720p_videos"],
            "rejected_videos": counts["rejected_videos"],
            "skipped_bad_uploader_videos": counts["skipped_bad_uploader_videos"],
            "failed_dl_videos": counts["failed_dl_videos"],
            "failed_extract_videos": counts["failed_extract_videos"],
            "pending_videos": counts["pending_videos"],
            "downloading_videos": counts["downloading_videos"],
            "downloaded_videos": counts["downloaded_videos"],
            "extracting_videos": counts["extracting_videos"],
            "queued_tmp_videos": self.slot_limiter.in_use,
            "max_queued_videos": self.slot_limiter.max_slots,
            "total_refreshes": counts["total_refreshes"],
            "total_card_draws": counts["total_card_draws"],
            "run_retried_720p": run_retried,
            "run_skipped_bad_uploaders": run_skipped_bad,
            "adaptive_720p": bool(self.args.adaptive_720p),
            "cookies_active": self.master_cookies_path is not None,
            "avg_sec_per_video": round(avg_sec, 2),
            "wall_elapsed_sec": round(wall_sec, 2),
            "eta_min": eta_min,
        }
        atomic_write_json(self.progress_path, payload)
        return payload

    def _heartbeat_loop(self, done_evt: threading.Event) -> None:
        while not done_evt.wait(timeout=15.0):
            try:
                self.write_progress()
            except Exception:
                pass

    def _load_manifest(self) -> list[dict[str, Any]]:
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {self.manifest_path}")
        entries: list[dict[str, Any]] = []
        seen: set[str] = set()
        with self.manifest_path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                raw = json.loads(s)
                norm = normalize_manifest_entry(raw, rank_idx=line_no)
                if norm["video_id"] in seen:
                    continue
                seen.add(norm["video_id"])
                entries.append(norm)
        # Save normalized snapshot inside work_dir for downstream clean_dataset.py
        with self.manifest_snapshot_path.open("w", encoding="utf-8") as out:
            for e in entries:
                out.write(json.dumps(e, ensure_ascii=False) + "\n")
        return entries

    def run(self) -> int:
        # Install signal handlers only when running on main thread
        prev_sigint = None
        if threading.current_thread() is threading.main_thread():
            def _handle_sig(signum: int, _frame: Any) -> None:
                if not self.interrupt_event.is_set():
                    self.status = "interrupted"
                    self.interrupt_event.set()
                    self.stop_event.set()
                    self.slot_limiter.notify_all()
                    self._log_line(f"[SIGNAL {signum}] Interrupt received; stopping cleanly...")

            prev_sigint = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, _handle_sig)
            if hasattr(signal, "SIGTERM"):
                signal.signal(signal.SIGTERM, _handle_sig)

        heartbeat_done = threading.Event()
        heartbeat_thread = threading.Thread(
            target=self._heartbeat_loop, args=(heartbeat_done,), daemon=True, name="heartbeat"
        )
        try:
            entries = self._load_manifest()
            sync_stats = self.db.sync_manifest_and_recover(
                entries=entries,
                videos_dirs=self.videos_dirs,
                tmp_videos_dir=self.tmp_videos_dir,
                retry_failed=self.args.retry_failed,
            )
            seed_stats = self.db.seed_uploader_profiles(self.extracted_dir)
            reset_720_stats: dict[str, int] = {"reset_dark": 0, "reset_low_match": 0, "reset_total": 0}
            if self.args.retry_dark_at_720p:
                reset_720_stats = self.db.reset_dark_and_low_match_for_720p(self.extracted_dir)
            pre_skipped_bad = 0
            if self.args.adaptive_720p:
                pre_skipped_bad = self.db.skip_known_bad_uploaders()
                if pre_skipped_bad > 0:
                    with self.run_stats_lock:
                        self.run_skipped_bad_uploaders += pre_skipped_bad

            counts0 = self.db.get_summary_counts()
            self._log_line(
                f"[START] manifest={len(entries)} | sync={sync_stats} | "
                f"uploaders={seed_stats} | reset_720p={reset_720_stats['reset_total']} "
                f"(dark={reset_720_stats['reset_dark']}, low_match={reset_720_stats['reset_low_match']}) | "
                f"pre_skipped_bad={pre_skipped_bad} | "
                f"resumed_accepted={counts0['accepted_videos']} ({counts0['total_refreshes']:,} rolls) | "
                f"target={self.args.target_refreshes:,} | max_videos={self.args.max_videos} | "
                f"adaptive_720p={bool(self.args.adaptive_720p)} | "
                f"dl_w={self.args.dl_workers} ext_w={self.args.extract_workers} max_q={self.args.max_queued_videos}"
            )

            if self.args.target_refreshes > 0 and counts0["total_refreshes"] >= self.args.target_refreshes:
                self.status = "completed_target"
                self.write_progress()
                self._log_line(
                    f"[DONE] Target refreshes already met ({counts0['total_refreshes']:,} >= {self.args.target_refreshes:,})."
                )
                return 0

            ready_rows, pending_rows = self.db.get_work_plan(self.args.max_videos)
            if not ready_rows and not pending_rows:
                self.status = "completed_manifest"
                self.write_progress()
                self._log_line("[DONE] No remaining videos to process within --max-videos budget.")
                return 0

            # Export browser cookies ONCE at startup before launching concurrent download threads
            self._prepare_cookies(entries)
            if (
                self.args.adaptive_720p
                and self.master_cookies_path is None
                and not getattr(self.args, "cookies_from_browser", "")
                and not getattr(self.args, "cookies", "")
            ):
                self._log_line(
                    "[ADAPTIVE-720P-NOTE] Running without --cookies-from-browser / --cookies; "
                    "Bilibili may cap unauthenticated streams at 480p."
                )

            # Pre-account for any resumed temporary videos already sitting in tmp_videos/
            resumed_tmp_cnt = sum(1 for r in ready_rows if bool(r.get("is_temp_video", 0)))
            self.slot_limiter = DiskSlotLimiter(
                max_slots=self.args.max_queued_videos,
                initial_in_use=resumed_tmp_cnt,
            )

            with self._inflight_cond:
                self._inflight_count = len(ready_rows) + len(pending_rows)

            # Enqueue local pilots (priority=0) & resumed temp downloads (priority=1) FIRST
            for r in ready_rows:
                prio = 0 if r.get("source_kind") == "local_pilot" else 1
                self.extract_queue.put((prio, self._next_seq(), r))

            # Enqueue remote downloads
            for r in pending_rows:
                self.dl_queue.put(r)

            dl_workers_n = max(0, int(self.args.dl_workers))
            ext_workers_n = max(1, int(self.args.extract_workers))
            if pending_rows and dl_workers_n == 0:
                dl_workers_n = 1
            self._dl_workers_active = dl_workers_n

            if dl_workers_n > 0:
                self._materialize_worker_cookies(dl_workers_n)

            self.write_progress()
            heartbeat_thread.start()

            ext_threads = [
                threading.Thread(
                    target=self._extract_worker,
                    args=(i,),
                    name=f"extract-{i}",
                    daemon=False,
                )
                for i in range(ext_workers_n)
            ]
            for t in ext_threads:
                t.start()

            dl_threads = [
                threading.Thread(
                    target=self._download_worker,
                    args=(i,),
                    name=f"dl-{i}",
                    daemon=False,
                )
                for i in range(dl_workers_n)
            ]
            for t in dl_threads:
                t.start()

            # Wait until every in-flight video (including live 480p -> 720p retries!) completes
            with self._inflight_cond:
                while self._inflight_count > 0:
                    self._inflight_cond.wait(timeout=0.5)

            # Now cleanly shut down downloaders first, then extractors
            for _ in range(dl_workers_n):
                self.dl_queue.put(None)

            for t in dl_threads:
                while t.is_alive():
                    t.join(timeout=0.5)

            for _ in range(ext_workers_n):
                self.extract_queue.put((999, self._next_seq(), None))

            for t in ext_threads:
                while t.is_alive():
                    t.join(timeout=0.5)

            if self.interrupt_event.is_set():
                self.status = "interrupted"
            elif self.status != "completed_target":
                counts_end = self.db.get_summary_counts()
                if (
                    self.args.target_refreshes > 0
                    and counts_end["total_refreshes"] >= self.args.target_refreshes
                ):
                    self.status = "completed_target"
                else:
                    self.status = "completed_manifest"

            final_prog = self.write_progress()
            self._log_line(
                f"[FINISH] status={final_prog['status']} | "
                f"accepted={final_prog['accepted_videos']} (720p={final_prog['accepted_720p_videos']}) "
                f"rejected={final_prog['rejected_videos']} skipped_bad_up={final_prog['skipped_bad_uploader_videos']} "
                f"failed_dl={final_prog['failed_dl_videos']} failed_ext={final_prog['failed_extract_videos']} | "
                f"retried_720p={final_prog['run_retried_720p']} | "
                f"total_refreshes={final_prog['total_refreshes']:,} total_draws={final_prog['total_card_draws']:,} | "
                f"wall={final_prog['wall_elapsed_sec']:.1f}s avg/vid={final_prog['avg_sec_per_video']:.1f}s"
            )
            return 130 if self.interrupt_event.is_set() else 0
        finally:
            heartbeat_done.set()
            if heartbeat_thread.is_alive():
                heartbeat_thread.join(timeout=2.0)
            self._cleanup_worker_cookies()
            self.db.close()
            if prev_sigint is not None and threading.current_thread() is threading.main_thread():
                signal.signal(signal.SIGINT, prev_sigint)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Resumable streaming producer-consumer orchestrator for Arknights shop-roll VOD extraction."
    )
    p.add_argument("--manifest", required=True, help="Path to manifest.jsonl")
    p.add_argument("--work-dir", default="pipeline_run", help="Working directory for state DB, tmp_videos, extracted outputs")
    p.add_argument("--target-refreshes", type=int, default=15000, help="Auto-stop once accepted refreshes reach this target (0 = unlimited)")
    p.add_argument("--max-videos", type=int, default=150, help="Max total manifest videos to process (0 = unlimited)")
    p.add_argument("--dl-workers", type=int, default=3, help="Concurrent Bilibili downloader threads")
    p.add_argument(
        "--limit-rate",
        default="",
        help="Optional per-worker yt-dlp --limit-rate cap in bytes/sec (e.g. 3.1M for 2 workers <= 50 Mbps total)",
    )
    p.add_argument("--extract-workers", type=int, default=4, help="Concurrent extractor worker processes")
    p.add_argument("--max-queued-videos", type=int, default=6, help="Max concurrent temp videos on disk (bounds disk usage)")
    p.add_argument("--keep-videos", action="store_true", help="Do not auto-delete freshly downloaded temp videos after extraction")
    p.add_argument(
        "--archive-videos-dir",
        default="",
        help="Optional cold-archive directory (e.g. F:\\arknights_shop_vod_archive): moves finished temp videos here (<accepted|rejected>/<480p|720p>/) instead of deleting",
    )
    p.add_argument("--fps", type=float, default=3.5, help="Sampling FPS passed to extract_shop_rolls.py")
    p.add_argument("--extract-threads", type=int, default=2, help="Decoder/worker threads passed as --threads to extract_shop_rolls.py")
    p.add_argument(
        "--extractor-script",
        default=str(SCRIPT_DIR / "extract_shop_rolls.py"),
        help="Path to extract_shop_rolls.py",
    )
    p.add_argument("--videos-dir", default=None, help="Optional directory containing pre-existing pilot videos")
    p.add_argument("--format", default=DEFAULT_YT_FORMAT, help=f"yt-dlp format selector for default 480p downloads (default: {DEFAULT_YT_FORMAT})")
    p.add_argument(
        "--format-720p",
        default=DEFAULT_YT_FORMAT_720P,
        help=f"yt-dlp format selector for 720p dark-theme / adaptive-retry downloads (default: {DEFAULT_YT_FORMAT_720P})",
    )
    p.add_argument(
        "--cookies-from-browser",
        default="",
        help="Browser to export cookies from ONCE at startup (e.g. firefox; default: off)",
    )
    p.add_argument(
        "--cookies",
        default="",
        help="Optional path to an existing Netscape cookies.txt file (bypasses browser export)",
    )
    p.add_argument(
        "--adaptive-720p",
        action="store_true",
        help="Enable uploader theme continuity, automatic 480p->720p retry for dark/low-match videos, and bad-uploader auto-skip",
    )
    p.add_argument(
        "--retry-dark-at-720p",
        action="store_true",
        help="On startup, reset previously rejected dark_theme_fast_skip / calib-ok low_slot_match_rate videos back to pending with force_720p=1",
    )
    p.add_argument("--save-calib-png", action="store_true", help="Pass --save-calib-png to extractor")
    p.add_argument(
        "--save-audit-crops",
        dest="save_audit_crops",
        action="store_true",
        default=True,
        help="Pass --save-audit-crops to extractor (default: enabled)",
    )
    p.add_argument(
        "--no-save-audit-crops",
        dest="save_audit_crops",
        action="store_false",
        help="Disable --save-audit-crops",
    )
    p.add_argument("--dl-timeout", type=float, default=900.0, help="Per-video download timeout in seconds")
    p.add_argument("--extract-timeout", type=float, default=1200.0, help="Per-video extraction timeout in seconds")
    p.add_argument("--retry-failed", action="store_true", help="Reset failed_dl/failed_extract videos back to pending on resume")
    p.add_argument("--yt-dlp-bin", default="yt-dlp", help="yt-dlp executable path or name")
    p.add_argument("--python-bin", default=sys.executable, help="Python executable for extractor subprocess")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    orch = PipelineOrchestrator(args)
    return orch.run()


if __name__ == "__main__":
    raise SystemExit(main())
