#!/usr/bin/env python3
"""
Comprehensive unit & end-to-end self-tests for `run_pipeline.py` and `clean_dataset.py`
using synthetic mock data + the real `v3_1_1_shop_spec.json` and `theoretical_baseline.py`.
"""

from __future__ import annotations

import csv
import json
import os
import random
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

STUDY_DIR = Path(__file__).resolve().parent
SPEC_PATH = STUDY_DIR / "v3_1_1_shop_spec.json"
RUN_PIPELINE_PY = STUDY_DIR / "run_pipeline.py"
CLEAN_DATASET_PY = STUDY_DIR / "clean_dataset.py"


MOCK_YT_DLP_CODE = r'''
import os, sys, time
from pathlib import Path

args = sys.argv[1:]
# Verify proxy env stripping & --proxy "" argument
for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    if k in os.environ and os.environ[k]:
        print(f"PROXY LEAKED: {k}={os.environ[k]}", file=sys.stderr)
        sys.exit(91)
if os.environ.get("NO_PROXY") != "*":
    print(f"NO_PROXY NOT SET TO *: {os.environ.get('NO_PROXY')!r}", file=sys.stderr)
    sys.exit(92)
if "--proxy" not in args:
    print("MISSING --proxy arg", file=sys.stderr)
    sys.exit(93)
p_idx = args.index("--proxy")
if p_idx + 1 >= len(args) or args[p_idx + 1] != "":
    print(f"--proxy value not empty: {args[p_idx+1:p_idx+2]}", file=sys.stderr)
    sys.exit(94)

out_idx = args.index("-o")
out_tmpl = args[out_idx + 1]
url = args[-1]

if "FAIL_DL" in url:
    time.sleep(0.05)
    print("ERROR: Simulated 404/network failure", file=sys.stderr)
    sys.exit(1)

out_file = Path(out_tmpl.replace("%(ext)s", "mp4"))
out_file.parent.mkdir(parents=True, exist_ok=True)
# Simulate downloading & record concurrent tmp_videos count
part_file = out_file.with_suffix(".mp4.part")
part_file.write_bytes(b"partial")
time.sleep(0.08)
part_file.unlink()
out_file.write_bytes(b"FAKE_MP4_DATA_" + url.encode("utf-8"))

# Record peak count of real .mp4 files in tmp_videos
peak_log = out_file.parent.parent / "peak_tmp_count.log"
cur_cnt = len([p for p in out_file.parent.glob("*.mp4")])
with peak_log.open("a", encoding="utf-8") as f:
    f.write(f"{time.time():.6f} {out_file.name} {cur_cnt}\n")
print(f"Downloaded {out_file.name}")
'''


MOCK_EXTRACTOR_CODE = r'''
import argparse, json, sys, time
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--video", required=True)
p.add_argument("--video-id", required=True)
p.add_argument("--out-dir", required=True)
p.add_argument("--fps", type=float, default=3.5)
p.add_argument("--threads", type=int, default=2)
p.add_argument("--save-calib-png", action="store_true")
p.add_argument("--save-audit-crops", action="store_true")
args = p.parse_args()

out_dir = Path(args.out_dir)
out_dir.mkdir(parents=True, exist_ok=True)
vid = args.video_id

call_log = out_dir.parent / "extract_calls.log"
with call_log.open("a", encoding="utf-8") as f:
    f.write(f"{time.time():.6f} {vid} {args.video}\n")

# Record tmp_videos count during active extraction too
tmp_dir = out_dir.parent / "tmp_videos"
if tmp_dir.exists():
    peak_log = out_dir.parent / "peak_tmp_count.log"
    cur_cnt = len([x for x in tmp_dir.glob("*.mp4")])
    with peak_log.open("a", encoding="utf-8") as f:
        f.write(f"{time.time():.6f} EXTRACT_{vid} {cur_cnt}\n")

time.sleep(0.18)

if "FAIL_EXT" in vid:
    print("Simulated extractor crash!", file=sys.stderr)
    sys.exit(2)

accepted = ("REJECTED" not in vid)
num_refreshes = 100 if accepted else 12
num_card_draws = 480 if accepted else 48
qc = {
    "video_id": vid,
    "accepted": accepted,
    "reject_reasons": [] if accepted else ["low_slot_match_rate"],
    "num_refreshes": num_refreshes,
    "num_card_draws": num_card_draws,
    "slot_match_rate": 0.96 if accepted else 0.42,
    "tier_badge_agree_rate": 0.98 if accepted else 0.55,
    "level_slot_consistency": 0.99 if accepted else 0.60,
    "observed_core_bonds": ["yanShip", "sargonShip", "victoriaShip", "kjeragShip", "egirShip"],
    "inferred_banned_core_bonds": ["siracusaShip", "kazimierzShip", "ursusShip", "iberiaShip", "lethaniaShip"],
    "observed_diy_names": [],
}
(out_dir / f"{vid}.qc.json").write_text(json.dumps(qc, indent=2), encoding="utf-8")
(out_dir / f"{vid}.rolls.csv").write_text("t_sec,round,shop_level,event_type\n", encoding="utf-8")
(out_dir / f"{vid}.snapshots.jsonl").write_text("{}\n", encoding="utf-8")
'''


def test_pipeline_orchestrator() -> None:
    print("\n=== TEST 1 & 2: run_pipeline.py (bounded queue, local pilot priority, error isolation, resume & crash recovery) ===")
    tmp_root = Path(tempfile.mkdtemp(prefix="test_shop_pipe_"))
    try:
        mock_yt = tmp_root / "mock_yt_dlp.py"
        mock_ext = tmp_root / "mock_extractor.py"
        mock_yt.write_text(MOCK_YT_DLP_CODE, encoding="utf-8")
        mock_ext.write_text(MOCK_EXTRACTOR_CODE, encoding="utf-8")

        pilot_dir = tmp_root / "videos"
        pilot_dir.mkdir(parents=True)
        pilot1 = pilot_dir / "BV1PILOT0001.mp4"
        pilot2 = pilot_dir / "BV1PILOT0002_p02.mp4"
        pilot1.write_bytes(b"PILOT_VIDEO_1_DO_NOT_DELETE")
        pilot2.write_bytes(b"PILOT_VIDEO_2_DO_NOT_DELETE")

        manifest_path = tmp_root / "manifest.jsonl"
        manifest_rows = [
            # Put remote entries BEFORE pilots in manifest to verify pilots are STILL prioritized first!
            {
                "match_id": "BV1REM0001",
                "bvid": "BV1REM0001",
                "page": 1,
                "url": "https://www.bilibili.com/video/BV1REM0001",
                "uploader": "UpA",
                "title": "Remote 1",
                "part_name": "P1",
                "upload_date": "20261205",
                "pubdate": 1796464800,
                "duration_sec": 2400,
                "band_hint_id": "band_bond",
                "band_hint_name": "贾维",
                "band_modifies_shop": False,
                "local_path": None,
                "manifest_rank": 1,
            },
            {
                "match_id": "BV1REM_FAIL_DL",
                "bvid": "BV1REM_FAIL_DL",
                "page": 1,
                "url": "https://www.bilibili.com/video/BV1REM_FAIL_DL",
                "uploader": "UpB",
                "title": "Fail DL",
                "part_name": "",
                "upload_date": "20261205",
                "pubdate": 1796464800,
                "duration_sec": 2400,
                "band_hint_id": "band_fund",
                "band_modifies_shop": False,
                "local_path": None,
                "manifest_rank": 2,
            },
            {
                "match_id": "BV1REM_FAIL_EXT",
                "bvid": "BV1REM_FAIL_EXT",
                "page": 1,
                "url": "https://www.bilibili.com/video/BV1REM_FAIL_EXT",
                "uploader": "UpC",
                "title": "Fail Ext",
                "part_name": "",
                "upload_date": "20261205",
                "pubdate": 1796464800,
                "duration_sec": 2400,
                "band_hint_id": "band_fund",
                "band_modifies_shop": False,
                "local_path": None,
                "manifest_rank": 3,
            },
            {
                "match_id": "BV1REM_REJECTED",
                "bvid": "BV1REM_REJECTED",
                "page": 1,
                "url": "https://www.bilibili.com/video/BV1REM_REJECTED",
                "uploader": "UpD",
                "title": "Rejected QC",
                "part_name": "",
                "upload_date": "20261205",
                "pubdate": 1796464800,
                "duration_sec": 2400,
                "band_hint_id": "band_fund",
                "band_modifies_shop": False,
                "local_path": None,
                "manifest_rank": 4,
            },
            {
                "match_id": "BV1PILOT0001",
                "bvid": "BV1PILOT0001",
                "page": 1,
                "url": "https://www.bilibili.com/video/BV1PILOT0001",
                "uploader": "PilotUp",
                "title": "Pilot 1",
                "part_name": "",
                "upload_date": "20261205",
                "pubdate": 1796464800,
                "duration_sec": 2400,
                "band_hint_id": "band_bond",
                "band_modifies_shop": False,
                "local_path": str(pilot1),
                "manifest_rank": 5,
            },
            {
                "match_id": "BV1PILOT0002_p02",
                "bvid": "BV1PILOT0002",
                "page": 2,
                "total_pages": 5,
                "url": "https://www.bilibili.com/video/BV1PILOT0002?p=2",
                "uploader": "PilotUp",
                "title": "Pilot 2",
                "part_name": "p2",
                "upload_date": "20261205",
                "pubdate": 1796464800,
                "duration_sec": 2400,
                "band_hint_id": "band_bond",
                "band_modifies_shop": False,
                # Omit local_path to test auto-discovery inside `videos/`!
                "local_path": None,
                "manifest_rank": 6,
            },
        ]
        for i in range(2, 8):
            manifest_rows.append(
                {
                    "match_id": f"BV1REM000{i}",
                    "bvid": f"BV1REM000{i}",
                    "page": 1,
                    "url": f"https://www.bilibili.com/video/BV1REM000{i}",
                    "uploader": f"Up{i}",
                    "title": f"Remote {i}",
                    "part_name": "",
                    "upload_date": "20261206",
                    "pubdate": 1796551200,
                    "duration_sec": 2400,
                    "band_hint_id": "band_bond",
                    "band_modifies_shop": False,
                    "local_path": None,
                    "manifest_rank": 5 + i,
                }
            )

        with manifest_path.open("w", encoding="utf-8") as f:
            for r in manifest_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        work_dir = tmp_root / "pipeline_run"
        # Inject fake proxy env vars to prove run_pipeline.py strips them for yt-dlp!
        test_env = dict(os.environ)
        test_env["HTTP_PROXY"] = "http://127.0.0.1:17972"
        test_env["HTTPS_PROXY"] = "http://127.0.0.1:17972"
        test_env["ALL_PROXY"] = "socks5://127.0.0.1:17972"

        # --- RUN 1: Stop early at target-refreshes=300 (3 accepted videos) with max-queued-videos=2 ---
        cmd1 = [
            sys.executable,
            str(RUN_PIPELINE_PY),
            "--manifest",
            str(manifest_path),
            "--work-dir",
            str(work_dir),
            "--target-refreshes",
            "300",
            "--max-videos",
            "12",
            "--dl-workers",
            "3",
            "--extract-workers",
            "2",
            "--max-queued-videos",
            "2",
            "--extractor-script",
            str(mock_ext),
            "--yt-dlp-bin",
            str(mock_yt),
            "--videos-dir",
            str(pilot_dir),
        ]
        r1 = subprocess.run(cmd1, env=test_env, capture_output=True, text=True)
        assert r1.returncode == 0, f"Run 1 failed rc={r1.returncode}:\n{r1.stdout}\n{r1.stderr}"

        # Verify pilots still exist and were NEVER deleted
        assert pilot1.exists() and pilot2.exists(), "Pre-existing pilot videos were deleted!"
        # Verify tmp_videos is completely clean after auto-delete
        leftover_tmp = list((work_dir / "tmp_videos").glob("*"))
        assert len(leftover_tmp) == 0, f"Expected empty tmp_videos/, found: {leftover_tmp}"

        # Verify peak tmp_videos count <= max_queued_videos (2)
        peak_log = work_dir / "peak_tmp_count.log"
        if peak_log.exists():
            peaks = [int(line.strip().split()[-1]) for line in peak_log.read_text().splitlines() if line.strip()]
            assert max(peaks) <= 2, f"Bounded disk queue violated! max observed={max(peaks)} > 2"

        # Verify pilots were scheduled FIRST before remote videos
        calls1 = [line.strip().split()[1] for line in (work_dir / "extract_calls.log").read_text().splitlines() if line.strip()]
        assert set(calls1[:2]) == {"BV1PILOT0001", "BV1PILOT0002_p02"}, f"Pilots not extracted first! order={calls1}"

        prog1 = json.loads((work_dir / "progress.json").read_text(encoding="utf-8"))
        assert prog1["status"] == "completed_target", f"Expected completed_target, got {prog1}"
        assert prog1["total_refreshes"] >= 300, f"Expected >= 300 refreshes, got {prog1['total_refreshes']}"
        print(f"  [OK] Run 1 passed: accepted={prog1['accepted_videos']} total_refreshes={prog1['total_refreshes']} peak_tmp<=2 pilots_first=True")

        # --- Simulate unclean crash before Run 2 ---
        conn = sqlite3.connect(str(work_dir / "state.sqlite"))
        pending_ids = [
            r[0]
            for r in conn.execute(
                "SELECT video_id FROM videos WHERE state='pending' AND video_id LIKE 'BV1REM000%' ORDER BY manifest_rank"
            ).fetchall()
        ]
        assert len(pending_ids) >= 2, f"Expected >=2 pending videos for crash recovery test, got {pending_ids}"
        crash_dl_vid, crash_ext_vid = pending_ids[0], pending_ids[1]
        # 1) Simulate crashed download with leftover .part
        (work_dir / "tmp_videos" / f"{crash_dl_vid}.mp4.part").write_bytes(b"corrupt_part")
        conn.execute("UPDATE videos SET state='downloading' WHERE video_id=?", (crash_dl_vid,))
        # 2) Simulate crashed extraction with valid temp mp4
        resumed_mp4 = work_dir / "tmp_videos" / f"{crash_ext_vid}.mp4"
        resumed_mp4.write_bytes(b"VALID_RESUMED_TEMP_MP4")
        conn.execute(
            "UPDATE videos SET state='extracting', local_path=?, is_temp_video=1 WHERE video_id=?",
            (str(resumed_mp4), crash_ext_vid),
        )
        conn.commit()
        conn.close()

        # --- RUN 2: Resume with higher target (15000 = exhaust all 12 videos) ---
        cmd2 = [
            sys.executable,
            str(RUN_PIPELINE_PY),
            "--manifest",
            str(manifest_path),
            "--work-dir",
            str(work_dir),
            "--target-refreshes",
            "15000",
            "--max-videos",
            "12",
            "--dl-workers",
            "3",
            "--extract-workers",
            "2",
            "--max-queued-videos",
            "2",
            "--extractor-script",
            str(mock_ext),
            "--yt-dlp-bin",
            str(mock_yt),
            "--videos-dir",
            str(pilot_dir),
        ]
        r2 = subprocess.run(cmd2, env=test_env, capture_output=True, text=True)
        assert r2.returncode == 0, f"Run 2 failed rc={r2.returncode}:\n{r2.stdout}\n{r2.stderr}"

        # Verify zero duplicate extractions across Run 1 + Run 2
        all_calls = [line.strip().split()[1] for line in (work_dir / "extract_calls.log").read_text().splitlines() if line.strip()]
        assert len(all_calls) == len(set(all_calls)), f"Duplicate extraction on resume! calls={all_calls}"

        # Verify state DB exact terminal counts: 9 accepted (2 pilots + 7 remote), 1 rejected, 1 failed_dl, 1 failed_extract
        conn = sqlite3.connect(str(work_dir / "state.sqlite"))
        states = dict(conn.execute("SELECT video_id, state FROM videos").fetchall())
        conn.close()
        assert states["BV1REM_FAIL_DL"] == "failed_dl"
        assert states["BV1REM_FAIL_EXT"] == "failed_extract"
        assert states["BV1REM_REJECTED"] == "done_rejected"
        assert states[crash_dl_vid] == "done_accepted", f"Crashed downloading vid not recovered: {states[crash_dl_vid]}"
        assert states[crash_ext_vid] == "done_accepted", f"Crashed extracting vid not recovered: {states[crash_ext_vid]}"
        assert not (work_dir / "tmp_videos" / f"{crash_dl_vid}.mp4.part").exists()
        assert len(list((work_dir / "tmp_videos").glob("*"))) == 0, "Temp videos leaked after Run 2!"

        prog2 = json.loads((work_dir / "progress.json").read_text(encoding="utf-8"))
        assert prog2["accepted_videos"] == 9
        assert prog2["rejected_videos"] == 1
        assert prog2["failed_dl_videos"] == 1
        assert prog2["failed_extract_videos"] == 1
        assert prog2["total_refreshes"] == 900
        print(f"  [OK] Run 2 resume + crash recovery + error isolation passed: {prog2['accepted_videos']} accepted, 1 rejected, 1 fail_dl, 1 fail_ext, 0 duplicate runs")

        # --- RUN 3: Idempotent re-run when target already met ---
        calls_before_r3 = len(all_calls)
        cmd3 = cmd2.copy()
        cmd3[cmd3.index("15000")] = "500"
        r3 = subprocess.run(cmd3, env=test_env, capture_output=True, text=True)
        assert r3.returncode == 0
        calls_after_r3 = [line.strip().split()[1] for line in (work_dir / "extract_calls.log").read_text().splitlines() if line.strip()]
        assert len(calls_after_r3) == calls_before_r3, "Run 3 should have skipped all work when target already met!"
        print("  [OK] Run 3 idempotent target-already-met skip passed")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def test_clean_dataset() -> None:
    print("\n=== TEST 3: clean_dataset.py (dedup, transitions, ban inference, overlap/dup stats, DIY, audit sheet, theoretical check) ===")
    assert SPEC_PATH.exists(), f"Missing real spec: {SPEC_PATH}"
    spec = json.loads(SPEC_PATH.read_text(encoding="utf-8"))

    # Pick real v3_1_1 operators grouped by core bond & tier from spec
    core_ids = [b["bondId"] for b in spec["bonds"] if b["isCore"]]
    active_cores = set(core_ids[:5])   # 5 active core bonds
    banned_cores = set(core_ids[5:])   # 5 banned core bonds
    assert len(active_cores) == 5 and len(banned_cores) == 5

    ops_by_core: dict[str, list[dict]] = {cb: [] for cb in active_cores}
    ops_by_tier: dict[int, list[dict]] = {t: [] for t in range(1, 7)}
    diy_t5: list[dict] = []
    diy_t6: list[dict] = []

    for c in spec["chess_catalog"]:
        if c.get("isDiy"):
            if c["tier"] == 5:
                diy_t5.append(c)
            elif c["tier"] == 6:
                diy_t6.append(c)
            continue
        if not c.get("visible", True):
            continue
        cb_hit = [b for b in c.get("bonds", []) if b in core_ids]
        if cb_hit and cb_hit[0] in active_cores:
            ops_by_core[cb_hit[0]].append(c)
            ops_by_tier[int(c["tier"])].append(c)

    # Pick deterministic anchor ops for exact assertions
    yan_op = next(c for c in ops_by_core[core_ids[0]] if c["tier"] <= 4)
    sar_op = next(c for c in ops_by_core[core_ids[1]] if c["tier"] <= 4)
    vic_op = next(c for c in ops_by_core[core_ids[2]] if c["tier"] <= 4)
    kje_op = next(c for c in ops_by_core[core_ids[3]] if c["tier"] <= 4)
    egi_op = next(c for c in ops_by_core[core_ids[4]] if c["tier"] <= 4)
    t1_ops = [c for c in ops_by_tier[1]][:5]
    assert len(t1_ops) >= 3

    tmp_root = Path(tempfile.mkdtemp(prefix="test_shop_clean_"))
    try:
        work_dir = tmp_root / "pipeline_run"
        ext_dir = work_dir / "extracted"
        ext_dir.mkdir(parents=True)

        # Write manifest_snapshot.jsonl (3 videos: 2 normal + 1 shop-modifying band)
        manifest_entries = [
            {
                "match_id": "VID_WIDE_NORM",
                "bvid": "BV1TESTNORM01",
                "page": 1,
                "uploader": "TesterA",
                "upload_date": "20261206",
                "duration_sec": 3000,
                "band_hint_id": "band_bond",
                "band_hint_name": "贾维",
                "band_modifies_shop": False,
            },
            {
                "match_id": "VID_JSON_SHOPMOD",
                "bvid": "BV1TESTMOD02",
                "page": 1,
                "uploader": "TesterB",
                "upload_date": "20261206",
                "duration_sec": 2900,
                "band_hint_id": "band_yan",
                "band_hint_name": "杜遥夜",
                "band_modifies_shop": True,
            },
            {
                "match_id": "VID_LONG_NORM",
                "bvid": "BV1TESTLONG03",
                "page": 1,
                "uploader": "TesterA",
                "upload_date": "20261207",
                "duration_sec": 3100,
                "band_hint_id": "band_gain",
                "band_hint_name": "铃兰",
                "band_modifies_shop": False,
            },
        ]
        with (work_dir / "manifest_snapshot.jsonl").open("w", encoding="utf-8") as f:
            for e in manifest_entries:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")

        # Create synthetic audit crops for all 3 videos
        for vid_idx, e in enumerate(manifest_entries):
            vid = e["match_id"]
            cdir = ext_dir / f"{vid}_audit_crops"
            cdir.mkdir(parents=True)
            for k in range(4):
                im = Image.new("RGB", (320, 96), (40 + 30 * vid_idx, 50 + 20 * k, 80))
                dr = ImageDraw.Draw(im)
                dr.text((10, 35), f"{vid} crop #{k}", fill=(255, 255, 255))
                im.save(cdir / f"roll_{k:03d}.png")

        # --- Video 1: Wide format (`slot0_*`..`slot4_*`) testing ALL cleaning rules ---
        v1 = "VID_WIDE_NORM"
        v1_rows = []
        fieldnames_v1 = [
            "t_sec", "frame_idx", "round", "shop_level", "event_type", "k_slots", "active_bonds", "frozen_carryover",
        ]
        for i in range(5):
            fieldnames_v1.extend([
                f"slot{i}_op_id", f"slot{i}_tier", f"slot{i}_badge_tier", f"slot{i}_conf", f"slot{i}_frozen", f"slot{i}_empty",
            ])

        def make_wide_row(t, rnd, lv, ev, ops, confs=None, badges=None, frozen=None, empty=None, ab="", k_override=None):
            k = k_override if k_override is not None else len(ops)
            row = {
                "t_sec": t, "frame_idx": int(t * 3), "round": rnd, "shop_level": lv,
                "event_type": ev, "k_slots": k, "active_bonds": ab,
                "frozen_carryover": any(frozen or []),
            }
            for i in range(5):
                if i < len(ops):
                    op = ops[i]
                    row[f"slot{i}_op_id"] = op["chessId"] if op else ""
                    row[f"slot{i}_tier"] = op["tier"] if op else ""
                    row[f"slot{i}_badge_tier"] = (badges[i] if badges else (op["tier"] if op else ""))
                    row[f"slot{i}_conf"] = (confs[i] if confs else 0.92)
                    row[f"slot{i}_frozen"] = (frozen[i] if frozen else False)
                    row[f"slot{i}_empty"] = (empty[i] if empty else (op is None))
                else:
                    for suf in ("op_id", "tier", "badge_tier", "conf", "frozen", "empty"):
                        row[f"slot{i}_{suf}"] = ""
            return row

        # Row 0: Round 1, L1, 3 slots (valid baseline)
        v1_rows.append(make_wide_row(10.0, 1, 1, "round_start", [t1_ops[0], t1_ops[1], t1_ops[2]], ab=core_ids[0]))
        # Row 1: Exact duplicate timestamp (DROP: drop_exact_dup_timestamp)
        v1_rows.append(make_wide_row(10.0, 1, 1, "round_start", [t1_ops[0], t1_ops[1], t1_ops[2]], ab=core_ids[0]))
        # Row 2: Fast glitch duplicate dt=0.25 < 0.40 (DROP: drop_fast_glitch_dup)
        v1_rows.append(make_wide_row(10.25, 1, 1, "round_start", [t1_ops[0], t1_ops[1], t1_ops[2]], ab=core_ids[0]))

        # Row 3: Round 5, L4, 5 slots: [yan, sar, vic, kje, egi] (all 5 active cores, active_bonds=yanShip)
        v1_rows.append(make_wide_row(100.0, 5, 4, "round_start", [yan_op, sar_op, vic_op, kje_op, egi_op], ab=core_ids[0]))
        # Row 4: buy_only (buys sar_op & kje_op -> unbought remaining are [yan_op, vic_op, egi_op]) (DROP from primary!)
        v1_rows.append(make_wide_row(102.0, 5, 4, "buy_only", [yan_op, None, vic_op, None, egi_op], empty=[False, True, False, True, False], ab=core_ids[0]))
        # Row 5: manual_refresh -> [yan_op, sar_op, yan_op, yan_op, t1_ops[0]]
        #   -> same_page_dup_pairs == 3 (3 copies of yan_op -> C(3,2)=3)!
        #   -> prev_roll_overlap_count vs unbought [yan_op, vic_op, egi_op]:
        #      NOTE: sar_op was BOUGHT in buy_only, so overlap is ONLY min(3,1)=1 for yan_op!
        #      Wait: what if t1_ops[0] == vic_op or egi_op? Avoid accidental collision by ensuring distinct op!
        other_op = next(c for c in ops_by_core[core_ids[1]] if c["chessId"] not in {yan_op["chessId"], sar_op["chessId"], vic_op["chessId"], kje_op["chessId"], egi_op["chessId"]})
        v1_rows.append(make_wide_row(105.0, 5, 4, "manual_refresh", [yan_op, sar_op, yan_op, yan_op, other_op], ab=core_ids[0]))

        # Row 6: freeze_toggle (DROP)
        v1_rows.append(make_wide_row(106.0, 5, 4, "freeze_toggle", [yan_op, sar_op, yan_op, yan_op, other_op], frozen=[True, False, False, False, False]))
        # Row 7: level_up_expand (DROP)
        v1_rows.append(make_wide_row(108.0, 5, 5, "level_up_expand", [yan_op, sar_op, vic_op, kje_op, egi_op]))
        # Row 8: unknown_transition (DROP)
        v1_rows.append(make_wide_row(109.0, 5, 5, "unknown_transition", [yan_op, sar_op, vic_op, kje_op, egi_op]))

        # Row 9: free_refresh (KEPT, is_free_refresh=True, is_clean_baseline_roll=False)
        v1_rows.append(make_wide_row(120.0, 6, 5, "free_refresh", [yan_op, sar_op, vic_op, kje_op, egi_op], ab=core_ids[0]))
        # Row 10: frozen_carryover (KEPT, frozen_carryover=True, is_clean_baseline_roll=False)
        v1_rows.append(make_wide_row(130.0, 7, 5, "round_start", [yan_op, sar_op, vic_op, kje_op, egi_op], frozen=[True, False, False, False, False]))
        # Row 11: low conf 0.55 (KEPT, is_complete_roll=False, is_clean_baseline_roll=False)
        v1_rows.append(make_wide_row(140.0, 8, 6, "manual_refresh", [yan_op, sar_op, vic_op, kje_op, egi_op], confs=[0.95, 0.55, 0.91, 0.90, 0.88]))
        # Row 12: tier_mismatch (badge_tier != tier) (KEPT, is_complete_roll=False)
        v1_rows.append(make_wide_row(150.0, 9, 6, "manual_refresh", [yan_op, sar_op, vic_op, kje_op, egi_op], badges=[yan_op["tier"], 6 if sar_op["tier"] != 6 else 1, vic_op["tier"], kje_op["tier"], egi_op["tier"]]))

        # Invalid rows (DROPPED with exact drop counts!)
        # Row 13: invalid shop_level=7
        v1_rows.append(make_wide_row(160.0, 10, 7, "manual_refresh", [yan_op, sar_op, vic_op, kje_op, egi_op]))
        # Row 14: invalid round=16
        v1_rows.append(make_wide_row(170.0, 16, 6, "manual_refresh", [yan_op, sar_op, vic_op, kje_op, egi_op]))
        # Row 15: slot count mismatch (L6 expects 5, given 4)
        v1_rows.append(make_wide_row(180.0, 11, 6, "manual_refresh", [yan_op, sar_op, vic_op, kje_op], k_override=4))

        # Add 25 clean L6 baseline rolls with 2 DIY T5 + 1 DIY T6 observed for solid stats & high ban_inference_conf
        rng = random.Random(12345)
        pool_active_l6 = [c for t in range(1, 7) for c in ops_by_tier[t]]
        for j in range(25):
            if j == 0 and len(diy_t5) >= 2 and len(diy_t6) >= 1:
                chosen = [diy_t5[0], diy_t5[1], diy_t6[0], yan_op, sar_op]
            else:
                chosen = [rng.choice(pool_active_l6) for _ in range(5)]
            v1_rows.append(make_wide_row(200.0 + j * 5.0, 12, 6, "manual_refresh", chosen, ab=core_ids[0]))

        with (ext_dir / f"{v1}.rolls.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames_v1)
            w.writeheader()
            w.writerows(v1_rows)
        (ext_dir / f"{v1}.qc.json").write_text(
            json.dumps(
                {
                    "accepted": True,
                    "reject_reasons": [],
                    "num_refreshes": len(v1_rows),
                    "num_card_draws": len(v1_rows) * 5,
                    "slot_match_rate": 0.97,
                    "tier_badge_agree_rate": 0.98,
                    "level_slot_consistency": 0.99,
                    "observed_core_bonds": sorted(active_cores),
                    "inferred_banned_core_bonds": sorted(banned_cores),
                    "observed_diy_names": [],
                }
            ),
            encoding="utf-8",
        )

        # --- Video 2: JSON `slots` format + band_modifies_shop=True + briefing bans ---
        v2 = "VID_JSON_SHOPMOD"
        with (ext_dir / f"{v2}.rolls.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["t_sec", "round", "shop_level", "event_type", "slots"])
            w.writeheader()
            for j in range(10):
                slots_payload = [
                    {"slot": idx, "op_id": op["chessId"], "tier": op["tier"], "badge_tier": op["tier"], "conf": 0.93}
                    for idx, op in enumerate([yan_op, sar_op, vic_op, kje_op, egi_op])
                ]
                w.writerow({
                    "t_sec": 30.0 + j * 4.0, "round": 6, "shop_level": 5, "event_type": "manual_refresh",
                    "slots": json.dumps(slots_payload, ensure_ascii=False),
                })
        (ext_dir / f"{v2}.qc.json").write_text(
            json.dumps(
                {
                    "accepted": True,
                    "reject_reasons": [],
                    "num_refreshes": 10,
                    "num_card_draws": 50,
                    "slot_match_rate": 0.99,
                    "tier_badge_agree_rate": 1.0,
                    "level_slot_consistency": 1.0,
                    "briefing_banned_core_bonds": sorted(banned_cores),
                }
            ),
            encoding="utf-8",
        )

        # --- Video 3: Long format (1-row-per-slot) ---
        v3 = "VID_LONG_NORM"
        with (ext_dir / f"{v3}.rolls.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["roll_idx", "t_sec", "round", "shop_level", "event_type", "slot_idx", "op_id", "tier", "conf"])
            w.writeheader()
            for r_i in range(6):
                for s_i, op in enumerate([yan_op, sar_op, vic_op, kje_op]):
                    w.writerow({
                        "roll_idx": r_i, "t_sec": 20.0 + r_i * 3.0, "round": 3, "shop_level": 2,
                        "event_type": "manual_refresh", "slot_idx": s_i, "op_id": op["chessId"], "tier": op["tier"], "conf": 0.91,
                    })
        (ext_dir / f"{v3}.qc.json").write_text(
            json.dumps({"accepted": True, "reject_reasons": [], "num_refreshes": 6, "num_card_draws": 24, "slot_match_rate": 0.95}),
            encoding="utf-8",
        )

        # --- Run clean_dataset.py ---
        out_dir = tmp_root / "dataset_final"
        cmd = [
            sys.executable,
            str(CLEAN_DATASET_PY),
            "--work-dir",
            str(work_dir),
            "--spec",
            str(SPEC_PATH),
            "--out-dir",
            str(out_dir),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, f"clean_dataset.py failed rc={res.returncode}:\n{res.stdout}\n{res.stderr}"

        # Assert all required artifacts exist
        for fn in (
            "rolls_raw_clean.csv",
            "rolls_raw_clean.parquet",
            "all_transitions_clean.parquet",
            "card_draws_clean.csv",
            "card_draws_clean.parquet",
            "matches_summary.csv",
            "cleaning_report.json",
            "audit_random_100.png",
        ):
            p = out_dir / fn
            assert p.exists() and p.stat().st_size > 0, f"Missing or empty output: {p}"

        report = json.loads((out_dir / "cleaning_report.json").read_text(encoding="utf-8"))
        drops = report["drop_counts"]
        assert drops.get("drop_exact_dup_timestamp") == 1, f"drops={drops}"
        assert drops.get("drop_fast_glitch_dup") == 1, f"drops={drops}"
        assert drops.get("drop_event_buy_only") == 1, f"drops={drops}"
        assert drops.get("drop_event_freeze_toggle") == 1, f"drops={drops}"
        assert drops.get("drop_event_level_up_expand") == 1, f"drops={drops}"
        assert drops.get("drop_event_unknown_transition") == 1, f"drops={drops}"
        assert drops.get("drop_invalid_shop_level") == 1, f"drops={drops}"
        assert drops.get("drop_invalid_round") == 1, f"drops={drops}"
        assert drops.get("drop_slot_count_mismatch") == 1, f"drops={drops}"

        rolls_df = pd.read_parquet(out_dir / "rolls_raw_clean.parquet")
        cards_df = pd.read_parquet(out_dir / "card_draws_clean.parquet")
        trans_df = pd.read_parquet(out_dir / "all_transitions_clean.parquet")
        matches_df = pd.read_csv(out_dir / "matches_summary.csv")

        # Verify buy_only was preserved in all_transitions_clean.parquet
        assert (trans_df["event_type"] == "buy_only").sum() == 1

        # Verify Row 5 (t_sec=105.0) exact same-page dup & post-buy_only overlap!
        r5 = rolls_df[(rolls_df["video_id"] == v1) & (rolls_df["t_sec"] == 105.0)].iloc[0]
        assert int(r5["same_page_dup_pairs"]) == 3, f"Expected 3 dup pairs, got {r5['same_page_dup_pairs']}"
        assert bool(r5["same_page_has_dup"]) is True
        assert int(r5["prev_roll_overlap_count"]) == 1, f"Expected overlap=1 (post buy_only), got {r5['prev_roll_overlap_count']}"
        assert bool(r5["prev_roll_same_level"]) is True

        # Verify free_refresh, frozen_carryover, band_modifies_shop, low-conf, tier_mismatch flags
        r_free = rolls_df[(rolls_df["video_id"] == v1) & (rolls_df["t_sec"] == 120.0)].iloc[0]
        assert bool(r_free["is_free_refresh"]) is True and bool(r_free["is_complete_roll"]) is True and bool(r_free["is_clean_baseline_roll"]) is False

        r_frz = rolls_df[(rolls_df["video_id"] == v1) & (rolls_df["t_sec"] == 130.0)].iloc[0]
        assert bool(r_frz["frozen_carryover"]) is True and bool(r_frz["is_clean_baseline_roll"]) is False

        r_lowc = rolls_df[(rolls_df["video_id"] == v1) & (rolls_df["t_sec"] == 140.0)].iloc[0]
        assert bool(r_lowc["is_complete_roll"]) is False and bool(r_lowc["is_clean_baseline_roll"]) is False

        r_tm = rolls_df[(rolls_df["video_id"] == v1) & (rolls_df["t_sec"] == 150.0)].iloc[0]
        assert int(r_tm["n_tier_mismatches"]) == 1 and bool(r_tm["is_complete_roll"]) is False

        v2_rolls = rolls_df[rolls_df["video_id"] == v2]
        assert len(v2_rolls) == 10
        assert bool(v2_rolls["band_modifies_shop"].all()) is True
        assert bool(v2_rolls["is_complete_roll"].all()) is True
        assert bool((~v2_rolls["is_clean_baseline_roll"]).all()) is True

        # Verify long format video 3 parsed all 6 rolls x 4 slots = 24 draws
        v3_rolls = rolls_df[rolls_df["video_id"] == v3]
        assert len(v3_rolls) == 6
        assert len(cards_df[cards_df["video_id"] == v3]) == 24

        # Verify active_bond matching on Round 5 L4 row (t_sec=100.0: yan_op matches active_bonds=yanShip, egi_op does not)
        c100 = cards_df[(cards_df["video_id"] == v1) & (cards_df["t_sec"] == 100.0)]
        yan_match = c100[c100["op_id"] == yan_op["chessId"]]["slot_matches_active_bond"].iloc[0]
        egi_match = c100[c100["op_id"] == egi_op["chessId"]]["slot_matches_active_bond"].iloc[0]
        assert bool(yan_match) is True and bool(egi_match) is False

        # Verify ban inference & DIY counts in matches_summary.csv
        m1 = matches_df[matches_df["video_id"] == v1].iloc[0]
        assert int(m1["n_observed_core_bonds"]) == 5
        assert set(str(m1["inferred_banned_core_bonds"]).split("|")) == banned_cores
        assert float(m1["ban_inference_conf"]) > 0.95
        assert int(m1["num_diy_observed_in_match_t5"]) == 2
        assert int(m1["num_diy_observed_in_match_t6"]) == 1

        m2 = matches_df[matches_df["video_id"] == v2].iloc[0]
        assert m2["ban_inference_source"] == "briefing+observed"
        assert float(m2["ban_inference_conf"]) > 0.95

        # Verify empirical vs theoretical check used real theoretical_baseline.py!
        theo = report["empirical_vs_theoretical"]
        assert "theoretical_baseline.py" in theo["theoretical_source"], f"Unexpected theo source: {theo['theoretical_source']}"
        assert "6" in theo["by_shop_level"] and theo["by_shop_level"]["6"]["theo_same_page_dup_iid"] is not None

        # Verify audit_random_100.png covers all 3 videos & opens cleanly via PIL
        sheet = report["audit_contact_sheet"]
        assert sheet["created"] is True and sheet["num_tiles"] == 12 and sheet["num_videos_represented"] == 3
        with Image.open(out_dir / "audit_random_100.png") as im:
            assert im.size[0] > 400 and im.size[1] > 200

        print(
            f"  [OK] clean_dataset.py passed all assertions: rolls={len(rolls_df)}, draws={len(cards_df)}, "
            f"drops={sum(drops.values())}, theo_src={theo['theoretical_source']}, audit_tiles={sheet['num_tiles']}"
        )
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    test_pipeline_orchestrator()
    test_clean_dataset()
    print("\nALL SELF-TESTS PASSED WITH ZERO ERRORS!")
