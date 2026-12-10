
import concurrent.futures, ctypes, json, os, shutil, sqlite3, subprocess, sys, time
import os
from pathlib import Path
import cv2, numpy as np
from rapidocr import RapidOCR

sys.stdout.reconfigure(encoding="utf-8")
REPO_ROOT = Path(__file__).resolve().parents[2]
EXT_DIR = Path(os.environ.get("SHOP_VOD_EXTRACTED_DIR", str(REPO_ROOT / "pipeline_run" / "extracted")))
DB_PATH = Path(os.environ.get("SHOP_VOD_STATE_DB", str(REPO_ROOT / "pipeline_run" / "state.sqlite")))
ARCH_ROOT = Path(os.environ.get("SHOP_VOD_ARCHIVE_DIR", str(REPO_ROOT / "archive")))
NON_ABYSS = ("绝境", "险境", "单人", "标准", "进阶", "规程20")

_OCR = None
def _init_worker():
    global _OCR
    try:
        h = ctypes.windll.kernel32.GetCurrentProcess()
        ctypes.windll.kernel32.SetProcessAffinityMask(h, 0xFFF)
        ctypes.windll.kernel32.SetPriorityClass(h, 0x00008000)
    except Exception:
        pass
    _OCR = RapidOCR(params={"EngineConfig.onnxruntime.intra_op_num_threads": 1, "EngineConfig.onnxruntime.inter_op_num_threads": 1})

def probe_dur(mp4_s):
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", mp4_s],
            timeout=8,
        ).decode("utf-8", "ignore").strip()
        return float(out)
    except Exception:
        return 0.0

def scan_one_mp4(item):
    qp_s, vid, mp4_s = item
    if not mp4_s or not os.path.exists(mp4_s):
        return (qp_s, vid, False, "no_mp4")
    dur = probe_dur(mp4_s)
    if dur <= 5:
        return (qp_s, vid, False, "short")
    abyss_hits = 0
    non_abyss_hits = 0
    hit_texts = []
    # Check ONLY 2 fast keyframe seeks: mid-match top-left badge + second mid-match top-left badge
    for frac in (0.35, 0.70):
        t = dur * frac
        try:
            raw = subprocess.check_output(
                [
                    "ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", mp4_s,
                    "-frames:v", "1",
                    "-vf", "crop=iw*0.30:ih*0.11:iw*0.01:ih*0.005,scale=512:-2",
                    "-f", "image2pipe", "-vcodec", "png", "-"
                ],
                timeout=8,
            )
        except Exception:
            continue
        if not raw:
            continue
        im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            continue
        res = _OCR(im, use_cls=False)
        for txt in (res.txts or ()):
            s = str(txt).replace(" ", "")
            if any(nb in s for nb in NON_ABYSS):
                non_abyss_hits += 1
                hit_texts.append(f"NON:{s}")
            elif "终极模拟" in s or "终极" in s or "经级" in s or "终级" in s:
                abyss_hits += 1
                hit_texts.append(f"ABYSS:{s}")
        if non_abyss_hits >= 1 or abyss_hits >= 1:
            break
    ok_ver = (non_abyss_hits == 0) and (abyss_hits >= 1)
    return (qp_s, vid, ok_ver, f"abyss={abyss_hits},non={non_abyss_hits},{hit_texts[:2]}")

def main():
    t0 = time.time()
    mp4_map = {p.stem: p for p in ARCH_ROOT.rglob("*.mp4")}
    rule1_recover = []
    rule2_items = []
    q_cache = {}
    kept_non_abyss = 0
    for qp in sorted(EXT_DIR.glob("*.qc.json")):
        try:
            q = json.loads(qp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if q.get("accepted"):
            continue
        if (q.get("reject_reasons") or []) != ["mode_not_verified_abyss_4p"]:
            continue
        vid = q.get("video_id") or qp.name.replace(".qc.json", "")
        ev = q.get("mode_evidence") or {}
        if int(ev.get("non_abyss_hits", 0) or 0) > 0:
            kept_non_abyss += 1
            continue
        ah = int(ev.get("abyss_text_hits", 0) or 0)
        rf = int(ev.get("red_title_frames", 0) or 0)
        if ah >= 1 and rf >= 3:
            rule1_recover.append((qp, q, vid, f"inframe_abyss_ocr_dark_sidebar(ah={ah},red={rf})"))
        else:
            q_cache[str(qp)] = (qp, q)
            mp4 = mp4_map.get(vid)
            rule2_items.append((str(qp), vid, str(mp4) if mp4 else ""))

    print(f"Rule 1 instant: {len(rule1_recover)} | Rule 2 2-frame scan: {len(rule2_items)} | Kept non-abyss: {kept_non_abyss}", flush=True)
    rule2_recover = []
    if rule2_items:
        with concurrent.futures.ProcessPoolExecutor(max_workers=6, initializer=_init_worker) as ex:
            futs = [ex.submit(scan_one_mp4, it) for it in rule2_items]
            done = 0
            for fut in concurrent.futures.as_completed(futs):
                qp_s, vid, ok_ver, reason = fut.result()
                done += 1
                if ok_ver:
                    qp, q = q_cache[qp_s]
                    rule2_recover.append((qp, q, vid, f"offline_2f_verified({reason})"))
                if done % 10 == 0 or done == len(rule2_items):
                    print(f"  [SCAN] {done}/{len(rule2_items)} | verified={len(rule2_recover)} ({time.time()-t0:.1f}s)", flush=True)

    all_recover = rule1_recover + rule2_recover
    print(f"TOTAL_RECOVERED={len(all_recover)} | added_raw_rolls={sum(int(q.get('num_refreshes',0) or 0) for _, q, _, _ in all_recover):,}", flush=True)
    conn = sqlite3.connect(str(DB_PATH))
    moved_mp4 = 0
    for qp, q, vid, why in all_recover:
        q["accepted"] = True
        q["mode_verified"] = True
        q["reject_reasons"] = []
        ev = q.get("mode_evidence") or {}
        ev["offline_recovered"] = True
        ev["offline_recovered_reason"] = why
        q["mode_evidence"] = ev
        qp.write_text(json.dumps(q, ensure_ascii=False, indent=2), encoding="utf-8")
        conn.execute("UPDATE videos SET state='done_accepted', reject_reasons='[]' WHERE video_id=?", (vid,))
        mp4 = mp4_map.get(vid)
        if mp4 is not None and mp4.exists() and "rejected" in mp4.parts:
            dst_dir = ARCH_ROOT / "accepted" / mp4.parent.name
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / mp4.name
            try:
                shutil.move(str(mp4), str(dst))
                moved_mp4 += 1
            except Exception:
                pass
    conn.commit()
    print("SQLITE_STAGE1:", conn.execute("SELECT COUNT(*), COALESCE(SUM(num_refreshes),0) FROM videos WHERE state='done_accepted'").fetchone(), "moved=", moved_mp4, flush=True)
    conn.close()

if __name__ == "__main__":
    main()
