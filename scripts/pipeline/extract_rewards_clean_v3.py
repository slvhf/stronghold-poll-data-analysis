
import json, sys, time
import os
from pathlib import Path
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parents[2]
EXT = Path(os.environ.get("SHOP_VOD_EXTRACTED_DIR", str(REPO_ROOT / "pipeline_run" / "extracted")))
OUT = Path(os.environ.get("SHOP_VOD_OUT_DIR", str(REPO_ROOT / "data" / "dataset_mega_v3")))
MANIFEST = Path(os.environ.get("SHOP_VOD_MANIFEST", str(REPO_ROOT / "data" / "discovery" / "manifest.jsonl")))
ROLLS_PQ = OUT / "rolls_raw_clean.parquet"

t0 = time.time()
# Get uploader, version_hint, video_resolution from rolls_raw_clean.parquet + manifest
meta_by_vid = {}
if ROLLS_PQ.exists():
    rdf = pd.read_parquet(ROLLS_PQ, columns=["video_id", "uploader", "version_hint", "video_resolution", "inferred_active_core_bonds"])
    for vid, g in rdf.groupby("video_id"):
        meta_by_vid[vid] = (
            str(g["uploader"].iat[0]),
            str(g["version_hint"].iat[0]),
            str(g["video_resolution"].iat[0]),
            str(g["inferred_active_core_bonds"].iat[0]),
        )

rows = []
raw_events = 0
dedup_dropped = 0
vids_with_rew = 0

for qp in sorted(EXT.glob("*.qc.json")):
    try:
        q = json.loads(qp.read_text(encoding="utf-8"))
    except Exception:
        continue
    if not q.get("accepted"):
        continue
    vid = q.get("video_id") or qp.name.replace(".qc.json", "")
    sp = EXT / f"{vid}.snapshots.jsonl"
    if not sp.exists():
        continue
    up, vh, res, cores = meta_by_vid.get(vid, ("", "unknown_act3", f"{(q.get('resolution') or [0,0])[0]}x{(q.get('resolution') or [0,0])[1]}", ""))

    # Load all snapshots of this video so we can also inspect consecutive frames / dedup
    vid_rew = []
    for ln in sp.open(encoding="utf-8", errors="ignore"):
        if '"reward_offer"' not in ln:
            continue
        try:
            rec = json.loads(ln)
        except Exception:
            continue
        if rec.get("event_type") != "reward_offer":
            continue
        raw_events += 1
        occ = [s for s in (rec.get("slots") or []) if s.get("status") == "OCCUPIED"]
        if not occ:
            continue
        ts = float(rec.get("ts_sec", 0.0))
        slvl = int(rec.get("shop_level") or 0)
        rd = int(rec.get("round") or 0)
        exp_t = min(6, slvl + 1) if slvl >= 1 else 0
        # Sort occupied slots left-to-right by slot_idx
        occ.sort(key=lambda s: int(s.get("slot_idx", 0)))
        ids = tuple(str(s.get("id") or "") for s in occ)
        id_set = frozenset(x for x in ids if x)
        confs = [float(s.get("conf") or 0.0) for s in occ]
        mean_c = sum(confs) / len(confs) if confs else 0.0
        # Deduplicate consecutive frames of the SAME reward popup!
        # Two consecutive reward_offer snapshots within 5s with same round and >=2 shared IDs (or subset of IDs) -> merge keeping the one with more cards / higher conf!
        if vid_rew:
            prev = vid_rew[-1]
            dt = ts - prev["ts_sec"]
            same_popup = (
                0.0 <= dt <= 6.0
                and prev["round"] == rd
                and prev["shop_level"] == slvl
                and (
                    (len(id_set & prev["_id_set"]) >= 2)
                    or (len(id_set) >= 1 and (id_set <= prev["_id_set"] or prev["_id_set"] <= id_set) and dt <= 2.5)
                )
            )
            if same_popup:
                dedup_dropped += 1
                # Keep better record (prefer 3 valid cards, then higher mean_conf)
                cur_score = (sum(1 for x in ids if x), len(occ), mean_c)
                if cur_score > prev["_score"]:
                    vid_rew[-1] = {
                        "video_id": vid, "uploader": up, "version_hint": vh, "video_resolution": res,
                        "inferred_active_core_bonds": cores,
                        "ts_sec": ts, "round": rd, "shop_level": slvl, "expected_tier": exp_t,
                        "n_occ": len(occ), "occ": occ, "_id_set": id_set, "_score": cur_score,
                    }
                continue
        vid_rew.append({
            "video_id": vid, "uploader": up, "version_hint": vh, "video_resolution": res,
            "inferred_active_core_bonds": cores,
            "ts_sec": ts, "round": rd, "shop_level": slvl, "expected_tier": exp_t,
            "n_occ": len(occ), "occ": occ, "_id_set": id_set, "_score": (sum(1 for x in ids if x), len(occ), mean_c),
        })

    if vid_rew:
        vids_with_rew += 1
    rd_seq = {}
    for seq_m, item in enumerate(vid_rew):
        rd = item["round"]
        rd_seq[rd] = rd_seq.get(rd, 0) + 1
        occ = item["occ"]
        row = {
            "video_id": item["video_id"],
            "uploader": item["uploader"],
            "version_hint": item["version_hint"],
            "video_resolution": item["video_resolution"],
            "inferred_active_core_bonds": item["inferred_active_core_bonds"],
            "reward_seq_in_match": seq_m,
            "reward_seq_in_round": rd_seq[rd] - 1,
            "ts_sec": item["ts_sec"],
            "round": rd,
            "shop_level": item["shop_level"],
            "expected_tier": item["expected_tier"],
            "n_occ": item["n_occ"],
        }
        valid_ids = []
        valid_tiers = []
        confs = []
        zero_p = 0; rh = 0; diy_cnt = 0
        for j in range(3):
            if j < len(occ):
                s = occ[j]
                oid = str(s.get("id") or "")
                nm = str(s.get("name") or "")
                tr = int(s.get("tier") or 0)
                cf = float(s.get("conf") or 0.0)
                bs = "|".join(s.get("bonds") or [])
                isd = bool(s.get("is_diy"))
                pr = s.get("price")
                rhd = bool(s.get("reward_hdr"))
                if oid: valid_ids.append(oid)
                if tr > 0: valid_tiers.append(tr)
                confs.append(cf)
                if pr == 0: zero_p += 1
                if rhd: rh += 1
                if isd: diy_cnt += 1
            else:
                oid = ""; nm = ""; tr = 0; cf = 0.0; bs = ""; isd = False
            row[f"c{j}_op_id"] = oid
            row[f"c{j}_name"] = nm
            row[f"c{j}_tier"] = tr
            row[f"c{j}_conf"] = cf
            row[f"c{j}_is_diy"] = isd
            row[f"c{j}_bonds"] = bs
        row["n_valid_cards"] = len(valid_ids)
        row["n_zero_price"] = zero_p
        row["n_reward_hdr"] = rh
        row["n_diy_cards"] = diy_cnt
        row["min_conf"] = min(confs) if confs else 0.0
        row["mean_conf"] = sum(confs) / len(confs) if confs else 0.0
        row["all_match_expected_tier"] = (len(valid_tiers) == 3 and item["expected_tier"] > 0 and all(t == item["expected_tier"] for t in valid_tiers))
        row["has_dup_in_3"] = (len(valid_ids) == 3 and len(set(valid_ids)) < 3)
        row["is_clean_3card_reward"] = bool(
            item["n_occ"] == 3
            and len(valid_ids) == 3
            and row["all_match_expected_tier"]
            and row["min_conf"] >= 0.70
        )
        rows.append(row)

df = pd.DataFrame(rows)
out_pq = OUT / "reward_offers_clean.parquet"
df.to_parquet(out_pq, index=False)
print(f"REWARDS DONE in {time.time()-t0:.1f}s: raw={raw_events:,} -> dedup={len(df):,} (dropped={dedup_dropped:,}) across {vids_with_rew} videos", flush=True)
print(f"  clean_3card_reward={int(df.is_clean_3card_reward.sum()):,} | n_valid==3: {int((df.n_valid_cards==3).sum()):,} | has_dup_in_3 (clean): {int(df[df.is_clean_3card_reward].has_dup_in_3.sum())}", flush=True)
print("  clean_3card by expected_tier:", df[df.is_clean_3card_reward].expected_tier.value_counts().sort_index().to_dict(), flush=True)
