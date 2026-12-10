"""Cross-match archived videos using 4-player left avatars, top-center per-round enemy counts, and solved 10-bond Ban signatures."""
import json
from itertools import combinations, permutations
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset_mega"
VERS = Path(r"data/game_spec")
PERMS4 = list(permutations(range(4)))


def solve_bans(rolls: pd.DataFrame):
    spec = json.loads((ROOT / "v3_1_1_shop_spec.json").read_text(encoding="utf-8-sig"))
    br = spec["ban_rules"]
    core_all = sorted(br["drawableCoreBonds"])
    addon_draw = sorted(br["drawableAddonBonds"])
    addon_never = set(br["neverBannedAddonBonds"])
    addon_opts = [set(a) | addon_never for a in combinations(addon_draw, 6)]
    cat_v31 = json.loads((VERS / "act3autochess-v3_1" / "chess.json").read_text(encoding="utf-8-sig"))
    cat_v311 = json.loads((VERS / "act3autochess-v3_1_1" / "chess.json").read_text(encoding="utf-8-sig"))

    slots = rolls[[f"slot{j}_op_id" for j in range(5)]].fillna("").to_numpy()
    confs = rolls[[f"slot{j}_conf" for j in range(5)]].fillna(0.0).to_numpy()
    K = rolls["k_slots"].to_numpy()

    out = {}
    for vid, idxs in rolls.groupby("video_id").groups.items():
        idxs = np.asarray(idxs)
        is_post = (rolls.version_hint.iat[idxs[0]] == "act3autochess-v3_1_1")
        cat = cat_v311 if is_post else cat_v31
        core_hits = {b: 0 for b in core_all}
        pub = {}
        for idx in idxs:
            for j in range(int(K[idx])):
                if confs[idx, j] < 0.90:
                    continue
                o = slots[idx, j]
                info = cat.get(o)
                if not info or not info.get("visible") or info.get("isDiy") or info.get("isGolden"):
                    continue
                bs = set(info.get("bonds", []))
                cb = bs & set(core_all)
                if len(cb) == 1:
                    core_hits[next(iter(cb))] += 1
                elif len(cb) == 0:
                    pub[o] = pub.get(o, 0) + 1
        sc = sorted(core_hits.items(), key=lambda x: -x[1])
        core_set = frozenset(b for b, _ in sc[:5])
        core_ok = (sc[4][1] >= 2 and sc[5][1] <= 1)
        best_pen = 10**9
        best_m = []
        for opt in addon_opts:
            pen = sum(cnt for o, cnt in pub.items() if not (set(cat[o]["bonds"]) & opt))
            if pen < best_pen:
                best_pen = pen
                best_m = [opt]
            elif pen == best_pen:
                best_m.append(opt)
        addon_set = frozenset(best_m[0] - addon_never) if len(best_m) == 1 and best_pen <= 1 else frozenset()
        out[vid] = {
            "uploader": str(rolls.uploader.iat[idxs[0]]),
            "upload_date": str(rolls.upload_date.iat[idxs[0]]),
            "n_rolls": len(idxs),
            "core_set": core_set,
            "core_ok": core_ok,
            "addon_set": addon_set,
        }
    return out


def main():
    hud = pd.read_parquet(DATA / "hud_extra_meta.parquet")
    rolls = pd.read_parquet(DATA / "rolls_raw_clean.parquet")
    avs = np.load(DATA / "sidebar_avatars.npz")
    bans = solve_bans(rolls)

    print(f"=== HUD EXTRA COVERAGE ({len(hud)} archived accepted videos) ===")
    print(f"  avatar_ok:   {int(hud.avatar_ok.sum())} / {len(hud)} ({100*hud.avatar_ok.mean():.1f}%)")
    print(f"  own_seat>=0: {int((hud.own_seat>=0).sum())} / {len(hud)} ({100*(hud.own_seat>=0).mean():.1f}%)")
    print(f"  combat_hits: {int(hud.combat_hits.sum()):,} / {int(hud.combat_probes.sum()):,} ({100*hud.combat_hits.sum()/max(1,hud.combat_probes.sum()):.1f}%)")

    # Per-round enemy count distribution across all parsed combat frames
    by_rd = {}
    enemy_maps = {}
    for _, row in hud.iterrows():
        vid = row["video_id"]
        em = {int(k): int(v) for k, v in json.loads(row["enemy_totals_json"]).items()}
        enemy_maps[vid] = em
        for rd, tot in em.items():
            by_rd.setdefault(rd, []).append(tot)
    print("\n=== PER-ROUND TOP-CENTER ENEMY COUNT DISTRIBUTION (median / p10..p90 / unique counts) ===")
    for rd in sorted(by_rd):
        arr = np.array(by_rd[rd])
        if len(arr) >= 5:
            print(f"  R{rd:2d}: n={len(arr):3d} | med={np.median(arr):4.1f} | p10..p90={np.percentile(arr,10):4.1f}..{np.percentile(arr,90):4.1f} | min..max={arr.min():2d}..{arr.max():3d} | distinct_vals={len(np.unique(arr))}")

    # Build normalized avatar vectors (N, 4, D) for all videos with avatar_ok
    vids = [v for v in hud["video_id"] if v in avs and v in bans]
    N = len(vids)
    vecs = np.zeros((N, 4, 24 * 24 * 3), dtype=np.float32)
    valid_seat = np.zeros((N, 4), dtype=bool)
    for i, vid in enumerate(vids):
        p = avs[vid].astype(np.float32)  # (4, 24, 24, 3)
        for s in range(4):
            v = p[s].reshape(-1)
            sd = float(v.std())
            if sd > 12.0:
                valid_seat[i, s] = True
                v = v - v.mean()
                vecs[i, s] = v / (np.linalg.norm(v) + 1e-6)

    # Vectorized pairwise 4x4 avatar similarity: (N*4, D) @ (D, N*4) -> (N, 4, N, 4)
    flat = vecs.reshape(N * 4, -1)
    sim_all = (flat @ flat.T).reshape(N, 4, N, 4)

    # Scan ALL pairs (i < j) for:
    # 1) High 4-avatar match (best 4-seat permutation mean >= 0.72 OR >= 3 seats >= 0.75!)
    # 2) High enemy-count sequence match (overlap >= 6 rounds and >= 75% exact matches!)
    # 3) Exact same 5-core + 6-addon bans!
    matches = []
    hud_idx = hud.set_index("video_id")
    for i in range(N):
        vi = vids[i]; bi = bans[vi]; ei = enemy_maps.get(vi, {})
        for j in range(i + 1, N):
            vj = vids[j]; bj = bans[vj]; ej = enemy_maps.get(vj, {})
            # Fast precheck on avatar OR enemy OR core bans
            core_eq = (bi["core_ok"] and bj["core_ok"] and bi["core_set"] == bj["core_set"])
            addon_eq = (bool(bi["addon_set"]) and bi["addon_set"] == bj["addon_set"])

            # Avatar 4x4 best permutation
            M = sim_all[i, :, j, :]  # (4, 4)
            best_perm_mean = -1.0; best_perm = None
            for pm in PERMS4:
                s = (M[0, pm[0]] + M[1, pm[1]] + M[2, pm[2]] + M[3, pm[3]]) * 0.25
                if s > best_perm_mean:
                    best_perm_mean = float(s); best_perm = pm
            n_av_hi = int(sum(1 for a_s, b_s in enumerate(best_perm) if M[a_s, b_s] >= 0.75))
            diag_mean = float(np.trace(M) * 0.25)

            # Enemy count overlap
            common_r = [rd for rd in ei if rd in ej and 1 <= rd <= 14]
            n_ov = len(common_r)
            n_eq = sum(1 for rd in common_r if ei[rd] == ej[rd])
            en_frac = n_eq / n_ov if n_ov else 0.0

            # Trigger if ANY strong match criterion holds
            is_cand = (
                (n_av_hi >= 3)
                or (best_perm_mean >= 0.72)
                or (n_ov >= 6 and en_frac >= 0.75)
                or (core_eq and addon_eq and (best_perm_mean >= 0.55 or (n_ov >= 4 and en_frac >= 0.50)))
            )
            if is_cand:
                matches.append({
                    "v1": vi, "v2": vj,
                    "u1": bi["uploader"], "u2": bj["uploader"],
                    "same_up": bi["uploader"] == bj["uploader"],
                    "d1": bi["upload_date"], "d2": bj["upload_date"],
                    "own1": int(hud_idx.loc[vi, "own_seat"]), "own2": int(hud_idx.loc[vj, "own_seat"]),
                    "av_mean": round(best_perm_mean, 3),
                    "av_diag": round(diag_mean, 3),
                    "av_hi": n_av_hi,
                    "en_eq": n_eq, "en_ov": n_ov, "en_frac": round(en_frac, 3),
                    "core_eq": core_eq, "addon_eq": addon_eq,
                    "perm": best_perm,
                })

    mdf = pd.DataFrame(matches)
    print(f"\n=== CANDIDATE SAME-MATCH / SAME-SQUAD PAIRS FOUND: {len(mdf)} ===")
    if len(mdf):
        # Tier 1: CONFIRMED SAME MATCH (core_eq AND (av_hi>=3 OR (en_ov>=5 and en_frac>=0.70)))
        diff_up = mdf[~mdf.same_up].sort_values(["core_eq", "av_mean", "en_frac"], ascending=False)
        same_up = mdf[mdf.same_up].sort_values(["core_eq", "av_mean", "en_frac"], ascending=False)
        print(f"  Different uploaders: {len(diff_up)} candidate pairs | Same uploader (fixed squad / dup): {len(same_up)} pairs")
        print("\n  --- TOP DIFFERENT-UPLOADER CANDIDATE PAIRS ---")
        for _, row in diff_up.head(25).iterrows():
            print(f"    {row.v1:18s} ({row.u1[:10]:10s}, s={row.own1}) <-> {row.v2:18s} ({row.u2[:10]:10s}, s={row.own2}) | av={row.av_mean:.3f}(diag={row.av_diag:.3f},hi={row.av_hi}/4) | enemy={row.en_eq}/{row.en_ov} ({100*row.en_frac:.0f}%) | core={int(row.core_eq)} addon={int(row.addon_eq)} | dates={row.d1}/{row.d2}")

        print("\n  --- TOP SAME-UPLOADER SAME-MATCH / SAME-SQUAD PAIRS (core_eq & en_frac>=0.6 or av_hi>=3) ---")
        same_strict = same_up[(same_up.core_eq) & ((same_up.av_hi >= 3) | (same_up.en_frac >= 0.70))]
        print(f"    Strict same-uploader matches (same core bans + avatars/enemies): {len(same_strict)}")
        for _, row in same_strict.head(15).iterrows():
            print(f"    {row.v1:18s} <-> {row.v2:18s} ({row.u1[:12]:12s}) | av={row.av_mean:.3f}(hi={row.av_hi}/4) | enemy={row.en_eq}/{row.en_ov} ({100*row.en_frac:.0f}%) | addon={int(row.addon_eq)} | dates={row.d1}/{row.d2}")

        # Build connected components of TRUE SAME-MATCH pairs (core_eq AND av_hi>=2 AND en_ov>=4 AND en_frac>=0.65)
        true_same = mdf[(mdf.core_eq) & ((mdf.en_ov >= 4) & (mdf.en_frac >= 0.65) | (mdf.av_hi >= 3) & (mdf.addon_eq))]
        print(f"\n  >>> HIGH-CONFIDENCE SAME-MATCH PAIRS (core_eq + strong enemy/avatar/addon match): {len(true_same)} (diff_uploader={int((~true_same.same_up).sum())}, same_uploader={int(true_same.same_up.sum())})")

        # Save visual montage of top different-uploader matches!
        vis_rows = []
        for _, row in diff_up.head(8).iterrows():
            p1 = avs[row.v1]; p2 = avs[row.v2]  # (4, 24, 24, 3)
            r1 = np.hstack([cv2.resize(p1[s], (48, 48), interpolation=cv2.INTER_NEAREST) for s in range(4)])
            r2 = np.hstack([cv2.resize(p2[row.perm[s]], (48, 48), interpolation=cv2.INTER_NEAREST) for s in range(4)])
            sep = np.full((48, 12, 3), 255, np.uint8)
            vis_rows.append(np.hstack([r1, sep, r2]))
            vis_rows.append(np.full((6, r1.shape[1]*2 + 12, 3), 40, np.uint8))
        if vis_rows:
            out_img = ROOT / "_hud_samples" / "matched_multipov_avatars.png"
            cv2.imwrite(str(out_img), np.vstack(vis_rows))
            print(f"  Saved avatar match verification image: {out_img}")

        mdf.to_csv(DATA / "multipov_candidates.csv", index=False)


if __name__ == "__main__":
    main()
