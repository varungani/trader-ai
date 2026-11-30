"""
Phase 7: Shortlisting First -> Multi-Strategy Matrix -> 3-Fold Rolling CV & LOTO Stress Audit
Evaluates on Clean EQ+BE 10-Year NSE Lake (2017 - 2026):
  Stage 1: 6 Shortlists (S1..S6) + 5 Rankers (R1..R5) holding strategy fixed
  Stage 2: 8 Strategy/Execution Styles (EX1..EX8) on top of winning shortlist
  Stage 3: 3 Independent Rolling Folds (2017-19, 2020-22, 2023-26),
           LOTO No-2020/21 Trade Edge, Hard-Years-Only (18,19,22,25,26), and NoTop5 Outlier Trim.
"""
from __future__ import annotations

import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))
from phase5_loss_guards_and_profit_levers import prepare_eq_be_tensors, LAKE_DIR
from phase6_audit_all_13_tracks import enrich_track_features

OUT_JSON = os.path.join(LAKE_DIR, "phase7_shortlist_strategies_cv.json")


def prep_extra_features(T: dict) -> dict:
    df = T["df"]
    dates = T["dates"]
    g = df.groupby("symbol", group_keys=False)
    o, h, l, c, v = df["adj_open"], df["adj_high"], df["adj_low"], df["adj_close"], df["adj_volume"]
    prev_c = g["adj_close"].shift(1)
    vwap = df["adj_vwap"].where(df["adj_vwap"] > 0, c)

    df["_gt_vwap"] = (c >= vwap).astype(float)
    df["vwap_ctrl_10"] = df.groupby("symbol")["_gt_vwap"].transform(lambda s: s.rolling(10, min_periods=5).mean())

    df["_dpt"] = np.where(df["trades"] > 0, df["deliv_qty"].where(df["deliv_qty"] > 0, df["volume"] * (df["deliv_pct"] / 100.0)) / df["trades"], np.nan)
    df["dpt_rel"] = df["_dpt"] / df.groupby("symbol")["_dpt"].transform(lambda s: s.rolling(20, min_periods=10).mean()).replace(0, np.nan)
    df["_deliv_cr"] = df["turnover_cr"] * (df["deliv_pct"] / 100.0)
    df["deliv_surge"] = df["_deliv_cr"] / df.groupby("symbol")["_deliv_cr"].transform(lambda s: s.rolling(20, min_periods=10).mean()).replace(0, np.nan)

    df["_dn_vol"] = np.where(c < prev_c, v, 0.0)
    max_dn_v10 = df.groupby("symbol")["_dn_vol"].transform(lambda s: s.shift(1).rolling(10, min_periods=5).max()).replace(0, np.nan)
    df["is_pocket"] = (c > prev_c) & (df["clv"] >= 0.60) & (v > max_dn_v10)

    df["ema30"] = g["adj_close"].transform(lambda s: s.ewm(span=30, adjust=False).mean())
    nD, nS = T["c"].shape
    e30_mat = np.full((nD, nS), np.nan, dtype=np.float32)
    e30_mat[df["d_id"].values, df["s_id"].values] = df["ema30"].values
    T["e30"] = e30_mat
    return T


def build_cands(df: pd.DataFrame, mask: np.ndarray, score: np.ndarray, head_n: int = 15) -> dict:
    sub = df[mask][["d_id", "s_id", "adj_high", "adj_close", "atr14"]].copy()
    sub["score"] = score[mask]
    sub = sub.sort_values(["d_id", "score"], ascending=[True, False])
    cands = {}
    for did, grp in sub.groupby("d_id", sort=False):
        top = grp.head(head_n)
        cands[int(did)] = list(zip(top["s_id"].values, top["adj_high"].values, top["adj_close"].values, top["atr14"].values))
    return cands


def run_sim_window(T: dict, cands: dict, start_date: str, end_date: str, cfg: dict) -> dict:
    dates = T["dates"]
    g4, g7 = T["g4"], T["g7"]
    o_mat, h_mat, l_mat, c_mat = T["o"], T["h"], T["l"], T["c"]
    e10_mat, e20_mat, e30_mat, e50_mat, lock_mat = T["e10"], T["e20"], T["e30"], T["e50"], T["lock"]

    mask_w = (dates >= pd.Timestamp(start_date)) & (dates <= pd.Timestamp(end_date))
    d_idxs = np.where(mask_w)[0]
    d0, d1 = int(d_idxs[0]), int(d_idxs[-1])

    cash = 100000.0
    daily_rf = (1.06) ** (1.0 / 252.0) - 1.0
    positions: list[dict] = []
    pending_orders: list[tuple[int, int, float, float, float]] = []
    trades: list[tuple[int, float]] = []  # (entry_yr, net_ret_pct)
    eq_curve = np.zeros(len(d_idxs), dtype=np.float64)

    base_slots = cfg.get("slots", 3)
    tier_w = cfg.get("tier_w", None)
    reg_mode = cfg.get("regime", "G4")       # "NONE", "G4", "G7", "HYB_320"
    entry_mode = cfg.get("entry", "late_9")  # "late_9", "late_nocap", "gtt", "open_920"
    trail_mode = cfg.get("trail", "e20")     # "e20", "10w", "dual_e30_15", "runway_e50_25"
    bear_def = cfg.get("bear_def", True)

    for step_i, d in enumerate(range(d0, d1 + 1)):
        if cash > 0:
            cash *= (1.0 + daily_rf)

        is_friday = (d + 1 >= len(dates)) or (dates[d].isocalendar()[1] != dates[d + 1].isocalendar()[1])
        is_deep_bear = not g4[d]

        if reg_mode == "NONE":
            slots_today = base_slots
        elif reg_mode == "G4":
            slots_today = base_slots if g4[d] else 0
        elif reg_mode == "G7":
            slots_today = base_slots if g7[d] else 0
        elif reg_mode == "HYB_320":
            slots_today = base_slots if (g4[d] and g7[d]) else (max(1, base_slots - 1) if g4[d] else 0)
        else:
            slots_today = base_slots

        still_open = []
        held_sids = set()

        for pos in positions:
            sid = pos["sid"]
            px_o, px_c, locked = o_mat[d, sid], c_mat[d, sid], lock_mat[d, sid]
            if np.isnan(px_c):
                pos["miss_cnt"] += 1
                if pos["miss_cnt"] >= 10:
                    exit_px = pos["last_valid_c"] * 0.990
                    proceeds = pos["qty"] * exit_px * (1.0 - 0.00175)
                    cash += proceeds
                    trades.append((pos["ent_yr"], (proceeds / pos["cost"] - 1.0) * 100.0))
                    continue
                still_open.append(pos)
                held_sids.add(sid)
                continue
            pos["miss_cnt"] = 0
            pos["last_valid_c"] = float(px_c)

            if pos["pending_exit"]:
                if not locked:
                    exit_px = float(px_o) * 0.9980
                    proceeds = pos["qty"] * exit_px * (1.0 - 0.00175)
                    cash += proceeds
                    trades.append((pos["ent_yr"], (proceeds / pos["cost"] - 1.0) * 100.0))
                    continue
                still_open.append(pos)
                held_sids.add(sid)
                continue

            held_days = d - pos["ent_d"]
            gain = float(px_c) / pos["ent_px"] - 1.0
            if gain >= 0.25:
                pos["unlocked_25"] = True
            if gain >= 0.20:
                pos["unlocked_20"] = True

            do_exit = False
            if px_c <= pos["sl"]:
                do_exit = True
            elif bear_def and is_deep_bear and held_days >= 3 and not np.isnan(e10_mat[d, sid]) and px_c < e10_mat[d, sid]:
                do_exit = True
            elif trail_mode == "10w":
                if is_friday and held_days >= 7 and not np.isnan(e50_mat[d, sid]) and px_c < e50_mat[d, sid]:
                    do_exit = True
            elif trail_mode == "runway_e50_25":
                if pos["unlocked_25"]:
                    if not np.isnan(e50_mat[d, sid]) and px_c < e50_mat[d, sid]:
                        do_exit = True
                elif held_days >= 5 and not np.isnan(e20_mat[d, sid]) and px_c < e20_mat[d, sid]:
                    do_exit = True
            elif trail_mode == "dual_e30_15":
                if pos["unlocked_20"]:
                    floor_px = pos["ent_px"] * 1.10
                    if px_c <= floor_px or (not np.isnan(e30_mat[d, sid]) and px_c < e30_mat[d, sid]):
                        do_exit = True
                elif held_days >= 5 and not np.isnan(e20_mat[d, sid]) and px_c < e20_mat[d, sid]:
                    do_exit = True
            else:  # "e20"
                if held_days >= 5 and not np.isnan(e20_mat[d, sid]) and px_c < e20_mat[d, sid]:
                    do_exit = True

            if do_exit:
                if locked:
                    pos["pending_exit"] = True
                    still_open.append(pos)
                    held_sids.add(sid)
                else:
                    exit_px = float(px_c) * 0.9980
                    proceeds = pos["qty"] * exit_px * (1.0 - 0.00175)
                    cash += proceeds
                    trades.append((pos["ent_yr"], (proceeds / pos["cost"] - 1.0) * 100.0))
            else:
                still_open.append(pos)
                held_sids.add(sid)

        positions = still_open
        cur_eq_pre = cash + sum(p["qty"] * p["last_valid_c"] for p in positions)

        if slots_today > 0:
            for sig_d, sid, piv, sig_c, sig_atr in pending_orders:
                if len(positions) >= slots_today or sid in held_sids:
                    continue
                px_o, px_h, px_l, px_c = o_mat[d, sid], h_mat[d, sid], l_mat[d, sid], c_mat[d, sid]
                if np.isnan(px_o) or np.isnan(px_c) or lock_mat[d, sid]:
                    continue

                fill_px = None
                if entry_mode in ("late_9", "late_nocap"):
                    rng_d = px_h - px_l
                    clv_d = (px_c - px_l) / rng_d if rng_d > 0 else 0.5
                    chg_d = (px_c / sig_c - 1.0) * 100.0 if sig_c > 0 else 0.0
                    cap_ok = True if entry_mode == "late_nocap" else (chg_d <= 9.0)
                    if px_h >= piv and px_c >= piv and clv_d >= 0.60 and cap_ok:
                        fill_px = float(px_c) * 1.0020
                elif entry_mode == "gtt":
                    if px_o <= piv * 1.025 and px_h >= piv:
                        fill_px = max(float(px_o), piv) * 1.0020
                elif entry_mode == "open_920":
                    gap = (px_o / sig_c - 1.0) if sig_c > 0 else 0.0
                    if -0.01 <= gap <= 0.03:
                        fill_px = float(px_o) * 1.0020
                if fill_px is None:
                    continue

                if tier_w is not None and len(positions) < len(tier_w):
                    slot_budget = min(cash, cur_eq_pre * tier_w[len(positions)])
                else:
                    slot_budget = min(cash, cur_eq_pre / max(1, slots_today))
                if slot_budget < 2000.0:
                    continue
                qty = slot_budget / (fill_px * 1.00175)
                cash -= slot_budget
                positions.append({
                    "sid": sid, "qty": qty, "ent_px": fill_px, "cost": slot_budget,
                    "sl": fill_px - 2.5 * sig_atr, "ent_d": d, "ent_yr": int(dates[d].year),
                    "last_valid_c": float(px_c), "miss_cnt": 0, "pending_exit": False,
                    "unlocked_20": False, "unlocked_25": False,
                })
                held_sids.add(sid)

        eq_curve[step_i] = cash + sum(p["qty"] * p["last_valid_c"] for p in positions)
        pending_orders = []
        if d < d1 and slots_today > 0 and d in cands:
            for sid, sig_h, sig_c, sig_atr in cands[d]:
                if sid not in held_sids:
                    pending_orders.append((d, int(sid), float(sig_h) * 1.002, float(sig_c), float(sig_atr)))

    w_dates = dates[d0:d1 + 1]
    eq_s = pd.Series(eq_curve, index=w_dates)
    final_eq = float(eq_curve[-1])
    years_n = max(0.2, (w_dates[-1] - w_dates[0]).days / 365.25)
    cagr = ((final_eq / 100000.0) ** (1.0 / years_n) - 1.0) * 100.0
    max_dd = float(((eq_curve / np.maximum.accumulate(eq_curve) - 1.0) * 100.0).min())
    cal = abs(cagr / max_dd) if max_dd < 0 else 9.9
    dret = eq_s.pct_change().dropna()
    sh = float((dret.mean() / (dret.std() + 1e-12)) * np.sqrt(252))

    rets = [r for _, r in trades]
    rs = sorted(rets)
    def _pf(arr):
        neg = abs(sum(x for x in arr if x <= 0))
        return round(sum(x for x in arr if x > 0) / neg, 2) if neg > 0 else 9.9

    def _subset_stats(keep_yrs: set[int]) -> tuple[float, float]:
        sub = [r for y, r in trades if y in keep_yrs]
        if not sub:
            return 0.0, 0.0
        return round(float(np.mean(sub)), 2), _pf(sub)

    loto_no2021_avg, loto_no2021_pf = _subset_stats({2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026})
    hard_avg, hard_pf = _subset_stats({2018, 2019, 2022, 2025, 2026})

    return {
        "eq": round(final_eq), "cagr": round(cagr, 1), "dd": round(max_dd, 1),
        "cal": round(cal, 2), "sh": round(sh, 2), "wr": round(float(np.mean([x > 0 for x in rs]) * 100.0) if rs else 0.0, 1),
        "pf": _pf(rs), "pf_nt5": _pf(rs[:-5]) if len(rs) > 8 else _pf(rs), "n": len(rs),
        "loto_no2021_avg": loto_no2021_avg, "loto_no2021_pf": loto_no2021_pf,
        "hard5_avg": hard_avg, "hard5_pf": hard_pf,
    }


def eval_full_cv(T: dict, label: str, cands: dict, cfg: dict) -> dict:
    r10 = run_sim_window(T, cands, "2017-01-01", "2026-11-27", cfg)
    fa = run_sim_window(T, cands, "2017-01-01", "2019-12-31", cfg)
    fb = run_sim_window(T, cands, "2020-01-01", "2022-12-31", cfg)
    fc = run_sim_window(T, cands, "2023-01-01", "2026-11-27", cfg)
    print(
        f"{label:38} | 10Y=Rs{r10['eq']:9,} ({r10['cagr']:+5.1f}% DD={r10['dd']:5.1f}% Sh={r10['sh']:4.2f} PF={r10['pf']:4.2f} NT5={r10['pf_nt5']:4.2f}) | "
        f"CV:[17-19:{fa['cagr']:+5.1f}% | 20-22:{fb['cagr']:+5.1f}% | 23-26:{fc['cagr']:+5.1f}%] | "
        f"LOTO(no20-21):{r10['loto_no2021_pf']:4.2f} | Hard5:{r10['hard5_pf']:4.2f}"
    )
    return {"label": label, "y10": r10, "fold_17_19": fa, "fold_20_22": fb, "fold_23_26": fc}


def main():
    T = prep_extra_features(enrich_track_features(prepare_eq_be_tensors()))
    df = T["df"]
    base_ok = (
        (df["series"] == "EQ")
        & df["close"].between(20.0, 8000.0)
        & (df["avg_turn20"] >= 2.0)
        & (~df["is_circuit_locked"])
        & (df["_anom_fwd60"] == 0)
        & df["pos_52w"].notna() & df["atr14"].notna() & df["ema20"].notna()
    ).values

    # Shortlists
    s1_pure = base_ok & (df["stage2"] & (df["pos_52w"] >= 0.85) & df["avg_turn20"].between(2.0, 75.0) & (df["deliv_pct"] >= 50.0) & (df["deliv_5d"] >= 52.0) & (~((df["upper_wick"] >= 0.45) & (df["gap_pct"] >= 3.0)))).values
    ep_eda = base_ok & ((df["ret_1d"] >= 4.5) & (df["clv"] >= 0.65) & (df["rvol"] >= 2.5) & (df["deliv_pct"] >= 40.0) & (df["ticket_rel"] >= 1.15) & df["above_ema50"] & (df["pos_52w"] >= 0.70) & df["avg_turn20"].between(2.0, 100.0)).values
    s2_l3 = s1_pure | ep_eda
    s3_inst_tight = (s1_pure & (df["inst_footprint"] >= 1.15).values & (df["dpt_rel"] >= 1.05).values) | ep_eda
    s4_calm_vwap = (s1_pure & (df["natr14"] <= 5.5).values & (df["vwap_ctrl_10"] >= 0.50).values) | ep_eda
    s5_plus_pocket = s2_l3 | (base_ok & (df["stage2"] & (df["pos_52w"] >= 0.75) & df["is_pocket"] & (df["dist_ema20"] <= 5.0) & (df["deliv_5d"] >= 55.0) & df["avg_turn20"].between(2.0, 75.0)).values)
    s6_no_deliv = base_ok & (df["stage2"] & (df["pos_52w"] >= 0.85) & df["avg_turn20"].between(2.0, 75.0) & (~((df["upper_wick"] >= 0.45) & (df["gap_pct"] >= 3.0)))).values

    # Rankers inside S2
    r1_bal = (df["inst_footprint"].clip(0, 3.5).fillna(0) * 18.0 + df["deliv_5d"].clip(30, 80).fillna(30) * 0.7 + df["comp_rs"].clip(-20, 80).fillna(0) * 0.45 + df["pos_52w"].clip(0, 1).fillna(0) * 20.0 - df["natr14"].clip(1, 10).fillna(4) * 2.5 + np.where(ep_eda, 12.0, 0.0)).values
    r2_inst_only = (df["dpt_rel"].clip(0, 4).fillna(0) * 25.0 + df["deliv_5d"].clip(30, 80).fillna(30) * 1.0 + df["vwap_ctrl_10"].fillna(0.5) * 20.0).values
    r3_rs_only = df["comp_rs"].fillna(-999.0).values
    r4_risk_adj = (df["inst_footprint"].clip(0, 3.5).fillna(0) * 15.0 + (df["comp_rs"].clip(-20, 80).fillna(0) / df["natr14"].clip(1.5, 10).fillna(4))).values
    r5_ep_turbo = r1_bal + np.where(ep_eda, 45.0, 0.0) + df["deliv_surge"].clip(0, 5).fillna(1) * 5.0

    base_cfg = {"slots": 3, "regime": "G4", "entry": "late_9", "trail": "e20", "bear_def": True}
    print("\n=== STAGE 1: SHORTLIST & RANKING ABLATION (EXACT SAME STRATEGY CHASSIS + 3-FOLD CV + LOTO) ===")
    stage1_out = []
    for lbl, m, sc in [
        ("S6. Price-Only Stage2 (NO Bhavcopy)", s6_no_deliv, r3_rs_only),
        ("S1. Pure Bhavcopy Deliv50+5D52 (No EP)", s1_pure, r1_bal),
        ("S2. L3 Shortlist (Deliv + EP) + BalRank", s2_l3, r1_bal),
        ("S3. Strict InstFootprint>=1.15 + EP", s3_inst_tight, r1_bal),
        ("S4. Calm NATR<=5.5 + VWAP>=50% + EP", s4_calm_vwap, r1_bal),
        ("S5. S2 + PocketPivots Deliv5D>=55", s5_plus_pocket, r1_bal),
        ("R2. S2 Ranked by Pure Inst/VWAP (NoRS)", s2_l3, r2_inst_only),
        ("R3. S2 Ranked by Pure CompRS", s2_l3, r3_rs_only),
        ("R4. S2 Ranked by Risk-Adj RS/NATR", s2_l3, r4_risk_adj),
        ("R5. S2 Ranked by EP Turbo Boost", s2_l3, r5_ep_turbo),
    ]:
        stage1_out.append(eval_full_cv(T, lbl, build_cands(df, m, sc, head_n=15), base_cfg))

    c_s2 = build_cands(df, s2_l3, r1_bal, head_n=15)
    c_s2_ra = build_cands(df, s2_l3, r4_risk_adj, head_n=15)

    print("\n=== STAGE 2: TESTING MANY STRATEGIES ON TOP OF S2 SHORTLIST (WITH 3-FOLD CV + LOTO) ===")
    stage2_out = []
    strat_tests = [
        ("EX1. G4 + Late9 + 20EMA (3S) [L3]", c_s2, {"slots": 3, "regime": "G4", "entry": "late_9", "trail": "e20", "bear_def": True}),
        ("EX2. Hybrid G4+G7 (3/2/0) + Late9 + E20", c_s2, {"slots": 3, "regime": "HYB_320", "entry": "late_9", "trail": "e20", "bear_def": True}),
        ("EX3. G4 + Morning GTT Pivot + 20EMA", c_s2, {"slots": 3, "regime": "G4", "entry": "gtt", "trail": "e20", "bear_def": True}),
        ("EX4. G4 + 9:20 Open Confirm + 20EMA", c_s2, {"slots": 3, "regime": "G4", "entry": "open_920", "trail": "e20", "bear_def": True}),
        ("EX5. G4 + 4 Slots (25%) + Late9 + E20", c_s2, {"slots": 4, "regime": "G4", "entry": "late_9", "trail": "e20", "bear_def": True}),
        ("EX6. G4 + Late9 + Weekly 10W EMA", c_s2, {"slots": 3, "regime": "G4", "entry": "late_9", "trail": "10w", "bear_def": True}),
        ("EX7. G4 + Late9 + Dual (+20%->E30/10%)", c_s2, {"slots": 3, "regime": "G4", "entry": "late_9", "trail": "dual_e30_15", "bear_def": True}),
        ("EX8. Hyb G4+G7 + Tier + 50EMA + Late9", c_s2, {"slots": 3, "tier_w": (0.45, 0.33, 0.22), "regime": "HYB_320", "entry": "late_9", "trail": "runway_e50_25", "bear_def": True}),
        ("EX9. RiskAdj Rank + G4 + Late9 + E20", c_s2_ra, {"slots": 3, "regime": "G4", "entry": "late_9", "trail": "e20", "bear_def": True}),
        ("EX10. RiskAdj + Hyb G4+G7 + Tier + Runway", c_s2_ra, {"slots": 3, "tier_w": (0.45, 0.33, 0.22), "regime": "HYB_320", "entry": "late_9", "trail": "runway_e50_25", "bear_def": True}),
    ]
    for lbl, mc, scfg in strat_tests:
        stage2_out.append(eval_full_cv(T, lbl, mc, scfg))

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"stage1_shortlists": stage1_out, "stage2_strategies": stage2_out}, f, indent=2)
    print(f"\nSaved Phase 7 CV & LOTO Matrix -> {OUT_JSON}")


if __name__ == "__main__":
    main()
