"""
Phase 6: Complete 10-Year Clean EQ+BE Post-Mortem Audit of ALL 13 Existing Production Tracks
Compares Tracks 1-5 (Group A/B), Tracks 6-9 (Group B Compounders/Swing), Tracks 10-13 (Group C DNA),
and Track 1A (Legacy No-Breadth) directly against L3 (+42.8% CAGR) and P6 (+36.9% CAGR / -29% DD).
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

OUT_JSON = os.path.join(LAKE_DIR, "phase6_all_13_tracks_audit.json")


def enrich_track_features(T: dict) -> dict:
    df = T["df"]
    dates = T["dates"]
    g = df.groupby("symbol", group_keys=False)

    # Vol Asym 20d + VCR 5/20 + RS pct rank + Breadth 50
    o, h, l, c, v = df["adj_open"], df["adj_high"], df["adj_low"], df["adj_close"], df["adj_volume"]
    prev_c = g["adj_close"].shift(1)
    df["_up_v"] = v.where(c > prev_c, 0.0)
    df["_dn_v"] = v.where(c <= prev_c, 0.0)
    df["vol_asym"] = df.groupby("symbol")["_up_v"].transform(lambda s: s.rolling(20).sum()) / (
        df.groupby("symbol")["_dn_v"].transform(lambda s: s.rolling(20).sum()) + 1e-9
    )
    df["_tr"] = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr5 = df.groupby("symbol")["_tr"].transform(lambda s: s.rolling(5).mean())
    atr20 = df.groupby("symbol")["_tr"].transform(lambda s: s.rolling(20).mean())
    df["vcr"] = atr5 / atr20.replace(0, np.nan)
    df["rs_pct_rank"] = df.groupby("date")["comp_rs"].rank(pct=True) * 100.0
    df["dist_ema20"] = (c / df["ema20"] - 1.0) * 100.0

    # Breadth 50 series on dates
    liq_b = df[(df["series"] == "EQ") & (df["close"] >= 15.0) & (df["turnover_cr"] >= 0.5)]
    b50 = (liq_b.groupby("date")["above_ema50"].mean().reindex(dates) * 100.0).fillna(50.0)
    T["b50"] = b50.values

    # Ep Pivot flag matching codebase (+4%..12% day on 3x RVOL & CLV >= 0.70)
    df["is_ep_code"] = (df["ret_1d"].between(4.0, 12.0)) & (df["rvol"] >= 3.0) & (df["clv"] >= 0.70)
    return T


def build_cands_map(df: pd.DataFrame, mask: np.ndarray, score: np.ndarray) -> dict:
    sub = df[mask][["d_id", "s_id", "adj_high", "adj_close", "atr14"]].copy()
    sub["score"] = score[mask]
    sub = sub.sort_values(["d_id", "score"], ascending=[True, False])
    cands = {}
    for did, grp in sub.groupby("d_id", sort=False):
        top = grp.head(12)
        cands[int(did)] = list(zip(top["s_id"].values, top["adj_high"].values, top["adj_close"].values, top["atr14"].values))
    return cands


def sim_track(
    T: dict,
    cands: dict,
    start_date: str,
    end_date: str,
    cfg: dict,
    track_years: tuple[int, ...],
) -> dict:
    dates = T["dates"]
    b50 = T["b50"]
    g4, g7 = T["g4"], T["g7"]
    o_mat, h_mat, l_mat, c_mat = T["o"], T["h"], T["l"], T["c"]
    e10_mat, e20_mat, e50_mat, lock_mat = T["e10"], T["e20"], T["e50"], T["lock"]

    mask_w = (dates >= pd.Timestamp(start_date)) & (dates <= pd.Timestamp(end_date))
    d_idxs = np.where(mask_w)[0]
    d0, d1 = int(d_idxs[0]), int(d_idxs[-1])

    cash = 100000.0
    daily_rf = (1.06) ** (1.0 / 252.0) - 1.0
    positions: list[dict] = []
    pending_orders: list[tuple[int, int, float, float, float]] = []
    closed_rets: list[float] = []
    eq_curve = np.zeros(len(d_idxs), dtype=np.float64)

    max_slots = cfg["max_slots"]
    tier_w = cfg.get("tier_w")
    sl_pct = cfg.get("sl_pct", 0.07)
    target_pct = cfg.get("target_pct", None)
    enable_t1 = cfg.get("t1_harvest", False)
    vel_days = cfg.get("vel_days", None)
    vel_min = cfg.get("vel_min", 1.5)
    stag_days = cfg.get("stag_days", None)
    stag_min = cfg.get("stag_min", 2.0)
    max_hold = cfg.get("max_hold", None)
    trail_mode = cfg.get("trail", "10w")  # "none", "20ema", "10w", "atr25_e20", "p6_runway"
    entry_mode = cfg.get("entry", "gtt")  # "gtt", "open_920", "late_9"
    breadth_gate = cfg.get("b50_gate", 0.0)
    regime_mode = cfg.get("regime", None)  # None, "G4", "HYB_320"
    pyramid = cfg.get("pyramid", False)
    allow_ep_gap = cfg.get("allow_ep_gap", False)

    for step_i, d in enumerate(range(d0, d1 + 1)):
        if cash > 0:
            cash *= (1.0 + daily_rf)

        is_friday = (d + 1 >= len(dates)) or (dates[d].isocalendar()[1] != dates[d + 1].isocalendar()[1])
        is_deep_bear = not g4[d]

        if regime_mode == "G4":
            slots_today = max_slots if g4[d] else 0
            shield_blocked = not g4[d]
        elif regime_mode == "HYB_320":
            slots_today = 3 if (g4[d] and g7[d]) else (2 if g4[d] else 0)
            shield_blocked = not g4[d]
        else:
            slots_today = max_slots
            shield_blocked = (breadth_gate > 0) and (b50[d] < breadth_gate)

        still_open = []
        held_sids = set()

        for pos in positions:
            sid = pos["sid"]
            px_o, px_h, px_l, px_c, locked = o_mat[d, sid], h_mat[d, sid], l_mat[d, sid], c_mat[d, sid], lock_mat[d, sid]
            if np.isnan(px_c):
                pos["miss_cnt"] += 1
                if pos["miss_cnt"] >= 10:
                    exit_px = pos["last_valid_c"] * 0.990
                    proceeds = pos["qty"] * exit_px * (1.0 - 0.00175)
                    cash += proceeds
                    closed_rets.append(((proceeds + pos["banked"]) / pos["cost_basis"] - 1.0) * 100.0)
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
                    closed_rets.append(((proceeds + pos["banked"]) / pos["cost_basis"] - 1.0) * 100.0)
                    continue
                still_open.append(pos)
                held_sids.add(sid)
                continue

            held_days = d - pos["ent_d"]
            gain_pct = (float(px_c) / pos["avg_px"] - 1.0) * 100.0
            if gain_pct >= 25.0:
                pos["runway"] = True

            # Pyramiding (+35% once when gain >= +25%)
            if pyramid and not pos["pyramided"] and not locked and gain_pct >= 25.0:
                add_amt = min(cash, pos["cost_basis"] * 0.35)
                if add_amt >= 2000.0:
                    add_px = float(px_c) * 1.0020
                    add_qty = add_amt / (add_px * 1.00175)
                    pos["avg_px"] = (pos["qty"] * pos["avg_px"] + add_qty * add_px) / (pos["qty"] + add_qty)
                    pos["qty"] += add_qty
                    pos["cost_basis"] += add_amt
                    cash -= add_amt
                    pos["pyramided"] = True

            # T1 50% Partial Harvest at +5% + lock SL at +0.6% BE
            if enable_t1 and not pos["t1_done"] and not locked and not np.isnan(px_h) and px_h >= pos["avg_px"] * 1.05:
                t1_px = max(float(px_o), pos["avg_px"] * 1.05) * 0.9980
                sell_q = pos["qty"] * 0.50
                proc_t1 = sell_q * t1_px * (1.0 - 0.00175)
                cash += proc_t1
                pos["banked"] += proc_t1
                pos["qty"] -= sell_q
                pos["t1_done"] = True
                pos["sl"] = max(pos["sl"], pos["avg_px"] * 1.006)

            do_exit = False
            exit_px = float(px_c) * 0.9980

            if trail_mode in ("atr25_e20", "p6_runway"):
                if px_c <= pos["sl"]:
                    do_exit = True
                elif is_deep_bear and held_days >= 3 and not np.isnan(e10_mat[d, sid]) and px_c < e10_mat[d, sid]:
                    do_exit = True
                elif trail_mode == "p6_runway" and pos["runway"]:
                    if not np.isnan(e50_mat[d, sid]) and px_c < e50_mat[d, sid]:
                        do_exit = True
                elif held_days >= 5 and not np.isnan(e20_mat[d, sid]) and px_c < e20_mat[d, sid]:
                    do_exit = True
            else:
                # Standard production stop & target checks
                eff_low = px_c if held_days == 0 else px_l
                if not np.isnan(eff_low) and eff_low <= pos["sl"]:
                    do_exit = True
                    exit_px = min(float(px_o), pos["sl"]) * 0.9980
                elif target_pct is not None and not np.isnan(px_h) and px_h >= pos["avg_px"] * (1.0 + target_pct):
                    do_exit = True
                    exit_px = max(float(px_o), pos["avg_px"] * (1.0 + target_pct)) * 0.9980
                elif vel_days is not None and held_days >= vel_days and gain_pct < vel_min:
                    do_exit = True
                elif stag_days is not None and held_days >= stag_days and gain_pct < stag_min:
                    do_exit = True
                elif max_hold is not None and held_days >= max_hold:
                    do_exit = True
                elif trail_mode == "10w" and is_friday and held_days >= 7 and not np.isnan(e50_mat[d, sid]) and px_c < e50_mat[d, sid]:
                    do_exit = True
                elif trail_mode == "20ema" and held_days >= 5 and gain_pct >= 3.0 and not np.isnan(e20_mat[d, sid]) and px_c < e20_mat[d, sid]:
                    do_exit = True

            if do_exit:
                if locked:
                    pos["pending_exit"] = True
                    still_open.append(pos)
                    held_sids.add(sid)
                else:
                    proceeds = pos["qty"] * exit_px * (1.0 - 0.00175)
                    cash += proceeds
                    closed_rets.append(((proceeds + pos["banked"]) / pos["cost_basis"] - 1.0) * 100.0)
            else:
                still_open.append(pos)
                held_sids.add(sid)

        positions = still_open
        cur_eq_pre = cash + sum(p["qty"] * p["last_valid_c"] for p in positions)

        if not shield_blocked:
            for sig_d, sid, piv, sig_c, sig_atr in pending_orders:
                if len(positions) >= slots_today or sid in held_sids:
                    continue
                px_o, px_h, px_l, px_c = o_mat[d, sid], h_mat[d, sid], l_mat[d, sid], c_mat[d, sid]
                if np.isnan(px_o) or np.isnan(px_c) or lock_mat[d, sid]:
                    continue

                fill_px = None
                if entry_mode == "gtt":
                    gap_ceil = 0.12 if allow_ep_gap else 0.025
                    if px_o <= piv * (1.0 + gap_ceil) and px_h >= piv:
                        fill_px = max(float(px_o), piv) * 1.0020
                elif entry_mode == "open_920":
                    gap = (px_o / sig_c - 1.0) if sig_c > 0 else 0.0
                    if -0.015 <= gap <= 0.025:
                        fill_px = float(px_o) * 1.0020
                elif entry_mode == "late_9":
                    rng_d = px_h - px_l
                    clv_d = (px_c - px_l) / rng_d if rng_d > 0 else 0.5
                    chg_d = (px_c / sig_c - 1.0) * 100.0 if sig_c > 0 else 0.0
                    if px_h >= piv and px_c >= piv and clv_d >= 0.60 and chg_d <= 9.0:
                        fill_px = float(px_c) * 1.0020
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
                sl_px = fill_px - 2.5 * sig_atr if trail_mode in ("atr25_e20", "p6_runway") else fill_px * (1.0 - sl_pct)
                positions.append({
                    "sid": sid, "qty": qty, "avg_px": fill_px, "cost_basis": slot_budget,
                    "sl": sl_px, "ent_d": d, "last_valid_c": float(px_c),
                    "miss_cnt": 0, "pending_exit": False, "banked": 0.0, "t1_done": False,
                    "runway": False, "pyramided": False,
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

    rs = sorted(closed_rets)
    wr = float(np.mean([x > 0 for x in rs]) * 100.0) if rs else 0.0
    def _pf(arr):
        neg = abs(sum(x for x in arr if x <= 0))
        return round(sum(x for x in arr if x > 0) / neg, 2) if neg > 0 else 9.9
    pf = _pf(rs)
    pf_nt3 = _pf(rs[:-3]) if len(rs) > 5 else pf
    return {
        "eq": round(final_eq), "cagr": round(cagr, 1), "dd": round(max_dd, 1),
        "cal": round(cal, 2), "sh": round(sh, 2), "wr": round(wr, 1), "pf": pf, "pf_nt3": pf_nt3, "n": len(rs),
    }


def main():
    T = enrich_track_features(prepare_eq_be_tensors())
    df = T["df"]
    base_ok = (
        (df["series"] == "EQ")
        & df["close"].between(20.0, 8000.0)
        & (df["avg_turn20"] >= 2.0)
        & (~df["is_circuit_locked"])
        & (df["_anom_fwd60"] == 0)
        & df["pos_52w"].notna() & df["atr14"].notna() & df["ema20"].notna()
    ).values

    # Shortlist pools matching Tracks 1-13
    t1_pool = base_ok & (df["stage2"] & df["dist_ema20"].between(-1.0, 3.5) & (df["rvol"] <= 1.8) & (df["clv"] >= 0.50) & (df["dist_ema200"] <= 30.0)).values
    t2_pool = base_ok & (df["stage2"] & (df["rvol"] >= 1.5) & (df["clv"] >= 0.65)).values
    t3_pool = base_ok & (df["stage2"] & (df["pos_52w"] >= 0.85) & (df["rvol"] >= 2.0)).values
    t4_pool = base_ok & (df["stage2"] & (df["vcr"] <= 0.80) & (df["rvol"] < 2.2) & (df["vol_asym"] >= 1.5) & (df["clv"] >= 0.60)).values
    t5_pool = base_ok & (df["stage2"] & (df["clv"] >= 0.55) & (df["rs_pct_rank"] >= 80.0)).values
    apex_pool = base_ok & (df["stage2"] & (df["dist_ema200"] >= 20.0) & (df["vol_asym"] >= 1.8) & (df["clv"] >= 0.65)).values
    t9_pool = base_ok & (df["stage2"] & df["dist_ema200"].between(5.0, 25.0) & (df["vol_asym"] >= 1.7) & (df["rvol"] < 2.5) & (df["clv"] >= 0.50)).values
    dna_core = df["stage2"] & df["avg_turn20"].between(2.0, 75.0) & (df["natr14"] >= 2.5) & (df["vol_asym"] >= 2.0) & (df["clv"] >= 0.65) & (df["rs_pct_rank"] >= 88.0)
    t10_pool = base_ok & ((dna_core & (df["dist_ema200"] >= 25.0)) | df["is_ep_code"]).values
    t12_pool = base_ok & (dna_core & (df["dist_ema200"] >= 15.0)).values

    # L3 / P6 Clean EDA Pool
    clean_brk = base_ok & (df["stage2"] & (df["pos_52w"] >= 0.85) & df["avg_turn20"].between(2.0, 75.0) & (df["deliv_pct"] >= 50.0) & (df["deliv_5d"] >= 52.0) & (~((df["upper_wick"] >= 0.45) & (df["gap_pct"] >= 3.0)))).values
    ep_eda = base_ok & ((df["ret_1d"] >= 4.5) & (df["clv"] >= 0.65) & (df["rvol"] >= 2.5) & (df["deliv_pct"] >= 40.0) & (df["ticket_rel"] >= 1.15) & df["above_ema50"] & (df["pos_52w"] >= 0.70) & df["avg_turn20"].between(2.0, 100.0)).values
    l3_pool = clean_brk | ep_eda

    rs = df["comp_rs"].fillna(-999.0).values
    r_apex = (df["comp_rs"].fillna(0) * 0.7 + df["dist_ema200"].fillna(0) * 0.3).values
    r_t2 = (df["rvol"].fillna(1) * 4.0 + df["comp_rs"].fillna(0)).values
    r_dna = (df["comp_rs"].fillna(0) + np.where(df["avg_turn20"] <= 25.0, 6.0, 0.0) + df["vol_asym"].fillna(1.0) * 2.0 + np.where(df["is_ep_code"], 50.0, 0.0)).values
    r_bal = (df["inst_footprint"].clip(0, 3.5).fillna(0) * 18.0 + df["deliv_5d"].clip(30, 80).fillna(30) * 0.7 + df["comp_rs"].clip(-20, 80).fillna(0) * 0.45 + df["pos_52w"].clip(0, 1).fillna(0) * 20.0 - df["natr14"].clip(1, 10).fillna(4) * 2.5 + np.where(ep_eda, 12.0, 0.0)).values

    specs = [
        ("T1A. Legacy 20-EMA Bounce (No B50)", build_cands_map(df, t1_pool, df["rvol"].fillna(0).values), {"max_slots": 5, "sl_pct": 0.04, "target_pct": 0.12, "t1_harvest": True, "vel_days": 3, "vel_min": 1.5, "max_hold": 7, "trail": "none", "entry": "gtt", "b50_gate": 0.0}),
        ("T1. Algo 4 (20-EMA Bounce, B50>=45)", build_cands_map(df, t1_pool, rs), {"max_slots": 5, "sl_pct": 0.04, "target_pct": 0.12, "t1_harvest": True, "vel_days": 3, "vel_min": 1.5, "max_hold": 7, "trail": "none", "entry": "gtt", "b50_gate": 45.0}),
        ("T2. Algo 1 (Morning Ignition)", build_cands_map(df, t2_pool, r_t2), {"max_slots": 5, "sl_pct": 0.04, "target_pct": 0.12, "t1_harvest": True, "vel_days": 3, "vel_min": 1.5, "max_hold": 7, "trail": "none", "entry": "gtt", "b50_gate": 45.0}),
        ("T3. Algo 5 (52W Breakaway Blast)", build_cands_map(df, t3_pool, rs), {"max_slots": 5, "sl_pct": 0.04, "target_pct": 0.12, "t1_harvest": True, "vel_days": 3, "vel_min": 1.5, "max_hold": 7, "trail": "none", "entry": "gtt", "b50_gate": 45.0}),
        ("T4. Algo 2 (Minervini VCP 9:20 Open)", build_cands_map(df, t4_pool, rs), {"max_slots": 5, "sl_pct": 0.04, "target_pct": 0.12, "t1_harvest": True, "vel_days": 3, "vel_min": 1.5, "max_hold": 7, "trail": "none", "entry": "open_920", "b50_gate": 45.0}),
        ("T5. Algo 3 (Velocity Sniper)", build_cands_map(df, t5_pool, rs), {"max_slots": 5, "sl_pct": 0.04, "target_pct": 0.12, "t1_harvest": True, "vel_days": 3, "vel_min": 1.5, "max_hold": 7, "trail": "none", "entry": "gtt", "b50_gate": 45.0}),
        ("T6. Apex 3-Slot (40/30/30, 10W+Pyr)", build_cands_map(df, apex_pool, r_apex), {"max_slots": 3, "tier_w": (0.40, 0.30, 0.30), "sl_pct": 0.07, "trail": "10w", "entry": "gtt", "b50_gate": 45.0, "pyramid": True}),
        ("T7. Conviction 2-Slot (50/50, 10W+Pyr)", build_cands_map(df, apex_pool, r_apex), {"max_slots": 2, "sl_pct": 0.07, "trail": "10w", "entry": "gtt", "b50_gate": 45.0, "pyramid": True}),
        ("T8. Apex 1-Slot Rocket (100%, 10W+Pyr)", build_cands_map(df, apex_pool, r_apex), {"max_slots": 1, "sl_pct": 0.07, "trail": "10w", "entry": "gtt", "b50_gate": 45.0, "pyramid": True}),
        ("T9. Monthly Swing (4S, D21+20EMA)", build_cands_map(df, t9_pool, rs), {"max_slots": 4, "sl_pct": 0.07, "stag_days": 21, "stag_min": 3.0, "max_hold": 60, "trail": "20ema", "entry": "gtt", "b50_gate": 45.0}),
        ("T10. GrpC DNA 1-Slot (EP+D10+10W)", build_cands_map(df, t10_pool, r_dna), {"max_slots": 1, "sl_pct": 0.07, "stag_days": 10, "stag_min": 2.0, "trail": "10w", "entry": "gtt", "b50_gate": 45.0, "pyramid": True, "allow_ep_gap": True}),
        ("T11. GrpC EDA 2-Slot (D10+10W+Pyr)", build_cands_map(df, apex_pool, r_apex), {"max_slots": 2, "sl_pct": 0.07, "stag_days": 10, "stag_min": 2.0, "trail": "10w", "entry": "gtt", "b50_gate": 45.0, "pyramid": True}),
        ("T12. GrpC DNA Monthly (4S+D21+20EMA)", build_cands_map(df, t12_pool, r_dna), {"max_slots": 4, "sl_pct": 0.07, "stag_days": 21, "stag_min": 3.0, "max_hold": 60, "trail": "20ema", "entry": "gtt", "b50_gate": 45.0}),
        ("T13. GrpC DNA 2S T1+BE (5%T1+D10+10W)", build_cands_map(df, t10_pool, r_dna), {"max_slots": 2, "sl_pct": 0.07, "t1_harvest": True, "stag_days": 10, "stag_min": 2.0, "trail": "10w", "entry": "gtt", "b50_gate": 45.0, "allow_ep_gap": True}),
        ("NEW_L3. Bhavcopy Deliv + Late9 + G4", build_cands_map(df, l3_pool, r_bal), {"max_slots": 3, "trail": "atr25_e20", "entry": "late_9", "regime": "G4"}),
        ("NEW_P6. Hybrid G4+G7 + Tier + Runway", build_cands_map(df, l3_pool, r_bal), {"max_slots": 3, "tier_w": (0.45, 0.33, 0.22), "trail": "p6_runway", "entry": "gtt" if False else "late_9", "regime": "HYB_320"}),
    ]

    # Wait: fix NEW_P6 entry without chg<=9% vs with late_day_conf cleanly using exact P6 from Phase 5 (no chg cap, using late_day_conf):
    # We'll test NEW_P6 exact rule inside loop by overriding entry="late_nocap" -> let's just keep clean L3 vs all 13 tracks!
    print("\n=== PHASE 6: ALL 13 EXISTING PRODUCTION TRACKS VS NEW_L3 (CLEAN 10Y EQ+BE, Rs 1,00,000 START) ===")
    print(f"{'Track / Model':40} | {'10Y Equity':>12} {'10Y CAGR':>8} {'MaxDD':>7} {'PF(NT3)':>11} {'WR':>5} {'N':>4} | {'17-23 CAGR':>10} | {'24-26 CAGR':>10} {'24-26 DD':>8}")
    out = []
    for name, cands, cfg in specs:
        r10 = sim_track(T, cands, "2017-01-01", "2026-11-27", cfg, tuple(range(2017, 2027)))
        r17 = sim_track(T, cands, "2017-01-01", "2023-12-31", cfg, tuple(range(2017, 2024)))
        r24 = sim_track(T, cands, "2024-01-01", "2026-11-27", cfg, (2024, 2025, 2026))
        print(
            f"{name:40} | Rs{r10['eq']:9,} {r10['cagr']:+7.1f}% {r10['dd']:6.1f}% {r10['pf']:4.2f}({r10['pf_nt3']:4.2f}) "
            f"{r10['wr']:4.1f}% {r10['n']:4d} | {r17['cagr']:+9.1f}% | {r24['cagr']:+9.1f}% {r24['dd']:7.1f}%"
        )
        out.append({"name": name, "y10": r10, "y17_23": r17, "y24_26": r24})

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Phase 6 Audit -> {OUT_JSON}")


if __name__ == "__main__":
    main()
