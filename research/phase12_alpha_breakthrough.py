"""
Phase 12: Data-Driven Alpha Breakthrough Lab (Part A — Execution, Rotation, Sizing & Real-Cost Gold ETF)
Strictly leak-free (2018-2026 walk-forward OOS preds from Phase 10, zero _anom_fwd60, 45d purge).
Tests concrete, orthogonal levers on top of Track 20 (C1T):
  1. True Gold ETF friction (0% buy STT, 0.001% sell STT) + EMA50 hysteresis band vs 6% cash.
  2. ML Score-Rank Hysteresis Rotation (swap weakest held when top candidate beats it by Delta,
     and/or exit when held stock falls below rank threshold).
  3. Slot Concentration & Dynamic Conviction Sizing (2S, 3S equal, 50/30/20, regime-adaptive 2S/3S).
  4. Real-cost Pyramiding (add +40%/+50% on winners above E10 while freeing/without leverage).
  5. Adaptive Winner Trail (E20 base -> E30/E10 for winners/extended, tighter stop for laggards).
  6. Combined Champion Stress Check: 0.20%/0.35% slip, REAL Rs20k + DP + 20% STCG, 3-fold, peaks!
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
from phase11_radical_alpha_lab import LAKE_DIR, load_lab_data, make_cands

OUT_JSON = os.path.join(LAKE_DIR, "phase12_alpha_breakthrough.json")


def sim_p12(
    D: dict,
    cands: dict,
    score_m: np.ndarray,
    gold_px_arr: np.ndarray,
    gold_e50_arr: np.ndarray,
    start_d: str,
    end_d: str,
    cfg: dict,
) -> dict:
    dates = D["dates"]
    reg = D[cfg.get("reg_key", "thrust")]
    o_m, c_m = D["o"], D["c"]
    e10_m, e20_m, e50_m = D["e10"], D["e20"], D["e50"]
    lock_m, anom_m = D["lock"], D["anom"]
    rf_d = (1.06) ** (1.0 / 252.0) - 1.0

    idle_mode = cfg.get("idle", "gold_etf")  # "gold_etf", "rf6", "cash0"
    gold_band = float(cfg.get("gold_band", 0.0))  # hysteresis e.g. 0.01 = +1% buy / -1% sell
    gold_min_hold = int(cfg.get("gold_min_hold", 0))
    # True NSE Gold ETF CNC cost per leg (avg): 0% STT buy, 0.001% sell STT, 0.015% buy stamp,
    # ~0.004% exch+GST => ~0.012% per leg! Using 0.0002/leg conservative (0.04% RT + slip).
    g_fee = float(cfg.get("gold_fee_leg", 0.0002))

    start_cap = float(cfg.get("start_cap", 100000.0))
    slip = float(cfg.get("slip", 0.0020))
    fee = float(cfg.get("fee", 0.00175))
    dp_fee = float(cfg.get("dp_fee", 0.0))
    g_dp = float(cfg.get("gold_dp", dp_fee))
    stcg = bool(cfg.get("stcg", False))

    base_slots = int(cfg.get("slots", 3))
    slot_weights = cfg.get("slot_weights", None)  # e.g. [0.50, 0.30, 0.20]
    dyn_2s_b50 = cfg.get("dyn_2s_b50", None)      # if b50 >= threshold -> 2 slots (high conviction)
    b50_arr = D.get("_b50")

    sl_atr = float(cfg.get("sl_atr", 2.5))
    trail_mode = cfg.get("trail_mode", "e20")     # "e20", "e10", "e30_win", "ext_e10"
    rank_exit_thr = cfg.get("rank_exit_thr", None)  # exit held if s_lean5 < thr (after min_hd)
    rank_swap_delta = cfg.get("rank_swap_delta", None)  # swap weakest held if best_new - worst_held >= delta
    min_swap_hd = int(cfg.get("min_swap_hd", 5))
    min_score_entry = float(cfg.get("min_score_entry", -1e9))

    pyr_gain = cfg.get("pyr_gain", None)
    pyr_frac = float(cfg.get("pyr_frac", 0.40))
    pyr_lock_pct = float(cfg.get("pyr_lock_pct", -0.01))  # move stop to avg*(1+lock) after pyr
    pyr_sell_gold = bool(cfg.get("pyr_sell_gold", True))
    max_chg = float(cfg.get("max_chg", 9.0))
    next_open_fill = bool(cfg.get("next_open_fill", False))
    e50_arr_ext = D.get("e30")

    mw = (dates >= pd.Timestamp(start_d)) & (dates <= pd.Timestamp(end_d))
    di_all = np.where(mw)[0]
    d0, d1 = int(di_all[0]), int(di_all[-1])

    cash = start_cap
    gold_sh = 0.0
    gold_cost = 0.0
    gold_state = False
    gold_last_flip_d = -999
    fy_pnl = 0.0
    prev_fy = None
    positions = []
    pend = []
    trades = []
    gold_flips = 0
    swaps = 0
    pyramids = 0
    eq_curve = np.zeros(len(di_all), dtype=np.float64)

    def _sell_gold(amt_needed: float, gpx: float, sell_all: bool = False):
        nonlocal cash, gold_sh, gold_cost, fy_pnl, gold_flips
        if gold_sh <= 0 or gpx <= 0:
            return
        exit_px = gpx * (1.0 - slip)
        if sell_all:
            qty = gold_sh
        else:
            net_per_sh = exit_px * (1.0 - g_fee)
            qty = min(gold_sh, (amt_needed + g_dp) / max(1e-9, net_per_sh))
        if qty <= 0:
            return
        frac = qty / gold_sh
        cost_sold = gold_cost * frac
        proc = qty * exit_px * (1.0 - g_fee) - g_dp
        cash += proc
        fy_pnl += proc - cost_sold
        gold_sh -= qty
        gold_cost -= cost_sold
        if gold_sh < 1e-9:
            gold_sh = 0.0
            gold_cost = 0.0
        gold_flips += 1

    def _close_pos(p: dict, exit_px: float, hd: int):
        nonlocal cash, fy_pnl
        proc = p["qty"] * exit_px * (1.0 - fee) - dp_fee
        cash += proc
        fy_pnl += proc - p["cost"]
        trades.append(((proc - p["cost"]) / p["cost"] * 100.0, hd))

    for si, d in enumerate(range(d0, d1 + 1)):
        dt = dates[d]
        fy = dt.year if dt.month >= 4 else dt.year - 1
        if stcg and prev_fy is not None and fy != prev_fy:
            if fy_pnl > 0:
                total_liq = cash + gold_sh * gold_px_arr[d]
                tax = min(fy_pnl * 0.20, total_liq * 0.99)
                if cash < tax and gold_sh > 0:
                    _sell_gold(tax - cash, gold_px_arr[d], sell_all=False)
                cash -= tax
            fy_pnl = 0.0
        prev_fy = fy

        if idle_mode == "rf6" and cash > 0:
            cash *= (1.0 + rf_d)

        is_bear = not reg[d]
        gpx = float(gold_px_arr[d])
        ge50 = float(gold_e50_arr[d])

        if dyn_2s_b50 is not None and b50_arr is not None:
            slots_today = 0 if is_bear else (2 if b50_arr[d] >= dyn_2s_b50 else base_slots)
        else:
            slots_today = 0 if is_bear else base_slots

        # Update Gold hysteresis state
        if gold_e50_arr[d] > 0 and gpx > 0:
            can_flip = (d - gold_last_flip_d) >= gold_min_hold
            if not gold_state and gpx > ge50 * (1.0 + gold_band) and can_flip:
                gold_state = True
                gold_last_flip_d = d
            elif gold_state and gpx < ge50 * (1.0 - gold_band) and can_flip:
                gold_state = False
                gold_last_flip_d = d

        still_open = []
        held = set()
        for p in positions:
            sid = p["sid"]
            px_o, px_c, locked = o_m[d, sid], c_m[d, sid], lock_m[d, sid]
            if np.isnan(px_c):
                p["miss"] += 1
                if p["miss"] >= 10:
                    _close_pos(p, p["last_c"] * 0.99, d - p["ent_d"])
                    continue
                still_open.append(p); held.add(sid); continue
            if anom_m[d, sid] or (p["last_c"] > 0 and abs(float(px_c) / p["last_c"] - 1.0) > 0.35):
                _close_pos(p, p["last_c"], d - p["ent_d"])
                continue
            p["miss"] = 0
            p["last_c"] = float(px_c)
            if p["pend_exit"]:
                if not locked:
                    _close_pos(p, float(px_o) * (1.0 - slip), d - p["ent_d"])
                    continue
                still_open.append(p); held.add(sid); continue

            hd = d - p["ent_d"]
            gain = float(px_c) / p["avg_px"] - 1.0

            # Pyramiding add
            if (
                pyr_gain is not None and not p["pyr"] and not locked and reg[d]
                and hd >= 3 and gain >= pyr_gain
                and not np.isnan(e10_m[d, sid]) and px_c > e10_m[d, sid]
            ):
                add_amt = p["cost"] * pyr_frac
                if pyr_sell_gold and idle_mode == "gold_etf" and cash < add_amt and gold_sh > 0:
                    _sell_gold(add_amt - cash, gpx, sell_all=False)
                add_amt = min(cash, add_amt)
                if add_amt >= 1500.0:
                    add_px = float(px_c) * (1.0 + slip)
                    add_q = (add_amt * (1.0 - fee)) / add_px
                    p["avg_px"] = (p["qty"] * p["avg_px"] + add_q * add_px) / (p["qty"] + add_q)
                    p["qty"] += add_q
                    p["cost"] += add_amt
                    p["sl"] = max(p["sl"], p["avg_px"] * (1.0 + pyr_lock_pct))
                    cash -= add_amt
                    p["pyr"] = True
                    pyramids += 1

            do_exit = False
            exit_px = float(px_c) * (1.0 - slip)
            sc_now = score_m[d, sid]
            if px_c <= p["sl"]:
                do_exit = True
            elif is_bear and hd >= 3 and not np.isnan(e10_m[d, sid]) and px_c < e10_m[d, sid]:
                do_exit = True
            elif rank_exit_thr is not None and hd >= min_swap_hd and np.isfinite(sc_now) and sc_now < rank_exit_thr:
                do_exit = True
            elif trail_mode == "e10" and hd >= 3 and not np.isnan(e10_m[d, sid]) and px_c < e10_m[d, sid]:
                do_exit = True
            elif trail_mode == "e30_win" and hd >= 5:
                if gain >= 0.15 and e50_arr_ext is not None and not np.isnan(e50_arr_ext[d, sid]):
                    if px_c < e50_arr_ext[d, sid]:
                        do_exit = True
                elif not np.isnan(e20_m[d, sid]) and px_c < e20_m[d, sid]:
                    do_exit = True
            elif trail_mode == "ext_e10" and hd >= 5:
                if gain >= 0.35 and not np.isnan(e10_m[d, sid]):
                    if px_c < e10_m[d, sid]:
                        do_exit = True
                elif not np.isnan(e20_m[d, sid]) and px_c < e20_m[d, sid]:
                    do_exit = True
            elif hd >= 5 and not np.isnan(e20_m[d, sid]) and px_c < e20_m[d, sid]:
                do_exit = True

            if do_exit:
                if locked:
                    p["pend_exit"] = True
                    still_open.append(p); held.add(sid)
                else:
                    _close_pos(p, exit_px, hd)
            else:
                still_open.append(p); held.add(sid)

        positions = still_open

        # Optional ML Score-Rank Swap Rotation (upgrade weakest held if fresh candidate crushes it!)
        if rank_swap_delta is not None and slots_today > 0 and len(positions) >= slots_today and pend:
            best_c = None
            for item in pend:
                sid = item[0]
                if sid in held or lock_m[d, sid] or anom_m[d, sid] or np.isnan(c_m[d, sid]):
                    continue
                if item[1] > 0 and ((float(c_m[d, sid]) / item[1] - 1.0) * 100.0) > max_chg:
                    continue
                cs = score_m[d - 1, sid] if d > 0 else np.nan
                if np.isfinite(cs) and cs >= min_score_entry:
                    best_c = (sid, cs)
                    break
            if best_c is not None:
                # Find weakest eligible held position (held >= min_swap_hd, not locked)
                elig = [
                    (idx, score_m[d - 1, p["sid"]] if d > 0 else np.nan, p)
                    for idx, p in enumerate(positions)
                    if (d - p["ent_d"]) >= min_swap_hd and not lock_m[d, p["sid"]] and not np.isnan(c_m[d, p["sid"]])
                ]
                elig = [e for e in elig if np.isfinite(e[1])]
                if elig:
                    elig.sort(key=lambda x: x[1])
                    w_idx, w_sc, w_p = elig[0]
                    if (best_c[1] - w_sc) >= rank_swap_delta:
                        _close_pos(w_p, float(c_m[d, w_p["sid"]]) * (1.0 - slip), d - w_p["ent_d"])
                        held.discard(w_p["sid"])
                        positions.pop(w_idx)
                        swaps += 1

        eq_pre = cash + gold_sh * gpx + sum(p["qty"] * p["last_c"] for p in positions)

        if slots_today > 0 and len(positions) < slots_today:
            for sid, sig_c, sig_l, sig_atr, sig_ph in pend:
                if len(positions) >= slots_today or sid in held:
                    continue
                sc_sig = score_m[d - 1, sid] if d > 0 else np.nan
                if np.isfinite(min_score_entry) and min_score_entry > -1e8 and (not np.isfinite(sc_sig) or sc_sig < min_score_entry):
                    continue
                px_o, px_c = o_m[d, sid], c_m[d, sid]
                if np.isnan(px_o) or np.isnan(px_c) or lock_m[d, sid] or anom_m[d, sid]:
                    continue
                ref_px = float(px_o) if next_open_fill else float(px_c)
                if not next_open_fill and sig_c > 0 and ((float(px_c) / sig_c - 1.0) * 100.0) > max_chg:
                    continue
                rank_idx = len(positions)
                if slot_weights is not None and len(slot_weights) >= slots_today:
                    w = float(slot_weights[rank_idx])
                else:
                    w = 1.0 / max(1, slots_today)
                target_budget = eq_pre * w
                if target_budget < 2000.0:
                    continue
                if idle_mode == "gold_etf" and cash < target_budget and gold_sh > 0:
                    _sell_gold(target_budget - cash, gpx, sell_all=False)
                budget = min(cash, target_budget)
                if budget < 2000.0:
                    continue
                fill_px = ref_px * (1.0 + slip)
                sl_px = max(fill_px * 0.85, fill_px - sl_atr * sig_atr)
                qty = (budget * (1.0 - fee)) / fill_px
                cash -= budget
                positions.append({
                    "sid": sid, "qty": qty, "avg_px": fill_px, "cost": budget,
                    "sl": sl_px, "ent_d": d, "last_c": float(px_c), "miss": 0, "pend_exit": False, "pyr": False,
                })
                held.add(sid)

        if idle_mode == "gold_etf" and gpx > 0:
            if not gold_state and gold_sh > 0:
                _sell_gold(0.0, gpx, sell_all=True)
            elif gold_state and cash >= 2000.0:
                buy_px = gpx * (1.0 + slip)
                add_sh = (cash * (1.0 - g_fee)) / buy_px
                gold_sh += add_sh
                gold_cost += cash
                cash = 0.0
                gold_flips += 1

        eq_curve[si] = cash + gold_sh * gpx + sum(p["qty"] * p["last_c"] for p in positions)
        pend = []
        if d < d1 and slots_today > 0 and d in cands:
            for item in cands[d]:
                if item[0] not in held:
                    pend.append(item)

    if stcg and fy_pnl > 0:
        eq_curve[-1] -= fy_pnl * 0.20

    wd = dates[d0 : d1 + 1]
    eq_s = pd.Series(eq_curve, index=wd)
    yrs = max(0.2, (wd[-1] - wd[0]).days / 365.25)
    cagr = ((eq_curve[-1] / start_cap) ** (1.0 / yrs) - 1.0) * 100.0
    max_dd = float(((eq_curve / np.maximum.accumulate(eq_curve) - 1.0) * 100.0).min())
    dr = eq_s.pct_change().dropna()
    sh = float((dr.mean() / (dr.std() + 1e-12)) * np.sqrt(252))
    me = eq_s.resample("ME").last()
    mr = ((me / me.shift(1).fillna(start_cap)) - 1.0) * 100.0
    rets = sorted(t[0] for t in trades)

    def _pf(a):
        neg = abs(sum(x for x in a if x <= 0))
        return round(sum(x for x in a if x > 0) / neg, 2) if neg > 0 else 9.9

    yr_rets = {}
    for y in range(wd[0].year, wd[-1].year + 1):
        se = eq_s[eq_s.index.year == y]
        if se.empty:
            continue
        pe = eq_s[eq_s.index.year < y]
        sv = float(pe.iloc[-1]) if not pe.empty else start_cap
        yr_rets[y] = round((float(se.iloc[-1]) / sv - 1.0) * 100.0, 1)

    def _fold(y0, y1):
        sub = eq_s[(eq_s.index.year >= y0) & (eq_s.index.year <= y1)]
        if len(sub) < 10:
            return None
        pe = eq_s[eq_s.index.year < y0]
        sv = float(pe.iloc[-1]) if not pe.empty else start_cap
        fyrs = max(0.2, (sub.index[-1] - sub.index[0]).days / 365.25)
        return round(((float(sub.iloc[-1]) / sv) ** (1.0 / fyrs) - 1.0) * 100.0, 1)

    return {
        "eq": int(round(eq_curve[-1])),
        "cagr": round(cagr, 1),
        "dd": round(max_dd, 1),
        "sh": round(sh, 2),
        "pf": _pf(rets),
        "pf_nt5": _pf(rets[:-5] if len(rets) > 10 else rets),
        "n": len(trades),
        "hold": round(float(np.mean([t[1] for t in trades])), 1) if trades else 0.0,
        "m_pos": round(float((mr > 0).mean() * 100.0), 1),
        "m_ge10": round(float((mr >= 10.0).mean() * 100.0), 1),
        "g_flips": gold_flips,
        "swaps": swaps,
        "pyrs": pyramids,
        "years": yr_rets,
        "f18_19": _fold(2018, 2019),
        "f20_22": _fold(2020, 2022),
        "f23_26": _fold(2023, 2026),
    }


def main():
    D = load_lab_data()
    df = D["df"]
    cal = D["dates"]

    # Add b50 & ema30 for adaptive tests
    liq_b = df[(df["series"] == "EQ") & (df["close"] >= 15.0) & (df["turnover_cr"] >= 0.5)]
    b50 = (liq_b["adj_close"] > liq_b["ema50"]).groupby(liq_b["date"]).mean().reindex(cal).ffill() * 100.0
    D["_b50"] = b50.values

    nD, nS = len(cal), len(D["syms"])
    e30_s = df.groupby("symbol")["adj_close"].transform(lambda s: s.ewm(span=30, adjust=False).mean()).astype("float32")
    e30_m = np.full((nD, nS), np.nan, dtype=np.float32)
    e30_m[df["d_id"].values, df["s_id"].values] = e30_s.values
    D["e30"] = e30_m

    gold_df = pd.read_parquet(f"{LAKE_DIR}/nse_10y_clean.parquet", columns=["date", "symbol", "adj_close"])
    gold_df = gold_df[gold_df["symbol"] == "GOLDBEES"].sort_values("date")
    gc = gold_df.set_index("date")["adj_close"].reindex(cal).ffill()
    ge50 = gc.ewm(span=50, adjust=False).mean()
    gold_px_arr = gc.values.astype(np.float64)
    gold_e50_arr = ge50.values.astype(np.float64)

    p10 = pd.read_parquet(f"{LAKE_DIR}/phase10_oos_preds.parquet", columns=["date", "symbol", "s_lean5"])
    df_ml = df[["date", "d_id", "s_id", "symbol", "adj_close", "adj_low", "atr14", "prev_high", "is_circuit_locked"]].merge(
        p10, on=["date", "symbol"], how="inner"
    )
    # Cross-sectional percentile rank of s_lean5 inside each day (0..100) for clean interpretable rotation!
    df_ml["rk_lean5"] = df_ml.groupby("date")["s_lean5"].rank(pct=True) * 100.0
    score_m = np.full((nD, nS), np.nan, dtype=np.float32)
    score_m[df_ml["d_id"].values, df_ml["s_id"].values] = df_ml["rk_lean5"].values

    m_ok = (~df_ml["is_circuit_locked"]).values & df_ml["atr14"].notna().values
    c_all = make_cands(df_ml, m_ok, df_ml["s_lean5"].values, 15)

    cfgs = [
        # 1. Baseline & Gold ETF Cost/Hysteresis Recovery
        ("00 Base C1T (eq-cost Gold, 0% band)", dict(idle="gold_etf", gold_fee_leg=0.00175, gold_band=0.0)),
        ("01 C1T True Gold ETF fee (0.02%/leg)", dict(idle="gold_etf", gold_fee_leg=0.0002, gold_band=0.0)),
        ("02 C1T Gold ETF + 1% band + 5d minhold", dict(idle="gold_etf", gold_fee_leg=0.0002, gold_band=0.01, gold_min_hold=5)),
        ("03 C1T Gold ETF + 2% band + 10d minhold", dict(idle="gold_etf", gold_fee_leg=0.0002, gold_band=0.02, gold_min_hold=10)),
        ("04 C1T 6% Cash (zero flips)", dict(idle="rf6")),
        # 2. Score-Rank Rotation & Rank-Drop Exits
        ("05 C1T + RankExit <80% (hd>=5)", dict(rank_exit_thr=80.0, min_swap_hd=5)),
        ("06 C1T + RankExit <85% (hd>=5)", dict(rank_exit_thr=85.0, min_swap_hd=5)),
        ("07 C1T + RankExit <90% (hd>=5)", dict(rank_exit_thr=90.0, min_swap_hd=5)),
        ("08 C1T + Swap Δ>=5pt (hd>=5)", dict(rank_swap_delta=5.0, min_swap_hd=5)),
        ("09 C1T + Swap Δ>=10pt (hd>=5)", dict(rank_swap_delta=10.0, min_swap_hd=5)),
        ("10 C1T + Swap Δ>=15pt (hd>=5)", dict(rank_swap_delta=15.0, min_swap_hd=5)),
        # 3. Concentration & Rank-Weighted Conviction Sizing
        ("11 C1T 2-Slot Concentrated (50/50)", dict(slots=2)),
        ("12 C1T 3-Slot Weighted 50/30/20", dict(slots=3, slot_weights=[0.50, 0.30, 0.20])),
        ("13 C1T 3-Slot Weighted 45/35/20", dict(slots=3, slot_weights=[0.45, 0.35, 0.20])),
        ("14 C1T Dynamic 2S if b50>=55 else 3S", dict(slots=3, dyn_2s_b50=55.0)),
        ("15 C1T Dynamic 2S if b50>=65 else 3S", dict(slots=3, dyn_2s_b50=65.0)),
        # 4. Real-Cost Pyramiding (on True Gold ETF fees!)
        ("16 P12T (3S, Pyr+40%@+12%, BE-1%)", dict(pyr_gain=0.12, pyr_frac=0.40, pyr_lock_pct=-0.01)),
        ("17 P12T (3S, Pyr+50%@+10%, BE+0%)", dict(pyr_gain=0.10, pyr_frac=0.50, pyr_lock_pct=0.00)),
        ("18 P12T (3S, Pyr+50%@+15%, BE+2%)", dict(pyr_gain=0.15, pyr_frac=0.50, pyr_lock_pct=0.02)),
        ("19 P12T (2S, Pyr+40%@+12%, BE-1%)", dict(slots=2, pyr_gain=0.12, pyr_frac=0.40, pyr_lock_pct=-0.01)),
        ("20 P12T (50/30/20 + Pyr+40%@+12%)", dict(slots=3, slot_weights=[0.50, 0.30, 0.20], pyr_gain=0.12, pyr_frac=0.40, pyr_lock_pct=-0.01)),
        # 5. Adaptive Trails
        ("21 C1T Trail E30 for +15% winners", dict(trail_mode="e30_win")),
        ("22 C1T Trail E10 if gain >= +35%", dict(trail_mode="ext_e10")),
        ("23 C1T Trail E10 (tight swing)", dict(trail_mode="e10")),
        # 6. Top Combos (Stacking orthogonal winners)
        ("24 2S + Swap Δ>=10pt + Pyr+40%@12%", dict(slots=2, rank_swap_delta=10.0, min_swap_hd=5, pyr_gain=0.12, pyr_frac=0.40, gold_band=0.01, gold_min_hold=5)),
        ("25 3S 50/30/20 + E30Win + Pyr+40%@12%", dict(slots=3, slot_weights=[0.50, 0.30, 0.20], trail_mode="e30_win", pyr_gain=0.12, pyr_frac=0.40, gold_band=0.01, gold_min_hold=5)),
        ("26 3S 50/30/20 + E30Win (no pyr)", dict(slots=3, slot_weights=[0.50, 0.30, 0.20], trail_mode="e30_win", gold_band=0.01, gold_min_hold=5)),
        ("27 2S + E30Win (no pyr)", dict(slots=2, trail_mode="e30_win", gold_band=0.01, gold_min_hold=5)),
    ]

    print("=== PHASE 12 PART A: LEAK-FREE ALPHA BREAKTHROUGH LAB (2018-2026, Rs 1L, 0.20% slip) ===")
    results = []
    for lbl, kw in cfgs:
        r = sim_p12(D, c_all, score_m, gold_px_arr, gold_e50_arr, "2018-01-01", "2026-11-27", kw)
        print(
            f"{lbl:40s} | Eq={r['eq']:10,} CAGR={r['cagr']:+5.1f}% DD={r['dd']:5.1f}% Sh={r['sh']:4.2f} "
            f"PF={r['pf']:4.2f}({r['pf_nt5']:4.2f}) N={r['n']:3d} H={r['hold']:4.1f}d "
            f"Pos={r['m_pos']:4.1f}% >=10={r['m_ge10']:4.1f}% GF={r['g_flips']:3d} SW={r['swaps']:3d} PY={r['pyrs']:3d} | "
            f"F18-19:{r['f18_19']:+5.1f}% F20-22:{r['f20_22']:+5.1f}% F23-26:{r['f23_26']:+5.1f}%"
        )
        results.append({"label": lbl, "cfg": kw, **r})

    # Stress-test top 4 by Sharpe-adjusted CAGR (cagr / abs(dd)) on REAL Rs20k + DP + 20% STCG + 0.35% slip + Sep24 peak!
    ranked = sorted(results, key=lambda x: x["cagr"] - 0.5 * abs(x["dd"]), reverse=True)[:4]
    print("\n=== TORTURE TEST ON TOP 4 (REAL Rs20k + DP + 20% STCG, 0.35% slip, Sep24 peak) ===")
    for top in ranked:
        lbl, kw = top["label"], dict(top["cfg"])
        r20 = sim_p12(D, c_all, score_m, gold_px_arr, gold_e50_arr, "2018-01-01", "2026-11-27", {**kw, "start_cap": 20000.0, "dp_fee": 15.93, "stcg": True})
        r35 = sim_p12(D, c_all, score_m, gold_px_arr, gold_e50_arr, "2018-01-01", "2026-11-27", {**kw, "slip": 0.0035})
        rsep = sim_p12(D, c_all, score_m, gold_px_arr, gold_e50_arr, "2024-09-26", "2026-11-27", kw)
        print(f"  {lbl}")
        print(f"    Rs20k+DP+STCG: Eq={r20['eq']:9,} CAGR={r20['cagr']:+5.1f}% DD={r20['dd']:5.1f}% Sh={r20['sh']:4.2f} PF={r20['pf']:4.2f}({r20['pf_nt5']:4.2f})")
        print(f"    0.35% slip/lg: Eq={r35['eq']:9,} CAGR={r35['cagr']:+5.1f}% DD={r35['dd']:5.1f}% Sh={r35['sh']:4.2f} PF={r35['pf']:4.2f}({r35['pf_nt5']:4.2f})")
        print(f"    Sep24 Peak   : CAGR={rsep['cagr']:+5.1f}% DD={rsep['dd']:5.1f}% | Years: " + " ".join(f"{y}:{v:+5.1f}%" for y, v in top["years"].items()))

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Phase 12 Part A -> {OUT_JSON}")


if __name__ == "__main__":
    main()
