"""
Phase 5: Clean EQ+BE Continuity Fix + Loss-Guard Ablation + Structural Profit-Lever Ablation
Tests across 2017-2023, 2024-2026, Full 10-Year (2017-2026), and NoTop3/NoTop5 Outlier Trim.
"""
from __future__ import annotations

import json
import os
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAKE_DIR = os.path.join(ROOT, "data", "research_lake")
OUT_JSON = os.path.join(LAKE_DIR, "phase5_loss_and_profit_ablation.json")


def prepare_eq_be_tensors():
    t0 = time.time()
    df = pd.read_parquet(os.path.join(LAKE_DIR, "nse_10y_clean.parquet"))
    macro = pd.read_parquet(os.path.join(LAKE_DIR, "macro_10y.parquet"))

    is_re = df["symbol"].str.contains(r"-RE\d*$", regex=True, na=False)
    is_etf = df["symbol"].str.contains(r"ETF|BEES|GOLD|NIFTY|GILT|LIQUID|SDL|BHARAT22|SENSEX", regex=True, na=False)
    # Keep BOTH EQ and BE series for price continuity (entries still restricted strictly to EQ!)
    df = df[df["series"].isin(["EQ", "BE"]) & (~is_re) & (~is_etf)].copy()
    df = df.sort_values(["symbol", "date", "series"]).drop_duplicates(subset=["symbol", "date"], keep="first").reset_index(drop=True)

    cal = pd.DatetimeIndex(sorted(df["date"].unique()))

    def _bench(sym: str) -> pd.Series:
        return macro[macro["symbol"] == sym].set_index("date")["close"].sort_index().reindex(cal).ffill()

    nsei = _bench("^NSEI")
    mid100 = _bench("^NSMIDCP")
    mid_e200 = mid100.ewm(span=200, adjust=False).mean()
    mn_ratio = mid100 / nsei.replace(0, np.nan)
    mn_e50 = mn_ratio.ewm(span=50, adjust=False).mean()
    mn_roc20 = (mn_ratio / mn_ratio.shift(20) - 1.0) * 100.0

    g = df.groupby("symbol", group_keys=False)
    o, h, l, c, v = df["adj_open"], df["adj_high"], df["adj_low"], df["adj_close"], df["adj_volume"]
    prev_c = g["adj_close"].shift(1)

    ema10 = g["adj_close"].transform(lambda s: s.ewm(span=10, adjust=False).mean())
    ema20 = g["adj_close"].transform(lambda s: s.ewm(span=20, adjust=False).mean())
    ema50 = g["adj_close"].transform(lambda s: s.ewm(span=50, adjust=False).mean())
    ema200 = g["adj_close"].transform(lambda s: s.ewm(span=200, adjust=False).mean())
    df["above_ema50"] = c > ema50
    df["above_ema200"] = c > ema200
    df["stage2"] = (c > ema50) & (ema50 > ema200)

    liq_b = df[(df["series"] == "EQ") & (df["close"] >= 15.0) & (df["turnover_cr"] >= 0.5)]
    b50 = liq_b.groupby("date")["above_ema50"].mean().reindex(cal) * 100.0
    b200 = liq_b.groupby("date")["above_ema200"].mean().reindex(cal) * 100.0
    b50_10d = b50 - b50.shift(10)

    stealth_warn = ((mn_ratio < mn_e50) & (mn_roc20 < -1.5)) | ((b50 < 45.0) & (b50_10d < -3.0))
    g4_on = (mid100 >= mid_e200) & (b200 >= 40.0)
    g7_on = ~stealth_warn

    h252 = g["adj_high"].transform(lambda s: s.rolling(252, min_periods=200).max())
    l252 = g["adj_low"].transform(lambda s: s.rolling(252, min_periods=200).min())
    pos_52w = (c - l252) / (h252 - l252).replace(0, np.nan)

    ret_1d = g["adj_close"].pct_change(1) * 100.0
    ret_21d = g["adj_close"].pct_change(21) * 100.0
    ret_63d = g["adj_close"].pct_change(63) * 100.0
    ret_126d = g["adj_close"].pct_change(126) * 100.0
    comp_rs = 0.50 * ret_21d + 0.30 * ret_63d + 0.20 * ret_126d

    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    df["_tr"] = tr
    atr14 = df.groupby("symbol")["_tr"].transform(lambda s: s.rolling(14).mean())
    natr14 = atr14 / c * 100.0

    rng = (h - l).replace(0, np.nan)
    clv = (c - l) / rng
    upper_wick = (h - np.maximum(o, c)) / rng
    gap_pct = (o / prev_c - 1.0) * 100.0

    avg_v20 = g["adj_volume"].transform(lambda s: s.rolling(20).mean())
    rvol = v / avg_v20.replace(0, np.nan)
    avg_turn20 = g["turnover_cr"].transform(lambda s: s.rolling(20).mean())

    deliv_5d = df.groupby("symbol")["deliv_pct"].transform(lambda s: s.rolling(5, min_periods=3).mean())
    deliv_shares = df["deliv_qty"].where(df["deliv_qty"] > 0, df["volume"] * (df["deliv_pct"] / 100.0))
    df["_dpt"] = np.where(df["trades"] > 0, deliv_shares / df["trades"], np.nan)
    deliv_per_trade_rel = df["_dpt"] / df.groupby("symbol")["_dpt"].transform(lambda s: s.rolling(20, min_periods=10).mean()).replace(0, np.nan)
    inst_footprint = (df["deliv_pct"] / 50.0) * deliv_per_trade_rel.clip(0.2, 3.0)

    df["_ticket_rs"] = np.where(df["trades"] > 0, (df["turnover_cr"] * 1e7) / df["trades"], np.nan)
    ticket_rel = df["_ticket_rs"] / df.groupby("symbol")["_ticket_rs"].transform(lambda s: s.rolling(20, min_periods=10).mean()).replace(0, np.nan)

    dist_ema200 = (c / ema200 - 1.0) * 100.0
    df["comp_rs"] = comp_rs
    df["pos_52w"] = pos_52w
    df["ret_1d"] = ret_1d
    df["clv"] = clv
    df["upper_wick"] = upper_wick
    df["gap_pct"] = gap_pct
    df["rvol"] = rvol
    df["natr14"] = natr14
    df["atr14"] = atr14
    df["avg_turn20"] = avg_turn20
    df["deliv_5d"] = deliv_5d
    df["inst_footprint"] = inst_footprint
    df["ticket_rel"] = ticket_rel
    df["dist_ema200"] = dist_ema200
    df["ema10"] = ema10
    df["ema20"] = ema20
    df["ema50"] = ema50
    df["_anom_fwd60"] = df.groupby("symbol")["is_unadjusted_anomaly"].transform(
        lambda s: s.rolling(61, min_periods=1).max().shift(-60).fillna(0)
    )

    df_sim = df[df["date"] >= pd.Timestamp("2017-01-01")].copy().reset_index(drop=True)
    sim_dates = pd.DatetimeIndex(sorted(df_sim["date"].unique()))
    syms = np.sort(df_sim["symbol"].unique())
    sym_to_id = {s: i for i, s in enumerate(syms)}
    date_to_id = {d: i for i, d in enumerate(sim_dates)}
    df_sim["d_id"] = df_sim["date"].map(date_to_id).values
    df_sim["s_id"] = df_sim["symbol"].map(sym_to_id).values

    nD, nS = len(sim_dates), len(syms)
    o_mat = np.full((nD, nS), np.nan, dtype=np.float32)
    h_mat = np.full((nD, nS), np.nan, dtype=np.float32)
    l_mat = np.full((nD, nS), np.nan, dtype=np.float32)
    c_mat = np.full((nD, nS), np.nan, dtype=np.float32)
    e10_mat = np.full((nD, nS), np.nan, dtype=np.float32)
    e20_mat = np.full((nD, nS), np.nan, dtype=np.float32)
    e50_mat = np.full((nD, nS), np.nan, dtype=np.float32)
    lock_mat = np.zeros((nD, nS), dtype=bool)

    di, si = df_sim["d_id"].values, df_sim["s_id"].values
    o_mat[di, si] = df_sim["adj_open"].values
    h_mat[di, si] = df_sim["adj_high"].values
    l_mat[di, si] = df_sim["adj_low"].values
    c_mat[di, si] = df_sim["adj_close"].values
    e10_mat[di, si] = df_sim["ema10"].values
    e20_mat[di, si] = df_sim["ema20"].values
    e50_mat[di, si] = df_sim["ema50"].values
    lock_mat[di, si] = df_sim["is_circuit_locked"].values

    print(f"Prepared EQ+BE 10Y tensors ({nD} dates x {nS} syms) in {time.time() - t0:.1f}s")
    return {
        "df": df_sim,
        "dates": sim_dates,
        "g4": g4_on.reindex(sim_dates).fillna(False).values,
        "g7": g7_on.reindex(sim_dates).fillna(False).values,
        "o": o_mat, "h": h_mat, "l": l_mat, "c": c_mat,
        "e10": e10_mat, "e20": e20_mat, "e50": e50_mat, "lock": lock_mat,
    }


def make_cands(df: pd.DataFrame, mask: np.ndarray, score: np.ndarray) -> dict:
    sub = df[mask][["d_id", "s_id", "adj_high", "adj_close", "atr14"]].copy()
    sub["score"] = score[mask]
    sub = sub.sort_values(["d_id", "score"], ascending=[True, False])
    cands = {}
    for did, grp in sub.groupby("d_id", sort=False):
        top = grp.head(15)
        cands[int(did)] = list(zip(top["s_id"].values, top["adj_high"].values, top["adj_close"].values, top["atr14"].values))
    return cands


def sim_run(
    T: dict,
    cands: dict,
    start_date: str,
    end_date: str,
    name: str,
    regime_mode: str = "G4",       # "G4", "G7", "HYB_320" (3 if G4&G7, 2 if G4&~G7, 0 if ~G4)
    base_slots: int = 3,
    tiered_weights: tuple[float, ...] | None = None,
    bear_defense: bool = True,
    max_t1_chg_pct: float | None = None,
    winner_runway_50ema: bool = False,  # switch to 50EMA once unrealized gain >= +25%
    pyramid_gain_pct: float | None = None,  # add +35% to position once gain >= threshold
    track_years: tuple[int, ...] = tuple(range(2017, 2027)),
) -> dict:
    dates = T["dates"]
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
    delist_cnt = 0

    for step_i, d in enumerate(range(d0, d1 + 1)):
        if cash > 0:
            cash *= (1.0 + daily_rf)

        is_deep_bear = not g4[d]
        if regime_mode == "G4":
            max_slots_today = base_slots if g4[d] else 0
        elif regime_mode == "G7":
            max_slots_today = base_slots if g7[d] else 0
        elif regime_mode == "HYB_320":
            if g4[d] and g7[d]:
                max_slots_today = base_slots
            elif g4[d]:
                max_slots_today = max(1, base_slots - 1)
            else:
                max_slots_today = 0
        else:
            max_slots_today = base_slots

        still_open = []
        held_sids = set()

        for pos in positions:
            sid = pos["sid"]
            px_o, px_c, locked = o_mat[d, sid], c_mat[d, sid], lock_mat[d, sid]
            if np.isnan(px_c):
                pos["miss_cnt"] += 1
                if pos["miss_cnt"] >= 10:
                    delist_cnt += 1
                    exit_px = pos["last_valid_c"] * 0.990
                    proceeds = pos["qty"] * exit_px * (1.0 - 0.00175)
                    cash += proceeds
                    closed_rets.append((proceeds / pos["cost_basis"] - 1.0) * 100.0)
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
                    closed_rets.append((proceeds / pos["cost_basis"] - 1.0) * 100.0)
                    continue
                still_open.append(pos)
                held_sids.add(sid)
                continue

            held_days = d - pos["ent_d"]
            gain_now = float(px_c) / pos["avg_px"] - 1.0
            if gain_now >= 0.25:
                pos["runway_unlocked"] = True

            # Optional Pyramiding (+35% of initial cost once when gain >= pyramid_gain_pct in Risk-On & not locked)
            if (
                pyramid_gain_pct is not None
                and not pos["pyramided"]
                and not locked
                and max_slots_today > 0
                and gain_now >= pyramid_gain_pct
                and not is_deep_bear
            ):
                add_amt = min(cash, pos["cost_basis"] * 0.35)
                if add_amt >= 2000.0:
                    add_px = float(px_c) * 1.0020
                    add_qty = add_amt / (add_px * 1.00175)
                    pos["avg_px"] = (pos["qty"] * pos["avg_px"] + add_qty * add_px) / (pos["qty"] + add_qty)
                    pos["qty"] += add_qty
                    pos["cost_basis"] += add_amt
                    pos["sl"] = max(pos["sl"], pos["avg_px"] * 0.95)  # protect breakeven-ish after pyramid
                    cash -= add_amt
                    pos["pyramided"] = True

            do_exit = False
            if px_c <= pos["sl"]:
                do_exit = True
            elif bear_defense and is_deep_bear and held_days >= 3 and not np.isnan(e10_mat[d, sid]) and px_c < e10_mat[d, sid]:
                do_exit = True
            elif winner_runway_50ema and pos["runway_unlocked"]:
                if not np.isnan(e50_mat[d, sid]) and px_c < e50_mat[d, sid]:
                    do_exit = True
            elif held_days >= 5 and not np.isnan(e20_mat[d, sid]) and px_c < e20_mat[d, sid]:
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
                    closed_rets.append((proceeds / pos["cost_basis"] - 1.0) * 100.0)
            else:
                still_open.append(pos)
                held_sids.add(sid)

        positions = still_open
        cur_eq_pre = cash + sum(p["qty"] * p["last_valid_c"] for p in positions)

        rank_i = 0
        for sig_d, sid, piv, sig_c, sig_atr in pending_orders:
            if len(positions) >= max_slots_today or sid in held_sids:
                continue
            px_o, px_h, px_l, px_c = o_mat[d, sid], h_mat[d, sid], l_mat[d, sid], c_mat[d, sid]
            if np.isnan(px_o) or np.isnan(px_c) or lock_mat[d, sid]:
                continue
            rng_d = px_h - px_l
            clv_d = (px_c - px_l) / rng_d if rng_d > 0 else 0.5
            if not (px_h >= piv and px_c >= piv and clv_d >= 0.60):
                continue
            if max_t1_chg_pct is not None and sig_c > 0 and ((px_c / sig_c - 1.0) * 100.0) > max_t1_chg_pct:
                continue

            fill_px = float(px_c) * 1.0020
            if tiered_weights is not None and len(positions) < len(tiered_weights):
                w = tiered_weights[len(positions)]
                slot_budget = min(cash, cur_eq_pre * w)
            else:
                slot_budget = min(cash, cur_eq_pre / max(1, max_slots_today))
            if slot_budget < 2000.0:
                continue
            qty = slot_budget / (fill_px * 1.00175)
            cash -= slot_budget
            positions.append({
                "sid": sid, "qty": qty, "avg_px": fill_px, "cost_basis": slot_budget,
                "sl": fill_px - 2.5 * sig_atr, "ent_d": d, "last_valid_c": float(px_c),
                "miss_cnt": 0, "pending_exit": False, "runway_unlocked": False, "pyramided": False,
            })
            held_sids.add(sid)
            rank_i += 1

        eq_curve[step_i] = cash + sum(p["qty"] * p["last_valid_c"] for p in positions)
        pending_orders = []
        if d < d1 and max_slots_today > 0 and d in cands:
            for sid, sig_h, sig_c, sig_atr in cands[d]:
                if sid not in held_sids:
                    pending_orders.append((d, int(sid), float(sig_h) * 1.002, float(sig_c), float(sig_atr)))

    w_dates = dates[d0:d1 + 1]
    eq_s = pd.Series(eq_curve, index=w_dates)
    final_eq = float(eq_curve[-1])
    years_n = max(0.2, (w_dates[-1] - w_dates[0]).days / 365.25)
    cagr = ((final_eq / 100000.0) ** (1.0 / years_n) - 1.0) * 100.0
    peak = np.maximum.accumulate(eq_curve)
    max_dd = float(((eq_curve / peak - 1.0) * 100.0).min())
    calmar = abs(cagr / max_dd) if max_dd < 0 else 9.9
    dret = eq_s.pct_change().dropna()
    sharpe = float((dret.mean() / (dret.std() + 1e-12)) * np.sqrt(252))

    rs = sorted(closed_rets)
    wr = float(np.mean([x > 0 for x in rs]) * 100.0) if rs else 0.0
    def _pf(arr):
        neg = abs(sum(x for x in arr if x <= 0))
        return round(sum(x for x in arr if x > 0) / neg, 2) if neg > 0 else 9.9
    pf_full = _pf(rs)
    pf_nt3 = _pf(rs[:-3]) if len(rs) > 5 else pf_full

    yr_rets = {}
    for y in track_years:
        sub_eq = eq_s[eq_s.index.year == y]
        if sub_eq.empty:
            continue
        prev_eq = eq_s[eq_s.index.year < y]
        start_v = float(prev_eq.iloc[-1]) if not prev_eq.empty else 100000.0
        yr_rets[str(y)] = round((float(sub_eq.iloc[-1]) / start_v - 1.0) * 100.0, 1)

    return {
        "name": name, "eq": round(final_eq), "cagr": round(cagr, 1), "dd": round(max_dd, 1),
        "cal": round(calmar, 2), "sh": round(sharpe, 2), "wr": round(wr, 1), "pf": pf_full,
        "pf_nt3": pf_nt3, "n": len(rs), "delist_fb": delist_cnt, "years": yr_rets,
    }


def main():
    T = prepare_eq_be_tensors()
    df = T["df"]
    base_ok = (
        (df["series"] == "EQ")  # Entries strictly EQ only!
        & df["close"].between(20.0, 8000.0)
        & (df["avg_turn20"] >= 2.0)
        & (~df["is_circuit_locked"])
        & (df["_anom_fwd60"] == 0)
        & df["pos_52w"].notna() & df["atr14"].notna() & df["ema20"].notna()
    ).values

    clean_brk = base_ok & (
        df["stage2"] & (df["pos_52w"] >= 0.85) & df["avg_turn20"].between(2.0, 75.0)
        & (df["deliv_pct"] >= 50.0) & (df["deliv_5d"] >= 52.0)
        & (~((df["upper_wick"] >= 0.45) & (df["gap_pct"] >= 3.0)))
    ).values
    ep_elig = base_ok & (
        (df["ret_1d"] >= 4.5) & (df["clv"] >= 0.65) & (df["rvol"] >= 2.5)
        & (df["deliv_pct"] >= 40.0) & (df["ticket_rel"] >= 1.15)
        & df["above_ema50"] & (df["pos_52w"] >= 0.70) & df["avg_turn20"].between(2.0, 100.0)
    ).values
    base_pool = clean_brk | ep_elig

    rank_bal = (
        df["inst_footprint"].clip(0, 3.5).fillna(0) * 18.0
        + df["deliv_5d"].clip(30, 80).fillna(30) * 0.7
        + df["comp_rs"].clip(-20, 80).fillna(0) * 0.45
        + df["pos_52w"].clip(0, 1).fillna(0) * 20.0
        - df["natr14"].clip(1, 10).fillna(4) * 2.5
        + np.where(ep_elig, 12.0, 0.0)
    ).values

    c_base = make_cands(df, base_pool, rank_bal)
    c_l1_ema200 = make_cands(df, base_pool & (df["dist_ema200"] <= 65.0).values, rank_bal)
    c_l2_natr = make_cands(df, base_pool & (df["natr14"] <= 6.5).values, rank_bal)
    c_l12 = make_cands(df, base_pool & (df["dist_ema200"] <= 65.0).values & (df["natr14"] <= 6.5).values, rank_bal)

    experiments = [
        ("0. G4 Baseline (Clean EQ+BE)", c_base, "G4", 3, None, True, None, False, None),
        ("L1. G4 + Cap Dist200EMA <= 65%", c_l1_ema200, "G4", 3, None, True, None, False, None),
        ("L2. G4 + Cap NATR14 <= 6.5%", c_l2_natr, "G4", 3, None, True, None, False, None),
        ("L3. G4 + Cap 3:20PM Chg <= 9%", c_base, "G4", 3, None, True, 9.0, False, None),
        ("L4. G4 + All 3 Loss Guards", c_l12, "G4", 3, None, True, 9.0, False, None),
        ("P1. G4 + Conviction Tier (45/33/22)", c_base, "G4", 3, (0.45, 0.33, 0.22), True, None, False, None),
        ("P2. G4 + 2-Slot Concentrated", c_base, "G4", 2, None, True, None, False, None),
        ("P3. G4 + 50EMA Runway on >=+25%", c_base, "G4", 3, None, True, None, True, None),
        ("P4. G4 + Pyramid +35% at >=+20%", c_base, "G4", 3, None, True, None, False, 0.20),
        ("P5. Hybrid G4+G7 Slots (3/2/0)", c_base, "HYB_320", 3, None, True, None, False, None),
        ("P6. Hybrid G4+G7 + Tier + Runway", c_base, "HYB_320", 3, (0.45, 0.33, 0.22), True, None, True, None),
        ("P7. Hybrid G4+G7 + Pyramid + Runway", c_base, "HYB_320", 3, None, True, None, True, 0.20),
        ("P8. G7 (~StealthWarn, Clean EQ+BE)", c_base, "G7", 3, None, False, None, False, None),
        ("P9. G7 + Cap NATR<=6.5% & T1<=9%", c_l2_natr, "G7", 3, None, False, 9.0, False, None),
    ]

    all_out = {}
    for wlabel, s_d, e_d, yrs, wkey in [
        ("2017-2023 (IN-SAMPLE)", "2017-01-01", "2023-12-31", tuple(range(2017, 2024)), "w17_23"),
        ("2024-2026 (HOLDOUT)", "2024-01-01", "2026-11-27", (2024, 2025, 2026), "w24_26"),
        ("2017-2026 (FULL 10Y)", "2017-01-01", "2026-11-27", tuple(range(2017, 2027)), "w10y"),
    ]:
        print(f"\n=== {wlabel} ===")
        rows = []
        for ename, ec, rm, bs, tw, bd, mt1, wr50, pyr in experiments:
            r = sim_run(T, ec, s_d, e_d, ename, rm, bs, tw, bd, mt1, wr50, pyr, yrs)
            yr_s = " ".join(f"{y}:{r['years'].get(str(y),0):+5.1f}%" for y in yrs)
            print(f"{ename:35} | Eq=Rs{r['eq']:9,} CAGR={r['cagr']:+5.1f}% DD={r['dd']:5.1f}% Cal={r['cal']:4.2f} Sh={r['sh']:4.2f} PF={r['pf']:4.2f}(NT3:{r['pf_nt3']:4.2f}) N={r['n']:3d} DF={r['delist_fb']:2d} | {yr_s}")
            rows.append(r)
        all_out[wkey] = rows

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(all_out, f, indent=2)
    print(f"\nSaved Phase 5 -> {OUT_JSON}")


if __name__ == "__main__":
    main()
