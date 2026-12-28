"""
Phase 8B: Deep Forensic Verification, Anti-Overfit Stress Testing & Signal Amplification
Uses the strictly OOS walk-forward predictions saved in `phase8_oos_preds.parquet`.

Checks:
  1. WHY did GBDT_Bull20 get +1.4% while Bull40 (+30.9%), Monster40 (+31.3%), EnsBull (+38.3%) crushed it?
     -> Inspect average NATR14, Turnover, Deliv5D, Hold Days, Win Rate, AvgWin/AvgLoss, CA exits, Top 5 winners!
  2. Stress-test #23 (PURE ML Ens + ETF Mom Idle) & #10 (PURE ML Ens, 6% cash) on:
     - Higher slippage (0.20% -> 0.35% -> 0.50% per leg!)
     - Execution timing (next_close vs next_open vs late_9)
     - 20% Annual STCG Tax (Section 111A + Section 70 loss set-off)
     - Realistic Rs 20,000 small account WITH flat Rs 15.93 CDSL DP charge per sell!
     - Standalone ETF Mom benchmark (0% equity) to isolate exact alpha over ETFs!
  3. Test smarter *low-DOF* portfolio combinations (no crazy parameter grid search!):
     - ML_Ens + S2_bal_score hybrid (diverse human+ML ensemble)
     - GBDT_Unc20 + Bull40 + Monster40 (multi-horizon ensemble)
     - 30-EMA / 20-EMA / 50-EMA / hysteresis exit checks (reduce churn!)
     - Turnover cap / liquidity floor checks (2 Cr vs 5 Cr vs 10 Cr/day)
     - Conviction sizing / VIX brake / Rank-buffer exit
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAKE_DIR = os.path.join(ROOT, "data", "research_lake")
OUT_JSON = os.path.join(LAKE_DIR, "phase8b_stress_audit.json")
PREDS_PARQUET = os.path.join(LAKE_DIR, "phase8_oos_preds.parquet")
sys.path.insert(0, os.path.join(ROOT, "research"))


def load_exec_bundle():
    t0 = time.time()
    df_raw = pd.read_parquet(os.path.join(LAKE_DIR, "nse_10y_clean.parquet"),
                             columns=["date", "symbol", "series", "adj_open", "adj_high", "adj_low", "adj_close", "is_circuit_locked", "is_unadjusted_anomaly"])
    macro = pd.read_parquet(os.path.join(LAKE_DIR, "macro_10y.parquet"))

    etf_syms = ["GOLDBEES", "SILVERBEES", "MON100", "NIFTYBEES", "LIQUIDBEES"]
    df_etf = df_raw[df_raw["symbol"].isin(etf_syms) & (df_raw["series"] == "EQ")].copy()
    df_etf = df_etf.sort_values(["symbol", "date"]).drop_duplicates(subset=["symbol", "date"], keep="last")

    is_re = df_raw["symbol"].str.contains(r"-RE\d*$", regex=True, na=False)
    is_etf = df_raw["symbol"].str.contains(r"ETF|BEES|GOLD|NIFTY|GILT|LIQUID|SDL|BHARAT22|SENSEX", regex=True, na=False)
    df = df_raw[df_raw["series"].isin(["EQ", "BE"]) & (~is_re) & (~is_etf)].copy()
    df = df.sort_values(["symbol", "date", "series"]).drop_duplicates(subset=["symbol", "date"], keep="first").reset_index(drop=True)
    del df_raw

    cal = pd.DatetimeIndex(sorted(df["date"].unique()))
    g = df.groupby("symbol", group_keys=False)
    df["ema10"] = g["adj_close"].transform(lambda s: s.ewm(span=10, adjust=False).mean()).astype("float32")
    df["ema20"] = g["adj_close"].transform(lambda s: s.ewm(span=20, adjust=False).mean()).astype("float32")
    df["ema30"] = g["adj_close"].transform(lambda s: s.ewm(span=30, adjust=False).mean()).astype("float32")
    df["ema50"] = g["adj_close"].transform(lambda s: s.ewm(span=50, adjust=False).mean()).astype("float32")

    sim_start = pd.Timestamp("2018-01-01")
    sim_dates = cal[cal >= sim_start]
    df_exec = df[df["date"] >= sim_start].copy()
    syms = np.sort(df_exec["symbol"].unique())
    sym_to_id = {s: i for i, s in enumerate(syms)}
    date_to_id = {d: i for i, d in enumerate(sim_dates)}
    df_exec["d_id"] = df_exec["date"].map(date_to_id).values
    df_exec["s_id"] = df_exec["symbol"].map(sym_to_id).values

    nD, nS = len(sim_dates), len(syms)
    mats = {}
    for k in ("o", "h", "l", "c", "e10", "e20", "e30", "e50"):
        mats[k] = np.full((nD, nS), np.nan, dtype=np.float32)
    di, si = df_exec["d_id"].values, df_exec["s_id"].values
    mats["o"][di, si] = df_exec["adj_open"].values
    mats["h"][di, si] = df_exec["adj_high"].values
    mats["l"][di, si] = df_exec["adj_low"].values
    mats["c"][di, si] = df_exec["adj_close"].values
    mats["e10"][di, si] = df_exec["ema10"].values
    mats["e20"][di, si] = df_exec["ema20"].values
    mats["e30"][di, si] = df_exec["ema30"].values
    mats["e50"][di, si] = df_exec["ema50"].values
    lock_mat = np.zeros((nD, nS), dtype=bool)
    anom_mat = np.zeros((nD, nS), dtype=bool)
    lock_mat[di, si] = df_exec["is_circuit_locked"].values
    anom_mat[di, si] = df_exec["is_unadjusted_anomaly"].values

    def _m(sym: str) -> pd.Series:
        return macro[macro["symbol"] == sym].set_index("date")["close"].sort_index().reindex(cal).ffill()

    nsei = _m("^NSEI")
    mid100 = _m("^NSMIDCP")
    mid_e200 = mid100.ewm(span=200, adjust=False).mean()

    oos = pd.read_parquet(PREDS_PARQUET)
    # Recompute exact causal G4/G7 from oos daily flag (already strictly causal <= d!)
    g4_s = oos.groupby("date")["g4_on"].first().reindex(sim_dates).fillna(0).astype(bool)
    g7_s = oos.groupby("date")["g7_on"].first().reindex(sim_dates).fillna(0).astype(bool)

    etf_close = df_etf.pivot(index="date", columns="symbol", values="adj_close").reindex(sim_dates).ffill()
    print(f"Loaded exec bundle ({nD}d x {nS} syms) + OOS preds ({len(oos):,} rows) in {time.time() - t0:.1f}s")
    return {
        "oos": oos, "dates": sim_dates, "syms": syms,
        "g4": g4_s.values, "g7": g7_s.values,
        "etf_close": etf_close, "lock": lock_mat, "anom": anom_mat,
        **mats,
    }


def idle_rets(B: dict, mode: str) -> np.ndarray:
    nD = len(B["dates"])
    rf_d = (1.06) ** (1.0 / 252.0) - 1.0
    if mode == "rf6":
        return np.full(nD, rf_d, dtype=np.float64)
    if mode == "cash0":
        return np.zeros(nD, dtype=np.float64)
    ec = B["etf_close"]
    rets = ec.pct_change().fillna(0.0).clip(-0.15, 0.15)
    e50 = ec.ewm(span=50, adjust=False).mean()
    mom63 = ec.pct_change(63)
    out = np.full(nD, rf_d, dtype=np.float64)
    if mode == "gold_trend":
        sig = (ec["GOLDBEES"] > e50["GOLDBEES"]).shift(1).fillna(False).values
        flips = np.abs(np.diff(sig.astype(int), prepend=0))
        return np.where(sig, rets["GOLDBEES"].values, rf_d) - flips * 0.0018
    if mode == "nifty_trend":
        sig = (ec["NIFTYBEES"] > e50["NIFTYBEES"]).shift(1).fillna(False).values
        flips = np.abs(np.diff(sig.astype(int), prepend=0))
        return np.where(sig, rets["NIFTYBEES"].values, rf_d) - flips * 0.0018
    if mode == "etf_mom":
        cands = [x for x in ["GOLDBEES", "MON100", "SILVERBEES"] if x in ec.columns]
        prev = "CASH"
        for i in range(1, nD):
            best, best_m = "CASH", 0.0
            for sym in cands:
                cv, ev, mv = ec[sym].iloc[i - 1], e50[sym].iloc[i - 1], mom63[sym].iloc[i - 1]
                if pd.notna(cv) and pd.notna(ev) and pd.notna(mv) and cv > ev and mv > best_m:
                    best_m, best = float(mv), sym
            sw = 0.0020 if best != prev else 0.0
            prev = best
            out[i] = (float(rets[best].iloc[i]) if best != "CASH" else rf_d) - sw
    if mode == "etf_mom_eqgold":
        # Equal-weight Gold + Mon100 + Silver above EMA50 (lower single-ETF luck!)
        cands = [x for x in ["GOLDBEES", "MON100", "SILVERBEES"] if x in ec.columns]
        prev_set: set[str] = set()
        for i in range(1, nD):
            on = {s for s in cands if pd.notna(ec[s].iloc[i - 1]) and pd.notna(e50[s].iloc[i - 1]) and ec[s].iloc[i - 1] > e50[s].iloc[i - 1]}
            sw = len(on ^ prev_set) * 0.0007
            prev_set = on
            if on:
                out[i] = float(np.mean([rets[s].iloc[i] for s in on])) - sw
            else:
                out[i] = rf_d - sw
    return out


def make_cands(df: pd.DataFrame, mask: np.ndarray, score_col: str, head_n: int = 20) -> dict:
    sub = df.loc[mask, ["d_id", "s_id", "adj_high", "adj_close", "atr14", "natr14", "avg_turn20", "deliv_5d", score_col]].dropna(subset=[score_col]).copy()
    sub = sub.sort_values(["d_id", score_col], ascending=[True, False])
    cands = {}
    for did, grp in sub.groupby("d_id", sort=False):
        top = grp.head(head_n)
        cands[int(did)] = list(zip(
            top["s_id"].values.astype(int),
            top["adj_high"].values.astype(float),
            top["adj_close"].values.astype(float),
            top["atr14"].values.astype(float),
            top["natr14"].values.astype(float),
            top["avg_turn20"].values.astype(float),
            top["deliv_5d"].values.astype(float),
        ))
    return cands


def sim(B: dict, cands: dict | None, start_date: str, end_date: str, cfg: dict) -> dict:
    dates, syms = B["dates"], B["syms"]
    g4, g7 = B["g4"], B["g7"]
    o_m, h_m, l_m, c_m = B["o"], B["h"], B["l"], B["c"]
    e10_m, e20_m, e30_m, e50_m = B["e10"], B["e20"], B["e30"], B["e50"]
    lock_m, anom_m = B["lock"], B["anom"]

    irets = idle_rets(B, cfg.get("idle", "rf6"))
    mask_w = (dates >= pd.Timestamp(start_date)) & (dates <= pd.Timestamp(end_date))
    d_idxs = np.where(mask_w)[0]
    d0, d1 = int(d_idxs[0]), int(d_idxs[-1])

    start_cap = float(cfg.get("start_cap", 100000.0))
    slip = float(cfg.get("slip", 0.0020))     # per-leg slippage
    fee = float(cfg.get("fee", 0.00175))      # statutory proportional fee per leg
    dp_fee = float(cfg.get("dp_fee", 0.0))    # flat CDSL DP Rs 15.93 per sell (enabled for 20k realism!)
    apply_stcg = bool(cfg.get("stcg", False)) # annual 20% STCG Sec 111A w/ Sec 70 loss set-off!
    slots = int(cfg.get("slots", 3))
    entry = cfg.get("entry", "next_close")
    trail = cfg.get("trail", "e20")
    regime = cfg.get("regime", "G4")
    sl_atr = float(cfg.get("sl_atr", 2.5))
    min_hold = int(cfg.get("min_hold", 5))
    max_natr = cfg.get("max_natr", None)

    cash = start_cap
    fy_pnl = 0.0
    prev_fy = None
    total_tax = 0.0
    positions = []
    pend = []
    trades = []
    eq_curve = np.zeros(len(d_idxs), dtype=np.float64)
    ca_exits = 0

    for step_i, d in enumerate(range(d0, d1 + 1)):
        dt = dates[d]
        fy = dt.year if dt.month >= 4 else dt.year - 1
        if apply_stcg and prev_fy is not None and fy != prev_fy:
            if fy_pnl > 0:
                tax = fy_pnl * 0.20
                cash -= tax
                total_tax += tax
            fy_pnl = 0.0
        prev_fy = fy

        if cash > 0:
            cash *= (1.0 + irets[d])

        is_bear = not g4[d]
        is_fri = (d + 1 >= len(dates)) or (dt.isocalendar()[1] != dates[d + 1].isocalendar()[1])
        if regime == "G4":
            max_slots_today = slots if g4[d] else 0
        elif regime == "HYB_320":
            max_slots_today = slots if (g4[d] and g7[d]) else (max(1, slots - 1) if g4[d] else 0)
        else:
            max_slots_today = slots

        still_open = []
        held = set()
        for p in positions:
            sid = p["sid"]
            px_o, px_c, locked = o_m[d, sid], c_m[d, sid], lock_m[d, sid]
            if np.isnan(px_c):
                p["miss"] += 1
                if p["miss"] >= 10:
                    proceeds = p["qty"] * p["last_c"] * 0.990 * (1.0 - fee) - dp_fee
                    cash += proceeds
                    pnl = proceeds - p["cost"]
                    fy_pnl += pnl
                    trades.append({**p, "exit_d": str(dt.date()), "ret": pnl / p["cost"] * 100.0, "days": d - p["ent_d"], "reason": "DELIST"})
                    continue
                still_open.append(p)
                held.add(sid)
                continue

            if anom_m[d, sid] or (p["last_c"] > 0 and abs(float(px_c) / p["last_c"] - 1.0) > 0.35):
                ca_exits += 1
                proceeds = p["qty"] * p["last_c"] * (1.0 - fee) - dp_fee
                cash += proceeds
                pnl = proceeds - p["cost"]
                fy_pnl += pnl
                trades.append({**p, "exit_d": str(dt.date()), "ret": pnl / p["cost"] * 100.0, "days": d - p["ent_d"], "reason": "CA_NEUTRAL"})
                continue

            p["miss"] = 0
            p["last_c"] = float(px_c)
            if p["pend_exit"]:
                if not locked:
                    proceeds = p["qty"] * float(px_o) * (1.0 - slip) * (1.0 - fee) - dp_fee
                    cash += proceeds
                    pnl = proceeds - p["cost"]
                    fy_pnl += pnl
                    trades.append({**p, "exit_d": str(dt.date()), "ret": pnl / p["cost"] * 100.0, "days": d - p["ent_d"], "reason": "LOCK_EXIT"})
                    continue
                still_open.append(p)
                held.add(sid)
                continue

            hd = d - p["ent_d"]
            gain = float(px_c) / p["ent_px"] - 1.0
            if gain >= 0.25:
                p["unlocked"] = True

            do_exit = False
            rsn = ""
            if px_c <= p["sl"]:
                do_exit, rsn = True, "SL"
            elif is_bear and hd >= 3 and not np.isnan(e10_m[d, sid]) and px_c < e10_m[d, sid]:
                do_exit, rsn = True, "BEAR_E10"
            elif trail == "e20" and hd >= min_hold and not np.isnan(e20_m[d, sid]) and px_c < e20_m[d, sid]:
                do_exit, rsn = True, "E20"
            elif trail == "e30" and hd >= min_hold and not np.isnan(e30_m[d, sid]) and px_c < e30_m[d, sid]:
                do_exit, rsn = True, "E30"
            elif trail == "e50" and hd >= min_hold and not np.isnan(e50_m[d, sid]) and px_c < e50_m[d, sid]:
                do_exit, rsn = True, "E50"
            elif trail == "10w" and is_fri and hd >= 7 and not np.isnan(e50_m[d, sid]) and px_c < e50_m[d, sid]:
                do_exit, rsn = True, "10W"
            elif trail == "runway_25":
                if p["unlocked"] and not np.isnan(e50_m[d, sid]) and px_c < e50_m[d, sid]:
                    do_exit, rsn = True, "RUN_E50"
                elif (not p["unlocked"]) and hd >= min_hold and not np.isnan(e20_m[d, sid]) and px_c < e20_m[d, sid]:
                    do_exit, rsn = True, "E20"

            if do_exit:
                if locked:
                    p["pend_exit"] = True
                    still_open.append(p)
                    held.add(sid)
                else:
                    proceeds = p["qty"] * float(px_c) * (1.0 - slip) * (1.0 - fee) - dp_fee
                    cash += proceeds
                    pnl = proceeds - p["cost"]
                    fy_pnl += pnl
                    trades.append({**p, "exit_d": str(dt.date()), "ret": pnl / p["cost"] * 100.0, "days": hd, "reason": rsn})
            else:
                still_open.append(p)
                held.add(sid)

        positions = still_open
        eq_pre = cash + sum(p["qty"] * p["last_c"] for p in positions)

        if max_slots_today > 0 and len(positions) < max_slots_today:
            for sid, piv, sig_c, sig_atr, sig_natr, sig_turn, sig_d5 in pend:
                if len(positions) >= max_slots_today or sid in held:
                    continue
                if max_natr is not None and sig_natr > max_natr:
                    continue
                px_o, px_h, px_l, px_c = o_m[d, sid], h_m[d, sid], l_m[d, sid], c_m[d, sid]
                if np.isnan(px_o) or np.isnan(px_c) or lock_m[d, sid] or anom_m[d, sid]:
                    continue
                fill_px = None
                if entry == "late_9":
                    rng = px_h - px_l
                    clv = (px_c - px_l) / rng if rng > 0 else 0.5
                    chg = (px_c / sig_c - 1.0) * 100.0 if sig_c > 0 else 0.0
                    if px_h >= piv and px_c >= piv and clv >= 0.60 and chg <= 9.0:
                        fill_px = float(px_c) * (1.0 + slip)
                elif entry == "next_close":
                    chg = (px_c / sig_c - 1.0) * 100.0 if sig_c > 0 else 0.0
                    if chg <= 9.0:
                        fill_px = float(px_c) * (1.0 + slip)
                elif entry == "next_open":
                    gap = (px_o / sig_c - 1.0) * 100.0 if sig_c > 0 else 0.0
                    if -3.0 <= gap <= 5.0:
                        fill_px = float(px_o) * (1.0 + slip)
                if fill_px is None:
                    continue
                budget = min(cash, eq_pre / max(1, max_slots_today))
                if budget < 2000.0:
                    continue
                qty = budget / (fill_px * (1.0 + fee))
                cash -= budget
                positions.append({
                    "sid": sid, "sym": str(syms[sid]), "qty": qty, "ent_px": fill_px, "cost": budget,
                    "sl": fill_px - sl_atr * sig_atr, "ent_d": d, "ent_yr": int(dt.year), "ent_dt": str(dt.date()),
                    "natr": sig_natr, "turn": sig_turn, "d5": sig_d5,
                    "last_c": float(px_c), "miss": 0, "pend_exit": False, "unlocked": False,
                })
                held.add(sid)

        eq_curve[step_i] = cash + sum(p["qty"] * p["last_c"] for p in positions)
        pend = []
        if d < d1 and max_slots_today > 0 and cands and d in cands:
            for item in cands[d]:
                if item[0] not in held:
                    pend.append((item[0], item[1] * 1.002, item[2], item[3], item[4], item[5], item[6]))

    if apply_stcg and fy_pnl > 0:
        tax = fy_pnl * 0.20
        cash -= tax
        total_tax += tax
        eq_curve[-1] -= tax

    w_dates = dates[d0:d1 + 1]
    eq_s = pd.Series(eq_curve, index=w_dates)
    final_eq = float(eq_curve[-1])
    years_n = max(0.2, (w_dates[-1] - w_dates[0]).days / 365.25)
    cagr = ((final_eq / start_cap) ** (1.0 / years_n) - 1.0) * 100.0
    max_dd = float(((eq_curve / np.maximum.accumulate(eq_curve) - 1.0) * 100.0).min())
    cal = abs(cagr / max_dd) if max_dd < 0 else 9.9
    dret = eq_s.pct_change().dropna()
    sh = float((dret.mean() / (dret.std() + 1e-12)) * np.sqrt(252))

    rets = [t["ret"] for t in trades]
    rs = sorted(rets)
    def _pf(arr):
        neg = abs(sum(x for x in arr if x <= 0))
        return round(sum(x for x in arr if x > 0) / neg, 2) if neg > 0 else 9.9

    yr_rets = {}
    for y in range(w_dates[0].year, w_dates[-1].year + 1):
        se = eq_s[eq_s.index.year == y]
        if se.empty:
            continue
        pe = eq_s[eq_s.index.year < y]
        sv = float(pe.iloc[-1]) if not pe.empty else start_cap
        yr_rets[str(y)] = round((float(se.iloc[-1]) / sv - 1.0) * 100.0, 1)

    wins = [t["ret"] for t in trades if t["ret"] > 0]
    losses = [t["ret"] for t in trades if t["ret"] <= 0]
    return {
        "eq": round(final_eq), "cagr": round(cagr, 1), "dd": round(max_dd, 1),
        "cal": round(cal, 2), "sh": round(sh, 2), "wr": round(len(wins) / len(trades) * 100.0, 1) if trades else 0.0,
        "pf": _pf(rs), "pf_nt5": _pf(rs[:-5]) if len(rs) > 8 else _pf(rs),
        "n": len(trades), "ca_exits": ca_exits, "tax_paid": round(total_tax),
        "avg_win": round(float(np.mean(wins)), 2) if wins else 0.0,
        "avg_loss": round(float(np.mean(losses)), 2) if losses else 0.0,
        "avg_days": round(float(np.mean([t["days"] for t in trades])), 1) if trades else 0.0,
        "avg_natr": round(float(np.mean([t["natr"] for t in trades])), 2) if trades else 0.0,
        "med_turn": round(float(np.median([t["turn"] for t in trades])), 1) if trades else 0.0,
        "avg_d5": round(float(np.mean([t["d5"] for t in trades])), 1) if trades else 0.0,
        "top5": sorted([(t["sym"], t["ent_dt"], round(t["ret"], 1), t["reason"]) for t in trades], key=lambda x: x[2], reverse=True)[:5],
        "worst3": sorted([(t["sym"], t["ent_dt"], round(t["ret"], 1), t["reason"]) for t in trades], key=lambda x: x[2])[:3],
        "years": yr_rets,
    }


def main():
    B = load_exec_bundle()
    oos = B["oos"]

    # Build fresh composite rank columns
    def _rk(col):
        return oos.groupby("date")[col].rank(pct=True)

    oos["p_ens_bull"] = (_rk("p_gbdt_bull20") * 0.35 + _rk("p_gbdt_bull40") * 0.35 + _rk("p_gbdt_monster40") * 0.30).astype("float32")
    oos["p_super_mix"] = (_rk("p_gbdt_bull40") * 0.30 + _rk("p_gbdt_uncond20") * 0.25 + _rk("p_gbdt_monster40") * 0.25 + _rk("s2_bal_score") * 0.20).astype("float32")
    oos["p_unc_mon"] = (_rk("p_gbdt_uncond20") * 0.45 + _rk("p_gbdt_bull40") * 0.30 + _rk("p_gbdt_monster40") * 0.25).astype("float32")
    oos["p_b40_mon"] = (_rk("p_gbdt_bull40") * 0.55 + _rk("p_gbdt_monster40") * 0.45).astype("float32")

    m_ok = (~oos["is_circuit_locked"]).values & oos["atr14"].notna().values & (oos["d_id"].values >= 0)
    m_turn5 = m_ok & (oos["avg_turn20"].values >= 5.0)
    m_turn10 = m_ok & (oos["avg_turn20"].values >= 10.0)
    m_s2 = m_ok & oos["is_s2"].values

    c_s2_bal = make_cands(oos, m_s2, "s2_bal_score", 15)
    c_b20 = make_cands(oos, m_ok, "p_gbdt_bull20", 20)
    c_b40 = make_cands(oos, m_ok, "p_gbdt_bull40", 20)
    c_mon = make_cands(oos, m_ok, "p_gbdt_monster40", 20)
    c_ens = make_cands(oos, m_ok, "p_ens_bull", 20)
    c_ens5 = make_cands(oos, m_turn5, "p_ens_bull", 20)
    c_ens10 = make_cands(oos, m_turn10, "p_ens_bull", 20)
    c_smix = make_cands(oos, m_ok, "p_super_mix", 20)
    c_umon = make_cands(oos, m_ok, "p_unc_mon", 20)
    c_b40m = make_cands(oos, m_ok, "p_b40_mon", 20)
    c_s2_b40 = make_cands(oos, m_s2, "p_gbdt_bull40", 15)

    print("\n=== 1. FORENSICS: WHY BULL20 (+1.4%) VS BULL40 (+30.9%) VS MONSTER40 (+31.3%) VS ENS (+38.3%) ===")
    for lbl, cd in [("EX1 (S2+Bal)", c_s2_bal), ("GBDT_Bull20", c_b20), ("GBDT_Bull40", c_b40), ("Monster40", c_mon), ("EnsBull", c_ens)]:
        r = sim(B, cd, "2018-01-01", "2026-11-27", {"slots": 3, "entry": "late_9" if lbl.startswith("EX1") else "next_close", "trail": "e20", "idle": "rf6"})
        print(f"  {lbl:14s} | CAGR={r['cagr']:+5.1f}% WR={r['wr']:4.1f}% AvgW={r['avg_win']:+5.1f}% AvgL={r['avg_loss']:+5.1f}% Hold={r['avg_days']:4.1f}d | NATR={r['avg_natr']:4.2f}% MedTurn={r['med_turn']:5.1f}Cr D5={r['avg_d5']:4.1f}% CA={r['ca_exits']}")
        print(f"                 | Top5: {r['top5']}")
        print(f"                 | Worst3: {r['worst3']}")

    print("\n=== 2. BENCHMARK & STRESS AUDIT ON #23 (PURE ML EnsBull + ETF Mom Idle) ===")
    stress_tests = [
        ("BM: 100% LIQUIDBEES (6% cash)", None, {"slots": 0, "idle": "rf6"}),
        ("BM: 100% GOLDBEES Trend (no eq)", None, {"slots": 0, "idle": "gold_trend"}),
        ("BM: 100% ETF Mom (Gold/Mon/Silv)", None, {"slots": 0, "idle": "etf_mom"}),
        ("BM: 100% ETF EqWt>EMA50 (no eq)", None, {"slots": 0, "idle": "etf_mom_eqgold"}),
        ("BM: 100% NIFTYBEES Trend (no eq)", None, {"slots": 0, "idle": "nifty_trend"}),
        ("EnsBull + 6% Cash (base 0.20% slip)", c_ens, {"slots": 3, "entry": "next_close", "trail": "e20", "idle": "rf6"}),
        ("EnsBull + 0.35% slip/leg (1.05% RT)", c_ens, {"slots": 3, "entry": "next_close", "trail": "e20", "idle": "rf6", "slip": 0.0035}),
        ("EnsBull + 0.50% slip/leg (1.35% RT)", c_ens, {"slots": 3, "entry": "next_close", "trail": "e20", "idle": "rf6", "slip": 0.0050}),
        ("EnsBull + next_open entry (6% cash)", c_ens, {"slots": 3, "entry": "next_open", "trail": "e20", "idle": "rf6"}),
        ("EnsBull + Turn>=5Cr (6% cash)", c_ens5, {"slots": 3, "entry": "next_close", "trail": "e20", "idle": "rf6"}),
        ("EnsBull + Turn>=10Cr (6% cash)", c_ens10, {"slots": 3, "entry": "next_close", "trail": "e20", "idle": "rf6"}),
        ("EnsBull + E30 trail (6% cash)", c_ens, {"slots": 3, "entry": "next_close", "trail": "e30", "idle": "rf6"}),
        ("EnsBull + E50 trail (6% cash)", c_ens, {"slots": 3, "entry": "next_close", "trail": "e50", "idle": "rf6"}),
        ("EnsBull + GOLDBEES Trend idle", c_ens, {"slots": 3, "entry": "next_close", "trail": "e20", "idle": "gold_trend"}),
        ("EnsBull + ETF EqWt>EMA50 idle", c_ens, {"slots": 3, "entry": "next_close", "trail": "e20", "idle": "etf_mom_eqgold"}),
        ("EnsBull + ETF Mom + 0.35% slip", c_ens, {"slots": 3, "entry": "next_close", "trail": "e20", "idle": "etf_mom", "slip": 0.0035}),
        ("EnsBull + ETF Mom + 20% STCG tax", c_ens, {"slots": 3, "entry": "next_close", "trail": "e20", "idle": "etf_mom", "stcg": True}),
        ("REAL Rs20k: EnsBull+ETF+DP15.93+STCG", c_ens, {"slots": 3, "entry": "next_close", "trail": "e20", "idle": "etf_mom", "start_cap": 20000, "dp_fee": 15.93, "stcg": True}),
        ("REAL Rs20k: EnsBull+Gold+DP15.93+STCG", c_ens, {"slots": 3, "entry": "next_close", "trail": "e20", "idle": "gold_trend", "start_cap": 20000, "dp_fee": 15.93, "stcg": True}),
        ("REAL Rs20k: S2+ML_B40+Gold+DP+STCG", c_s2_b40, {"slots": 3, "entry": "late_9", "trail": "e20", "idle": "gold_trend", "start_cap": 20000, "dp_fee": 15.93, "stcg": True}),
        # Low-DOF Multi-horizon Ensembles
        ("COMBO: SuperMix (ML+S2) + 6% cash", c_smix, {"slots": 3, "entry": "next_close", "trail": "e20", "idle": "rf6"}),
        ("COMBO: SuperMix + GoldTrend idle", c_smix, {"slots": 3, "entry": "next_close", "trail": "e20", "idle": "gold_trend"}),
        ("COMBO: Unc+B40+Mon + 6% cash", c_umon, {"slots": 3, "entry": "next_close", "trail": "e20", "idle": "rf6"}),
        ("COMBO: Unc+B40+Mon + GoldTrend idle", c_umon, {"slots": 3, "entry": "next_close", "trail": "e20", "idle": "gold_trend"}),
        ("COMBO: B40+Mon (no B20!) + 6% cash", c_b40m, {"slots": 3, "entry": "next_close", "trail": "e20", "idle": "rf6"}),
        ("COMBO: B40+Mon + GoldTrend + E20", c_b40m, {"slots": 3, "entry": "next_close", "trail": "e20", "idle": "gold_trend"}),
        ("COMBO: B40+Mon + E30 + GoldTrend", c_b40m, {"slots": 3, "entry": "next_close", "trail": "e30", "idle": "gold_trend"}),
        ("COMBO: B40+Mon + Run25 + GoldTrend", c_b40m, {"slots": 3, "entry": "next_close", "trail": "runway_25", "idle": "gold_trend"}),
    ]

    out = []
    for lbl, cd, cfg in stress_tests:
        r9 = sim(B, cd, "2018-01-01", "2026-11-27", cfg)
        fa = sim(B, cd, "2018-01-01", "2019-12-31", cfg)
        fb = sim(B, cd, "2020-01-01", "2022-12-31", cfg)
        fc = sim(B, cd, "2023-01-01", "2026-11-27", cfg)
        print(f"  {lbl:38s} | Eq={r9['eq']:9,} CAGR={r9['cagr']:+5.1f}% DD={r9['dd']:5.1f}% Sh={r9['sh']:4.2f} PF={r9['pf']:4.2f}(NT5:{r9['pf_nt5']:4.2f}) N={r9['n']:3d} | F18-19:{fa['cagr']:+5.1f}% F20-22:{fb['cagr']:+5.1f}% F23-26:{fc['cagr']:+5.1f}%")
        out.append({"label": lbl, "y9": r9, "f18_19": fa, "f20_22": fb, "f23_26": fc})

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Phase 8B audit -> {OUT_JSON}")


if __name__ == "__main__":
    main()
