"""
Phase 11: Unfiltered Radical Alpha Lab — 6 Unconventional India-Specific Swing Engines (2018-2026)

Zero holding back, zero fake lookahead, full realistic NSE friction (0.75% RT + circuit locks +
causal corporate-action neutral exit + REAL Rs 20k DP Rs 15.93 + 20% Annual STCG check!).

Tests 6 genuinely distinct, high-octane retail-only alpha mechanisms that funds can't/won't run:
  A. MICRO-CAP DESERT (Rs 0.5 - 5 Cr/day, >=200 trades): Zero-institution smallcap territory!
  B. SHOCK-AND-FOLLOW EP SNIPER: First breakout Day-1 gap/surge (ret>=6%, rvol>=3x, deliv_surge>=3x,
     ticket_rel>=1.3x, clv>=0.70) out of a calm base (NOT already stretched!).
  C. TOP-1% SELECTIVITY SNIPER (1-Slot & 2-Slot All-In Conviction!): Only fires when score is in
     India's top 0.5% - 1% (or turnover/delivery ignition passes), else parks in GOLDBEES/cash!
  D. STEALTH ACCUMULATION SQUEEZE (Day-1 Emergence): 60D flatline (range<=28%) + rising deliv_5d
     + ticket_rel>=1.15 + Day-1 close > 20D high on rvol>=2x — tight 1.5x ATR stop = huge R!
  E. TURNOVER-EXPLOSION RE-RATING (5D/60D turnover >= 3.0x): Institutional discovery wave near
     52W highs with rising ticket size and high delivery!
  F. DIP-BUY THE BEAST (Pullback INSIDE top Stage-2 leaders): pos_52w>=0.75, close>EMA50,
     rsi2<=12, ret_3d<=-5%, deliv_pct>=50% — high-WR 3-8 day snapback!
  G. HYBRID SUPER-BEAST: Blends the winning unconventional engines + Phase 10 ML Lean5 Sniper
     (including 1-slot/2-slot conviction, breadth-thrust trigger, and REAL Rs 20k compounding!).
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
OUT_JSON = os.path.join(LAKE_DIR, "phase11_radical_alpha_lab.json")


def _rsi(s: pd.Series, period: int) -> pd.Series:
    d = s.diff()
    ag = d.clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    al = (-d).clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    return 100.0 - (100.0 / (1.0 + ag / al.replace(0.0, np.nan)))


def load_lab_data() -> dict:
    t0 = time.time()
    print("[1/3] Loading 10Y NSE lake down to Rs 0.5 Cr/day retail-only microcap zone...")
    df_raw = pd.read_parquet(os.path.join(LAKE_DIR, "nse_10y_clean.parquet"))
    macro = pd.read_parquet(os.path.join(LAKE_DIR, "macro_10y.parquet"))

    gold_df = df_raw[(df_raw["symbol"] == "GOLDBEES") & (df_raw["series"] == "EQ")].sort_values("date").drop_duplicates("date", keep="last")

    is_re = df_raw["symbol"].str.contains(r"-RE\d*$", regex=True, na=False)
    is_etf = df_raw["symbol"].str.contains(r"ETF|BEES|GOLD|NIFTY|GILT|LIQUID|SDL|BHARAT22|SENSEX", regex=True, na=False)
    df = df_raw[df_raw["series"].isin(["EQ", "BE"]) & (~is_re) & (~is_etf)].copy()
    df = df.sort_values(["symbol", "date", "series"]).drop_duplicates(["symbol", "date"], keep="first").reset_index(drop=True)
    del df_raw

    cal = pd.DatetimeIndex(sorted(df["date"].unique()))
    mid100 = macro[macro["symbol"] == "^NSMIDCP"].set_index("date")["close"].sort_index().reindex(cal).ffill()
    nsei = macro[macro["symbol"] == "^NSEI"].set_index("date")["close"].sort_index().reindex(cal).ffill()
    mid_e200 = mid100.ewm(span=200, adjust=False).mean()
    nsei_e50 = nsei.ewm(span=50, adjust=False).mean()

    g = df.groupby("symbol", group_keys=False)
    o = df["adj_open"].astype("float32")
    h = df["adj_high"].astype("float32")
    l = df["adj_low"].astype("float32")
    c = df["adj_close"].astype("float32")
    v = df["adj_volume"].astype("float32")
    prev_c = g["adj_close"].shift(1).astype("float32")

    ema10 = g["adj_close"].transform(lambda s: s.ewm(span=10, adjust=False).mean()).astype("float32")
    ema20 = g["adj_close"].transform(lambda s: s.ewm(span=20, adjust=False).mean()).astype("float32")
    ema50 = g["adj_close"].transform(lambda s: s.ewm(span=50, adjust=False).mean()).astype("float32")
    ema200 = g["adj_close"].transform(lambda s: s.ewm(span=200, adjust=False).mean()).astype("float32")
    df["ema10"], df["ema20"], df["ema50"], df["ema200"] = ema10, ema20, ema50, ema200

    # Breadth strictly on liquid EQ >= 0.5 Cr
    abv50 = (c > ema50)
    abv200 = (c > ema200)
    df["stage2"] = (c > ema50) & (ema50 > ema200)
    liq_b = df[(df["series"] == "EQ") & (df["close"] >= 15.0) & (df["turnover_cr"] >= 0.5)]
    b50 = abv50.loc[liq_b.index].groupby(liq_b["date"]).mean().reindex(cal).ffill() * 100.0
    b200 = abv200.loc[liq_b.index].groupby(liq_b["date"]).mean().reindex(cal).ffill() * 100.0
    b50_chg5 = b50 - b50.shift(5)
    g4_on = (mid100 >= mid_e200) & (b200 >= 40.0)
    thrust_on = g4_on | ((b50_chg5 >= 7.0) & (b50 >= 30.0))  # Breadth thrust catches V-bottoms early!
    nifty_ok = nsei >= nsei_e50

    df["ret_1d"] = ((c / prev_c) - 1.0) * 100.0
    df["ret_3d"] = g["adj_close"].pct_change(3).astype("float32") * 100.0
    df["ret_5d"] = g["adj_close"].pct_change(5).astype("float32") * 100.0
    df["ret_21d"] = g["adj_close"].pct_change(21).astype("float32") * 100.0
    df["ret_63d"] = g["adj_close"].pct_change(63).astype("float32") * 100.0
    df["ret_126d"] = g["adj_close"].pct_change(126).astype("float32") * 100.0
    df["prev_ret_20d"] = g["adj_close"].transform(lambda s: s.shift(1).pct_change(20)).astype("float32") * 100.0
    df["comp_rs"] = (0.50 * df["ret_21d"] + 0.30 * df["ret_63d"] + 0.20 * df["ret_126d"]).astype("float32")

    h252 = g["adj_high"].transform(lambda s: s.rolling(252, min_periods=180).max()).astype("float32")
    l252 = g["adj_low"].transform(lambda s: s.rolling(252, min_periods=180).min()).astype("float32")
    h60_prev = g["adj_high"].transform(lambda s: s.shift(1).rolling(60, min_periods=40).max()).astype("float32")
    l60_prev = g["adj_low"].transform(lambda s: s.shift(1).rolling(60, min_periods=40).min()).astype("float32")
    h20_prev = g["adj_high"].transform(lambda s: s.shift(1).rolling(20, min_periods=12).max()).astype("float32")
    df["pos_52w"] = ((c - l252) / (h252 - l252).replace(0.0, np.nan)).astype("float32")
    df["rng_60_pct"] = (((h60_prev - l60_prev) / l60_prev.replace(0.0, np.nan)) * 100.0).astype("float32")
    df["brk_20h"] = (c > h20_prev)
    df["prev_high"] = g["adj_high"].shift(1).astype("float32")

    rng = (h - l).replace(0.0, np.nan)
    df["clv"] = ((c - l) / rng).astype("float32")
    df["gap_pct"] = ((o / prev_c) - 1.0) * 100.0
    df["rsi2"] = g["adj_close"].transform(lambda s: _rsi(s, 2)).astype("float32")

    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1).astype("float32")
    df["_tr"] = tr
    df["atr14"] = df.groupby("symbol")["_tr"].transform(lambda s: s.rolling(14, min_periods=10).mean()).astype("float32")
    df["natr14"] = ((df["atr14"] / c) * 100.0).astype("float32")

    avg_v20 = g["adj_volume"].transform(lambda s: s.rolling(20, min_periods=10).mean()).astype("float32")
    df["rvol"] = (v / avg_v20.replace(0.0, np.nan)).clip(0, 30).astype("float32")
    df["turn_5d"] = g["turnover_cr"].transform(lambda s: s.rolling(5, min_periods=3).mean()).astype("float32")
    df["turn_20d"] = g["turnover_cr"].transform(lambda s: s.rolling(20, min_periods=10).mean()).astype("float32")
    df["turn_60d"] = g["turnover_cr"].transform(lambda s: s.shift(5).rolling(60, min_periods=30).mean()).astype("float32")
    df["turn_exp"] = (df["turn_5d"] / df["turn_60d"].replace(0.0, np.nan)).clip(0, 30).astype("float32")
    df["trades_20d"] = g["trades"].transform(lambda s: s.rolling(20, min_periods=10).mean()).astype("float32")

    df["deliv_5d"] = g["deliv_pct"].transform(lambda s: s.rolling(5, min_periods=3).mean()).astype("float32")
    df["deliv_20d"] = g["deliv_pct"].transform(lambda s: s.shift(5).rolling(20, min_periods=10).mean()).astype("float32")
    df["deliv_rise"] = (df["deliv_5d"] - df["deliv_20d"]).astype("float32")

    deliv_sh = df["deliv_qty"].where(df["deliv_qty"] > 0, df["volume"] * (df["deliv_pct"] / 100.0)).astype("float32")
    df["_dpt"] = np.where(df["trades"] > 0, deliv_sh / df["trades"], np.nan).astype("float32")
    dpt_ma20 = df.groupby("symbol")["_dpt"].transform(lambda s: s.rolling(20, min_periods=10).mean()).astype("float32")
    df["dpt_rel"] = (df["_dpt"] / dpt_ma20.replace(0.0, np.nan)).clip(0, 10).astype("float32")
    df["inst_fp"] = ((df["deliv_pct"] / 50.0) * df["dpt_rel"].clip(0.2, 3.0)).astype("float32")

    df["_tkt"] = np.where(df["trades"] > 0, (df["turnover_cr"] * 1e7) / df["trades"], np.nan).astype("float32")
    tkt_ma20 = df.groupby("symbol")["_tkt"].transform(lambda s: s.rolling(20, min_periods=10).mean()).astype("float32")
    df["ticket_rel"] = (df["_tkt"] / tkt_ma20.replace(0.0, np.nan)).clip(0, 10).astype("float32")

    df["_dcr"] = (df["turnover_cr"] * (df["deliv_pct"] / 100.0)).astype("float32")
    dcr_ma20 = df.groupby("symbol")["_dcr"].transform(lambda s: s.rolling(20, min_periods=10).mean()).astype("float32")
    df["deliv_surge"] = (df["_dcr"] / dcr_ma20.replace(0.0, np.nan)).clip(0, 30).astype("float32")

    df.drop(columns=["_tr", "_dpt", "_tkt", "_dcr"], inplace=True)

    # Slice to 2018-2026 for apples-to-apples comparison with Phase 8-10!
    sim_start = pd.Timestamp("2018-01-01")
    sim_dates = cal[cal >= sim_start]
    df_s = df[df["date"] >= sim_start].copy().reset_index(drop=True)
    del df
    syms = np.sort(df_s["symbol"].unique())
    s2i = {s: i for i, s in enumerate(syms)}
    d2i = {d: i for i, d in enumerate(sim_dates)}
    df_s["d_id"] = df_s["date"].map(d2i).astype("int32")
    df_s["s_id"] = df_s["symbol"].map(s2i).astype("int32")

    nD, nS = len(sim_dates), len(syms)
    mats = {k: np.full((nD, nS), np.nan, dtype=np.float32) for k in ("o", "h", "l", "c", "e10", "e20", "e50")}
    di, si = df_s["d_id"].values, df_s["s_id"].values
    for k, col in [("o", "adj_open"), ("h", "adj_high"), ("l", "adj_low"), ("c", "adj_close"), ("e10", "ema10"), ("e20", "ema20"), ("e50", "ema50")]:
        mats[k][di, si] = df_s[col].values
    lock_m = np.zeros((nD, nS), dtype=bool)
    anom_m = np.zeros((nD, nS), dtype=bool)
    lock_m[di, si] = df_s["is_circuit_locked"].values
    anom_m[di, si] = df_s["is_unadjusted_anomaly"].values

    # GOLDBEES > EMA50 idle daily return (strictly lagged d-1)
    gc = gold_df.set_index("date")["adj_close"].reindex(sim_dates).ffill()
    ge50 = gc.ewm(span=50, adjust=False).mean()
    g_ret = gc.pct_change().fillna(0.0).clip(-0.15, 0.15).values
    g_sig = (gc > ge50).shift(1).fillna(False).values
    g_flips = np.abs(np.diff(g_sig.astype(int), prepend=0))
    rf_d = (1.06) ** (1.0 / 252.0) - 1.0
    gold_idle = np.where(g_sig, g_ret, rf_d) - g_flips * 0.0018

    print(f"    Lab tensors ready: {len(df_s):,} rows | {nD}d x {nS} syms in {time.time() - t0:.1f}s")
    return {
        "df": df_s, "dates": sim_dates, "syms": syms, "s2i": s2i, "d2i": d2i,
        "g4": g4_on.reindex(sim_dates).fillna(False).values,
        "thrust": thrust_on.reindex(sim_dates).fillna(False).values,
        "nifty_ok": nifty_ok.reindex(sim_dates).fillna(False).values,
        "gold_idle": gold_idle, "rf_idle": np.full(nD, rf_d, dtype=np.float64),
        "lock": lock_m, "anom": anom_m, **mats,
    }


def make_cands(df: pd.DataFrame, mask: np.ndarray, score: np.ndarray, head_n: int = 15, min_score: float = -1e9) -> dict:
    sub = df.loc[mask, ["d_id", "s_id", "adj_close", "adj_low", "atr14", "prev_high"]].copy()
    sub["sc"] = score[mask]
    sub = sub[np.isfinite(sub["sc"]) & (sub["sc"] >= min_score)].sort_values(["d_id", "sc"], ascending=[True, False])
    out = {}
    for did, grp in sub.groupby("d_id", sort=False):
        t = grp.head(head_n)
        out[int(did)] = list(zip(
            t["s_id"].values.astype(int),
            t["adj_close"].values.astype(float),
            t["adj_low"].values.astype(float),
            t["atr14"].values.astype(float),
            t["prev_high"].values.astype(float),
        ))
    return out


def sim_engine(D: dict, cands: dict, start_d: str, end_d: str, cfg: dict) -> dict:
    dates = D["dates"]
    reg_key = cfg.get("reg_key", "g4")
    reg = D[reg_key] if reg_key != "none" else np.ones(len(dates), dtype=bool)
    o_m, h_m, l_m, c_m = D["o"], D["h"], D["l"], D["c"]
    e10_m, e20_m, e50_m = D["e10"], D["e20"], D["e50"]
    lock_m, anom_m = D["lock"], D["anom"]
    irets = D["gold_idle"] if cfg.get("idle", "gold") == "gold" else D["rf_idle"]

    mw = (dates >= pd.Timestamp(start_d)) & (dates <= pd.Timestamp(end_d))
    di_all = np.where(mw)[0]
    d0, d1 = int(di_all[0]), int(di_all[-1])

    start_cap = float(cfg.get("start_cap", 100000.0))
    slip = float(cfg.get("slip", 0.0020))
    fee = float(cfg.get("fee", 0.00175))
    dp_fee = float(cfg.get("dp_fee", 0.0))
    apply_stcg = bool(cfg.get("stcg", False))

    slots = int(cfg.get("slots", 3))
    trail = cfg.get("trail", "e20")      # "e10", "e20", "e50", "snap_bounce"
    sl_mode = cfg.get("sl_mode", "atr")  # "atr", "bar_low", "pct"
    sl_mult = float(cfg.get("sl_mult", 2.5))
    sl_pct = float(cfg.get("sl_pct", 0.05))
    tp_pct = cfg.get("tp_pct", None)
    max_hold = cfg.get("max_hold", None)
    bear_exit = bool(cfg.get("bear_exit", True))
    max_chg = float(cfg.get("max_chg", 12.0))
    pyr_gain = cfg.get("pyr_gain", None)

    cash = start_cap
    fy_pnl = 0.0
    prev_fy = None
    positions = []
    pend = []
    trades = []
    eq_curve = np.zeros(len(di_all), dtype=np.float64)

    for si, d in enumerate(range(d0, d1 + 1)):
        dt = dates[d]
        fy = dt.year if dt.month >= 4 else dt.year - 1
        if apply_stcg and prev_fy is not None and fy != prev_fy:
            if fy_pnl > 0:
                cash -= fy_pnl * 0.20
            fy_pnl = 0.0
        prev_fy = fy

        if cash > 0:
            cash *= (1.0 + irets[d])

        is_bear = not reg[d]
        max_slots_today = slots if reg[d] else 0

        still_open = []
        held = set()
        for p in positions:
            sid = p["sid"]
            px_o, px_h, px_l, px_c, locked = o_m[d, sid], h_m[d, sid], l_m[d, sid], c_m[d, sid], lock_m[d, sid]
            if np.isnan(px_c):
                p["miss"] += 1
                if p["miss"] >= 10:
                    proc = p["qty"] * p["last_c"] * 0.99 * (1.0 - fee) - dp_fee
                    cash += proc; fy_pnl += proc - p["cost"]
                    trades.append(((proc - p["cost"]) / p["cost"] * 100.0, d - p["ent_d"]))
                    continue
                still_open.append(p); held.add(sid); continue
            if anom_m[d, sid] or (p["last_c"] > 0 and abs(float(px_c) / p["last_c"] - 1.0) > 0.35):
                proc = p["qty"] * p["last_c"] * (1.0 - fee) - dp_fee
                cash += proc; fy_pnl += proc - p["cost"]
                trades.append(((proc - p["cost"]) / p["cost"] * 100.0, d - p["ent_d"]))
                continue
            p["miss"] = 0; p["last_c"] = float(px_c)
            if p["pend_exit"]:
                if not locked:
                    proc = p["qty"] * float(px_o) * (1.0 - slip) * (1.0 - fee) - dp_fee
                    cash += proc; fy_pnl += proc - p["cost"]
                    trades.append(((proc - p["cost"]) / p["cost"] * 100.0, d - p["ent_d"]))
                    continue
                still_open.append(p); held.add(sid); continue

            hd = d - p["ent_d"]
            gain = float(px_c) / p["avg_px"] - 1.0

            if pyr_gain is not None and not p["pyr"] and not locked and reg[d] and hd >= 3 and gain >= pyr_gain and not np.isnan(e10_m[d, sid]) and px_c > e10_m[d, sid]:
                add_amt = min(cash, p["cost"] * 0.40)
                if add_amt >= 2000.0:
                    add_px = float(px_c) * (1.0 + slip)
                    add_q = (add_amt * (1.0 - fee)) / add_px
                    p["avg_px"] = (p["qty"] * p["avg_px"] + add_q * add_px) / (p["qty"] + add_q)
                    p["qty"] += add_q; p["cost"] += add_amt
                    p["sl"] = max(p["sl"], p["avg_px"] * 0.99)
                    cash -= add_amt; p["pyr"] = True

            do_exit = False
            exit_px = float(px_c) * (1.0 - slip)
            if px_c <= p["sl"]:
                do_exit = True
            elif tp_pct is not None and not np.isnan(px_h) and float(px_h) >= p["avg_px"] * (1.0 + tp_pct):
                exit_px = max(p["avg_px"] * (1.0 + tp_pct), float(px_o)) if (not np.isnan(px_o) and float(px_o) > p["avg_px"] * (1.0 + tp_pct)) else p["avg_px"] * (1.0 + tp_pct)
                do_exit = True
            elif bear_exit and is_bear and hd >= 3 and not np.isnan(e10_m[d, sid]) and px_c < e10_m[d, sid]:
                do_exit = True
            elif max_hold is not None and hd >= max_hold:
                do_exit = True
            elif trail == "snap_bounce" and hd >= 1 and p["prev_h_entry"] > 0 and px_c > p["prev_h_entry"]:
                do_exit = True
            elif trail == "e10" and hd >= 3 and not np.isnan(e10_m[d, sid]) and px_c < e10_m[d, sid]:
                do_exit = True
            elif trail == "e20" and hd >= 5 and not np.isnan(e20_m[d, sid]) and px_c < e20_m[d, sid]:
                do_exit = True
            elif trail == "e50" and hd >= 7 and not np.isnan(e50_m[d, sid]) and px_c < e50_m[d, sid]:
                do_exit = True

            if do_exit:
                if locked:
                    p["pend_exit"] = True; still_open.append(p); held.add(sid)
                else:
                    proc = p["qty"] * exit_px * (1.0 - fee) - dp_fee
                    cash += proc; fy_pnl += proc - p["cost"]
                    trades.append(((proc - p["cost"]) / p["cost"] * 100.0, hd))
            else:
                still_open.append(p); held.add(sid)

        positions = still_open
        eq_pre = cash + sum(p["qty"] * p["last_c"] for p in positions)

        if max_slots_today > 0 and len(positions) < max_slots_today:
            for sid, sig_c, sig_l, sig_atr, sig_ph in pend:
                if len(positions) >= max_slots_today or sid in held:
                    continue
                px_o, px_c = o_m[d, sid], c_m[d, sid]
                if np.isnan(px_o) or np.isnan(px_c) or lock_m[d, sid] or anom_m[d, sid]:
                    continue
                if sig_c > 0 and ((float(px_c) / sig_c - 1.0) * 100.0) > max_chg:
                    continue
                fill_px = float(px_c) * (1.0 + slip)
                budget = min(cash, eq_pre / max(1, max_slots_today))
                if budget < 2000.0:
                    continue
                if sl_mode == "bar_low":
                    sl_px = max(fill_px * 0.88, float(sig_l) * 0.99)
                elif sl_mode == "pct":
                    sl_px = fill_px * (1.0 - sl_pct)
                else:
                    sl_px = max(fill_px * 0.85, fill_px - sl_mult * sig_atr)
                qty = (budget * (1.0 - fee)) / fill_px
                cash -= budget
                positions.append({
                    "sid": sid, "qty": qty, "avg_px": fill_px, "cost": budget,
                    "sl": sl_px, "ent_d": d, "prev_h_entry": float(sig_ph),
                    "last_c": float(px_c), "miss": 0, "pend_exit": False, "pyr": False,
                })
                held.add(sid)

        eq_curve[si] = cash + sum(p["qty"] * p["last_c"] for p in positions)
        pend = []
        if d < d1 and max_slots_today > 0 and d in cands:
            for item in cands[d]:
                if item[0] not in held:
                    pend.append(item)

    if apply_stcg and fy_pnl > 0:
        cash -= fy_pnl * 0.20; eq_curve[-1] -= fy_pnl * 0.20

    wd = dates[d0:d1 + 1]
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
        yr_rets[str(y)] = round((float(se.iloc[-1]) / sv - 1.0) * 100.0, 1)

    return {
        "eq": round(float(eq_curve[-1])), "cagr": round(cagr, 1), "dd": round(max_dd, 1),
        "sh": round(sh, 2), "wr": round(np.mean([x > 0 for x in rets]) * 100.0, 1) if rets else 0.0,
        "pf": _pf(rets), "pf_nt5": _pf(rets[:-5]) if len(rets) > 8 else _pf(rets),
        "n": len(rets), "hold": round(float(np.mean([t[1] for t in trades])), 1) if trades else 0.0,
        "m_med": round(float(mr.median()), 1), "m_pos": round(float((mr > 0).mean() * 100.0), 1),
        "m_ge10": round(float((mr >= 10.0).mean() * 100.0), 1),
        "years": yr_rets,
    }


def main():
    D = load_lab_data()
    df = D["df"]

    base_eq = (df["series"] == "EQ") & (~df["is_circuit_locked"]) & df["close"].between(20.0, 8000.0) & df["atr14"].notna() & df["pos_52w"].notna()
    base_eq_v = base_eq.values

    print("[2/3] Building all 6 radical alpha engines (+ ML Lean5 sniper blend)...")

    # A. MICROCAP DESERT (Rs 0.5 - 5 Cr/day, >=200 trades, real delivery!)
    m_micro = base_eq_v & df["turn_20d"].between(0.5, 5.0).values & (df["trades_20d"].values >= 200) & df["stage2"].values & (df["pos_52w"].values >= 0.85) & (df["deliv_5d"].values >= 50.0)
    sc_micro = (df["inst_fp"].clip(0, 4).fillna(0) * 20.0 + df["comp_rs"].clip(-20, 120).fillna(0) * 0.5 + df["deliv_5d"].fillna(40) * 0.6).values

    # A2. MICRO+SMALL (Rs 0.5 - 15 Cr/day!)
    m_msmall = base_eq_v & df["turn_20d"].between(0.5, 15.0).values & (df["trades_20d"].values >= 250) & df["stage2"].values & (df["pos_52w"].values >= 0.85) & (df["deliv_5d"].values >= 50.0)

    # B. SHOCK-AND-FOLLOW EP SNIPER (fresh Day-1 institutional news explosion from calm base!)
    m_shock = (
        base_eq_v & (df["turn_20d"].values >= 1.0) & (df["trades_20d"].values >= 200)
        & (df["ret_1d"].values >= 6.0) & (df["rvol"].values >= 3.0)
        & (df["deliv_surge"].values >= 3.0) & (df["ticket_rel"].values >= 1.25)
        & (df["clv"].values >= 0.70) & df["prev_ret_20d"].between(-12.0, 18.0).values
        & (df["adj_close"].values > df["ema50"].values)
    )
    sc_shock = (df["deliv_surge"].clip(0, 20).fillna(0) * 4.0 + df["ticket_rel"].clip(0, 6).fillna(0) * 15.0 + df["rvol"].clip(0, 15).fillna(0) * 3.0).values

    # B2. SHOCK-AND-FOLLOW (wider microcap >=0.5 Cr, ret>=5%, rvol>=2.5)
    m_shock2 = (
        base_eq_v & (df["turn_20d"].values >= 0.5) & (df["trades_20d"].values >= 150)
        & (df["ret_1d"].values >= 5.0) & (df["rvol"].values >= 2.5)
        & (df["deliv_pct"].values >= 38.0) & (df["ticket_rel"].values >= 1.15)
        & (df["clv"].values >= 0.68) & df["prev_ret_20d"].between(-15.0, 25.0).values
        & (df["adj_close"].values > df["ema50"].values)
    )

    # D. STEALTH ACCUMULATION SQUEEZE (60D tight flatline + climbing delivery + Day-1 breakout!)
    m_squeeze = (
        base_eq_v & (df["turn_20d"].values >= 0.5) & (df["trades_20d"].values >= 150)
        & (df["rng_60_pct"].values <= 30.0) & (df["deliv_rise"].values >= 3.0)
        & (df["deliv_5d"].values >= 45.0) & df["brk_20h"].values
        & (df["rvol"].values >= 2.0) & (df["clv"].values >= 0.65)
        & (df["ticket_rel"].values >= 1.10)
    )
    sc_sq = (df["deliv_rise"].clip(0, 25).fillna(0) * 3.0 + df["rvol"].clip(0, 12).fillna(0) * 5.0 + (40.0 - df["rng_60_pct"].clip(0, 40).fillna(30)) * 1.5).values

    # E. TURNOVER-EXPLOSION RE-RATING (5D/60D turnover >= 3x near 52W highs!)
    m_texp = (
        base_eq_v & (df["turn_20d"].values >= 0.5) & (df["turn_20d"].values <= 50.0)
        & (df["trades_20d"].values >= 200) & (df["turn_exp"].values >= 3.0)
        & (df["pos_52w"].values >= 0.80) & df["stage2"].values
        & (df["ticket_rel"].values >= 1.15) & (df["deliv_pct"].values >= 40.0)
        & (df["clv"].values >= 0.60)
    )
    sc_texp = (df["turn_exp"].clip(0, 15).fillna(0) * 8.0 + df["inst_fp"].clip(0, 4).fillna(0) * 15.0 + df["comp_rs"].clip(-10, 120).fillna(0) * 0.4).values

    # F. DIP-BUY THE BEAST (3-day flush inside strong Stage-2 leaders!)
    m_dip = (
        base_eq_v & (df["turn_20d"].values >= 2.0)
        & (df["pos_52w"].values >= 0.75) & (df["adj_close"].values > df["ema50"].values)
        & (df["rsi2"].values <= 12.0) & (df["ret_3d"].values <= -5.0)
        & (df["deliv_pct"].values >= 48.0)
    )
    sc_dip = (df["comp_rs"].clip(-20, 150).fillna(0) * 0.8 + (20.0 - df["rsi2"].clip(0, 20)) * 3.0 + df["deliv_pct"].fillna(40) * 0.5).values

    # Merge Phase 10 Lean5 OOS ML predictions for Engine C (Top-1% Selectivity Sniper!) & G (Super-Beast!)
    p10_path = os.path.join(LAKE_DIR, "phase10_oos_preds.parquet")
    p10 = pd.read_parquet(p10_path, columns=["date", "symbol", "s_lean5"])
    df_ml = df[["date", "d_id", "s_id", "symbol", "adj_close", "adj_low", "atr14", "prev_high", "is_circuit_locked"]].merge(p10, on=["date", "symbol"], how="inner")
    m_ml_ok = (~df_ml["is_circuit_locked"]).values & df_ml["atr14"].notna().values
    ml_sc = df_ml["s_lean5"].values

    c_micro = make_cands(df, m_micro, sc_micro, 15)
    c_msmall = make_cands(df, m_msmall, sc_micro, 15)
    c_shock = make_cands(df, m_shock, sc_shock, 15)
    c_shock2 = make_cands(df, m_shock2, sc_shock, 15)
    c_sq = make_cands(df, m_squeeze, sc_sq, 15)
    c_texp = make_cands(df, m_texp, sc_texp, 15)
    c_dip = make_cands(df, m_dip, sc_dip, 15)

    c_ml_all = make_cands(df_ml, m_ml_ok, ml_sc, 15)
    c_ml_top1 = make_cands(df_ml, m_ml_ok, ml_sc, 10, min_score=0.985)  # ONLY top 1.5% in India!
    c_ml_top05 = make_cands(df_ml, m_ml_ok, ml_sc, 5, min_score=0.992)  # ONLY top 0.8% in India!

    # Combined radical event pool: Shock + Squeeze + Turnover Explosion (PURE unconventional!)
    m_events = m_shock | m_squeeze | m_texp
    sc_events = (
        np.where(m_shock, 60.0 + df["deliv_surge"].clip(0, 15).fillna(0) * 3.0, 0.0)
        + np.where(m_squeeze, 45.0 + df["deliv_rise"].clip(0, 20).fillna(0) * 2.0, 0.0)
        + np.where(m_texp, 50.0 + df["turn_exp"].clip(0, 12).fillna(0) * 4.0, 0.0)
        + df["inst_fp"].clip(0, 4).fillna(0) * 10.0
    )
    c_events = make_cands(df, m_events, sc_events, 15)

    # Combined SUPER-BEAST: Microcap Desert + Shock + Turnover-Exp + Top-1% ML boost!
    df_ml2 = df_ml[["date", "symbol", "s_lean5"]].copy()
    df_tmp = df[["date", "symbol"]].merge(df_ml2, on=["date", "symbol"], how="left")
    lean5_arr = df_tmp["s_lean5"].fillna(0.0).values
    m_beast = m_msmall | m_shock2 | m_texp | (lean5_arr >= 0.985)
    sc_beast = (
        lean5_arr * 100.0
        + np.where(m_shock2, 25.0, 0.0)
        + np.where(m_texp, 15.0, 0.0)
        + np.where(m_msmall, 10.0, 0.0)
    )
    c_beast = make_cands(df, m_beast & base_eq_v, sc_beast, 15)

    tests = [
        # A. Microcap Desert (ZERO institutions!)
        ("A1. MICROCAP 0.5-5Cr (3S, E20, Gold)", c_micro, {"slots": 3}),
        ("A2. MICROCAP 0.5-5Cr (2S, E20, Gold)", c_micro, {"slots": 2}),
        ("A3. MICROCAP 0.5-5Cr (3S, Thrust!)", c_micro, {"slots": 3, "reg_key": "thrust"}),
        ("A4. MICRO+SMALL 0.5-15Cr (3S, E20)", c_msmall, {"slots": 3}),
        ("A5. MICRO+SMALL 0.5-15Cr (3S, E50)", c_msmall, {"slots": 3, "trail": "e50"}),
        ("A6. MICRO+SMALL 0.5-15Cr (NoRegime)", c_msmall, {"slots": 3, "reg_key": "none"}),
        # B. Shock-and-Follow EP Sniper
        ("B1. SHOCK EP (3S, BarLow SL, E20)", c_shock, {"slots": 3, "sl_mode": "bar_low"}),
        ("B2. SHOCK EP (3S, 2.5ATR, E20)", c_shock, {"slots": 3}),
        ("B3. SHOCK EP Wide (3S, E20, Thrust)", c_shock2, {"slots": 3, "reg_key": "thrust"}),
        ("B4. SHOCK EP Wide (2S, E20, NoReg)", c_shock2, {"slots": 2, "reg_key": "none"}),
        # C. Top-1% Selectivity ML Sniper (1S & 2S Conviction!)
        ("C1. ML Lean5 ALL (3S, E20, Gold)", c_ml_all, {"slots": 3}),
        ("C2. ML Lean5 TOP1.5% (2S, E20, Gold)", c_ml_top1, {"slots": 2}),
        ("C3. ML Lean5 TOP1.5% (1S ALL-IN!)", c_ml_top1, {"slots": 1}),
        ("C4. ML Lean5 TOP0.8% (2S, E20, Gold)", c_ml_top05, {"slots": 2}),
        ("C5. ML Lean5 ALL (2S, Thrust!)", c_ml_all, {"slots": 2, "reg_key": "thrust"}),
        ("C6. ML Lean5 ALL (3S, Pyramid+40%@12)", c_ml_all, {"slots": 3, "pyr_gain": 0.12}),
        # D. Stealth Accumulation Squeeze
        ("D1. SQUEEZE Day-1 (3S, BarLow, E20)", c_sq, {"slots": 3, "sl_mode": "bar_low"}),
        ("D2. SQUEEZE Day-1 (3S, 2.5ATR, E20)", c_sq, {"slots": 3}),
        # E. Turnover-Explosion Re-Rating
        ("E1. TURN-EXP 3x (3S, E20, Gold)", c_texp, {"slots": 3}),
        ("E2. TURN-EXP 3x (2S, E20, Thrust)", c_texp, {"slots": 2, "reg_key": "thrust"}),
        ("E3. TURN-EXP 3x (3S, NoRegime, E20)", c_texp, {"slots": 3, "reg_key": "none"}),
        # F. Dip-Buy the Beast (Fast Bull Pullback!)
        ("F1. DIP-BEAST (3S, -5%SL, PrevHi)", c_dip, {"slots": 3, "sl_mode": "pct", "sl_pct": 0.05, "trail": "snap_bounce", "max_hold": 10}),
        ("F2. DIP-BEAST (3S, -5%SL, TP+10%/10D)", c_dip, {"slots": 3, "sl_mode": "pct", "sl_pct": 0.05, "tp_pct": 0.10, "max_hold": 10, "trail": "e20"}),
        # G. Combined Radical Events & Super-Beast
        ("G1. EVENTS(Shock+Sq+TExp) (3S, E20)", c_events, {"slots": 3}),
        ("G2. EVENTS(Shock+Sq+TExp) (3S, Thrust)", c_events, {"slots": 3, "reg_key": "thrust"}),
        ("G3. SUPER-BEAST (3S, E20, Gold)", c_beast, {"slots": 3}),
        ("G4. SUPER-BEAST (2S, E20, Gold)", c_beast, {"slots": 2}),
        ("G5. SUPER-BEAST (3S, Thrust!)", c_beast, {"slots": 3, "reg_key": "thrust"}),
        ("G6. SUPER-BEAST (3S, E20, 0.35% slip)", c_beast, {"slots": 3, "slip": 0.0035}),
        ("G7. SUPER-BEAST Rs20k+DP+STCG (3S)", c_beast, {"slots": 3, "start_cap": 20000, "dp_fee": 15.93, "stcg": True}),
    ]

    print("\n[3/3] === PHASE 11 RADICAL ALPHA LAB (2018-2026, ZERO LOOKAHEAD, GOLDBEES>E50 IDLE) ===")
    hdr = f"{'Engine':38s} | {'CAGR':>6s} {'DD':>6s} {'Sh':>4s} {'WR':>5s} {'PF':>4s} {'NT5':>4s} {'N':>4s} {'Hold':>5s} | {'%Pos':>5s} {'%>10':>5s} | {'F18-19':>6s} {'F20-22':>6s} {'F23-26':>6s}"
    print(hdr)
    print("-" * len(hdr))
    res = []
    for lbl, cd, cfg in tests:
        r9 = sim_engine(D, cd, "2018-01-01", "2026-11-27", cfg)
        fa = sim_engine(D, cd, "2018-01-01", "2019-12-31", cfg)
        fb = sim_engine(D, cd, "2020-01-01", "2022-12-31", cfg)
        fc = sim_engine(D, cd, "2023-01-01", "2026-11-27", cfg)
        print(
            f"{lbl:38s} | {r9['cagr']:+5.1f}% {r9['dd']:5.1f}% {r9['sh']:4.2f} {r9['wr']:4.1f}% {r9['pf']:4.2f} {r9['pf_nt5']:4.2f} {r9['n']:4d} {r9['hold']:4.1f}d | "
            f"{r9['m_pos']:4.1f}% {r9['m_ge10']:4.1f}% | {fa['cagr']:+5.1f}% {fb['cagr']:+5.1f}% {fc['cagr']:+5.1f}%"
        )
        res.append({"label": lbl, "y9": r9, "f18_19": fa, "f20_22": fb, "f23_26": fc})

    # Yearly breakdown for Top 5 by CAGR (requiring N>=40 and NT5>=1.25 so no fluke!)
    top = sorted([r for r in res if r["y9"]["n"] >= 40 and r["y9"]["pf_nt5"] >= 1.25], key=lambda x: x["y9"]["cagr"], reverse=True)[:5]
    print("\n=== TOP 5 ROBUST ENGINES (YEAR-BY-YEAR) ===")
    for r in top:
        ys = " ".join(f"{y}:{v:+5.1f}%" for y, v in r["y9"]["years"].items())
        print(f"  {r['label']:38s} | Rs1L->{r['y9']['eq']:10,} | {ys}")

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved Phase 11 -> {OUT_JSON}")


if __name__ == "__main__":
    main()
