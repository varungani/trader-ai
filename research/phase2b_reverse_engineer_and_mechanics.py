"""
Phase 2B: Reverse-Engineering Real NSE Winners (+25%+) vs Losers (-15%-)
& Testing Entry/Stop Physics Across All 3,533 NSE EQ Stocks (2016 - 2023)
Strictly keeps 2024 - 2026 UNTOUCHED as holdout.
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
OUT_JSON = os.path.join(LAKE_DIR, "phase2b_anatomy_results.json")


def run_phase2b() -> None:
    t0 = time.time()
    df = pd.read_parquet(os.path.join(LAKE_DIR, "nse_10y_clean.parquet"))
    macro = pd.read_parquet(os.path.join(LAKE_DIR, "macro_10y.parquet"))

    is_re = df["symbol"].str.contains(r"-RE\d*$", regex=True, na=False)
    is_etf = df["symbol"].str.contains(r"ETF|BEES|GOLD|NIFTY|GILT|LIQUID|SDL|BHARAT22|SENSEX", regex=True, na=False)
    df = df[(df["series"] == "EQ") & (~is_re) & (~is_etf) & (df["date"] <= pd.Timestamp("2023-12-31"))].copy()
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)

    nsei = macro[macro["symbol"] == "^NSEI"].set_index("date")["close"].sort_index()
    nsei_ema50 = nsei.ewm(span=50, adjust=False).mean()
    nsei_bull = nsei > nsei_ema50
    vix = macro[macro["symbol"] == "^INDIAVIX"].set_index("date")["close"].sort_index()

    g = df.groupby("symbol", group_keys=False)
    o, h, l, c, v = df["adj_open"], df["adj_high"], df["adj_low"], df["adj_close"], df["adj_volume"]
    vwap = df["adj_vwap"].where(df["adj_vwap"] > 0, c)
    prev_c = g["adj_close"].shift(1)

    ema20 = g["adj_close"].transform(lambda s: s.ewm(span=20, adjust=False).mean())
    ema50 = g["adj_close"].transform(lambda s: s.ewm(span=50, adjust=False).mean())
    ema200 = g["adj_close"].transform(lambda s: s.ewm(span=200, adjust=False).mean())
    df["above_ema50"] = c > ema50
    df["stage2"] = (c > ema50) & (ema50 > ema200)

    liq_b = df[(df["close"] >= 15.0) & (df["turnover_cr"] >= 0.5)]
    breadth = liq_b.groupby("date")["above_ema50"].mean() * 100.0
    breadth_5d_chg = breadth - breadth.shift(5)

    ret_1d = (c / prev_c - 1.0) * 100.0
    ret_5d = g["adj_close"].pct_change(5) * 100.0
    ret_21d = g["adj_close"].pct_change(21) * 100.0
    ret_63d = g["adj_close"].pct_change(63) * 100.0
    ret_126d = g["adj_close"].pct_change(126) * 100.0
    comp_rs = 0.50 * ret_21d + 0.30 * ret_63d + 0.20 * ret_126d

    rng = (h - l).replace(0, np.nan)
    clv = (c - l) / rng
    avg_v20 = g["adj_volume"].transform(lambda s: s.rolling(20).mean())
    rvol = v / avg_v20.replace(0, np.nan)
    df["_up_v"] = v.where(c > prev_c, 0.0)
    df["_dn_v"] = v.where(c <= prev_c, 0.0)
    vol_asym = df.groupby("symbol")["_up_v"].transform(lambda s: s.rolling(20).sum()) / (
        df.groupby("symbol")["_dn_v"].transform(lambda s: s.rolling(20).sum()) + 1e-9
    )

    h5 = g["adj_high"].transform(lambda s: s.rolling(5).max())
    l5 = g["adj_low"].transform(lambda s: s.rolling(5).min())
    h20 = g["adj_high"].transform(lambda s: s.rolling(20).max())
    l20 = g["adj_low"].transform(lambda s: s.rolling(20).min())
    h252 = g["adj_high"].transform(lambda s: s.rolling(252).max())
    l252 = g["adj_low"].transform(lambda s: s.rolling(252).min())
    vcp_ratio = (h5 - l5) / (h20 - l20).replace(0, np.nan)
    pos_52w = (c - l252) / (h252 - l252).replace(0, np.nan)

    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    df["_tr"] = tr
    atr14 = df.groupby("symbol")["_tr"].transform(lambda s: s.rolling(14).mean())
    natr14 = atr14 / c * 100.0

    deliv_pct = df["deliv_pct"]
    deliv_mean20 = g["deliv_pct"].transform(lambda s: s.rolling(20, min_periods=10).mean())
    df["_deliv_cr"] = df["turnover_cr"] * (deliv_pct / 100.0)
    deliv_surge = df["_deliv_cr"] / df.groupby("symbol")["_deliv_cr"].transform(lambda s: s.rolling(20, min_periods=10).mean()).replace(0, np.nan)
    df["_ticket_rs"] = np.where(df["trades"] > 0, (df["turnover_cr"] * 1e7) / df["trades"], np.nan)
    ticket_rel = df["_ticket_rs"] / df.groupby("symbol")["_ticket_rs"].transform(lambda s: s.rolling(20, min_periods=10).mean()).replace(0, np.nan)
    close_vs_vwap = (c - vwap) / atr14.replace(0, np.nan)

    df["nsei_close"] = df["date"].map(nsei)
    rs_line = c / df["nsei_close"].replace(0, np.nan)
    df["_rs_line"] = rs_line
    rs_new_high = rs_line >= df.groupby("symbol")["_rs_line"].transform(lambda s: s.shift(1).rolling(60).max())

    avg_turn20 = g["turnover_cr"].transform(lambda s: s.rolling(20).mean())

    df["avg_turn20"] = avg_turn20
    df["comp_rs"] = comp_rs
    df["clv"] = clv
    df["rvol"] = rvol
    df["vol_asym"] = vol_asym
    df["vcp_ratio"] = vcp_ratio
    df["pos_52w"] = pos_52w
    df["natr14"] = natr14
    df["deliv_pct_rel"] = deliv_pct - deliv_mean20
    df["deliv_surge"] = deliv_surge
    df["ticket_rel"] = ticket_rel
    df["close_vs_vwap"] = close_vs_vwap
    df["rs_new_high"] = rs_new_high
    df["ret_1d"] = ret_1d
    df["ret_5d"] = ret_5d
    df["ret_21d"] = ret_21d
    df["ret_63d"] = ret_63d
    df["dist_ema20"] = (c / ema20 - 1.0) * 100.0
    df["dist_ema200"] = (c / ema200 - 1.0) * 100.0
    df["breadth"] = df["date"].map(breadth)
    df["breadth_5d_chg"] = df["date"].map(breadth_5d_chg)
    df["nsei_bull"] = df["date"].map(nsei_bull).fillna(False)
    df["vix"] = df["date"].map(vix)
    df["year"] = df["date"].dt.year

    # Forward windows (t+1 open & t+1 close/high/low)
    df["entry_t1_open"] = g["adj_open"].shift(-1)
    df["t1_high"] = g["adj_high"].shift(-1)
    df["t1_low"] = g["adj_low"].shift(-1)
    df["t1_close"] = g["adj_close"].shift(-1)
    df["t1_locked"] = g["is_circuit_locked"].shift(-1).fillna(True)
    df["_anom_fwd30"] = df.groupby("symbol")["is_unadjusted_anomaly"].transform(lambda s: s.rolling(31, min_periods=1).max().shift(-30))

    df["fwd_20d"] = (g["adj_close"].shift(-21) / df["entry_t1_open"] - 1.0) * 100.0
    fwd_max_h20 = df.groupby("symbol")["adj_high"].transform(lambda s: s.shift(-1).rolling(20).max().shift(-19))
    fwd_min_l20 = df.groupby("symbol")["adj_low"].transform(lambda s: s.shift(-1).rolling(20).min().shift(-19))
    df["mfe_20d"] = (fwd_max_h20 / df["entry_t1_open"] - 1.0) * 100.0
    df["mae_20d"] = (fwd_min_l20 / df["entry_t1_open"] - 1.0) * 100.0

    valid = (
        (df["date"] <= pd.Timestamp("2023-11-15"))
        & (df["close"] >= 20.0)
        & (df["avg_turn20"] >= 2.0)
        & (~df["is_circuit_locked"])
        & (~df["t1_locked"])
        & (df["_anom_fwd30"] == 0)
        & df["fwd_20d"].notna()
        & (df["entry_t1_open"] > 0)
    )
    sub = df[valid].copy()

    # =========================================================================
    # 1. ANATOMY COMPARISON: REAL +25% WINNERS vs -15% LOSERS (2016 - 2021 Disc)
    # =========================================================================
    disc = sub[sub["year"] <= 2021]
    big_win = disc[(disc["fwd_20d"] >= 20.0) & (disc["mfe_20d"] >= 25.0)]
    big_loss = disc[disc["fwd_20d"] <= -15.0]
    chop = disc[disc["fwd_20d"].between(-3.0, 3.0)]

    anat_cols = [
        "close", "avg_turn20", "deliv_pct", "deliv_pct_rel", "deliv_surge",
        "ticket_rel", "close_vs_vwap", "clv", "rvol", "vol_asym", "comp_rs",
        "pos_52w", "vcp_ratio", "natr14", "ret_5d", "dist_ema20", "dist_ema200",
        "breadth", "breadth_5d_chg", "vix", "mae_20d"
    ]
    print(f"\n=== 1. REVERSE-ENGINEERING ANATOMY (DISCOVERY 2016-2021) ===")
    print(f"Counts -> Big Winners (+20%+, N={len(big_win):,}) vs Flat Chop (N={len(chop):,}) vs Big Losers (-15%-, N={len(big_loss):,})")
    print(f"{'Metric (Day t BEFORE Entry)':24} | {'Winner Med':>10} | {'Chop Med':>10} | {'Loser Med':>10} | {'Win-Lose':>10}")
    print("-" * 76)
    anat_out = []
    for col in anat_cols:
        wm = float(big_win[col].median())
        cm = float(chop[col].median())
        lm = float(big_loss[col].median())
        print(f"{col:24} | {wm:10.2f} | {cm:10.2f} | {lm:10.2f} | {wm - lm:+10.2f}")
        anat_out.append({"metric": col, "winner_med": round(wm, 3), "chop_med": round(cm, 3), "loser_med": round(lm, 3)})

    # =========================================================================
    # 2. WHY DID -7% STOP FAIL & WHAT STOP / ENTRY / EXIT ACTUALLY WINS?
    # =========================================================================
    # Notice in Winners (+20%+ 20D), what was their MAE (how low did they dip before winning)?
    print("\n=== 2. HOW MUCH DO REAL +20% WINNERS DIP BEFORE RALLYING? (MAE QUANTILES) ===")
    for q in [0.50, 0.25, 0.15, 0.10]:
        print(f"  {int((1-q)*100)}% of +20% winners dip no worse than {big_win['mae_20d'].quantile(q):+.2f}% intraday! (10th/25th/50th MAE)")
    print(f"  Median winner NATR14 = {big_win['natr14'].median():.2f}% -> -7% fixed stop = {7.0 / big_win['natr14'].median():.2f}x ATR only!")

    # Simulate realistic trade outcomes across 2016-2023 under 4 different ENTRY + EXIT MECHANICS
    # Test on ALL clean setups matching Pos52W >= 0.85, Deliv >= 50%, RS_Lead or Stage2 DNA
    c_arr = df["adj_close"].values
    o_arr = df["adj_open"].values
    h_arr = df["adj_high"].values
    l_arr = df["adj_low"].values
    atr_arr = natr14.values / 100.0 * c_arr
    sym_arr = df["symbol"].values
    ema20_arr = ema20.values
    n = len(df)

    def _eval_exit_mechanic(mask_series, entry_mode="t1_open", stop_mode="close_stop", sl_param=0.07, tp_param=999.0, trail_mode="ema20", max_days=25):
        idxs = np.where((valid & mask_series).values)[0]
        res_rows = []
        for idx in idxs:
            if idx + max_days + 2 >= n or sym_arr[idx] != sym_arr[idx + max_days + 1]:
                continue
            piv = h_arr[idx] * 1.002  # GTT above today's high
            if entry_mode == "t1_open":
                ent = o_arr[idx + 1] * 1.0025
                start_k = 1
                day0_open_gap = (o_arr[idx + 1] / c_arr[idx] - 1.0)
                if day0_open_gap > 0.03 or day0_open_gap < -0.02:
                    continue
            elif entry_mode == "gtt_high":
                # Triggers next day if t+1 High >= piv and Open <= piv*1.025
                if o_arr[idx + 1] > piv * 1.025 or h_arr[idx + 1] < piv:
                    continue
                ent = max(piv, o_arr[idx + 1]) * 1.0025
                start_k = 1
            elif entry_mode == "late_day_conf":
                # Buys near t+1 close ONLY if t+1 High >= piv AND t+1 Close > t+1 Open & Close >= piv (confirmed hold, avoids midday fade!)
                rng_1 = h_arr[idx + 1] - l_arr[idx + 1]
                clv_1 = (c_arr[idx + 1] - l_arr[idx + 1]) / rng_1 if rng_1 > 0 else 0.5
                if h_arr[idx + 1] < piv or c_arr[idx + 1] < piv or clv_1 < 0.60:
                    continue
                ent = c_arr[idx + 1] * 1.0025
                start_k = 2
            else:
                continue

            if stop_mode == "atr2.5_close":
                sl = ent - 2.5 * atr_arr[idx]
            elif stop_mode == "atr2.5_intraday":
                sl = ent - 2.5 * atr_arr[idx]
            else:
                sl = ent * (1.0 - sl_param)
            tp = ent * (1.0 + tp_param) if tp_param < 100 else 1e12

            exit_px = c_arr[idx + max_days]
            for k in range(start_k, max_days + 1):
                lo_k = l_arr[idx + k]
                hi_k = h_arr[idx + k]
                cl_k = c_arr[idx + k]
                op_k = o_arr[idx + k]
                # Day-0 immunity on intraday fill
                check_lo = cl_k if (k == start_k and entry_mode != "t1_open") else lo_k
                if "close" in stop_mode:
                    if cl_k <= sl:
                        exit_px = cl_k * 0.9975
                        break
                else:
                    if op_k <= sl:
                        exit_px = op_k * 0.9975
                        break
                    if check_lo <= sl:
                        exit_px = sl * 0.9975
                        break
                if hi_k >= tp:
                    exit_px = tp * 0.9975
                    break
                if trail_mode == "ema20" and k >= 5 and cl_k < ema20_arr[idx + k]:
                    exit_px = cl_k * 0.9975
                    break
            else:
                exit_px = c_arr[idx + max_days] * 0.9975

            net_ret = (exit_px / ent - 1.0) * 100.0 - 0.35  # deduct 0.35% round-trip Indian delivery friction
            res_rows.append((int(df["year"].iloc[idx]), net_ret))
        if not res_rows:
            return None
        rdf = pd.DataFrame(res_rows, columns=["yr", "ret"])
        d_sub = rdf[rdf["yr"] <= 2021]
        v_sub = rdf[rdf["yr"] >= 2022]
        pos_yrs = sum(1 for y, g_y in rdf.groupby("yr") if g_y["ret"].mean() > 0)
        tot_yrs = rdf["yr"].nunique()
        def _pf(s):
            w = s[s > 0].sum()
            l_s = abs(s[s <= 0].sum())
            return round(float(w / l_s), 2) if l_s > 0 else 9.9
        return {
            "n_disc": len(d_sub), "disc_avg": round(float(d_sub["ret"].mean()), 2), "disc_wr": round(float((d_sub["ret"] > 0).mean() * 100), 1), "disc_pf": _pf(d_sub["ret"]),
            "n_val": len(v_sub), "val_avg": round(float(v_sub["ret"].mean()), 2), "val_wr": round(float((v_sub["ret"] > 0).mean() * 100), 1), "val_pf": _pf(v_sub["ret"]),
            "pos_yrs": f"{pos_yrs}/{tot_yrs}",
        }

    # Test mechanics on clean High-52W + NSE Delivery + Stage2 + Rising Breadth pool
    core_pool = (
        df["stage2"]
        & (df["pos_52w"] >= 0.85)
        & (df["deliv_pct"] >= 50.0)
        & df["avg_turn20"].between(2.0, 100.0)
        & (df["vol_asym"] >= 1.8)
        & (df["clv"] >= 0.60)
        & (df["breadth_5d_chg"] > 0)
        & df["nsei_bull"]
    )
    ep_pool = (
        (df["adj_close"] > ema50)
        & ((df["adj_open"] / prev_c - 1.0) * 100.0).between(4.0, 14.0)
        & (df["rvol"] >= 2.5)
        & (df["clv"] >= 0.65)
        & (df["deliv_pct"] >= 45.0)
    )

    tests = [
        ("Core | t1_open | SL -7% Intra | TP +20%", core_pool, "t1_open", "intra", 0.07, 0.20, "none", 30),
        ("Core | t1_open | SL -7% Close | 20EMA Trail", core_pool, "t1_open", "close_stop", 0.07, 999.0, "ema20", 40),
        ("Core | t1_open | 2.5x ATR Close | 20EMA Trail", core_pool, "t1_open", "atr2.5_close", 0.0, 999.0, "ema20", 40),
        ("Core | GTT > High | 2.5x ATR Close | 20EMA Trail", core_pool, "gtt_high", "atr2.5_close", 0.0, 999.0, "ema20", 40),
        ("Core | Late-Day Conf | 2.5x ATR Close | 20EMA", core_pool, "late_day_conf", "atr2.5_close", 0.0, 999.0, "ema20", 40),
        ("Core | GTT > High | SL -7% Intra | 20EMA Trail", core_pool, "gtt_high", "intra", 0.07, 999.0, "ema20", 40),
        ("EP+Deliv | t1_open | 2.5x ATR Close | 20EMA", ep_pool, "t1_open", "atr2.5_close", 0.0, 999.0, "ema20", 40),
        ("EP+Deliv | Late-Day Conf | 2.5x ATR Close | 20EMA", ep_pool, "late_day_conf", "atr2.5_close", 0.0, 999.0, "ema20", 40),
    ]

    print("\n=== 3. ENTRY & STOP PHYSICS TEST (NET OF 0.35% FRICTION, 2016-2021 vs 2022-2023) ===")
    print(f"{'Rule Tested':48} | {'N_D':>5} | {'D_Avg':>6} | {'D_WR':>5} | {'D_PF':>5} | {'N_V':>5} | {'V_Avg':>6} | {'V_WR':>5} | {'V_PF':>5} | {'Yrs+':>5}")
    print("-" * 116)
    mech_out = []
    for label, m, em, sm, slp, tpp, trm, md in tests:
        r = _eval_exit_mechanic(m, em, sm, slp, tpp, trm, md)
        if r:
            print(f"{label:48} | {r['n_disc']:5,} | {r['disc_avg']:+5.2f}% | {r['disc_wr']:4.1f}% | {r['disc_pf']:5.2f} | {r['n_val']:5,} | {r['val_avg']:+5.2f}% | {r['val_wr']:4.1f}% | {r['val_pf']:5.2f} | {r['pos_yrs']:>5}")
            mech_out.append({"label": label, **r})

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"anatomy": anat_out, "mechanics": mech_out}, f, indent=2)
    print(f"\nSaved Phase 2B results -> {OUT_JSON} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    run_phase2b()
