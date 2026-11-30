"""
Phase 2: Deep 10-Year NSE Discovery & Validation EDA (2016 - 2023)
Strictly keeps 2024 - 2026 UNTOUCHED as final out-of-sample holdout.

Evaluates raw predictive power (Rank IC, realistic t+1 Open forward returns, and
path-dependent asymmetric hit rates: +20% before -7%, +12% before -4%) across ALL
clean operating NSE EQ stocks (~1,500-2,000 stocks/day, zero survivorship bias).

Tests brand-new NSE microstructure metrics alongside classic structure/regime:
  - Real NSE Delivery % & Delivery % Spike vs 20D baseline
  - Delivery Rupee Volume Shock & Quiet Stealth Accumulation
  - Intraday Speculative Churn Trap (High RVOL + Low Delivery %)
  - Institutional Ticket Size (Turnover / No. of Trades vs 20D baseline)
  - Close vs Exchange VWAP ((Close - VWAP) / ATR)
  - Market Breadth (% > 50 EMA), Breadth 5D Slope, India VIX regime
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
OUT_JSON = os.path.join(LAKE_DIR, "phase2_discovery_results.json")


def compute_discovery_features_and_targets() -> None:
    t0 = time.time()
    clean_path = os.path.join(LAKE_DIR, "nse_10y_clean.parquet")
    macro_path = os.path.join(LAKE_DIR, "macro_10y.parquet")

    df = pd.read_parquet(clean_path)
    macro = pd.read_parquet(macro_path)
    print(f"Loaded raw clean lake: {len(df):,} rows, {df['symbol'].nunique()} symbols")

    # 1. Strip non-operating equities: keep EQ series only, drop -RE rights & ETF-like symbols
    is_re = df["symbol"].str.contains(r"-RE\d*$", regex=True, na=False)
    is_etf = df["symbol"].str.contains(r"ETF|BEES|GOLD|NIFTY|GILT|LIQUID|SDL|BHARAT22|SENSEX", regex=True, na=False)
    df = df[(df["series"] == "EQ") & (~is_re) & (~is_etf)].copy()
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    print(f"Operating NSE EQ stocks: {len(df):,} rows, {df['symbol'].nunique()} symbols")

    # Holdout boundary: strictly exclude 2024-2026 from Phase 2!
    # Keep up to 2023-12-31 for forward targets cleanly inside 2016-2023 (need ~35 rows into early 2024?
    # Wait: even stricter: filter evaluation dates <= 2023-11-15 so forward 30d targets NEVER touch 2024!)
    df = df[df["date"] <= pd.Timestamp("2023-12-31")].copy()
    print(f"Discovery + Validation window (2016 - 2023): {len(df):,} rows")

    # Extract ^NSEI and ^INDIAVIX from macro
    nsei = macro[macro["symbol"] == "^NSEI"].set_index("date")["close"].sort_index()
    nsei_ema50 = nsei.ewm(span=50, adjust=False).mean()
    nsei_bull = (nsei > nsei_ema50)
    vix = macro[macro["symbol"] == "^INDIAVIX"].set_index("date")["close"].sort_index()

    g = df.groupby("symbol", group_keys=False)

    # Core adjusted OHLCV aliases
    o = df["adj_open"]
    h = df["adj_high"]
    l = df["adj_low"]
    c = df["adj_close"]
    v = df["adj_volume"]
    vwap = df["adj_vwap"].where(df["adj_vwap"] > 0, c)

    # Compute EMAs and indicators per symbol efficiently
    ema20 = g["adj_close"].transform(lambda s: s.ewm(span=20, adjust=False).mean())
    ema50 = g["adj_close"].transform(lambda s: s.ewm(span=50, adjust=False).mean())
    ema200 = g["adj_close"].transform(lambda s: s.ewm(span=200, adjust=False).mean())

    df["above_ema50"] = (c > ema50)
    df["stage2"] = (c > ema50) & (ema50 > ema200)

    # Market breadth computed across ALL operating NSE EQ stocks (close >= 15 & turnover >= 0.5 Cr)
    liq_breadth = df[(df["close"] >= 15.0) & (df["turnover_cr"] >= 0.5)]
    daily_breadth = liq_breadth.groupby("date")["above_ema50"].mean() * 100.0
    daily_breadth_5d_chg = daily_breadth - daily_breadth.shift(5)

    # Returns & Composite RS
    prev_c = g["adj_close"].shift(1)
    ret_1d = c / prev_c - 1.0
    ret_5d = g["adj_close"].pct_change(5)
    ret_21d = g["adj_close"].pct_change(21)
    ret_63d = g["adj_close"].pct_change(63)
    ret_126d = g["adj_close"].pct_change(126)
    comp_rs = (0.50 * ret_21d + 0.30 * ret_63d + 0.20 * ret_126d) * 100.0

    # Microstructure: CLV, RVOL, Vol Asym, Range compression, ATR14
    rng = (h - l).replace(0, np.nan)
    clv = (c - l) / rng
    avg_v20 = g["adj_volume"].transform(lambda s: s.rolling(20).mean())
    rvol = v / avg_v20.replace(0, np.nan)

    up_v = v.where(c > prev_c, 0.0)
    dn_v = v.where(c <= prev_c, 0.0)
    df["_up_v"] = up_v
    df["_dn_v"] = dn_v
    up_v20 = df.groupby("symbol")["_up_v"].transform(lambda s: s.rolling(20).sum())
    dn_v20 = df.groupby("symbol")["_dn_v"].transform(lambda s: s.rolling(20).sum())
    vol_asym = up_v20 / (dn_v20 + 1e-9)

    h5 = g["adj_high"].transform(lambda s: s.rolling(5).max())
    l5 = g["adj_low"].transform(lambda s: s.rolling(5).min())
    h20 = g["adj_high"].transform(lambda s: s.rolling(20).max())
    l20 = g["adj_low"].transform(lambda s: s.rolling(20).min())
    h60 = g["adj_high"].transform(lambda s: s.rolling(60).max())
    h252 = g["adj_high"].transform(lambda s: s.rolling(252).max())
    l252 = g["adj_low"].transform(lambda s: s.rolling(252).min())
    vcp_ratio = (h5 - l5) / (h20 - l20).replace(0, np.nan)
    pos_52w = (c - l252) / (h252 - l252).replace(0, np.nan)

    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    df["_tr"] = tr
    atr14 = df.groupby("symbol")["_tr"].transform(lambda s: s.rolling(14).mean())
    natr14 = atr14 / c * 100.0

    # --- BRAND NEW NSE-NATIVE FEATURES ---
    # 1. Real Delivery % and spike vs 20D mean
    deliv_pct = df["deliv_pct"]
    deliv_mean20 = g["deliv_pct"].transform(lambda s: s.rolling(20, min_periods=10).mean())
    deliv_pct_rel = deliv_pct - deliv_mean20

    # 2. Delivery Rupee Volume Surge (Deliv Turnover Cr / 20D avg Deliv Turnover Cr)
    df["_deliv_cr"] = df["turnover_cr"] * (deliv_pct / 100.0)
    deliv_cr_avg20 = df.groupby("symbol")["_deliv_cr"].transform(lambda s: s.rolling(20, min_periods=10).mean())
    deliv_surge = df["_deliv_cr"] / deliv_cr_avg20.replace(0, np.nan)

    # 3. Institutional Trade Ticket Size (Rs/Trade vs 20D avg Rs/Trade)
    df["_ticket_rs"] = np.where(df["trades"] > 0, (df["turnover_cr"] * 1e7) / df["trades"], np.nan)
    ticket_avg20 = df.groupby("symbol")["_ticket_rs"].transform(lambda s: s.rolling(20, min_periods=10).mean())
    ticket_rel = df["_ticket_rs"] / ticket_avg20.replace(0, np.nan)

    # 4. Close vs Exchange VWAP (ATR-normalized)
    close_vs_vwap = (c - vwap) / atr14.replace(0, np.nan)

    # 5. Relative Strength vs NIFTY making 60D High
    df["nsei_close"] = df["date"].map(nsei)
    rs_line = c / df["nsei_close"].replace(0, np.nan)
    df["_rs_line"] = rs_line
    rs_60_prev = df.groupby("symbol")["_rs_line"].transform(lambda s: s.shift(1).rolling(60).max())
    rs_new_high = rs_line >= rs_60_prev

    # 6. Liquidity & Turnover averages
    avg_turn20 = g["turnover_cr"].transform(lambda s: s.rolling(20).mean())
    gap_pct = (o / prev_c - 1.0) * 100.0
    dist_ema20 = (c / ema20 - 1.0) * 100.0
    dist_ema200 = (c / ema200 - 1.0) * 100.0

    # Attach features cleanly
    df["avg_turn20"] = avg_turn20
    df["comp_rs"] = comp_rs
    df["clv"] = clv
    df["rvol"] = rvol
    df["vol_asym"] = vol_asym
    df["vcp_ratio"] = vcp_ratio
    df["pos_52w"] = pos_52w
    df["natr14"] = natr14
    df["deliv_pct_rel"] = deliv_pct_rel
    df["deliv_surge"] = deliv_surge
    df["ticket_rel"] = ticket_rel
    df["close_vs_vwap"] = close_vs_vwap
    df["rs_new_high"] = rs_new_high
    df["gap_pct"] = gap_pct
    df["ret_1d"] = ret_1d * 100.0
    df["ret_5d"] = ret_5d * 100.0
    df["dist_ema20"] = dist_ema20
    df["dist_ema200"] = dist_ema200
    df["breadth"] = df["date"].map(daily_breadth)
    df["breadth_5d_chg"] = df["date"].map(daily_breadth_5d_chg)
    df["nsei_bull"] = df["date"].map(nsei_bull).fillna(False)
    df["vix"] = df["date"].map(vix)

    # --- ZERO-LOOKAHEAD T+1 OPEN ENTRY & PATH-DEPENDENT SWING TARGETS ---
    # Realistic execution: evaluate signal at Day t close -> buy at Day t+1 Open (if not circuit-locked)
    df["entry_t1"] = g["adj_open"].shift(-1)
    df["t1_locked"] = g["is_circuit_locked"].shift(-1).fillna(True)

    # Mark anomalies in any forward 30d window to drop contaminated split artifacts
    df["_anom_fwd30"] = df.groupby("symbol")["is_unadjusted_anomaly"].transform(
        lambda s: s.rolling(31, min_periods=1).max().shift(-30)
    )

    df["fwd_5d"] = (g["adj_close"].shift(-6) / df["entry_t1"] - 1.0) * 100.0
    df["fwd_10d"] = (g["adj_close"].shift(-11) / df["entry_t1"] - 1.0) * 100.0
    df["fwd_20d"] = (g["adj_close"].shift(-21) / df["entry_t1"] - 1.0) * 100.0

    # Path-dependent 30-day forward MFE/MAE from t+1 Open
    fwd_max_h20 = df.groupby("symbol")["adj_high"].transform(lambda s: s.shift(-1).rolling(20).max().shift(-19))
    fwd_min_l20 = df.groupby("symbol")["adj_low"].transform(lambda s: s.shift(-1).rolling(20).min().shift(-19))
    df["mfe_20d"] = (fwd_max_h20 / df["entry_t1"] - 1.0) * 100.0
    df["mae_20d"] = (fwd_min_l20 / df["entry_t1"] - 1.0) * 100.0

    # Conservative stop-first hit check (+15% before -6% AND +20% before -7% within 30 sessions)
    # Vectorized exact path scan across valid sample
    hi_arr = df["adj_high"].values
    lo_arr = df["adj_low"].values
    sym_arr = df["symbol"].values
    ent_arr = df["entry_t1"].values
    n = len(df)

    win_15_6 = np.full(n, np.nan)
    win_20_7 = np.full(n, np.nan)
    # Only compute on liquid non-locked signal rows up to 2023-11-15
    df["year"] = df["date"].dt.year
    base_valid = (
        (df["date"] <= pd.Timestamp("2023-11-15"))
        & (df["close"] >= 20.0)
        & (df["avg_turn20"] >= 2.0)
        & (~df["is_circuit_locked"])
        & (~df["t1_locked"])
        & (df["_anom_fwd30"] == 0)
        & df["fwd_20d"].notna()
        & df["entry_t1"].notna()
        & (df["entry_t1"] > 0)
    )

    valid_idxs = np.where(base_valid.values)[0]
    print(f"Scanning path-dependent stops/targets across {len(valid_idxs):,} clean trading opportunities...")
    for idx in valid_idxs:
        if idx + 30 >= n or sym_arr[idx] != sym_arr[idx + 30]:
            continue
        ent = ent_arr[idx]
        t15, s6 = ent * 1.15, ent * 0.94
        t20, s7 = ent * 1.20, ent * 0.93
        r15, r20 = 0.0, 0.0
        decided15, decided20 = False, False
        for k in range(1, 31):
            hi_k = hi_arr[idx + k]
            lo_k = lo_arr[idx + k]
            if not decided15:
                if lo_k <= s6:
                    r15, decided15 = 0.0, True
                elif hi_k >= t15:
                    r15, decided15 = 1.0, True
            if not decided20:
                if lo_k <= s7:
                    r20, decided20 = 0.0, True
                elif hi_k >= t20:
                    r20, decided20 = 1.0, True
            if decided15 and decided20:
                break
        win_15_6[idx] = r15
        win_20_7[idx] = r20

    df["win_15_before_6"] = win_15_6
    df["win_20_before_7"] = win_20_7

    clean = df[base_valid & df["win_20_before_7"].notna()].copy()
    disc = clean[clean["year"] <= 2021]
    val = clean[clean["year"] >= 2022]
    print(f"Clean valid sample -> Discovery (2016-2021): {len(disc):,} | Validation (2022-2023): {len(val):,}")

    # --- PART A: SINGLE-FACTOR RANK IC & QUINTILE SPREAD IN DISCOVERY (2016-2021) ---
    factors = [
        "deliv_pct", "deliv_pct_rel", "deliv_surge", "ticket_rel", "close_vs_vwap",
        "clv", "rvol", "vol_asym", "comp_rs", "vcp_ratio", "pos_52w", "natr14",
        "avg_turn20", "dist_ema20", "dist_ema200", "ret_5d", "breadth", "breadth_5d_chg", "vix"
    ]
    print("\n=== PART A: DISCOVERY (2016-2021) SINGLE-FACTOR SPEARMAN RANK IC vs 20D RETURN ===")
    print(f"{'Feature':18} | {'Disc IC':>8} | {'Val IC':>8} | {'Q5 20d':>8} | {'Q1 20d':>8} | {'Spread':>8} | {'Q5 (+20/-7)':>11} | {'Q1 (+20/-7)':>11}")
    print("-" * 105)
    factor_rows = []
    for f in factors:
        sub_d = disc[[f, "fwd_20d", "win_20_before_7"]].dropna()
        sub_v = val[[f, "fwd_20d"]].dropna()
        ic_d = float(sub_d[f].rank().corr(sub_d["fwd_20d"].rank()))
        ic_v = float(sub_v[f].rank().corr(sub_v["fwd_20d"].rank()))
        try:
            qs = pd.qcut(sub_d[f], 5, labels=False, duplicates="drop")
            q_top = qs == qs.max()
            q_bot = qs == qs.min()
            q5_r = float(sub_d.loc[q_top, "fwd_20d"].mean())
            q1_r = float(sub_d.loc[q_bot, "fwd_20d"].mean())
            q5_w = float(sub_d.loc[q_top, "win_20_before_7"].mean() * 100.0)
            q1_w = float(sub_d.loc[q_bot, "win_20_before_7"].mean() * 100.0)
        except Exception:
            q5_r = q1_r = q5_w = q1_w = 0.0
        print(f"{f:18} | {ic_d:+7.4f} | {ic_v:+7.4f} | {q5_r:+7.2f}% | {q1_r:+7.2f}% | {q5_r - q1_r:+7.2f}% | {q5_w:10.1f}% | {q1_w:10.1f}%")
        factor_rows.append({"feature": f, "disc_ic": round(ic_d, 4), "val_ic": round(ic_v, 4), "q5_20d": round(q5_r, 2), "q1_20d": round(q1_r, 2), "spread": round(q5_r - q1_r, 2), "q5_win20": round(q5_w, 1), "q1_win20": round(q1_w, 1)})

    # --- PART B: SPECIFIC SETUP ARCHETYPES & NSE MICROSTRUCTURE TESTS ---
    # Note: Random baseline win_20_before_7 ~ 26% because 7 / (20 + 7) = 25.9%!
    # Anything cleanly > 34-40% on +20 before -7 has HUGE mathematical expectancy (+20 * W - 7 * (1-W))!
    masks = {
        "0_Baseline_All_Clean_EQ": pd.Series(True, index=clean.index),
        "1_Baseline_Stage2_Uptrend": clean["stage2"],
        "2_TRAP_Intraday_Churn_RVOL2+_Deliv<=28": clean["stage2"] & (clean["rvol"] >= 2.0) & (clean["deliv_pct"] <= 28.0),
        "3_TRAP_Close_Below_VWAP_On_Surge": clean["stage2"] & (clean["rvol"] >= 1.8) & (clean["close_vs_vwap"] < -0.2),
        "4_NSE_Quiet_Deliv_Stealth_Accum": clean["stage2"] & (clean["deliv_surge"] >= 1.8) & (clean["deliv_pct"] >= 55.0) & (clean["ret_1d"].between(0.0, 3.5)) & (clean["clv"] >= 0.60),
        "5_NSE_Institutional_Block_Ticket_1.5x": clean["stage2"] & (clean["ticket_rel"] >= 1.5) & (clean["deliv_pct"] >= 50.0) & (clean["clv"] >= 0.65),
        "6_NSE_VWAP_Strong_Close_VCP_Deliv": clean["stage2"] & (clean["vcp_ratio"] <= 0.48) & (clean["deliv_pct"] >= 55.0) & (clean["close_vs_vwap"] > 0.25) & (clean["vol_asym"] >= 1.8),
        "7_RS_Leading_60D_MidSmall_2to75Cr": clean["stage2"] & clean["rs_new_high"] & clean["avg_turn20"].between(2.0, 75.0) & (clean["vol_asym"] >= 2.0) & (clean["clv"] >= 0.65),
        "8_RS_Leading_+_NSE_Deliv_Confirmed": clean["stage2"] & clean["rs_new_high"] & clean["avg_turn20"].between(2.0, 75.0) & (clean["vol_asym"] >= 2.0) & (clean["clv"] >= 0.65) & (clean["deliv_pct"] >= 50.0) & (clean["close_vs_vwap"] > 0.0),
        "9_REGIME_Setup8_Breadth>=50&_Rising": clean["stage2"] & clean["rs_new_high"] & clean["avg_turn20"].between(2.0, 75.0) & (clean["vol_asym"] >= 2.0) & (clean["clv"] >= 0.65) & (clean["deliv_pct"] >= 50.0) & (clean["breadth"] >= 50.0) & (clean["breadth_5d_chg"] > 0) & clean["nsei_bull"],
        "10_EVENT_Episodic_Pivot_Gap4+_RVOL2.5+": (clean["adj_close"] > ema50.loc[clean.index]) & clean["gap_pct"].between(4.0, 14.0) & (clean["rvol"] >= 2.5) & (clean["clv"] >= 0.65),
        "11_EVENT_EP_+_Real_Deliv>=45%": (clean["adj_close"] > ema50.loc[clean.index]) & clean["gap_pct"].between(4.0, 14.0) & (clean["rvol"] >= 2.5) & (clean["clv"] >= 0.65) & (clean["deliv_pct"] >= 45.0),
    }

    print("\n=== PART B: DISCOVERY (2016-2021) vs VALIDATION (2022-2023) REAL PATH OUTCOMES (+20% BEFORE -7%) ===")
    print(f"{'Archetype':40} | {'N_Disc':>7} | {'D_20d':>7} | {'D_Win20':>7} | {'D_EV':>6} | {'N_Val':>6} | {'V_20d':>7} | {'V_Win20':>7} | {'V_EV':>6} | {'Yrs+>0':>6}")
    print("-" * 124)
    arch_rows = []
    for name, m in masks.items():
        sub_d = clean[m & (clean["year"] <= 2021)]
        sub_v = clean[m & (clean["year"] >= 2022)]
        sub_all = clean[m]

        def _metrics(s):
            if len(s) == 0:
                return 0, 0.0, 0.0, 0.0
            w20 = float(s["win_20_before_7"].mean())
            ev = w20 * 20.0 - (1.0 - w20) * 7.0 - 0.5  # net of ~0.5% friction+slippage
            return len(s), float(s["fwd_20d"].mean()), w20 * 100.0, ev

        nd, md, wd, evd = _metrics(sub_d)
        nv, mv, wv, evv = _metrics(sub_v)
        # Year-by-year stability across 2016..2023 (8 years)
        pos_yrs = 0
        for y in range(2016, 2024):
            gy = sub_all[sub_all["year"] == y]
            if len(gy) >= 5:
                wy = float(gy["win_20_before_7"].mean())
                if (wy * 20.0 - (1.0 - wy) * 7.0 - 0.5) > 0:
                    pos_yrs += 1
        print(f"{name:40} | {nd:7,} | {md:+6.2f}% | {wd:6.1f}% | {evd:+5.2f} | {nv:6,} | {mv:+6.2f}% | {wv:6.1f}% | {evv:+5.2f} | {pos_yrs:4}/8")
        arch_rows.append({"name": name, "n_disc": nd, "disc_20d": round(md, 2), "disc_win20": round(wd, 1), "disc_ev": round(evd, 2), "n_val": nv, "val_20d": round(mv, 2), "val_win20": round(wv, 1), "val_ev": round(evv, 2), "pos_yrs_of_8": pos_yrs})

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"factors": factor_rows, "archetypes": arch_rows}, f, indent=2)
    print(f"\nSaved Phase 2 results -> {OUT_JSON} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    compute_discovery_features_and_targets()
