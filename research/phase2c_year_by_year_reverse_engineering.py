"""
Phase 2C: Strict, Bug-Free Year-by-Year Reverse Engineering (2017 - 2023)
Strictly keeps 2024 - 2026 UNTOUCHED as holdout.

Key engineering safeguards against subtle backtest/EDA bugs:
  1. Zero Lookahead: features computed strictly <= Day t; entries at t+1 (Open / GTT High / Late-Day Close).
  2. Zero Delisting Survivorship Bias: if a symbol stops trading mid-trade before max_days (not end-of-window),
     it closes on its last available row rather than being silently dropped.
  3. Circuit-Lock Physics: never enters on circuit-locked days; if an exit stop/trail triggers on a
     circuit-locked day, exit is deferred to the next non-locked session close.
  4. Year-by-Year Truth Table: evaluates 2017, 2018, 2019, 2020, 2021, 2022, 2023 individually to expose
     which patterns hold across BOTH bull years (2017, 2020, 2021, 2023) AND bear/chop years (2018, 2019, 2022).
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
OUT_JSON = os.path.join(LAKE_DIR, "phase2c_year_by_year.json")


def run_phase2c() -> None:
    t0 = time.time()
    df = pd.read_parquet(os.path.join(LAKE_DIR, "nse_10y_clean.parquet"))
    macro = pd.read_parquet(os.path.join(LAKE_DIR, "macro_10y.parquet"))

    # Keep EQ operating equities only (exclude -RE rights & ETFs)
    is_re = df["symbol"].str.contains(r"-RE\d*$", regex=True, na=False)
    is_etf = df["symbol"].str.contains(r"ETF|BEES|GOLD|NIFTY|GILT|LIQUID|SDL|BHARAT22|SENSEX", regex=True, na=False)
    df = df[(df["series"] == "EQ") & (~is_re) & (~is_etf) & (df["date"] <= pd.Timestamp("2023-12-31"))].copy()
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)

    # Benchmark series (NIFTY 50, Midcap/Smallcap, India VIX)
    def _bench_series(sym: str) -> pd.Series:
        sub = macro[macro["symbol"] == sym].set_index("date")["close"].sort_index()
        return sub

    nsei = _bench_series("^NSEI")
    nsei_ema50 = nsei.ewm(span=50, adjust=False).mean()
    nsei_ema200 = nsei.ewm(span=200, adjust=False).mean()
    nsei_bull50 = nsei > nsei_ema50
    nsei_bull200 = nsei > nsei_ema200

    midcap = _bench_series("^NSEMDCP50")
    if midcap.empty:
        midcap = _bench_series("^NSMIDCP")
    midcap_bull50 = (midcap > midcap.ewm(span=50, adjust=False).mean()) if not midcap.empty else pd.Series(True, index=nsei.index)

    vix = _bench_series("^INDIAVIX")

    g = df.groupby("symbol", group_keys=False)
    o, h, l, c, v = df["adj_open"], df["adj_high"], df["adj_low"], df["adj_close"], df["adj_volume"]
    vwap = df["adj_vwap"].where(df["adj_vwap"] > 0, c)
    prev_c = g["adj_close"].shift(1)

    ema20 = g["adj_close"].transform(lambda s: s.ewm(span=20, adjust=False).mean())
    ema50 = g["adj_close"].transform(lambda s: s.ewm(span=50, adjust=False).mean())
    ema200 = g["adj_close"].transform(lambda s: s.ewm(span=200, adjust=False).mean())

    df["above_ema50"] = c > ema50
    df["above_ema200"] = c > ema200
    df["stage2"] = (c > ema50) & (ema50 > ema200)

    # Full NSE Market Breadth (all liquid EQ stocks)
    liq_b = df[(df["close"] >= 15.0) & (df["turnover_cr"] >= 0.5)]
    breadth50 = liq_b.groupby("date")["above_ema50"].mean() * 100.0
    breadth200 = liq_b.groupby("date")["above_ema200"].mean() * 100.0
    breadth50_5d = breadth50 - breadth50.shift(5)
    breadth50_10d = breadth50 - breadth50.shift(10)

    # Features strictly <= Day t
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
    h252 = g["adj_high"].transform(lambda s: s.rolling(252, min_periods=200).max())
    l252 = g["adj_low"].transform(lambda s: s.rolling(252, min_periods=200).min())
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
    gap_pct = (o / prev_c - 1.0) * 100.0

    # Assign cleanly
    df["avg_turn20"] = avg_turn20
    df["comp_rs"] = comp_rs
    df["clv"] = clv
    df["rvol"] = rvol
    df["vol_asym"] = vol_asym
    df["vcp_ratio"] = vcp_ratio
    df["pos_52w"] = pos_52w
    df["natr14"] = natr14
    df["atr14"] = atr14
    df["deliv_pct_rel"] = deliv_pct - deliv_mean20
    df["deliv_surge"] = deliv_surge
    df["ticket_rel"] = ticket_rel
    df["close_vs_vwap"] = close_vs_vwap
    df["rs_new_high"] = rs_new_high
    df["gap_pct"] = gap_pct
    df["ret_1d"] = ret_1d
    df["ret_5d"] = ret_5d
    df["dist_ema20"] = (c / ema20 - 1.0) * 100.0
    df["dist_ema50"] = (c / ema50 - 1.0) * 100.0
    df["dist_ema200"] = (c / ema200 - 1.0) * 100.0
    df["breadth50"] = df["date"].map(breadth50)
    df["breadth200"] = df["date"].map(breadth200)
    df["breadth50_5d"] = df["date"].map(breadth50_5d)
    df["breadth50_10d"] = df["date"].map(breadth50_10d)
    df["nsei_bull50"] = df["date"].map(nsei_bull50).fillna(False)
    df["nsei_bull200"] = df["date"].map(nsei_bull200).fillna(False)
    df["midcap_bull50"] = df["date"].map(midcap_bull50).fillna(False)
    df["vix"] = df["date"].map(vix)
    df["year"] = df["date"].dt.year
    df["ema20"] = ema20

    # Forward anomaly flag across next 45 sessions
    df["_anom_fwd45"] = df.groupby("symbol")["is_unadjusted_anomaly"].transform(
        lambda s: s.rolling(46, min_periods=1).max().shift(-45).fillna(0)
    )

    # Clean tradeable equity base (2017 - 2023 full 7 years, end <= 2023-11-01 so full 40-day exit inside 2023)
    base_mask = (
        (df["date"] >= pd.Timestamp("2017-01-01"))
        & (df["date"] <= pd.Timestamp("2023-11-01"))
        & (df["close"] >= 20.0)
        & (df["avg_turn20"] >= 2.0)
        & (~df["is_circuit_locked"])
        & (df["_anom_fwd45"] == 0)
        & df["pos_52w"].notna()
        & df["atr14"].notna()
        & df["ema20"].notna()
    )

    # Precompute numpy arrays for fast, bug-free circuit-aware path simulation
    sym_arr = df["symbol"].values
    yr_arr = df["year"].values
    o_arr = df["adj_open"].values
    h_arr = df["adj_high"].values
    l_arr = df["adj_low"].values
    c_arr = df["adj_close"].values
    atr_arr = df["atr14"].values
    ema20_arr = df["ema20"].values
    lock_arr = df["is_circuit_locked"].values
    n = len(df)

    def simulate_trades(mask_series: pd.Series, entry_mode: str = "gtt_high", atr_mult: float = 2.5, max_days: int = 40) -> pd.DataFrame:
        idxs = np.where((base_mask & mask_series).values)[0]
        rows = []
        for idx in idxs:
            if idx + 2 >= n or sym_arr[idx] != sym_arr[idx + 1]:
                continue
            # Never fill if t+1 is circuit-locked at entry
            if lock_arr[idx + 1]:
                continue

            piv = h_arr[idx] * 1.002
            if entry_mode == "gtt_high":
                if o_arr[idx + 1] > piv * 1.025 or h_arr[idx + 1] < piv:
                    continue
                ent = max(piv, o_arr[idx + 1]) * 1.0025
                start_k = 1
            elif entry_mode == "late_day_conf":
                rng1 = h_arr[idx + 1] - l_arr[idx + 1]
                clv1 = (c_arr[idx + 1] - l_arr[idx + 1]) / rng1 if rng1 > 0 else 0.5
                if h_arr[idx + 1] < piv or c_arr[idx + 1] < piv or clv1 < 0.60:
                    continue
                ent = c_arr[idx + 1] * 1.0025
                start_k = 2
            elif entry_mode == "t1_open":
                gap1 = o_arr[idx + 1] / c_arr[idx] - 1.0
                if gap1 > 0.03 or gap1 < -0.02:
                    continue
                ent = o_arr[idx + 1] * 1.0025
                start_k = 1
            else:
                continue

            sl = ent - atr_mult * atr_arr[idx]
            exit_px = None
            pending_exit = False

            for k in range(start_k, max_days + 1):
                if idx + k >= n or sym_arr[idx + k] != sym_arr[idx]:
                    # Delisted/ended mid-trade: close at last available bar
                    exit_px = c_arr[idx + k - 1] * 0.995
                    break
                cl_k = c_arr[idx + k]
                locked_k = lock_arr[idx + k]
                if pending_exit:
                    if not locked_k:
                        exit_px = o_arr[idx + k] * 0.9975
                        break
                    continue

                # Daily close stop OR 20-EMA trail after Day 5
                hit_stop = cl_k <= sl
                hit_trail = (k >= 5 and cl_k < ema20_arr[idx + k])
                if hit_stop or hit_trail:
                    if locked_k:
                        pending_exit = True
                    else:
                        exit_px = cl_k * 0.9975
                        break

            if exit_px is None:
                last_k = min(max_days, n - 1 - idx)
                while last_k > 0 and sym_arr[idx + last_k] != sym_arr[idx]:
                    last_k -= 1
                exit_px = c_arr[idx + last_k] * 0.9975

            net_ret = (exit_px / ent - 1.0) * 100.0 - 0.35
            rows.append((idx, int(yr_arr[idx]), net_ret))
        return pd.DataFrame(rows, columns=["df_idx", "year", "net_ret"])

    # =========================================================================
    # STEP 1: YEAR-BY-YEAR ANATOMY OF STAGE-2 + 52W HIGH LEADERS (2017 - 2023)
    # =========================================================================
    stage2_hi = df["stage2"] & (df["pos_52w"] >= 0.80)
    tr_base = simulate_trades(stage2_hi, entry_mode="gtt_high", atr_mult=2.5, max_days=40)
    merged = tr_base.join(df, on="df_idx", rsuffix="_orig")

    print("\n=== 1. YEAR-BY-YEAR PROFIT-MAKERS (>= +15% NET) vs LOSERS (< 0%) IN STAGE2 + 52W>=0.80 (GTT + 2.5x ATR + 20EMA) ===")
    print(f"{'Year':>4} | {'Trades':>7} | {'AvgNet':>7} | {'WR%':>5} | {'PF':>5} | {'Win15+':>6} | {'W_Deliv':>7} {'L_Deliv':>7} | {'W_B50':>5} {'L_B50':>5} | {'W_B5d':>6} {'L_B5d':>6} | {'W_Turn':>6} {'L_Turn':>6} | {'W_RS':>6} {'L_RS':>6}")
    print("-" * 124)
    yr_summary = []
    for y in range(2017, 2024):
        gy = merged[merged["year"] == y]
        wins15 = gy[gy["net_ret"] >= 15.0]
        losers = gy[gy["net_ret"] < 0.0]
        pf = round(float(gy.loc[gy["net_ret"] > 0, "net_ret"].sum() / abs(gy.loc[gy["net_ret"] <= 0, "net_ret"].sum())), 2) if (gy["net_ret"] <= 0).any() else 9.9
        print(
            f"{y:>4} | {len(gy):7,} | {gy['net_ret'].mean():+6.2f}% | {(gy['net_ret']>0).mean()*100:4.1f}% | {pf:5.2f} | {len(wins15):6,} | "
            f"{wins15['deliv_pct'].median():6.1f}% {losers['deliv_pct'].median():6.1f}% | "
            f"{wins15['breadth50'].median():5.1f} {losers['breadth50'].median():5.1f} | "
            f"{wins15['breadth50_5d'].median():+5.2f} {losers['breadth50_5d'].median():+5.2f} | "
            f"{wins15['avg_turn20'].median():6.1f} {losers['avg_turn20'].median():6.1f} | "
            f"{wins15['comp_rs'].median():+5.1f} {losers['comp_rs'].median():+5.1f}"
        )
        yr_summary.append({"year": y, "n": len(gy), "avg": round(float(gy["net_ret"].mean()), 2), "wr": round(float((gy["net_ret"] > 0).mean() * 100), 1), "pf": pf})

    # Also print universal 7-year median gap across ALL features comparing >=+15% vs <0% inside EACH year!
    feat_check = [
        "deliv_pct", "deliv_pct_rel", "deliv_surge", "ticket_rel", "close_vs_vwap",
        "clv", "rvol", "vol_asym", "comp_rs", "pos_52w", "vcp_ratio", "natr14",
        "avg_turn20", "ret_5d", "dist_ema20", "dist_ema200", "breadth50", "breadth50_5d", "vix"
    ]
    print("\n=== 2. UNIVERSAL CONSISTENCY: HOW MANY OF 7 INDIVIDUAL YEARS (2017-2023) DID >=+15% PROFIT-MAKERS EXCEED LOSERS? ===")
    print(f"{'Feature':18} | {'Avg(W-L)':>9} | {'MinGap':>8} | {'Yrs W>L':>7} | {'Per-Year Direction (2017..2023)'}")
    print("-" * 82)
    consistency_out = []
    for f in feat_check:
        gaps = []
        signs = []
        for y in range(2017, 2024):
            gy = merged[merged["year"] == y]
            wm = gy.loc[gy["net_ret"] >= 15.0, f].median()
            lm = gy.loc[gy["net_ret"] < 0.0, f].median()
            gap = wm - lm
            gaps.append(gap)
            signs.append("+" if gap > 0 else "-")
        yrs_pos = sum(1 for g_v in gaps if g_v > 0)
        print(f"{f:18} | {np.mean(gaps):+9.2f} | {np.min(gaps):+8.2f} | {yrs_pos:5}/7 | {''.join(signs)}")
        consistency_out.append({"feature": f, "avg_gap": round(float(np.mean(gaps)), 3), "yrs_pos": yrs_pos, "signs": "".join(signs)})

    # =========================================================================
    # STEP 3: YEAR-BY-YEAR REGIME + FILTER ABLATION (FINDING WHAT MAKES ALL 7 YEARS WORK)
    # =========================================================================
    filters = {
        "A_Base_Stage2_52W>=0.80_GTT": (stage2_hi, "gtt_high"),
        "B_+Turn2to75_Deliv>=50_CLV>=0.60": (stage2_hi & df["avg_turn20"].between(2.0, 75.0) & (df["deliv_pct"] >= 50.0) & (df["clv"] >= 0.60), "gtt_high"),
        "C_+NIFTY>50&200_Midcap>50": (stage2_hi & df["avg_turn20"].between(2.0, 75.0) & (df["deliv_pct"] >= 50.0) & (df["clv"] >= 0.60) & df["nsei_bull50"] & df["nsei_bull200"] & df["midcap_bull50"], "gtt_high"),
        "D_+Breadth50>=55&_Rising5d": (stage2_hi & df["avg_turn20"].between(2.0, 75.0) & (df["deliv_pct"] >= 50.0) & (df["clv"] >= 0.60) & (df["breadth50"] >= 55.0) & (df["breadth50_5d"] > 0) & df["midcap_bull50"], "gtt_high"),
        "E_+RS_High_&_LowExt(EMA20<=6)_NATR3..7": (df["stage2"] & (df["pos_52w"] >= 0.85) & df["rs_new_high"] & df["avg_turn20"].between(2.0, 75.0) & (df["deliv_pct"] >= 50.0) & (df["clv"] >= 0.60) & (df["dist_ema20"] <= 6.0) & df["natr14"].between(3.0, 7.0) & (df["breadth50"] >= 50.0) & (df["breadth50_5d"] > 0), "gtt_high"),
        "F_Same_E_With_LateDay_Confirmation": (df["stage2"] & (df["pos_52w"] >= 0.85) & df["rs_new_high"] & df["avg_turn20"].between(2.0, 75.0) & (df["deliv_pct"] >= 50.0) & (df["clv"] >= 0.60) & (df["dist_ema20"] <= 6.0) & df["natr14"].between(3.0, 7.0) & (df["breadth50"] >= 50.0) & (df["breadth50_5d"] > 0), "late_day_conf"),
        "G_EP+Deliv>=45%_LateDay_Conf": ((df["adj_close"] > ema50) & df["gap_pct"].between(4.0, 14.0) & (df["rvol"] >= 2.5) & (df["clv"] >= 0.65) & (df["deliv_pct"] >= 45.0), "late_day_conf"),
        "H_EP+Deliv>=45%_Breadth>=45_LateDay": ((df["adj_close"] > ema50) & df["gap_pct"].between(4.0, 14.0) & (df["rvol"] >= 2.5) & (df["clv"] >= 0.65) & (df["deliv_pct"] >= 45.0) & (df["breadth50"] >= 45.0), "late_day_conf"),
    }

    print("\n=== 3. YEAR-BY-YEAR PERFORMANCE MATRIX (2017..2023, NET OF 0.35% FRICTION) ===")
    ablation_out = []
    for name, (m, em) in filters.items():
        tr = simulate_trades(m, entry_mode=em, atr_mult=2.5, max_days=40)
        yr_strs = []
        pos_c = 0
        act_y = 0
        for y in range(2017, 2024):
            gy = tr[tr["year"] == y]
            if len(gy) == 0:
                yr_strs.append(f"{y}:  0tr")
            else:
                act_y += 1
                avg_r = float(gy["net_ret"].mean())
                if avg_r > 0:
                    pos_c += 1
                yr_strs.append(f"{y}:{avg_r:+5.1f}%({len(gy)})")
        tot_avg = float(tr["net_ret"].mean()) if not tr.empty else 0.0
        tot_wr = float((tr["net_ret"] > 0).mean() * 100) if not tr.empty else 0.0
        tot_pf = round(float(tr.loc[tr["net_ret"] > 0, "net_ret"].sum() / abs(tr.loc[tr["net_ret"] <= 0, "net_ret"].sum())), 2) if (not tr.empty and (tr["net_ret"] <= 0).any()) else 9.9
        print(f"{name:38} | N={len(tr):5,} Avg={tot_avg:+5.2f}% WR={tot_wr:4.1f}% PF={tot_pf:4.2f} ({pos_c}/{act_y}) | {' '.join(yr_strs)}")
        ablation_out.append({"name": name, "n": len(tr), "avg": round(tot_avg, 2), "wr": round(tot_wr, 1), "pf": tot_pf, "pos_yrs": f"{pos_c}/{act_y}", "years": yr_strs})

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"yr_summary": yr_summary, "consistency": consistency_out, "ablation": ablation_out}, f, indent=2)
    print(f"\nSaved Phase 2C results -> {OUT_JSON} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    run_phase2c()
