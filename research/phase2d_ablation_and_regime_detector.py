"""
Phase 2D: Clean Single-Factor Ablation + Early Bear/Bull Regime Detection (2017 - 2023)
Strictly keeps 2024 - 2026 UNTOUCHED as final holdout.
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
OUT_JSON = os.path.join(LAKE_DIR, "phase2d_ablation_regime.json")


def run_phase2d() -> None:
    t0 = time.time()
    df = pd.read_parquet(os.path.join(LAKE_DIR, "nse_10y_clean.parquet"))
    macro = pd.read_parquet(os.path.join(LAKE_DIR, "macro_10y.parquet"))

    is_re = df["symbol"].str.contains(r"-RE\d*$", regex=True, na=False)
    is_etf = df["symbol"].str.contains(r"ETF|BEES|GOLD|NIFTY|GILT|LIQUID|SDL|BHARAT22|SENSEX", regex=True, na=False)
    df = df[(df["series"] == "EQ") & (~is_re) & (~is_etf) & (df["date"] <= pd.Timestamp("2023-12-31"))].copy()
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)

    def _bench(sym: str) -> pd.Series:
        return macro[macro["symbol"] == sym].set_index("date")["close"].sort_index()

    nsei = _bench("^NSEI")
    midcap = _bench("^NSEMDCP50")
    usdinr = _bench("INR=X")
    tnx = _bench("^TNX")
    vix = _bench("^INDIAVIX")

    # Macro regime series (zero lookahead <= t)
    nsei_b50 = nsei > nsei.ewm(span=50, adjust=False).mean()
    nsei_b200 = nsei > nsei.ewm(span=200, adjust=False).mean()
    mid_ema50 = midcap.ewm(span=50, adjust=False).mean()
    mid_ema200 = midcap.ewm(span=200, adjust=False).mean()
    mid_b50 = midcap > mid_ema50
    mid_b200 = midcap > mid_ema200
    mid_golden = mid_ema50 > mid_ema200

    # FII liquidity stress proxies: INR spiking > 2.5% over 63 trading days OR > 50 EMA; US10Y > 50 EMA + rising > 15% in 63d
    inr_stress = (usdinr / usdinr.shift(63) - 1.0) > 0.025
    tnx_stress = (tnx / tnx.shift(63) - 1.0) > 0.20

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

    h252 = g["adj_high"].transform(lambda s: s.rolling(252, min_periods=200).max())
    l252 = g["adj_low"].transform(lambda s: s.rolling(252, min_periods=200).min())
    h252_prev = g["adj_high"].transform(lambda s: s.shift(1).rolling(252, min_periods=200).max())
    l252_prev = g["adj_low"].transform(lambda s: s.shift(1).rolling(252, min_periods=200).min())
    df["is_nh52"] = h >= h252_prev
    df["is_nl52"] = l <= l252_prev

    # Market-wide Breadth & Net New Highs across all liquid EQ stocks
    liq_b = df[(df["close"] >= 15.0) & (df["turnover_cr"] >= 0.5)]
    b50 = liq_b.groupby("date")["above_ema50"].mean() * 100.0
    b200 = liq_b.groupby("date")["above_ema200"].mean() * 100.0
    nh_cnt = liq_b.groupby("date")["is_nh52"].sum()
    nl_cnt = liq_b.groupby("date")["is_nl52"].sum()
    nh_nl_ratio = (nh_cnt - nl_cnt) / (nh_cnt + nl_cnt + 1e-9)
    nh_nl_ema10 = nh_nl_ratio.ewm(span=10, adjust=False).mean()
    b50_5d = b50 - b50.shift(5)
    b200_10d = b200 - b200.shift(10)

    # Stock features <= t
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

    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    df["_tr"] = tr
    atr14 = df.groupby("symbol")["_tr"].transform(lambda s: s.rolling(14).mean())
    natr14 = atr14 / c * 100.0

    deliv_pct = df["deliv_pct"]
    df["_deliv_cr"] = df["turnover_cr"] * (deliv_pct / 100.0)
    deliv_surge = df["_deliv_cr"] / df.groupby("symbol")["_deliv_cr"].transform(lambda s: s.rolling(20, min_periods=10).mean()).replace(0, np.nan)
    df["_ticket_rs"] = np.where(df["trades"] > 0, (df["turnover_cr"] * 1e7) / df["trades"], np.nan)
    ticket_rel = df["_ticket_rs"] / df.groupby("symbol")["_ticket_rs"].transform(lambda s: s.rolling(20, min_periods=10).mean()).replace(0, np.nan)

    df["nsei_close"] = df["date"].map(nsei)
    rs_line = c / df["nsei_close"].replace(0, np.nan)
    df["_rs_line"] = rs_line
    rs_new_high = rs_line >= df.groupby("symbol")["_rs_line"].transform(lambda s: s.shift(1).rolling(60).max())

    avg_turn20 = g["turnover_cr"].transform(lambda s: s.rolling(20).mean())
    pos_52w = (c - l252) / (h252 - l252).replace(0, np.nan)
    dist_ema20 = (c / ema20 - 1.0) * 100.0

    df["avg_turn20"] = avg_turn20
    df["comp_rs"] = comp_rs
    df["clv"] = clv
    df["rvol"] = rvol
    df["vol_asym"] = vol_asym
    df["pos_52w"] = pos_52w
    df["natr14"] = natr14
    df["atr14"] = atr14
    df["deliv_surge"] = deliv_surge
    df["ticket_rel"] = ticket_rel
    df["rs_new_high"] = rs_new_high
    df["dist_ema20"] = dist_ema20
    df["ema20"] = ema20
    df["year"] = df["date"].dt.year

    # Map market regime signals
    df["b50"] = df["date"].map(b50)
    df["b200"] = df["date"].map(b200)
    df["b50_5d"] = df["date"].map(b50_5d)
    df["b200_10d"] = df["date"].map(b200_10d)
    df["nh_nl_ema10"] = df["date"].map(nh_nl_ema10)
    df["nsei_b50"] = df["date"].map(nsei_b50).fillna(False)
    df["nsei_b200"] = df["date"].map(nsei_b200).fillna(False)
    df["mid_b50"] = df["date"].map(mid_b50).fillna(False)
    df["mid_b200"] = df["date"].map(mid_b200).fillna(False)
    df["mid_golden"] = df["date"].map(mid_golden).fillna(False)
    df["inr_stress"] = df["date"].map(inr_stress).fillna(False)
    df["tnx_stress"] = df["date"].map(tnx_stress).fillna(False)
    df["vix"] = df["date"].map(vix)

    df["_anom_fwd45"] = df.groupby("symbol")["is_unadjusted_anomaly"].transform(
        lambda s: s.rolling(46, min_periods=1).max().shift(-45).fillna(0)
    )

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

    def sim(mask_s: pd.Series, entry_mode: str = "gtt_high", atr_mult: float = 2.5, max_days: int = 40):
        idxs = np.where((base_mask & mask_s).values)[0]
        rows = []
        for idx in idxs:
            if idx + 2 >= n or sym_arr[idx] != sym_arr[idx + 1] or lock_arr[idx + 1]:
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
            else:
                continue

            sl = ent - atr_mult * atr_arr[idx]
            exit_px = None
            pending_exit = False
            for k in range(start_k, max_days + 1):
                if idx + k >= n or sym_arr[idx + k] != sym_arr[idx]:
                    exit_px = c_arr[idx + k - 1] * 0.995
                    break
                cl_k = c_arr[idx + k]
                locked_k = lock_arr[idx + k]
                if pending_exit:
                    if not locked_k:
                        exit_px = o_arr[idx + k] * 0.9975
                        break
                    continue
                if cl_k <= sl or (k >= 5 and cl_k < ema20_arr[idx + k]):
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
            rows.append((int(yr_arr[idx]), net_ret))
        rdf = pd.DataFrame(rows, columns=["yr", "ret"])
        return rdf

    def report_row(label: str, rdf: pd.DataFrame) -> dict:
        if rdf.empty:
            print(f"{label:48} | EMPTY")
            return {"label": label, "n": 0}
        yr_s = []
        pos_c = 0
        act = 0
        for y in range(2017, 2024):
            gy = rdf[rdf["yr"] == y]
            if len(gy) == 0:
                yr_s.append(f"{y}:0")
            else:
                act += 1
                m = float(gy["ret"].mean())
                if m > 0:
                    pos_c += 1
                yr_s.append(f"{y}:{m:+4.1f}%({len(gy)})")
        avg = float(rdf["ret"].mean())
        wr = float((rdf["ret"] > 0).mean() * 100.0)
        neg_s = abs(float(rdf.loc[rdf["ret"] <= 0, "ret"].sum()))
        pf = round(float(rdf.loc[rdf["ret"] > 0, "ret"].sum()) / neg_s, 2) if neg_s > 0 else 9.9
        print(f"{label:48} | N={len(rdf):6,} Avg={avg:+5.2f}% WR={wr:4.1f}% PF={pf:4.2f} ({pos_c}/{act}) | {' '.join(yr_s)}")
        return {"label": label, "n": len(rdf), "avg": round(avg, 2), "wr": round(wr, 1), "pf": pf, "pos_yrs": f"{pos_c}/{act}", "years": yr_s}

    # =========================================================================
    # PART 1: SINGLE-FEATURE ABLATION ON TOP OF CLEAN STAGE-2 + POS52W >= 0.85
    # =========================================================================
    s0 = df["stage2"] & (df["pos_52w"] >= 0.85)
    print("\n=== PART 1: SINGLE-FEATURE ABLATION ON STAGE-2 + POS_52W >= 0.85 (NO REGIME GATE YET) ===")
    ab_tests = [
        ("0. Base: Stage2 + Pos52W>=0.85 (GTT)", s0, "gtt_high"),
        ("1. + Low Extension (dist_ema20 <= 6%)", s0 & (df["dist_ema20"] <= 6.0), "gtt_high"),
        ("2. + RS 60D New High", s0 & df["rs_new_high"], "gtt_high"),
        ("3. + Real NSE Deliv% >= 50%", s0 & (df["deliv_pct"] >= 50.0), "gtt_high"),
        ("4. + Deliv Surge >= 1.3x (6/7 winner)", s0 & (df["deliv_surge"] >= 1.3), "gtt_high"),
        ("5. + Ticket Size Rel >= 1.15x (7/7 winner)", s0 & (df["ticket_rel"] >= 1.15), "gtt_high"),
        ("6. + Mid/Small Turn 2..75 Cr", s0 & df["avg_turn20"].between(2.0, 75.0), "gtt_high"),
        ("7. + Vol Asym >= 1.8", s0 & (df["vol_asym"] >= 1.8), "gtt_high"),
        ("8. + NATR14 3.0..7.0%", s0 & df["natr14"].between(3.0, 7.0), "gtt_high"),
        ("9. + Combo: RS_High + LowExt<=6 + VolAsym>=1.8", s0 & df["rs_new_high"] & (df["dist_ema20"] <= 6.0) & (df["vol_asym"] >= 1.8), "gtt_high"),
        ("10.+ Combo + Ticket>=1.15 + DelivSurge>=1.2", s0 & df["rs_new_high"] & (df["dist_ema20"] <= 7.0) & (df["vol_asym"] >= 1.8) & ((df["ticket_rel"] >= 1.15) | (df["deliv_surge"] >= 1.2)), "gtt_high"),
        ("11. Base + Late-Day Confirmation", s0, "late_day_conf"),
        ("12. Combo 9 + Late-Day Confirmation", s0 & df["rs_new_high"] & (df["dist_ema20"] <= 6.0) & (df["vol_asym"] >= 1.8), "late_day_conf"),
    ]
    part1_out = [report_row(lbl, sim(m, em)) for lbl, m, em in ab_tests]

    # =========================================================================
    # PART 2: CAN WE DETECT BEAR / CHOP YEARS EARLY? REGIME DETECTOR ABLATION
    # =========================================================================
    # Test regime filters on clean Turn 2..75 + VolAsym>=1.8 + Pos52W>=0.85 stock pool
    pool = df["stage2"] & (df["pos_52w"] >= 0.85) & df["avg_turn20"].between(2.0, 75.0) & (df["vol_asym"] >= 1.8) & (df["dist_ema20"] <= 8.0)

    # First show % of trading days active per year under each Regime Filter!
    regimes = {
        "R0_No_Regime_Filter": pd.Series(True, index=df.index),
        "R1_NIFTY_Above_50&200_EMA": df["nsei_b50"] & df["nsei_b200"],
        "R2_Midcap50_GoldenCross(50EMA>200EMA)": df["mid_golden"] & df["mid_b50"],
        "R3_Midcap50>200EMA_&_NIFTY>50EMA": df["mid_b200"] & df["nsei_b50"],
        "R4_FullNSE_Breadth200>=50%": df["b200"] >= 50.0,
        "R5_FullNSE_NH-NL_EMA10 > 0": df["nh_nl_ema10"] > 0.0,
        "R6_Macro_NoINR/TNX_Shock_+_Mid200": df["mid_b200"] & (~df["inr_stress"]) & (~df["tnx_stress"]),
        "R7_Regime_Composite(Mid50>200 & B200>=50 & NH>NL)": df["mid_golden"] & df["mid_b50"] & (df["b200"] >= 50.0) & (df["nh_nl_ema10"] > 0.0),
        "R8_Oversold_Breadth_Surge(B50<45 & +3%5d)": (df["b50"] < 45.0) & (df["b50_5d"] >= 3.0),
    }

    print("\n=== PART 2A: % OF TRADING DAYS EACH REGIME FILTER STAYS RISK-ON BY YEAR ===")
    day_df = df.drop_duplicates(subset=["date"]).set_index("date").sort_index()
    day_df = day_df[(day_df.index >= pd.Timestamp("2017-01-01")) & (day_df.index <= pd.Timestamp("2023-11-01"))]
    for rname, rmask in regimes.items():
        # map per date
        d_on = rmask.groupby(df["date"]).first().reindex(day_df.index).fillna(False)
        pcts = [f"{y}:{d_on[day_df.index.year == y].mean()*100:3.0f}%" for y in range(2017, 2024)]
        print(f"{rname:48} | {' '.join(pcts)}")

    print("\n=== PART 2B: REGIME IMPACT ON CLEAN STOCK POOL (GTT HIGH + 2.5x ATR CLOSE + 20EMA) ===")
    part2_out = [report_row(rname, sim(pool & rmask, "gtt_high")) for rname, rmask in regimes.items()]

    print("\n=== PART 2C: SAME TOP REGIMES WITH LATE-DAY CONFIRMATION ===")
    part2c_out = [
        report_row(f"{rname} + LateConf", sim(pool & regimes[rname], "late_day_conf"))
        for rname in ["R0_No_Regime_Filter", "R2_Midcap50_GoldenCross(50EMA>200EMA)", "R5_FullNSE_NH-NL_EMA10 > 0", "R7_Regime_Composite(Mid50>200 & B200>=50 & NH>NL)"]
    ]

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"ablation": part1_out, "regimes_gtt": part2_out, "regimes_late": part2c_out}, f, indent=2)
    print(f"\nSaved Phase 2D -> {OUT_JSON} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    run_phase2d()
