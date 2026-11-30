"""
Phase 2E: Leading vs Lagging Bear/Bull Detector + Strategy Archetype + Sector RS Ablation (2017 - 2023)
Strictly keeps 2024 - 2026 UNTOUCHED as final locked holdout.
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
OUT_JSON = os.path.join(LAKE_DIR, "phase2e_leading_regime_archetype.json")

SECTORS = [
    "^CNXAUTO",
    "^CNXENERGY",
    "^CNXFMCG",
    "^CNXINFRA",
    "^CNXIT",
    "^CNXMETAL",
    "^CNXPHARMA",
    "^CNXREALTY",
    "^NSEBANK",
]


def run_phase2e() -> None:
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
    mid100 = _bench("^NSMIDCP")
    mid50 = _bench("^NSEMDCP50")
    vix = _bench("^INDIAVIX")
    usdinr = _bench("INR=X")
    crude = _bench("CL=F")
    tnx = _bench("^TNX")

    # Align macro series onto NSE trading calendar
    cal = pd.DatetimeIndex(sorted(df["date"].unique()))
    nsei = nsei.reindex(cal).ffill()
    mid100 = mid100.reindex(cal).ffill()
    mid50 = mid50.reindex(cal).ffill()
    vix = vix.reindex(cal).ffill()
    usdinr = usdinr.reindex(cal).ffill()
    crude = crude.reindex(cal).ffill()
    tnx = tnx.reindex(cal).ffill()

    # Core index trends & leading ratio signals (strictly <= t)
    nsei_ema20 = nsei.ewm(span=20, adjust=False).mean()
    nsei_ema50 = nsei.ewm(span=50, adjust=False).mean()
    nsei_ema200 = nsei.ewm(span=200, adjust=False).mean()
    mid_ema20 = mid100.ewm(span=20, adjust=False).mean()
    mid_ema50 = mid100.ewm(span=50, adjust=False).mean()
    mid_ema200 = mid100.ewm(span=200, adjust=False).mean()

    mid_nifty_ratio = mid100 / nsei.replace(0, np.nan)
    mn_ema50 = mid_nifty_ratio.ewm(span=50, adjust=False).mean()
    mn_roc20 = (mid_nifty_ratio / mid_nifty_ratio.shift(20) - 1.0) * 100.0

    # VIX, Crude, INR shock signals
    vix_ema20 = vix.ewm(span=20, adjust=False).mean()
    vix_rising = (vix > 20.0) & (vix > vix_ema20 * 1.10)
    crude_shock = (crude / crude.shift(63) - 1.0) > 0.20
    inr_shock = (usdinr / usdinr.shift(63) - 1.0) > 0.025
    tnx_shock = (tnx / tnx.shift(63) - 1.0) > 0.20
    macro_shock_cnt = vix_rising.astype(int) + crude_shock.astype(int) + inr_shock.astype(int) + tnx_shock.astype(int)

    # Stock-level precomputations
    g = df.groupby("symbol", group_keys=False)
    o, h, l, c, v = df["adj_open"], df["adj_high"], df["adj_low"], df["adj_close"], df["adj_volume"]
    prev_c = g["adj_close"].shift(1)

    ema20 = g["adj_close"].transform(lambda s: s.ewm(span=20, adjust=False).mean())
    ema50 = g["adj_close"].transform(lambda s: s.ewm(span=50, adjust=False).mean())
    ema200 = g["adj_close"].transform(lambda s: s.ewm(span=200, adjust=False).mean())
    df["above_ema20"] = c > ema20
    df["above_ema50"] = c > ema50
    df["above_ema200"] = c > ema200
    df["stage2"] = (c > ema50) & (ema50 > ema200)

    h252 = g["adj_high"].transform(lambda s: s.rolling(252, min_periods=200).max())
    l252 = g["adj_low"].transform(lambda s: s.rolling(252, min_periods=200).min())
    h252_prev = g["adj_high"].transform(lambda s: s.shift(1).rolling(252, min_periods=200).max())
    l252_prev = g["adj_low"].transform(lambda s: s.shift(1).rolling(252, min_periods=200).min())
    df["is_nh52"] = h >= h252_prev
    df["is_nl52"] = l <= l252_prev

    # Market-wide Breadth across all liquid NSE EQ stocks
    liq_b = df[(df["close"] >= 15.0) & (df["turnover_cr"] >= 0.5)]
    b20 = liq_b.groupby("date")["above_ema20"].mean().reindex(cal) * 100.0
    b50 = liq_b.groupby("date")["above_ema50"].mean().reindex(cal) * 100.0
    b200 = liq_b.groupby("date")["above_ema200"].mean().reindex(cal) * 100.0
    nh_cnt = liq_b.groupby("date")["is_nh52"].sum().reindex(cal).fillna(0.0)
    nl_cnt = liq_b.groupby("date")["is_nl52"].sum().reindex(cal).fillna(0.0)
    nh_nl = (nh_cnt - nl_cnt) / (nh_cnt + nl_cnt + 1e-9)
    nh_nl_ema5 = nh_nl.ewm(span=5, adjust=False).mean()
    nh_nl_ema10 = nh_nl.ewm(span=10, adjust=False).mean()
    b50_ema10 = b50.ewm(span=10, adjust=False).mean()
    b50_10d = b50 - b50.shift(10)
    b200_20d = b200 - b200.shift(20)

    # Sector index breadth: how many of the 9 NSE sector indices are above 50EMA and beating NIFTY over 63d?
    sec_px = macro[macro["symbol"].isin(SECTORS)].pivot(index="date", columns="symbol", values="close").reindex(cal).ffill()
    sec_ema50 = sec_px.ewm(span=50, adjust=False).mean()
    sec_above50_pct = (sec_px > sec_ema50).mean(axis=1) * 100.0
    sec_ret63 = sec_px.pct_change(63) * 100.0
    nsei_ret63 = nsei.pct_change(63) * 100.0
    sec_is_leader = sec_px.gt(sec_ema50) & sec_ret63.sub(nsei_ret63, axis=0).gt(0.0)

    # Compute dynamic proxy sector for each stock using rolling 63d return correlation (strictly <= t)
    # Use stock close pivot for fast matrix dot product
    px_piv = df.pivot(index="date", columns="symbol", values="adj_close").reindex(cal)
    stk_ret1 = px_piv.pct_change()
    sec_ret1 = sec_px.pct_change()
    # Rolling 63d correlation approximated via rolling standardized covariance
    stk_mean = stk_ret1.rolling(63, min_periods=40).mean()
    stk_std = stk_ret1.rolling(63, min_periods=40).std().replace(0, np.nan)
    sec_mean = sec_ret1.rolling(63, min_periods=40).mean()
    sec_std = sec_ret1.rolling(63, min_periods=40).std().replace(0, np.nan)

    best_corr = pd.DataFrame(-9.0, index=cal, columns=px_piv.columns)
    best_sec_ok = pd.DataFrame(False, index=cal, columns=px_piv.columns)
    for sec in SECTORS:
        s_z = (sec_ret1[sec] - sec_mean[sec]) / sec_std[sec]
        # cov(stk, sec) = mean(stk*sec) - mean(stk)*mean(sec) -> corr = cov / (stk_std * sec_std)
        cov = stk_ret1.mul(sec_ret1[sec], axis=0).rolling(63, min_periods=40).mean() - stk_mean.mul(sec_mean[sec], axis=0)
        corr = cov.div(stk_std.mul(sec_std[sec], axis=0))
        mask_better = corr > best_corr
        best_corr = best_corr.where(~mask_better, corr)
        sec_flag = sec_is_leader[sec]
        best_sec_ok = best_sec_ok.where(~mask_better, best_sec_ok.apply(lambda col: sec_flag, axis=0))

    # Map proxy sector strength back onto long df cleanly via MultiIndex stack
    sec_ok_long = best_sec_ok.stack().rename("proxy_sec_leader")
    sec_ok_long.index.names = ["date", "symbol"]
    df = df.merge(sec_ok_long.reset_index(), on=["date", "symbol"], how="left")
    df["proxy_sec_leader"] = df["proxy_sec_leader"].fillna(False)

    # Stock technical & institutional Bhavcopy features <= t
    ret_1d = g["adj_close"].pct_change(1) * 100.0
    ret_5d = g["adj_close"].pct_change(5) * 100.0
    ret_63d = g["adj_close"].pct_change(63) * 100.0
    ret_126d = g["adj_close"].pct_change(126) * 100.0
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
    atr5 = df.groupby("symbol")["_tr"].transform(lambda s: s.rolling(5).mean())
    atr14 = df.groupby("symbol")["_tr"].transform(lambda s: s.rolling(14).mean())
    atr20 = df.groupby("symbol")["_tr"].transform(lambda s: s.rolling(20).mean())
    natr14 = atr14 / c * 100.0
    vcr = atr5 / atr20.replace(0, np.nan)

    df["_deliv_cr"] = df["turnover_cr"] * (df["deliv_pct"] / 100.0)
    deliv_surge = df["_deliv_cr"] / df.groupby("symbol")["_deliv_cr"].transform(lambda s: s.rolling(20, min_periods=10).mean()).replace(0, np.nan)
    df["_ticket_rs"] = np.where(df["trades"] > 0, (df["turnover_cr"] * 1e7) / df["trades"], np.nan)
    ticket_rel = df["_ticket_rs"] / df.groupby("symbol")["_ticket_rs"].transform(lambda s: s.rolling(20, min_periods=10).mean()).replace(0, np.nan)

    avg_turn20 = g["turnover_cr"].transform(lambda s: s.rolling(20).mean())
    pos_52w = (c - l252) / (h252 - l252).replace(0, np.nan)
    dist_ema20 = (c / ema20 - 1.0) * 100.0
    dist_ema50 = (c / ema50 - 1.0) * 100.0

    # Prior 3-day volume dryup for VCP pullback
    v_prev3 = df.groupby("symbol")["adj_volume"].transform(lambda s: s.shift(1).rolling(3).mean())
    dryup = (v_prev3 / avg_v20.replace(0, np.nan)) <= 0.85

    df["avg_turn20"] = avg_turn20
    df["ret_1d"] = ret_1d
    df["ret_5d"] = ret_5d
    df["ret_63d"] = ret_63d
    df["ret_126d"] = ret_126d
    df["clv"] = clv
    df["rvol"] = rvol
    df["vol_asym"] = vol_asym
    df["atr14"] = atr14
    df["natr14"] = natr14
    df["vcr"] = vcr
    df["deliv_surge"] = deliv_surge
    df["ticket_rel"] = ticket_rel
    df["pos_52w"] = pos_52w
    df["dist_ema20"] = dist_ema20
    df["dist_ema50"] = dist_ema50
    df["ema20"] = ema20
    df["dryup"] = dryup
    df["year"] = df["date"].dt.year

    # Build day-level regime table (zero lookahead)
    reg_df = pd.DataFrame(index=cal)
    reg_df["year"] = reg_df.index.year
    reg_df["nsei_gt_50"] = nsei > nsei_ema50
    reg_df["nsei_gt_200"] = nsei > nsei_ema200
    reg_df["mid_gt_20"] = mid100 > mid_ema20
    reg_df["mid_gt_50"] = mid100 > mid_ema50
    reg_df["mid_gt_200"] = mid100 > mid_ema200
    reg_df["mn_ratio_gt_50"] = mid_nifty_ratio > mn_ema50
    reg_df["mn_roc20_pos"] = mn_roc20 > 0.0
    reg_df["b20"] = b20
    reg_df["b50"] = b50
    reg_df["b200"] = b200
    reg_df["b50_10d"] = b50_10d
    reg_df["b200_20d"] = b200_20d
    reg_df["nh_nl_ema5"] = nh_nl_ema5
    reg_df["nh_nl_ema10"] = nh_nl_ema10
    reg_df["sec_above50_pct"] = sec_above50_pct
    reg_df["vix"] = vix
    reg_df["vix_rising"] = vix_rising
    reg_df["macro_shock_cnt"] = macro_shock_cnt
    # Leading Divergence Warning: NIFTY above 50EMA, YET Breadth50 < 45% OR Mid/Nifty breaking 50EMA with negative 20d slope!
    reg_df["stealth_bear_warn"] = ((mid_nifty_ratio < mn_ema50) & (mn_roc20 < -1.5)) | ((b50 < 45.0) & (b50_10d < -3.0))
    reg_df["early_bull_thrust"] = (b50 > b50_ema10) & ((b50_10d >= 6.0) | (nh_nl_ema5 > 0.05)) & (mid100 > mid_ema20)
    reg_df["clean_bull"] = (b200 >= 50.0) & (mid100 > mid_ema50) & (sec_above50_pct >= 55.0) & (~reg_df["stealth_bear_warn"])

    for col in reg_df.columns:
        df[f"reg_{col}"] = df["date"].map(reg_df[col])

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
    date_arr = df["date"].values
    yr_arr = df["year"].values
    o_arr = df["adj_open"].values
    h_arr = df["adj_high"].values
    l_arr = df["adj_low"].values
    c_arr = df["adj_close"].values
    atr_arr = df["atr14"].values
    ema20_arr = df["ema20"].values
    lock_arr = df["is_circuit_locked"].values
    n = len(df)

    def sim(mask_s: pd.Series, entry_mode: str = "gtt_high", atr_mult: float = 2.5, max_days: int = 40) -> pd.DataFrame:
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
            elif entry_mode == "t1_open":
                if o_arr[idx + 1] > c_arr[idx] * 1.04:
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
            rows.append((date_arr[idx], int(yr_arr[idx]), net_ret))
        return pd.DataFrame(rows, columns=["date", "yr", "ret"])

    def summarize(label: str, rdf: pd.DataFrame) -> dict:
        if rdf.empty:
            print(f"{label:52} | EMPTY")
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
        print(f"{label:52} | N={len(rdf):6,} Avg={avg:+5.2f}% WR={wr:4.1f}% PF={pf:4.2f} ({pos_c}/{act}) | {' '.join(yr_s)}")
        return {"label": label, "n": len(rdf), "avg": round(avg, 2), "wr": round(wr, 1), "pf": pf, "pos_yrs": f"{pos_c}/{act}", "years": yr_s}

    # =========================================================================
    # PART 1: LEADING VS LAGGING REGIME INDICATORS (2017 - 2023)
    # =========================================================================
    print("\n=== PART 1A: LEADING INDICATORS % ACTIVE DAYS BY YEAR (2017-2023) ===")
    reg_checks = [
        ("L1_Mid100 > EMA50 (Classic Midcap Trend)", reg_df["mid_gt_50"]),
        ("L2_Mid/Nifty Ratio > EMA50 (Small/Mid Lead)", reg_df["mn_ratio_gt_50"]),
        ("L3_SecAbove50EMA >= 55% (Broad Sector Bull)", reg_df["sec_above50_pct"] >= 55.0),
        ("L4_Breadth50 >= 50% (Short-Term Breadth)", reg_df["b50"] >= 50.0),
        ("L5_Stealth_Bear_Warn (Div / Early Crack)", reg_df["stealth_bear_warn"]),
        ("L6_Clean_Bull (B200>=50 & Mid50 & Sec55 & ~Warn)", reg_df["clean_bull"]),
        ("L7_Clean_Bull OR Early_Bull_Thrust", reg_df["clean_bull"] | reg_df["early_bull_thrust"]),
        ("L8_No_Macro_Shock (shock_cnt == 0)", reg_df["macro_shock_cnt"] == 0),
        ("L9_VIX <= 18 (Low Volatility Regime)", reg_df["vix"] <= 18.0),
    ]
    rsub = reg_df[(reg_df.index >= pd.Timestamp("2017-01-01")) & (reg_df.index <= pd.Timestamp("2023-11-01"))]
    part1a = {}
    for rname, rser in reg_checks:
        s = rser.loc[rsub.index]
        pcts = [f"{y}:{int(round(s[rsub['year']==y].mean()*100)):3d}%" for y in range(2017, 2024)]
        print(f"{rname:52} | {' '.join(pcts)}")
        part1a[rname] = pcts

    # Test regime filters on Best Single-Factor Pool from Phase 2D: Stage2 + Pos52W>=0.85 + Deliv%>=50 + Turn 2..75
    pool_core = df["stage2"] & (df["pos_52w"] >= 0.85) & (df["deliv_pct"] >= 50.0) & df["avg_turn20"].between(2.0, 75.0)
    print("\n=== PART 1B: LEADING REGIME IMPACT ON STRONG POOL (Stage2+Pos52W>=.85+Deliv>=50+Turn2..75) ===")
    part1b = []
    part1b.append(summarize("R0_No_Regime_Filter (GTT)", sim(pool_core, "gtt_high")))
    part1b.append(summarize("R1_Mid100 > EMA50 (GTT)", sim(pool_core & reg_df["mid_gt_50"].reindex(df["date"]).values, "gtt_high")))
    part1b.append(summarize("R2_Mid/Nifty > EMA50 (GTT)", sim(pool_core & df["reg_mn_ratio_gt_50"], "gtt_high")))
    part1b.append(summarize("R3_SecAbove50 >= 55% (GTT)", sim(pool_core & (df["reg_sec_above50_pct"] >= 55.0), "gtt_high")))
    part1b.append(summarize("R4_Breadth50 >= 50% (GTT)", sim(pool_core & (df["reg_b50"] >= 50.0), "gtt_high")))
    part1b.append(summarize("R5_~Stealth_Bear_Warn (GTT)", sim(pool_core & (~df["reg_stealth_bear_warn"]), "gtt_high")))
    part1b.append(summarize("R6_Clean_Bull (GTT)", sim(pool_core & df["reg_clean_bull"], "gtt_high")))
    part1b.append(summarize("R7_CleanBull_OR_EarlyThrust (GTT)", sim(pool_core & (df["reg_clean_bull"] | df["reg_early_bull_thrust"]), "gtt_high")))
    part1b.append(summarize("R8_CleanBull_OR_Thrust + NoMacroShock (GTT)", sim(pool_core & (df["reg_clean_bull"] | df["reg_early_bull_thrust"]) & (df["reg_macro_shock_cnt"] == 0), "gtt_high")))
    part1b.append(summarize("R9_CleanBull_OR_Thrust + LateDayConf", sim(pool_core & (df["reg_clean_bull"] | df["reg_early_bull_thrust"]), "late_day_conf")))

    # Check forward 40d market environment by Stealth Bear Warn vs Clean Bull!
    # Also check how many days BEFORE 2018-02-01, 2020-02-20, 2022-01-17 Stealth_Bear_Warn / Clean_Bull turned OFF!
    milestones = {
        "2018_Crash": ("2018-01-01", "2018-04-30"),
        "2020_COVID": ("2020-01-15", "2020-04-15"),
        "2022_Bear": ("2021-10-15", "2022-07-31"),
        "2023_BullStart": ("2023-03-01", "2023-06-30"),
    }
    print("\n=== PART 1C: EXACT TURNING-POINT DATES FOR LEADING VS LAGGING SIGNALS ===")
    turning = {}
    for mname, (d1, d2) in milestones.items():
        w = reg_df.loc[d1:d2]
        first_warn = w.index[w["stealth_bear_warn"]].min() if w["stealth_bear_warn"].any() else None
        first_mid20 = w.index[~w["mid_gt_20"]].min() if (~w["mid_gt_20"]).any() else None
        first_mid50 = w.index[~w["mid_gt_50"]].min() if (~w["mid_gt_50"]).any() else None
        first_b50_off = w.index[w["b50"] < 50.0].min() if (w["b50"] < 50.0).any() else None
        first_sec_off = w.index[w["sec_above50_pct"] < 55.0].min() if (w["sec_above50_pct"] < 55.0).any() else None
        first_bull_on = w.index[w["clean_bull"] | w["early_bull_thrust"]].min() if (w["clean_bull"] | w["early_bull_thrust"]).any() else None
        info = {
            "stealth_warn_on": str(first_warn.date()) if pd.notna(first_warn) else None,
            "mid_lt_20ema": str(first_mid20.date()) if pd.notna(first_mid20) else None,
            "b50_lt_50pct": str(first_b50_off.date()) if pd.notna(first_b50_off) else None,
            "sec_lt_55pct": str(first_sec_off.date()) if pd.notna(first_sec_off) else None,
            "mid_lt_50ema": str(first_mid50.date()) if pd.notna(first_mid50) else None,
            "bull_or_thrust_on": str(first_bull_on.date()) if pd.notna(first_bull_on) else None,
        }
        print(f"{mname:16} | {info}")
        turning[mname] = info

    # =========================================================================
    # PART 2: SETUP ARCHETYPE & SECTOR OVERLAY ABLATION
    # =========================================================================
    print("\n=== PART 2: STRATEGY ARCHETYPE + SECTOR RS ABLATION (2017 - 2023) ===")
    arch_a = df["stage2"] & (df["pos_52w"] >= 0.85) & (df["deliv_pct"] >= 50.0) & df["avg_turn20"].between(2.0, 75.0)
    arch_a_sec = arch_a & df["proxy_sec_leader"]

    arch_b_ep = (
        (df["ret_1d"] >= 4.5)
        & (df["clv"] >= 0.65)
        & (df["rvol"] >= 2.5)
        & (df["deliv_pct"] >= 40.0)
        & (df["ticket_rel"] >= 1.15)
        & df["above_ema50"]
        & df["avg_turn20"].between(2.0, 100.0)
    )
    arch_b_ep_high = arch_b_ep & (df["pos_52w"] >= 0.70)

    arch_c_vcp = (
        df["stage2"]
        & (df["pos_52w"] >= 0.75)
        & df["dist_ema20"].between(-1.0, 4.5)
        & (df["vcr"] <= 0.80)
        & df["dryup"]
        & (df["deliv_pct"] >= 45.0)
        & (df["ret_1d"] > 0.0)
        & (df["clv"] >= 0.60)
        & df["avg_turn20"].between(2.0, 75.0)
    )

    arch_d_wash = (
        df["above_ema200"]
        & (df["ret_126d"] >= 15.0)
        & df["dist_ema50"].between(-5.0, 4.0)
        & (df["reg_b50"] < 45.0)
        & (df["ret_1d"] >= 2.0)
        & (df["clv"] >= 0.70)
        & (df["deliv_pct"] >= 50.0)
        & df["avg_turn20"].between(2.0, 100.0)
    )

    arch_e_inst = (
        df["above_ema50"]
        & (df["deliv_pct"] >= 55.0)
        & (df["deliv_surge"] >= 1.5)
        & (df["ticket_rel"] >= 1.25)
        & (df["vol_asym"] >= 1.8)
        & (df["ret_1d"] >= 1.5)
        & (df["clv"] >= 0.65)
        & df["avg_turn20"].between(2.0, 75.0)
    )

    part2 = []
    tests = [
        ("A1. Stage2+Pos85+Deliv50 (GTT)", arch_a, "gtt_high"),
        ("A2. A1 + Proxy Sector Leader (GTT)", arch_a_sec, "gtt_high"),
        ("A3. A1 + Proxy Sector Leader (LateDayConf)", arch_a_sec, "late_day_conf"),
        ("B1. EP Shock (Ret>=4.5+RVOL2.5+Deliv40+Tkt) t1_open", arch_b_ep, "t1_open"),
        ("B2. EP Shock + Pos52W>=0.70 (t1_open)", arch_b_ep_high, "t1_open"),
        ("B3. EP Shock + Pos52W>=0.70 (GTT High)", arch_b_ep_high, "gtt_high"),
        ("B4. EP Shock + Pos52W>=0.70 (LateDayConf)", arch_b_ep_high, "late_day_conf"),
        ("C1. VCP Tight 20EMA Bounce + Dryup (GTT High)", arch_c_vcp, "gtt_high"),
        ("C2. VCP Tight 20EMA Bounce + Dryup (LateDayConf)", arch_c_vcp, "late_day_conf"),
        ("C3. C1 + Proxy Sector Leader (GTT High)", arch_c_vcp & df["proxy_sec_leader"], "gtt_high"),
        ("D1. Oversold Leader Reclaim B50<45 (t1_open)", arch_d_wash, "t1_open"),
        ("D2. Oversold Leader Reclaim B50<45 (GTT High)", arch_d_wash, "gtt_high"),
        ("E1. Pure Institutional Deliv+Ticket+VolAsym (GTT)", arch_e_inst, "gtt_high"),
        ("E2. Pure Institutional Deliv+Ticket (LateDayConf)", arch_e_inst, "late_day_conf"),
    ]
    for lbl, m, em in tests:
        part2.append(summarize(lbl, sim(m, em)))

    out = {"part1a_pct_days": part1a, "part1b_regimes": part1b, "part1c_turning": turning, "part2_archetypes": part2}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Phase 2E -> {OUT_JSON} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    run_phase2e()
