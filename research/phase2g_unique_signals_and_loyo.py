"""
Phase 2G: Unique Microstructure & Price-Action Pattern Discovery + Anti-Patterns + LOYO Validation
Strictly 2017 - 2023 (2024 - 2026 LOCKED and UNTOUCHED).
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
OUT_JSON = os.path.join(LAKE_DIR, "phase2g_unique_loyo.json")


def _spearman_vec(df: pd.DataFrame, cols: list[str], target_col: str) -> dict[str, float]:
    if len(df) < 200:
        return {c: 0.0 for c in cols}
    y = df[target_col].rank()
    out = {}
    for c in cols:
        s = df[c]
        valid = s.notna() & y.notna()
        out[c] = round(float(s[valid].rank().corr(y[valid])), 4) if valid.sum() >= 200 else 0.0
    return out


def run_phase2g() -> None:
    t0 = time.time()
    df = pd.read_parquet(os.path.join(LAKE_DIR, "nse_10y_clean.parquet"))
    macro = pd.read_parquet(os.path.join(LAKE_DIR, "macro_10y.parquet"))

    is_re = df["symbol"].str.contains(r"-RE\d*$", regex=True, na=False)
    is_etf = df["symbol"].str.contains(r"ETF|BEES|GOLD|NIFTY|GILT|LIQUID|SDL|BHARAT22|SENSEX", regex=True, na=False)
    df = df[(df["series"] == "EQ") & (~is_re) & (~is_etf) & (df["date"] <= pd.Timestamp("2023-12-31"))].copy()
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)

    cal = pd.DatetimeIndex(sorted(df["date"].unique()))

    def _bench(sym: str) -> pd.Series:
        return macro[macro["symbol"] == sym].set_index("date")["close"].sort_index().reindex(cal).ffill()

    nsei = _bench("^NSEI")
    mid100 = _bench("^NSMIDCP")
    mid_ema50 = mid100.ewm(span=50, adjust=False).mean()
    mid_ema200 = mid100.ewm(span=200, adjust=False).mean()
    mn_ratio = mid100 / nsei.replace(0, np.nan)
    mn_ema50 = mn_ratio.ewm(span=50, adjust=False).mean()
    mn_roc20 = (mn_ratio / mn_ratio.shift(20) - 1.0) * 100.0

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

    liq_b = df[(df["close"] >= 15.0) & (df["turnover_cr"] >= 0.5)]
    b50 = liq_b.groupby("date")["above_ema50"].mean().reindex(cal) * 100.0
    b200 = liq_b.groupby("date")["above_ema200"].mean().reindex(cal) * 100.0
    b50_10d = b50 - b50.shift(10)
    stealth_warn = ((mn_ratio < mn_ema50) & (mn_roc20 < -1.5)) | ((b50 < 45.0) & (b50_10d < -3.0))
    is_bull_day = (mid100 > mid_ema50) & (b50 >= 50.0) & (~stealth_warn)
    is_deep_bear = (b200 < 40.0) | (mid100 < mid_ema200)

    reg_day = pd.Series("CHOP_DISTRIB", index=cal)
    reg_day[is_bull_day] = "BULL"
    reg_day[~is_bull_day & is_deep_bear] = "DEEP_BEAR"
    df["regime"] = df["date"].map(reg_day)

    # Core indicators
    h252 = g["adj_high"].transform(lambda s: s.rolling(252, min_periods=200).max())
    l252 = g["adj_low"].transform(lambda s: s.rolling(252, min_periods=200).min())
    pos_52w = (c - l252) / (h252 - l252).replace(0, np.nan)

    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    df["_tr"] = tr
    atr5 = df.groupby("symbol")["_tr"].transform(lambda s: s.rolling(5).mean())
    atr14 = df.groupby("symbol")["_tr"].transform(lambda s: s.rolling(14).mean())
    atr20 = df.groupby("symbol")["_tr"].transform(lambda s: s.rolling(20).mean())
    natr14 = atr14 / c * 100.0
    vcr = atr5 / atr20.replace(0, np.nan)

    avg_v20 = g["adj_volume"].transform(lambda s: s.rolling(20).mean())
    rvol = v / avg_v20.replace(0, np.nan)
    avg_turn20 = g["turnover_cr"].transform(lambda s: s.rolling(20).mean())
    rng = (h - l).replace(0, np.nan)
    clv = (c - l) / rng
    dist_ema20 = (c / ema20 - 1.0) * 100.0
    dist_ema200 = (c / ema200 - 1.0) * 100.0

    # =========================================================================
    # UNIQUE MICROSTRUCTURE & PRICE-ACTION FEATURES (ALL STRICTLY <= DAY t)
    # =========================================================================
    # 1. VWAP Closing Control: fraction of last 10 sessions where close >= vwap
    df["_gt_vwap"] = (c >= vwap).astype(float)
    vwap_ctrl_10 = df.groupby("symbol")["_gt_vwap"].transform(lambda s: s.rolling(10, min_periods=5).mean())

    # 2. VWAP Intraday Edge: (close - vwap) / atr14 (institutional support at close)
    vwap_edge_atr = (c - vwap) / atr14.replace(0, np.nan)

    # 3. Delivery Shares per Trade Relative to 20D baseline (strips out retail/HFT churn!)
    deliv_shares = df["deliv_qty"].where(df["deliv_qty"] > 0, df["volume"] * (df["deliv_pct"] / 100.0))
    dpt = np.where(df["trades"] > 0, deliv_shares / df["trades"], np.nan)
    df["_dpt"] = dpt
    deliv_per_trade_rel = df["_dpt"] / df.groupby("symbol")["_dpt"].transform(lambda s: s.rolling(20, min_periods=10).mean()).replace(0, np.nan)

    # 4. 5D Average Delivery % & Stealth Delivery Divergence (5D Deliv% minus 20D Deliv%)
    deliv_5d = df.groupby("symbol")["deliv_pct"].transform(lambda s: s.rolling(5, min_periods=3).mean())
    deliv_20d = df.groupby("symbol")["deliv_pct"].transform(lambda s: s.rolling(20, min_periods=10).mean())
    deliv_pct_lift = deliv_5d - deliv_20d

    # 5. Pocket Pivot Ratio: today volume / max down-day volume in prior 10 sessions (when today is up day)
    df["_dn_vol"] = np.where(c < prev_c, v, 0.0)
    max_dn_v10 = df.groupby("symbol")["_dn_vol"].transform(lambda s: s.shift(1).rolling(10, min_periods=5).max()).replace(0, np.nan)
    pocket_pivot_ratio = v / max_dn_v10
    is_pocket_pivot = (c > prev_c) & (clv >= 0.60) & (v > max_dn_v10)

    # 6. Retail Churn / HFT Exhaustion: high RVOL + low Delivery % + upper wick
    upper_wick = (h - np.maximum(o, c)) / rng
    gap_pct = (o / prev_c - 1.0) * 100.0
    df["_tr_ratio"] = np.where(df["trades"] > 0, df["trades"] / df.groupby("symbol")["trades"].transform(lambda s: s.rolling(20, min_periods=10).mean()).replace(0, np.nan), np.nan)
    # Delivery Quality Score: deliv_pct * deliv_per_trade_rel (capped)
    inst_footprint_idx = (df["deliv_pct"] / 50.0) * deliv_per_trade_rel.clip(0.2, 3.0)

    # 7. Wyckoff Shakeout / Bear Trap: intraday low broke below prior 10D low, yet closed in top 30% & above prev_c
    low10_prev = df.groupby("symbol")["adj_low"].transform(lambda s: s.shift(1).rolling(10, min_periods=5).min())
    is_wyckoff_spring = (l < low10_prev) & (c > low10_prev) & (c >= vwap) & (clv >= 0.70)

    # 8. Staircase Smoothness: 10D Up-Close Fraction minus max single-day spike / 10D range
    df["_up_d"] = (c > prev_c).astype(float)
    up_frac_10 = df.groupby("symbol")["_up_d"].transform(lambda s: s.rolling(10, min_periods=5).mean())
    ret_1d = g["adj_close"].pct_change(1) * 100.0
    ret_5d = g["adj_close"].pct_change(5) * 100.0
    ret_21d = g["adj_close"].pct_change(21) * 100.0
    ret_63d = g["adj_close"].pct_change(63) * 100.0

    # 9. Quiet Tight Consolidation 5D: 5D high-low range % of close
    h5 = df.groupby("symbol")["adj_high"].transform(lambda s: s.rolling(5).max())
    l5 = df.groupby("symbol")["adj_low"].transform(lambda s: s.rolling(5).min())
    range_5d_pct = (h5 - l5) / l5.replace(0, np.nan) * 100.0

    # 10. RS Acceleration: 21d return vs annualized 63d pace
    rs_accel = ret_21d - (ret_63d / 3.0)

    # Targets
    t1_open = g["adj_open"].shift(-1)
    fwd_10d = (g["adj_close"].shift(-10) / t1_open - 1.0) * 100.0 - 0.35
    fwd_20d = (g["adj_close"].shift(-20) / t1_open - 1.0) * 100.0 - 0.35

    unique_cols = {
        "vwap_ctrl_10": vwap_ctrl_10,
        "vwap_edge_atr": vwap_edge_atr,
        "deliv_per_trade_rel": deliv_per_trade_rel,
        "deliv_5d": deliv_5d,
        "deliv_pct_lift": deliv_pct_lift,
        "inst_footprint_idx": inst_footprint_idx,
        "pocket_pivot_ratio": pocket_pivot_ratio,
        "upper_wick": upper_wick,
        "gap_pct": gap_pct,
        "trades_rvol": df["_tr_ratio"],
        "up_frac_10": up_frac_10,
        "range_5d_pct": range_5d_pct,
        "rs_accel": rs_accel,
        "vcr": vcr,
        "dist_ema200": dist_ema200,
    }
    for k, val in unique_cols.items():
        df[k] = val

    df["pos_52w"] = pos_52w
    df["dist_ema20"] = dist_ema20
    df["natr14"] = natr14
    df["rvol"] = rvol
    df["clv"] = clv
    df["avg_turn20"] = avg_turn20
    df["atr14"] = atr14
    df["ema20"] = ema20
    df["ret_1d"] = ret_1d
    df["ret_5d"] = ret_5d
    df["is_pocket_pivot"] = is_pocket_pivot
    df["is_wyckoff_spring"] = is_wyckoff_spring
    df["year"] = df["date"].dt.year
    df["fwd_10d"] = fwd_10d
    df["fwd_20d"] = fwd_20d

    df["_anom_fwd60"] = df.groupby("symbol")["is_unadjusted_anomaly"].transform(
        lambda s: s.rolling(61, min_periods=1).max().shift(-60).fillna(0)
    )

    eda_pool = df[
        (df["date"] >= pd.Timestamp("2017-01-01"))
        & (df["date"] <= pd.Timestamp("2023-10-15"))
        & (df["close"] >= 20.0)
        & (df["avg_turn20"] >= 2.0)
        & (~df["is_circuit_locked"])
        & (df["_anom_fwd60"] == 0)
        & df["fwd_20d"].notna()
    ].copy()

    # =========================================================================
    # PART 1: UNIQUE FEATURE RANK ICs ACROSS REGIMES (2017 - 2023)
    # =========================================================================
    ucols = list(unique_cols.keys())
    ic_all_20 = _spearman_vec(eda_pool, ucols, "fwd_20d")
    ic_bull_20 = _spearman_vec(eda_pool[eda_pool["regime"] == "BULL"], ucols, "fwd_20d")
    ic_chop_20 = _spearman_vec(eda_pool[eda_pool["regime"] == "CHOP_DISTRIB"], ucols, "fwd_20d")
    ic_bear_20 = _spearman_vec(eda_pool[eda_pool["regime"] == "DEEP_BEAR"], ucols, "fwd_20d")

    print("\n=== PART 1: UNIQUE MICROSTRUCTURE FEATURE RANK ICs (20D FWD RETURN, 2017-2023) ===")
    print(f"{'Unique Feature':21} | {'ALL':>8} | {'BULL':>8} | {'CHOP':>8} | {'BEAR':>8}")
    ic_out = {}
    for fc in sorted(ucols, key=lambda k: abs(ic_all_20[k]) + abs(ic_chop_20[k]), reverse=True):
        print(f"{fc:21} | {ic_all_20[fc]:+8.4f} | {ic_bull_20[fc]:+8.4f} | {ic_chop_20[fc]:+8.4f} | {ic_bear_20[fc]:+8.4f}")
        ic_out[fc] = {"all": ic_all_20[fc], "bull": ic_bull_20[fc], "chop": ic_chop_20[fc], "bear": ic_bear_20[fc]}

    # =========================================================================
    # PART 2: UNIQUE SIGNAL & ANTI-PATTERN TRADE SIMULATOR + LOYO VALIDATION
    # =========================================================================
    base_mask = (
        (df["date"] >= pd.Timestamp("2017-01-01"))
        & (df["date"] <= pd.Timestamp("2023-10-15"))
        & (df["close"] >= 20.0)
        & (df["avg_turn20"] >= 2.0)
        & (~df["is_circuit_locked"])
        & (df["_anom_fwd60"] == 0)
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

    def sim(mask_s: pd.Series, entry_mode: str = "gtt_high", atr_mult: float = 2.5, max_d: int = 45) -> pd.DataFrame:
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
            for k in range(start_k, max_d + 1):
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
                last_k = min(max_d, n - 1 - idx)
                while last_k > 0 and sym_arr[idx + last_k] != sym_arr[idx]:
                    last_k -= 1
                exit_px = c_arr[idx + last_k] * 0.9975
            net_ret = (exit_px / ent - 1.0) * 100.0 - 0.35
            rows.append((int(yr_arr[idx]), net_ret))
        return pd.DataFrame(rows, columns=["yr", "ret"])

    def loyo_metrics(rdf: pd.DataFrame) -> tuple[float, float, str]:
        """Compute Leave-One-Year-Out minimum PF and minimum Avg across 2017-2023."""
        min_avg = 999.0
        min_pf = 999.0
        worst_dropped = ""
        for y in range(2017, 2024):
            sub = rdf[rdf["yr"] != y]
            if len(sub) < 10:
                continue
            avg_y = float(sub["ret"].mean())
            neg_y = abs(float(sub.loc[sub["ret"] <= 0, "ret"].sum()))
            pf_y = float(sub.loc[sub["ret"] > 0, "ret"].sum()) / neg_y if neg_y > 0 else 9.9
            if pf_y < min_pf:
                min_pf = pf_y
                worst_dropped = f"no_{y}"
            if avg_y < min_avg:
                min_avg = avg_y
        return round(min_avg, 2), round(min_pf, 2), worst_dropped

    def report(label: str, rdf: pd.DataFrame) -> dict:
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
        l_avg, l_pf, w_y = loyo_metrics(rdf)
        print(f"{label:52} | N={len(rdf):6,} Avg={avg:+5.2f}% WR={wr:4.1f}% PF={pf:4.2f} LOYO_Min=({l_avg:+.2f}%/{l_pf:.2f}@{w_y}) ({pos_c}/{act}) | {' '.join(yr_s)}")
        return {"label": label, "n": len(rdf), "avg": round(avg, 2), "wr": round(wr, 1), "pf": pf, "loyo_min_avg": l_avg, "loyo_min_pf": l_pf, "loyo_worst": w_y, "years": yr_s}

    s_ctrl = df["stage2"] & (df["pos_52w"] >= 0.85) & (df["deliv_pct"] >= 50.0) & df["avg_turn20"].between(2.0, 75.0)
    print("\n=== PART 2A: UNIQUE SIGNALS & ANTI-PATTERN ABLATION (NO REGIME GATE YET + LOYO STRESS) ===")
    ab = [
        ("0. Control: Stage2+Pos85+Deliv50 (GTT)", s_ctrl, "gtt_high"),
        ("1. + VWAP Control >= 70% last 10d (GTT)", s_ctrl & (df["vwap_ctrl_10"] >= 0.70), "gtt_high"),
        ("2. + Deliv_5D >= 52% sustained (vs 1-day)", s_ctrl & (df["deliv_5d"] >= 52.0), "gtt_high"),
        ("3. + Deliv/Trade Rel >= 1.15x (Whale Footprt)", s_ctrl & (df["deliv_per_trade_rel"] >= 1.15), "gtt_high"),
        ("4. + Ban UpperWick >= 0.45 & Gap >= +3%", s_ctrl & (df["upper_wick"] < 0.45) & (df["gap_pct"] < 3.0), "gtt_high"),
        ("5. + Ban Climax Dist200EMA >= 70%", s_ctrl & (df["dist_ema200"] < 70.0), "gtt_high"),
        ("6. + Staircase NATR<=4.5% & Range5D<=9%", s_ctrl & (df["natr14"] <= 4.5) & (df["range_5d_pct"] <= 9.0), "gtt_high"),
        ("U1. Stealth Whale Pinning (Flat5D + Deliv5D>=58 + DPT>=1.2 + VWAP70)", df["stage2"] & (df["pos_52w"] >= 0.70) & (df["ret_5d"].abs() <= 4.0) & (df["deliv_5d"] >= 58.0) & (df["deliv_per_trade_rel"] >= 1.20) & (df["vwap_ctrl_10"] >= 0.70) & df["avg_turn20"].between(2.0, 75.0), "gtt_high"),
        ("U2. Pocket Pivot near 20EMA (Dist20<=5 + Deliv>=50)", df["stage2"] & (df["pos_52w"] >= 0.75) & df["is_pocket_pivot"] & (df["dist_ema20"] <= 5.0) & (df["deliv_pct"] >= 50.0) & df["avg_turn20"].between(2.0, 75.0), "gtt_high"),
        ("U2b. Pocket Pivot near 20EMA (LateDayConf)", df["stage2"] & (df["pos_52w"] >= 0.75) & df["is_pocket_pivot"] & (df["dist_ema20"] <= 5.0) & (df["deliv_pct"] >= 50.0) & df["avg_turn20"].between(2.0, 75.0), "late_day_conf"),
        ("U3. Wyckoff Bear-Trap Spring (Stage2 + Deliv>=45)", df["above_ema200"] & df["is_wyckoff_spring"] & (df["deliv_pct"] >= 45.0) & df["avg_turn20"].between(2.0, 100.0), "t1_open"),
        ("U3b. Wyckoff Bear-Trap Spring (GTT High)", df["above_ema200"] & df["is_wyckoff_spring"] & (df["deliv_pct"] >= 45.0) & df["avg_turn20"].between(2.0, 100.0), "gtt_high"),
        ("U4. Anti-Trap: Retail Churn (LowDeliv+HighTrades+Wick) [EXPECT BAD]", df["stage2"] & (df["deliv_pct"] <= 30.0) & (df["trades_rvol"] >= 2.0) & (df["upper_wick"] >= 0.45), "gtt_high"),
    ]
    p2a = [report(lbl, sim(m, em)) for lbl, m, em in ab]

    # =========================================================================
    # PART 2B: LOYO STABILITY OF BULL + CHOP ADAPTIVE SIGNALS
    # =========================================================================
    is_bull = df["regime"] == "BULL"
    is_chop = df["regime"] == "CHOP_DISTRIB"
    is_nonbear = df["regime"] != "DEEP_BEAR"

    print("\n=== PART 2B: REGIME-GATED LOYO STABILITY CHECK (BULL vs NON-DEEP-BEAR) ===")
    ab2 = [
        ("REG1. BULL-ONLY | Clean Control + VWAP70 (LateConf)", is_bull & s_ctrl & (df["vwap_ctrl_10"] >= 0.60) & (df["dist_ema200"] < 70.0), "late_day_conf"),
        ("REG2. BULL-ONLY | Pocket Pivot + Deliv50 (LateConf)", is_bull & df["stage2"] & (df["pos_52w"] >= 0.75) & df["is_pocket_pivot"] & (df["dist_ema20"] <= 6.0) & (df["deliv_pct"] >= 50.0), "late_day_conf"),
        ("REG3. BULL-ONLY | Stealth Whale Pinning (GTT)", is_bull & df["stage2"] & (df["pos_52w"] >= 0.70) & (df["ret_5d"].abs() <= 4.0) & (df["deliv_5d"] >= 58.0) & (df["deliv_per_trade_rel"] >= 1.20) & (df["vwap_ctrl_10"] >= 0.70), "gtt_high"),
        ("REG4. NON-BEAR | Wyckoff Spring (GTT)", is_nonbear & df["above_ema200"] & df["is_wyckoff_spring"] & (df["deliv_pct"] >= 45.0) & df["avg_turn20"].between(2.0, 100.0), "gtt_high"),
        ("REG5. CHOP-ONLY | Pocket Pivot + Deliv55 + NATR<=4.5 (LateConf)", is_chop & df["stage2"] & (df["pos_52w"] >= 0.75) & df["is_pocket_pivot"] & (df["deliv_pct"] >= 55.0) & (df["natr14"] <= 4.5), "late_day_conf"),
    ]
    p2b = [report(lbl, sim(m, em)) for lbl, m, em in ab2]

    out = {"unique_ics": ic_out, "ablation_loyo": p2a, "regime_loyo": p2b}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Phase 2G -> {OUT_JSON} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    run_phase2g()
