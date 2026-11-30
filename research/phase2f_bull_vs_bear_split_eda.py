"""
Phase 2F: Separate Bull vs Bear/Chop Regime EDA (2016 - 2023)
Tests feature Rank ICs, Winner vs Loser anatomy, Entry Archetypes, and Exit Mechanics
SEPARATELY inside Bull Days vs Bear/Chop Days (zero lookahead, 2024-2026 strictly locked).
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
OUT_JSON = os.path.join(LAKE_DIR, "phase2f_bull_vs_bear_eda.json")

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


def _spearman_vec(df: pd.DataFrame, cols: list[str], target_col: str) -> dict[str, float]:
    if len(df) < 200:
        return {c: 0.0 for c in cols}
    y = df[target_col].rank()
    out = {}
    for c in cols:
        s = df[c]
        valid = s.notna() & y.notna()
        if valid.sum() < 200:
            out[c] = 0.0
        else:
            out[c] = round(float(s[valid].rank().corr(y[valid])), 4)
    return out


def run_phase2f() -> None:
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
    vix = _bench("^INDIAVIX")

    mid_ema50 = mid100.ewm(span=50, adjust=False).mean()
    mid_ema200 = mid100.ewm(span=200, adjust=False).mean()
    mn_ratio = mid100 / nsei.replace(0, np.nan)
    mn_ema50 = mn_ratio.ewm(span=50, adjust=False).mean()
    mn_roc20 = (mn_ratio / mn_ratio.shift(20) - 1.0) * 100.0

    # Sector RS alignment <= t
    sec_px = macro[macro["symbol"].isin(SECTORS)].pivot(index="date", columns="symbol", values="close").reindex(cal).ffill()
    sec_ret63 = sec_px.pct_change(63) * 100.0
    nsei_ret63 = nsei.pct_change(63) * 100.0
    sec_excess63 = sec_ret63.sub(nsei_ret63, axis=0)

    px_piv = df.pivot(index="date", columns="symbol", values="adj_close").reindex(cal)
    stk_ret1 = px_piv.pct_change()
    sec_ret1 = sec_px.pct_change()
    stk_mean = stk_ret1.rolling(63, min_periods=40).mean()
    stk_std = stk_ret1.rolling(63, min_periods=40).std().replace(0, np.nan)
    sec_mean = sec_ret1.rolling(63, min_periods=40).mean()
    sec_std = sec_ret1.rolling(63, min_periods=40).std().replace(0, np.nan)

    best_corr = pd.DataFrame(-9.0, index=cal, columns=px_piv.columns)
    best_sec_exc = pd.DataFrame(0.0, index=cal, columns=px_piv.columns)
    for sec in SECTORS:
        cov = stk_ret1.mul(sec_ret1[sec], axis=0).rolling(63, min_periods=40).mean() - stk_mean.mul(sec_mean[sec], axis=0)
        corr = cov.div(stk_std.mul(sec_std[sec], axis=0))
        mask_better = corr > best_corr
        best_corr = best_corr.where(~mask_better, corr)
        exc_vals = np.broadcast_to(sec_excess63[sec].values[:, None], corr.shape)
        best_sec_exc = best_sec_exc.where(~mask_better, exc_vals)

    sec_exc_long = best_sec_exc.stack().rename("sector_rs_63d")
    sec_exc_long.index.names = ["date", "symbol"]
    df = df.merge(sec_exc_long.reset_index(), on=["date", "symbol"], how="left")

    # Stock-level features <= t
    g = df.groupby("symbol", group_keys=False)
    o, h, l, c, v = df["adj_open"], df["adj_high"], df["adj_low"], df["adj_close"], df["adj_volume"]
    prev_c = g["adj_close"].shift(1)

    ema10 = g["adj_close"].transform(lambda s: s.ewm(span=10, adjust=False).mean())
    ema20 = g["adj_close"].transform(lambda s: s.ewm(span=20, adjust=False).mean())
    ema50 = g["adj_close"].transform(lambda s: s.ewm(span=50, adjust=False).mean())
    ema200 = g["adj_close"].transform(lambda s: s.ewm(span=200, adjust=False).mean())
    df["above_ema20"] = c > ema20
    df["above_ema50"] = c > ema50
    df["above_ema200"] = c > ema200
    df["stage2"] = (c > ema50) & (ema50 > ema200)

    # Full NSE breadth & regime classification <= t
    liq_b = df[(df["close"] >= 15.0) & (df["turnover_cr"] >= 0.5)]
    b20 = liq_b.groupby("date")["above_ema20"].mean().reindex(cal) * 100.0
    b50 = liq_b.groupby("date")["above_ema50"].mean().reindex(cal) * 100.0
    b200 = liq_b.groupby("date")["above_ema200"].mean().reindex(cal) * 100.0
    b50_10d = b50 - b50.shift(10)

    stealth_warn = ((mn_ratio < mn_ema50) & (mn_roc20 < -1.5)) | ((b50 < 45.0) & (b50_10d < -3.0))
    is_bull_day = (mid100 > mid_ema50) & (b50 >= 50.0) & (~stealth_warn)
    is_deep_bear_day = (b200 < 40.0) | (mid100 < mid_ema200)

    reg_day = pd.Series("CHOP_DISTRIB", index=cal)
    reg_day[is_bull_day] = "BULL"
    reg_day[~is_bull_day & is_deep_bear_day] = "DEEP_BEAR"

    df["regime"] = df["date"].map(reg_day)
    df["b20"] = df["date"].map(b20)
    df["b50"] = df["date"].map(b50)
    df["b200"] = df["date"].map(b200)
    df["vix"] = df["date"].map(vix)

    # Technical + Microstructure features <= t
    h252 = g["adj_high"].transform(lambda s: s.rolling(252, min_periods=200).max())
    l252 = g["adj_low"].transform(lambda s: s.rolling(252, min_periods=200).min())
    pos_52w = (c - l252) / (h252 - l252).replace(0, np.nan)

    ret_1d = g["adj_close"].pct_change(1) * 100.0
    ret_5d = g["adj_close"].pct_change(5) * 100.0
    ret_21d = g["adj_close"].pct_change(21) * 100.0
    ret_63d = g["adj_close"].pct_change(63) * 100.0
    ret_126d = g["adj_close"].pct_change(126) * 100.0

    df["nsei_close"] = df["date"].map(nsei)
    nsei_21 = df["date"].map(nsei.pct_change(21) * 100.0)
    nsei_63 = df["date"].map(nsei.pct_change(63) * 100.0)
    rs_21d = ret_21d - nsei_21
    rs_63d = ret_63d - nsei_63
    comp_rs = 0.50 * ret_21d + 0.30 * ret_63d + 0.20 * ret_126d

    # Wilder-style EMA RSI14
    delta = c - prev_c
    df["_gain"] = delta.clip(lower=0.0)
    df["_loss"] = (-delta).clip(lower=0.0)
    avg_g = df.groupby("symbol")["_gain"].transform(lambda s: s.ewm(alpha=1 / 14, adjust=False).mean())
    avg_l = df.groupby("symbol")["_loss"].transform(lambda s: s.ewm(alpha=1 / 14, adjust=False).mean())
    rsi14 = 100.0 - (100.0 / (1.0 + avg_g / avg_l.replace(0, np.nan)))

    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    df["_tr"] = tr
    atr5 = df.groupby("symbol")["_tr"].transform(lambda s: s.rolling(5).mean())
    atr14 = df.groupby("symbol")["_tr"].transform(lambda s: s.rolling(14).mean())
    atr20 = df.groupby("symbol")["_tr"].transform(lambda s: s.rolling(20).mean())
    natr14 = atr14 / c * 100.0
    vcr = atr5 / atr20.replace(0, np.nan)

    atr_dist_20 = (c - ema20) / atr14.replace(0, np.nan)
    dist_ema20 = (c / ema20 - 1.0) * 100.0
    dist_ema50 = (c / ema50 - 1.0) * 100.0
    dist_ema200 = (c / ema200 - 1.0) * 100.0

    rng = (h - l).replace(0, np.nan)
    clv = (c - l) / rng
    gap_pct = (o / prev_c - 1.0) * 100.0
    avg_v20 = g["adj_volume"].transform(lambda s: s.rolling(20).mean())
    rvol = v / avg_v20.replace(0, np.nan)
    df["_up_v"] = v.where(c > prev_c, 0.0)
    df["_dn_v"] = v.where(c <= prev_c, 0.0)
    vol_asym = df.groupby("symbol")["_up_v"].transform(lambda s: s.rolling(20).sum()) / (
        df.groupby("symbol")["_dn_v"].transform(lambda s: s.rolling(20).sum()) + 1e-9
    )

    df["_deliv_cr"] = df["turnover_cr"] * (df["deliv_pct"] / 100.0)
    deliv_surge = df["_deliv_cr"] / df.groupby("symbol")["_deliv_cr"].transform(lambda s: s.rolling(20, min_periods=10).mean()).replace(0, np.nan)
    df["_ticket_rs"] = np.where(df["trades"] > 0, (df["turnover_cr"] * 1e7) / df["trades"], np.nan)
    ticket_rel = df["_ticket_rs"] / df.groupby("symbol")["_ticket_rs"].transform(lambda s: s.rolling(20, min_periods=10).mean()).replace(0, np.nan)
    avg_turn20 = g["turnover_cr"].transform(lambda s: s.rolling(20).mean())

    # Future forward returns strictly for EDA target measurement (1d delay open entry -> Close at t+10 / t+20)
    t1_open = g["adj_open"].shift(-1)
    fwd_5d = (g["adj_close"].shift(-5) / t1_open - 1.0) * 100.0 - 0.35
    fwd_10d = (g["adj_close"].shift(-10) / t1_open - 1.0) * 100.0 - 0.35
    fwd_20d = (g["adj_close"].shift(-20) / t1_open - 1.0) * 100.0 - 0.35
    fwd_max30 = (g["adj_high"].transform(lambda s: s.shift(-1).rolling(30, min_periods=20).max().shift(-29)) / t1_open - 1.0) * 100.0

    # Store features cleanly
    feats = {
        "pos_52w": pos_52w,
        "comp_rs": comp_rs,
        "rs_21d": rs_21d,
        "rs_63d": rs_63d,
        "sector_rs_63d": df["sector_rs_63d"],
        "ret_1d": ret_1d,
        "ret_5d": ret_5d,
        "ret_21d": ret_21d,
        "rsi14": rsi14,
        "dist_ema20": dist_ema20,
        "dist_ema50": dist_ema50,
        "dist_ema200": dist_ema200,
        "atr_dist_20": atr_dist_20,
        "natr14": natr14,
        "vcr": vcr,
        "clv": clv,
        "gap_pct": gap_pct,
        "rvol": rvol,
        "vol_asym": vol_asym,
        "deliv_pct": df["deliv_pct"],
        "deliv_surge": deliv_surge,
        "ticket_rel": ticket_rel,
        "avg_turn20": avg_turn20,
    }
    for k, val in feats.items():
        df[k] = val

    df["atr14"] = atr14
    df["ema10"] = ema10
    df["ema20"] = ema20
    df["year"] = df["date"].dt.year
    df["fwd_5d"] = fwd_5d
    df["fwd_10d"] = fwd_10d
    df["fwd_20d"] = fwd_20d
    df["fwd_max30"] = fwd_max30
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
        & df["pos_52w"].notna()
    ].copy()

    # =========================================================================
    # PART 0: REGIME DAY BREAKDOWN BY YEAR
    # =========================================================================
    print("=== PART 0: REGIME SPLIT BY YEAR (2017 - 2023) ===")
    day_sub = reg_day.loc["2017-01-01":"2023-10-15"]
    reg_counts = {}
    for y in range(2017, 2024):
        sy = day_sub[day_sub.index.year == y]
        b = int((sy == "BULL").sum())
        c_d = int((sy == "CHOP_DISTRIB").sum())
        db = int((sy == "DEEP_BEAR").sum())
        print(f"  {y}: BULL={b:3d}d ({b/len(sy)*100:4.1f}%) | CHOP_DISTRIB={c_d:3d}d ({c_d/len(sy)*100:4.1f}%) | DEEP_BEAR={db:3d}d ({db/len(sy)*100:4.1f}%)")
        reg_counts[str(y)] = {"BULL": b, "CHOP_DISTRIB": c_d, "DEEP_BEAR": db}

    # =========================================================================
    # PART 1: SPLIT RANK IC MATRIX — BULL vs CHOP/DISTRIB vs DEEP BEAR
    # =========================================================================
    feat_cols = list(feats.keys())
    ic_bull_10 = _spearman_vec(eda_pool[eda_pool["regime"] == "BULL"], feat_cols, "fwd_10d")
    ic_bull_20 = _spearman_vec(eda_pool[eda_pool["regime"] == "BULL"], feat_cols, "fwd_20d")
    ic_chop_10 = _spearman_vec(eda_pool[eda_pool["regime"] == "CHOP_DISTRIB"], feat_cols, "fwd_10d")
    ic_chop_20 = _spearman_vec(eda_pool[eda_pool["regime"] == "CHOP_DISTRIB"], feat_cols, "fwd_20d")
    ic_bear_10 = _spearman_vec(eda_pool[eda_pool["regime"] == "DEEP_BEAR"], feat_cols, "fwd_10d")
    ic_bear_20 = _spearman_vec(eda_pool[eda_pool["regime"] == "DEEP_BEAR"], feat_cols, "fwd_20d")

    print("\n=== PART 1: SPLIT RANK IC COMPARISON (BULL vs CHOP_DISTRIB vs DEEP_BEAR, 2017-2023) ===")
    print(f"{'Feature':16} | {'BULL 10d':>9} {'BULL 20d':>9} | {'CHOP 10d':>9} {'CHOP 20d':>9} | {'BEAR 10d':>9} {'BEAR 20d':>9}")
    ic_table = {}
    for fc in sorted(feat_cols, key=lambda k: abs(ic_bull_20[k] - ic_bear_20[k]), reverse=True):
        print(
            f"{fc:16} | {ic_bull_10[fc]:+9.4f} {ic_bull_20[fc]:+9.4f} | "
            f"{ic_chop_10[fc]:+9.4f} {ic_chop_20[fc]:+9.4f} | "
            f"{ic_bear_10[fc]:+9.4f} {ic_bear_20[fc]:+9.4f}"
        )
        ic_table[fc] = {
            "bull_10d": ic_bull_10[fc],
            "bull_20d": ic_bull_20[fc],
            "chop_10d": ic_chop_10[fc],
            "chop_20d": ic_chop_20[fc],
            "bear_10d": ic_bear_10[fc],
            "bear_20d": ic_bear_20[fc],
        }

    # =========================================================================
    # PART 2: MEDIAN FEATURE ANATOMY OF WINNERS (>=+15% IN 20D) VS LOSERS (<=-7% IN 20D)
    # =========================================================================
    print("\n=== PART 2: BULL WINNERS VS BEAR/CHOP WINNERS (MEDIAN FEATURE VALUES ON DAY t) ===")
    anat_cols = ["pos_52w", "rs_63d", "sector_rs_63d", "rsi14", "dist_ema20", "dist_ema50", "ret_5d", "natr14", "deliv_pct", "deliv_surge", "ticket_rel", "vol_asym", "avg_turn20"]
    anat = {}
    for rgroup, rmask in [("BULL", eda_pool["regime"] == "BULL"), ("NON_BULL", eda_pool["regime"] != "BULL")]:
        sub = eda_pool[rmask]
        win = sub[sub["fwd_20d"] >= 15.0]
        los = sub[sub["fwd_20d"] <= -7.0]
        print(f"\n  [{rgroup}] Win (>=+15% 20d) N={len(win):,} | Loss (<=-7% 20d) N={len(los):,}")
        anat[rgroup] = {"win_n": int(len(win)), "los_n": int(len(los)), "features": {}}
        for ac in anat_cols:
            wm = float(win[ac].median())
            lm = float(los[ac].median())
            print(f"    {ac:14}: Win={wm:7.2f} | Los={lm:7.2f} | Diff={wm - lm:+7.2f}")
            anat[rgroup]["features"][ac] = {"win_med": round(wm, 2), "los_med": round(lm, 2)}

    # =========================================================================
    # PART 3: SEPARATE BULL VS NON-BULL STRATEGY & EXIT MATRIX (2017 - 2023)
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
    ema10_arr = df["ema10"].values
    ema20_arr = df["ema20"].values
    lock_arr = df["is_circuit_locked"].values
    n = len(df)

    def sim_exit(mask_s: pd.Series, entry_mode: str, exit_style: str) -> pd.DataFrame:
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

            if exit_style == "bull_wide_20ema":
                sl = ent - 2.5 * atr_arr[idx]
                max_d = 60
                tp = None
                stag_d = None
                use_10ema = False
            elif exit_style == "med_day10_20ema":
                sl = ent - 2.2 * atr_arr[idx]
                max_d = 40
                tp = None
                stag_d = 10
                use_10ema = False
            elif exit_style == "bear_hit_run":
                sl = ent - 1.8 * atr_arr[idx]
                max_d = 20
                tp = ent * 1.12
                stag_d = 8
                use_10ema = True
            else:
                continue

            exit_px = None
            pending_exit = False
            for k in range(start_k, max_d + 1):
                if idx + k >= n or sym_arr[idx + k] != sym_arr[idx]:
                    exit_px = c_arr[idx + k - 1] * 0.995
                    break
                cl_k = c_arr[idx + k]
                hi_k = h_arr[idx + k]
                locked_k = lock_arr[idx + k]
                if pending_exit:
                    if not locked_k:
                        exit_px = o_arr[idx + k] * 0.9975
                        break
                    continue
                if tp is not None and hi_k >= tp:
                    exit_px = tp * 0.9975
                    break
                trail_ema = ema10_arr[idx + k] if use_10ema else ema20_arr[idx + k]
                hit_sl = cl_k <= sl
                hit_trail = k >= 5 and cl_k < trail_ema
                hit_stag = stag_d is not None and k == stag_d and (cl_k / ent - 1.0) < 0.02
                if hit_sl or hit_trail or hit_stag:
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

    def summ(label: str, rdf: pd.DataFrame) -> dict:
        if rdf.empty:
            print(f"{label:54} | EMPTY")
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
        print(f"{label:54} | N={len(rdf):6,} Avg={avg:+5.2f}% WR={wr:4.1f}% PF={pf:4.2f} ({pos_c}/{act}) | {' '.join(yr_s)}")
        return {"label": label, "n": len(rdf), "avg": round(avg, 2), "wr": round(wr, 1), "pf": pf, "pos_yrs": f"{pos_c}/{act}", "years": yr_s}

    is_bull = df["regime"] == "BULL"
    is_nonbull = df["regime"] != "BULL"
    is_chop = df["regime"] == "CHOP_DISTRIB"
    is_deepbear = df["regime"] == "DEEP_BEAR"

    # Archetypes
    s_brk = df["stage2"] & (df["pos_52w"] >= 0.85) & (df["deliv_pct"] >= 50.0) & df["avg_turn20"].between(2.0, 75.0)
    s_ep = (df["ret_1d"] >= 4.5) & (df["clv"] >= 0.65) & (df["rvol"] >= 2.5) & (df["deliv_pct"] >= 40.0) & (df["ticket_rel"] >= 1.15) & df["above_ema50"] & df["avg_turn20"].between(2.0, 100.0)
    s_vcp = df["stage2"] & (df["pos_52w"] >= 0.75) & df["dist_ema20"].between(-1.0, 4.5) & (df["vcr"] <= 0.80) & (df["deliv_pct"] >= 45.0) & (df["ret_1d"] > 0.0) & (df["clv"] >= 0.60) & df["avg_turn20"].between(2.0, 75.0)

    # Bear/Chop-native setups derived directly from Split Rank ICs
    s_chop_sec_leader = df["stage2"] & (df["pos_52w"] >= 0.80) & (df["sector_rs_63d"] >= 5.0) & df["natr14"].between(2.0, 4.2) & (df["deliv_pct"] >= 50.0) & (df["deliv_surge"] >= 1.30)
    s_deepbear_liq_rebound = (df["avg_turn20"] >= 10.0) & (df["vcr"] <= 0.75) & df["dist_ema50"].between(-18.0, -2.0) & (df["deliv_pct"] >= 50.0) & (df["rvol"] >= 1.30) & (df["clv"] >= 0.70) & (df["ret_1d"] >= 1.5)
    # 1. Defensive / Low-NATR RS Leader in Sector Leader
    s_bear_rs_def = df["above_ema200"] & (df["rs_63d"] >= 12.0) & (df["sector_rs_63d"] > 0.0) & df["natr14"].between(2.0, 4.5) & (df["deliv_pct"] >= 50.0) & df["dist_ema20"].between(-1.0, 4.0) & (df["clv"] >= 0.60)
    # 2. Institutional Oversold / Pullback Reclaim
    s_bear_pullback = df["above_ema200"] & (df["rs_63d"] >= 5.0) & df["rsi14"].between(35.0, 52.0) & (df["deliv_pct"] >= 52.0) & (df["deliv_surge"] >= 1.35) & (df["ret_1d"] >= 1.5) & (df["clv"] >= 0.70)
    # 3. Deep Washout Exhaustion Bounce
    s_bear_washout = (df["b20"] <= 28.0) & (df["rsi14"] <= 38.0) & (df["ret_1d"] >= 2.5) & (df["clv"] >= 0.72) & (df["deliv_pct"] >= 45.0) & (df["deliv_surge"] >= 1.30)

    print("\n=== PART 3A: INSIDE BULL REGIME DAYS (EXIT COMPARISON) ===")
    p3_bull = []
    for lbl, m, em, ex in [
        ("BULL | Stage2+Pos85+Deliv50 (GTT) + BullWide20", is_bull & s_brk, "gtt_high", "bull_wide_20ema"),
        ("BULL | Stage2+Pos85+Deliv50 (GTT) + MedDay10", is_bull & s_brk, "gtt_high", "med_day10_20ema"),
        ("BULL | Stage2+Pos85+Deliv50 (LateConf) + BullWide", is_bull & s_brk, "late_day_conf", "bull_wide_20ema"),
        ("BULL | EP Shock (LateConf) + BullWide", is_bull & s_ep & (df["pos_52w"] >= 0.70), "late_day_conf", "bull_wide_20ema"),
        ("BULL | VCP 20EMA (LateConf) + BullWide", is_bull & s_vcp, "late_day_conf", "bull_wide_20ema"),
    ]:
        p3_bull.append(summ(lbl, sim_exit(m, em, ex)))

    print("\n=== PART 3B: INSIDE NON-BULL DAYS (CHOP/DISTRIB + DEEP BEAR) — WHAT WORKS? ===")
    p3_bear = []
    for lbl, m, em, ex in [
        ("NON-BULL | Standard 52W Breakout (GTT) + Wide20", is_nonbull & s_brk, "gtt_high", "bull_wide_20ema"),
        ("NON-BULL | Standard 52W Breakout (GTT) + BearHitRun", is_nonbull & s_brk, "gtt_high", "bear_hit_run"),
        ("NON-BULL | Standard 52W Brk (LateConf) + BearHitRun", is_nonbull & s_brk, "late_day_conf", "bear_hit_run"),
        ("NON-BULL | EP Shock Pos70 (LateConf) + BullWide20", is_nonbull & s_ep & (df["pos_52w"] >= 0.70), "late_day_conf", "bull_wide_20ema"),
        ("NON-BULL | EP Shock Pos70 (LateConf) + BearHitRun", is_nonbull & s_ep & (df["pos_52w"] >= 0.70), "late_day_conf", "bear_hit_run"),
        ("NON-BULL | VCP 20EMA (LateConf) + BearHitRun", is_nonbull & s_vcp, "late_day_conf", "bear_hit_run"),
        ("NON-BULL | Bear RS LowNATR Leader (GTT) + HitRun", is_nonbull & s_bear_rs_def, "gtt_high", "bear_hit_run"),
        ("NON-BULL | Bear RS LowNATR Leader (Late) + HitRun", is_nonbull & s_bear_rs_def, "late_day_conf", "bear_hit_run"),
        ("NON-BULL | Bear Inst Pullback RSI35-52 (t1_open) + Hit", is_nonbull & s_bear_pullback, "t1_open", "bear_hit_run"),
        ("NON-BULL | Bear Inst Pullback RSI35-52 (Late) + Wide", is_nonbull & s_bear_pullback, "late_day_conf", "bull_wide_20ema"),
        ("NON-BULL | Deep Washout B20<=28 Bounce (t1_open)", is_nonbull & s_bear_washout, "t1_open", "bear_hit_run"),
        ("NON-BULL | Deep Washout B20<=28 Bounce (t1_open) W20", is_nonbull & s_bear_washout, "t1_open", "bull_wide_20ema"),
        ("CHOP-ONLY | EP Shock (LateConf) + BearHitRun", is_chop & s_ep, "late_day_conf", "bear_hit_run"),
        ("CHOP-ONLY | Bear RS LowNATR Leader (Late) + HitRun", is_chop & s_bear_rs_def, "late_day_conf", "bear_hit_run"),
        ("CHOP-ONLY | Chop SecLeader LowNATR (Late) + HitRun", is_chop & s_chop_sec_leader, "late_day_conf", "bear_hit_run"),
        ("CHOP-ONLY | Chop SecLeader LowNATR (GTT) + HitRun", is_chop & s_chop_sec_leader, "gtt_high", "bear_hit_run"),
        ("DEEP-BEAR | Liq Rebound VCR<=0.75 (t1_open) + HitRun", is_deepbear & s_deepbear_liq_rebound, "t1_open", "bear_hit_run"),
        ("DEEP-BEAR | Liq Rebound VCR<=0.75 (GTT) + HitRun", is_deepbear & s_deepbear_liq_rebound, "gtt_high", "bear_hit_run"),
    ]:
        p3_bear.append(summ(lbl, sim_exit(m, em, ex)))

    out = {"reg_counts": reg_counts, "split_ics": ic_table, "anatomy": anat, "bull_matrix": p3_bull, "bear_matrix": p3_bear}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Phase 2F -> {OUT_JSON} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    run_phase2f()
