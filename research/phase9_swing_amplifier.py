"""
Phase 9: Pure Swing-Trading Profit Amplifier (3-Seed Bagged Multi-Horizon ML, 2018-2026)

Goal:
  Push TRUE SWING returns (avg hold ~7 to 15 trading days = 1.5 to 3 weeks!) as high as
  genuinely possible on clean survivorship-free NSE data WITHOUT lookahead or cherry-picking:
    1. Adds rich swing-specific & institutional accumulation features:
         - Quiet accumulation (low ATR ratio x sustained deliv_5d)
         - Delivery z-scores (z20, z60) & deliv acceleration
         - Range compression (5D/20D VCP coil), dist_52w_high, pullback-from-10D-high
         - Episodic Pivot / PEAD proxy (gap >= 4% & rvol >= 2.5 & ticket_rel >= 1.15)
         - Idiosyncratic excess return vs Nifty (stock ret - ^NSEI ret at 5D, 21D, 63D)
         - Rolling 20D/60D return skew & vol-normalized breakout strength
    2. 3-Seed Bagged Walk-Forward Models (45-day purge gap, ZERO `_anom_fwd60`!):
         - SW_B40_BAG3   : 3-seed HistGBDT -> 40D cross-sectional return rank
         - SW_MON40_BAG3 : 3-seed HistGBDTCls -> P(fwd40 >= +20% & min_low20 > -8%)
         - SW_MON20_BAG3 : 3-seed HistGBDTCls -> P(fwd20 >= +12% & min_low10 > -5%)
         - SW_MON10_BAG3 : 3-seed HistGBDTCls -> P(fwd10 >= +8%  & min_low5  > -4%)
         - SW_RADJ20_BAG3: 3-seed HistGBDT -> 20D risk-adjusted (ret/NATR) CS rank
    3. Tests true SWING profit levers on top of GOLDBEES > EMA50 idle cash:
         - Capped swing horizons (10d, 15d, 20d) vs E10 / E15 / E20 trails
         - Dead-money rotation (cut <+1% after Day 6/7 to free cash for #1 fresh swing)
         - Conviction tier sizing (50/30/20 & 45/30/25 vs equal 33/33/33)
         - Winner pyramiding (+35% add-on at >= +8% / +12% gain in Bull!)
         - Partial bag + runner (Half @ +7% / +10% + BE + E20)
         - Full torture test: 3 folds (18-19, 20-22, 23-26), noTop5 PF, 0.35% slip,
           and REAL Rs 20,000 + flat Rs 15.93 CDSL DP + 20% Annual STCG!
"""
from __future__ import annotations

import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAKE_DIR = os.path.join(ROOT, "data", "research_lake")
OUT_JSON = os.path.join(LAKE_DIR, "phase9_swing_amplifier.json")
PREDS_PARQUET = os.path.join(LAKE_DIR, "phase9_oos_preds.parquet")

TEST_YEARS = list(range(2018, 2027))
PURGE_DAYS = 45
SEEDS = (11, 42, 97)


def _rsi(s: pd.Series, period: int) -> pd.Series:
    d = s.diff()
    ag = d.clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    al = (-d).clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    return 100.0 - (100.0 / (1.0 + ag / al.replace(0.0, np.nan)))


def build_panel() -> dict:
    t0 = time.time()
    print("[1/4] Loading 10Y NSE parquet lake & building enriched swing features...")
    df_raw = pd.read_parquet(os.path.join(LAKE_DIR, "nse_10y_clean.parquet"))
    macro = pd.read_parquet(os.path.join(LAKE_DIR, "macro_10y.parquet"))

    df_etf = df_raw[(df_raw["symbol"] == "GOLDBEES") & (df_raw["series"] == "EQ")].copy()
    df_etf = df_etf.sort_values("date").drop_duplicates(subset=["date"], keep="last")

    is_re = df_raw["symbol"].str.contains(r"-RE\d*$", regex=True, na=False)
    is_etf = df_raw["symbol"].str.contains(r"ETF|BEES|GOLD|NIFTY|GILT|LIQUID|SDL|BHARAT22|SENSEX", regex=True, na=False)
    df = df_raw[df_raw["series"].isin(["EQ", "BE"]) & (~is_re) & (~is_etf)].copy()
    df = df.sort_values(["symbol", "date", "series"]).drop_duplicates(subset=["symbol", "date"], keep="first").reset_index(drop=True)
    del df_raw

    cal = pd.DatetimeIndex(sorted(df["date"].unique()))

    def _m(sym: str) -> pd.Series:
        return macro[macro["symbol"] == sym].set_index("date")["close"].sort_index().reindex(cal).ffill()

    nsei = _m("^NSEI")
    mid100 = _m("^NSMIDCP")
    cnxsc = _m("^CNXSC")
    vix = _m("^INDIAVIX")
    crude = _m("CL=F")
    usdinr = _m("INR=X")
    tnx = _m("^TNX")

    nsei_r5 = nsei.pct_change(5) * 100.0
    nsei_r21 = nsei.pct_change(21) * 100.0
    nsei_r63 = nsei.pct_change(63) * 100.0
    nsei_e50 = nsei.ewm(span=50, adjust=False).mean()
    nsei_e200 = nsei.ewm(span=200, adjust=False).mean()
    mid_e200 = mid100.ewm(span=200, adjust=False).mean()
    sc_e200 = cnxsc.ewm(span=200, adjust=False).mean()
    mn_ratio = mid100 / nsei.replace(0.0, np.nan)
    mn_e50 = mn_ratio.ewm(span=50, adjust=False).mean()
    mn_roc20 = (mn_ratio / mn_ratio.shift(20) - 1.0) * 100.0

    sec_syms = ["^NSEBANK", "^CNXIT", "^CNXAUTO", "^CNXPHARMA", "^CNXENERGY", "^CNXINFRA", "^CNXFMCG", "^CNXMETAL", "^CNXREALTY"]
    sec_b50 = pd.DataFrame({s: (_m(s) > _m(s).ewm(span=50, adjust=False).mean()).astype(float) for s in sec_syms if not _m(s).isna().all()}).mean(axis=1) * 100.0
    sec_disp = pd.DataFrame({s: _m(s).pct_change(21) * 100.0 for s in sec_syms if not _m(s).isna().all()}).std(axis=1)

    gold_c = df_etf.set_index("date")["adj_close"].reindex(cal).ffill()

    g = df.groupby("symbol", group_keys=False)
    o = df["adj_open"].astype("float32")
    h = df["adj_high"].astype("float32")
    l = df["adj_low"].astype("float32")
    c = df["adj_close"].astype("float32")
    v = df["adj_volume"].astype("float32")
    vwap = df["adj_vwap"].where(df["adj_vwap"] > 0, c).astype("float32")
    prev_c = g["adj_close"].shift(1).astype("float32")

    ema10 = g["adj_close"].transform(lambda s: s.ewm(span=10, adjust=False).mean()).astype("float32")
    ema15 = g["adj_close"].transform(lambda s: s.ewm(span=15, adjust=False).mean()).astype("float32")
    ema20 = g["adj_close"].transform(lambda s: s.ewm(span=20, adjust=False).mean()).astype("float32")
    ema50 = g["adj_close"].transform(lambda s: s.ewm(span=50, adjust=False).mean()).astype("float32")
    ema200 = g["adj_close"].transform(lambda s: s.ewm(span=200, adjust=False).mean()).astype("float32")

    df["ema10"], df["ema15"], df["ema20"], df["ema50"], df["ema200"] = ema10, ema15, ema20, ema50, ema200
    df["above_ema50"] = c > ema50
    df["above_ema200"] = c > ema200

    liq_b = df[(df["series"] == "EQ") & (df["close"] >= 15.0) & (df["turnover_cr"] >= 0.5)]
    b50 = liq_b.groupby("date")["above_ema50"].mean().reindex(cal).ffill() * 100.0
    b200 = liq_b.groupby("date")["above_ema200"].mean().reindex(cal).ffill() * 100.0
    g4_on = (mid100 >= mid_e200) & (b200 >= 40.0)

    df["ret_1d"] = ((c / prev_c) - 1.0) * 100.0
    for k in (2, 3, 5, 10, 21, 63, 126, 252):
        df[f"ret_{k}d"] = g["adj_close"].pct_change(k).astype("float32") * 100.0
    df["comp_rs"] = (0.50 * df["ret_21d"] + 0.30 * df["ret_63d"] + 0.20 * df["ret_126d"]).astype("float32")
    df["mom_12_1"] = (df["ret_252d"] - df["ret_21d"]).astype("float32")
    df["rs_accel"] = (df["ret_21d"] - df["ret_63d"] / 3.0).astype("float32")

    df["dist_ema10"] = ((c / ema10) - 1.0) * 100.0
    df["dist_ema20"] = ((c / ema20) - 1.0) * 100.0
    df["dist_ema50"] = ((c / ema50) - 1.0) * 100.0
    df["dist_ema200"] = ((c / ema200) - 1.0) * 100.0

    # Channels & Compression (VCP coil!)
    h252 = g["adj_high"].transform(lambda s: s.rolling(252, min_periods=180).max()).astype("float32")
    l252 = g["adj_low"].transform(lambda s: s.rolling(252, min_periods=180).min()).astype("float32")
    h63 = g["adj_high"].transform(lambda s: s.rolling(63, min_periods=40).max()).astype("float32")
    l63 = g["adj_low"].transform(lambda s: s.rolling(63, min_periods=40).min()).astype("float32")
    h20 = g["adj_high"].transform(lambda s: s.rolling(20, min_periods=12).max()).astype("float32")
    l20 = g["adj_low"].transform(lambda s: s.rolling(20, min_periods=12).min()).astype("float32")
    h10 = g["adj_high"].transform(lambda s: s.rolling(10, min_periods=6).max()).astype("float32")
    h5 = g["adj_high"].transform(lambda s: s.rolling(5, min_periods=3).max()).astype("float32")
    l5 = g["adj_low"].transform(lambda s: s.rolling(5, min_periods=3).min()).astype("float32")
    h20_prev = g["adj_high"].transform(lambda s: s.shift(1).rolling(20, min_periods=15).max()).astype("float32")

    df["pos_52w"] = ((c - l252) / (h252 - l252).replace(0.0, np.nan)).astype("float32")
    df["pos_63d"] = ((c - l63) / (h63 - l63).replace(0.0, np.nan)).astype("float32")
    df["dist_52h"] = ((c / h252) - 1.0) * 100.0
    df["dd_63h"] = ((c / h63) - 1.0) * 100.0
    df["dd_10h"] = ((c / h10) - 1.0) * 100.0
    df["hh20_brk"] = ((c / h20_prev) - 1.0) * 100.0
    df["range_compress"] = ((h5 - l5) / (h20 - l20).replace(0.0, np.nan)).clip(0, 2).astype("float32")

    rng = (h - l).replace(0.0, np.nan)
    df["clv"] = ((c - l) / rng).astype("float32")
    df["upper_wick"] = ((h - np.maximum(o, c)) / rng).astype("float32")
    df["lower_wick"] = ((np.minimum(o, c) - l) / rng).astype("float32")
    df["gap_pct"] = ((o / prev_c) - 1.0) * 100.0
    df["intraday_ret"] = ((c / o) - 1.0) * 100.0

    # Volatility & Amihud & Skew
    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1).astype("float32")
    df["_tr"] = tr
    atr5 = df.groupby("symbol")["_tr"].transform(lambda s: s.rolling(5, min_periods=3).mean()).astype("float32")
    atr14 = df.groupby("symbol")["_tr"].transform(lambda s: s.rolling(14, min_periods=10).mean()).astype("float32")
    atr20 = df.groupby("symbol")["_tr"].transform(lambda s: s.rolling(20, min_periods=12).mean()).astype("float32")
    df["atr14"] = atr14
    df["natr14"] = ((atr14 / c) * 100.0).astype("float32")
    df["vol_ratio_5_20"] = (atr5 / atr20.replace(0.0, np.nan)).astype("float32")
    df["brk_atr_str"] = (df["ret_1d"] / df["natr14"].replace(0.0, np.nan)).clip(-8, 8).astype("float32")
    df["skew_20"] = df.groupby("symbol")["ret_1d"].transform(lambda s: s.rolling(20, min_periods=12).skew()).clip(-5, 5).astype("float32")

    df["_up"] = (c > prev_c).astype("float32")
    df["up_frac_10"] = df.groupby("symbol")["_up"].transform(lambda s: s.rolling(10, min_periods=6).mean()).astype("float32")
    df["up_frac_20"] = df.groupby("symbol")["_up"].transform(lambda s: s.rolling(20, min_periods=12).mean()).astype("float32")
    df["rsi2"] = g["adj_close"].transform(lambda s: _rsi(s, 2)).astype("float32")
    df["rsi14"] = g["adj_close"].transform(lambda s: _rsi(s, 14)).astype("float32")

    avg_v20 = g["adj_volume"].transform(lambda s: s.rolling(20, min_periods=10).mean()).astype("float32")
    avg_trd20 = g["trades"].transform(lambda s: s.rolling(20, min_periods=10).mean()).astype("float32")
    df["rvol"] = (v / avg_v20.replace(0.0, np.nan)).clip(0, 20).astype("float32")
    df["trades_rvol"] = (df["trades"].astype("float32") / avg_trd20.replace(0.0, np.nan)).clip(0, 20).astype("float32")
    df["avg_turn20"] = g["turnover_cr"].transform(lambda s: s.rolling(20, min_periods=10).mean()).astype("float32")
    df["log_turn20"] = np.log1p(df["avg_turn20"].clip(lower=0.0)).astype("float32")
    df["_amihud"] = (df["ret_1d"].abs() / df["turnover_cr"].replace(0.0, np.nan)).clip(0, 50).astype("float32")
    df["amihud_20"] = df.groupby("symbol")["_amihud"].transform(lambda s: s.rolling(20, min_periods=10).mean()).astype("float32")

    # Delivery Microstructure & Z-Scores (Unique NSE edge!)
    df["deliv_pct"] = df["deliv_pct"].astype("float32")
    df["deliv_5d"] = df.groupby("symbol")["deliv_pct"].transform(lambda s: s.rolling(5, min_periods=3).mean()).astype("float32")
    df["deliv_20d"] = df.groupby("symbol")["deliv_pct"].transform(lambda s: s.rolling(20, min_periods=10).mean()).astype("float32")
    df["deliv_60d"] = df.groupby("symbol")["deliv_pct"].transform(lambda s: s.rolling(60, min_periods=20).mean()).astype("float32")
    dstd20 = df.groupby("symbol")["deliv_pct"].transform(lambda s: s.rolling(20, min_periods=10).std()).replace(0.0, np.nan)
    dstd60 = df.groupby("symbol")["deliv_pct"].transform(lambda s: s.rolling(60, min_periods=20).std()).replace(0.0, np.nan)
    df["deliv_z20"] = ((df["deliv_pct"] - df["deliv_20d"]) / dstd20).clip(-4, 4).astype("float32")
    df["deliv_z60"] = ((df["deliv_5d"] - df["deliv_60d"]) / dstd60).clip(-4, 4).astype("float32")
    df["deliv_trend"] = (df["deliv_5d"] - df["deliv_20d"]).astype("float32")

    deliv_sh = df["deliv_qty"].where(df["deliv_qty"] > 0, df["volume"] * (df["deliv_pct"] / 100.0)).astype("float32")
    df["_dpt"] = np.where(df["trades"] > 0, deliv_sh / df["trades"], np.nan).astype("float32")
    dpt_ma20 = df.groupby("symbol")["_dpt"].transform(lambda s: s.rolling(20, min_periods=10).mean()).astype("float32")
    df["dpt_rel"] = (df["_dpt"] / dpt_ma20.replace(0.0, np.nan)).clip(0, 10).astype("float32")
    df["inst_footprint"] = ((df["deliv_pct"] / 50.0) * df["dpt_rel"].clip(0.2, 3.0)).astype("float32")

    df["_tkt"] = np.where(df["trades"] > 0, (df["turnover_cr"] * 1e7) / df["trades"], np.nan).astype("float32")
    tkt_ma20 = df.groupby("symbol")["_tkt"].transform(lambda s: s.rolling(20, min_periods=10).mean()).astype("float32")
    df["ticket_rel"] = (df["_tkt"] / tkt_ma20.replace(0.0, np.nan)).clip(0, 10).astype("float32")

    df["_dcr"] = (df["turnover_cr"] * (df["deliv_pct"] / 100.0)).astype("float32")
    dcr_ma20 = df.groupby("symbol")["_dcr"].transform(lambda s: s.rolling(20, min_periods=10).mean()).astype("float32")
    df["deliv_surge"] = (df["_dcr"] / dcr_ma20.replace(0.0, np.nan)).clip(0, 20).astype("float32")

    df["_gt_vwap"] = (c >= vwap).astype("float32")
    df["vwap_ctrl_10"] = df.groupby("symbol")["_gt_vwap"].transform(lambda s: s.rolling(10, min_periods=5).mean()).astype("float32")
    df["close_vs_vwap"] = (((c / vwap) - 1.0) * 100.0).clip(-15, 15).astype("float32")

    # Interaction / Swing Alpha Features!
    df["quiet_accum"] = (df["deliv_5d"].fillna(40) / df["vol_ratio_5_20"].clip(0.3, 2.5).fillna(1.0)).astype("float32")
    df["pead_proxy"] = ((df["gap_pct"] >= 3.5) & (df["rvol"] >= 2.2) & (df["clv"] >= 0.60) & (df["ticket_rel"] >= 1.1)).astype("float32")
    df["deliv_x_clv"] = (df["deliv_surge"].clip(0, 8).fillna(1) * df["clv"].fillna(0.5)).astype("float32")
    df["coil_x_deliv"] = ((1.0 / df["range_compress"].clip(0.2, 2.0).fillna(1.0)) * (df["deliv_5d"].fillna(40) / 50.0)).astype("float32")

    # Forward Targets (STRICTLY training / purged!)
    c_t1 = g["adj_close"].shift(-1).astype("float32")
    c_t11 = g["adj_close"].shift(-11).astype("float32")
    c_t21 = g["adj_close"].shift(-21).astype("float32")
    c_t41 = g["adj_close"].shift(-41).astype("float32")
    df["fwd_ret10"] = ((c_t11 / c_t1) - 1.0).astype("float32")
    df["fwd_ret20"] = ((c_t21 / c_t1) - 1.0).astype("float32")
    df["fwd_ret40"] = ((c_t41 / c_t1) - 1.0).astype("float32")

    # Clean swing barrier labels (zero lookahead at inference!)
    min_l5 = g["adj_low"].transform(lambda s: s.shift(-2).rolling(5, min_periods=4).min().shift(-4)).astype("float32")
    min_l10 = g["adj_low"].transform(lambda s: s.shift(-2).rolling(10, min_periods=8).min().shift(-9)).astype("float32")
    min_l20 = g["adj_low"].transform(lambda s: s.shift(-2).rolling(20, min_periods=15).min().shift(-19)).astype("float32")
    df["y_mon10"] = ((df["fwd_ret10"] >= 0.08) & ((min_l5 / c_t1 - 1.0) > -0.04)).astype("int8")
    df["y_mon20"] = ((df["fwd_ret20"] >= 0.12) & ((min_l10 / c_t1 - 1.0) > -0.05)).astype("int8")
    df["y_mon40"] = ((df["fwd_ret40"] >= 0.20) & ((min_l20 / c_t1 - 1.0) > -0.08)).astype("int8")
    df["y_radj20"] = (df["fwd_ret20"].clip(-0.35, 0.70) / (df["natr14"].clip(1.5, 10.0) / 100.0)).astype("float32")

    anom_f41 = g["is_unadjusted_anomaly"].transform(lambda s: s.shift(-1).rolling(41, min_periods=1).max().shift(-40).fillna(0)).astype("bool")
    df["_train_anom_free"] = ~anom_f41
    df.drop(columns=["_up", "_tr", "_dpt", "_tkt", "_dcr", "_gt_vwap", "_amihud"], inplace=True)

    macro_df = pd.DataFrame({
        "b50": b50, "b200": b200, "b50_chg5": b50 - b50.shift(5), "b50_chg10": b50 - b50.shift(10),
        "nsei_e50_dist": ((nsei / nsei_e50) - 1.0) * 100.0,
        "nsei_e200_dist": ((nsei / nsei_e200) - 1.0) * 100.0,
        "mid_e200_dist": ((mid100 / mid_e200) - 1.0) * 100.0,
        "sc_e200_dist": ((cnxsc / sc_e200) - 1.0) * 100.0,
        "mn_ratio_e50": ((mn_ratio / mn_e50) - 1.0) * 100.0,
        "mn_roc20": mn_roc20, "sec_b50": sec_b50, "sec_disp": sec_disp,
        "vix_level": vix, "vix_pct252": vix.rolling(252, min_periods=60).rank(pct=True),
        "vix_chg5": vix.pct_change(5) * 100.0,
        "crude_ret21": crude.pct_change(21) * 100.0,
        "usdinr_ret21": usdinr.pct_change(21) * 100.0,
        "tnx_chg21": tnx.diff(21),
        "mkt_r5": nsei_r5, "mkt_r21": nsei_r21, "mkt_r63": nsei_r63,
        "g4_on": g4_on.astype(np.int8),
    }, index=cal).astype("float32")
    df = df.merge(macro_df, left_on="date", right_index=True, how="left")

    # Idiosyncratic excess momentum vs Nifty 50!
    df["ex_r5"] = (df["ret_5d"] - df["mkt_r5"]).astype("float32")
    df["ex_r21"] = (df["ret_21d"] - df["mkt_r21"]).astype("float32")
    df["ex_r63"] = (df["ret_63d"] - df["mkt_r63"]).astype("float32")

    liq_m = (df["series"] == "EQ") & df["close"].between(20.0, 8000.0) & (df["avg_turn20"] >= 2.0) & df["natr14"].notna() & df["pos_52w"].notna()
    liq = df.loc[liq_m].copy()
    rk_cols = [
        "comp_rs", "ex_r21", "ex_r63", "pos_52w", "dist_52h", "dist_ema200", "natr14",
        "avg_turn20", "amihud_20", "deliv_pct", "deliv_5d", "deliv_z60", "dpt_rel",
        "ticket_rel", "inst_footprint", "deliv_surge", "rvol", "vwap_ctrl_10",
        "range_compress", "quiet_accum", "coil_x_deliv", "rsi2", "skew_20",
    ]
    for col in rk_cols:
        liq[f"rk_{col}"] = liq.groupby("date")[col].rank(pct=True).astype("float32")

    liq["ry_fwd20"] = liq.groupby("date")["fwd_ret20"].rank(pct=True).astype("float32")
    liq["ry_fwd40"] = liq.groupby("date")["fwd_ret40"].rank(pct=True).astype("float32")
    liq["ry_radj20"] = liq.groupby("date")["y_radj20"].rank(pct=True).astype("float32")

    # Execution matrices (2018-2026)
    sim_start = pd.Timestamp("2018-01-01")
    sim_dates = cal[cal >= sim_start]
    df_e = df[df["date"] >= sim_start].copy()
    syms = np.sort(df_e["symbol"].unique())
    s2i = {s: i for i, s in enumerate(syms)}
    d2i = {d: i for i, d in enumerate(sim_dates)}
    df_e["d_id"] = df_e["date"].map(d2i).values
    df_e["s_id"] = df_e["symbol"].map(s2i).values

    nD, nS = len(sim_dates), len(syms)
    mats = {k: np.full((nD, nS), np.nan, dtype=np.float32) for k in ("o", "h", "l", "c", "e10", "e15", "e20", "e50")}
    di, si = df_e["d_id"].values, df_e["s_id"].values
    for k, col in [("o", "adj_open"), ("h", "adj_high"), ("l", "adj_low"), ("c", "adj_close"), ("e10", "ema10"), ("e15", "ema15"), ("e20", "ema20"), ("e50", "ema50")]:
        mats[k][di, si] = df_e[col].values
    lock_m = np.zeros((nD, nS), dtype=bool)
    anom_m = np.zeros((nD, nS), dtype=bool)
    lock_m[di, si] = df_e["is_circuit_locked"].values
    anom_m[di, si] = df_e["is_unadjusted_anomaly"].values

    liq["d_id"] = liq["date"].map(d2i).fillna(-1).astype("int32")
    liq["s_id"] = liq["symbol"].map(s2i).fillna(-1).astype("int32")

    # Precompute GOLDBEES > EMA50 idle daily return (strictly lagged d-1!)
    gc = gold_c.reindex(sim_dates).ffill()
    ge50 = gc.ewm(span=50, adjust=False).mean()
    g_ret = gc.pct_change().fillna(0.0).clip(-0.15, 0.15).values
    g_sig = (gc > ge50).shift(1).fillna(False).values
    g_flips = np.abs(np.diff(g_sig.astype(int), prepend=0))
    rf_d = (1.06) ** (1.0 / 252.0) - 1.0
    gold_idle = np.where(g_sig, g_ret, rf_d) - g_flips * 0.0018

    print(f"    Panel ready: {len(liq):,} rows | Exec {nD}d x {nS} syms in {time.time() - t0:.1f}s")
    return {
        "liq": liq, "dates": sim_dates, "syms": syms,
        "g4": g4_on.reindex(sim_dates).fillna(False).values,
        "gold_idle": gold_idle,
        "rf_idle": np.full(nD, rf_d, dtype=np.float64),
        "lock": lock_m, "anom": anom_m, **mats,
    }


def train_bagged_wf(D: dict) -> pd.DataFrame:
    print("[2/4] Training 3-seed bagged walk-forward swing models (2018-2026, 45d purge)...")
    t0 = time.time()
    liq = D["liq"]

    base_feats = [
        "ret_1d", "ret_2d", "ret_3d", "ret_5d", "ret_10d", "ret_21d", "ret_63d", "ret_126d", "ret_252d",
        "ex_r5", "ex_r21", "ex_r63", "comp_rs", "mom_12_1", "rs_accel",
        "dist_ema10", "dist_ema20", "dist_ema50", "dist_ema200",
        "pos_52w", "pos_63d", "dist_52h", "dd_63h", "dd_10h", "hh20_brk", "range_compress",
        "clv", "upper_wick", "lower_wick", "gap_pct", "intraday_ret",
        "natr14", "vol_ratio_5_20", "brk_atr_str", "skew_20",
        "up_frac_10", "up_frac_20", "rsi2", "rsi14",
        "rvol", "trades_rvol", "log_turn20", "amihud_20",
        "deliv_pct", "deliv_5d", "deliv_20d", "deliv_60d", "deliv_z20", "deliv_z60", "deliv_trend",
        "dpt_rel", "ticket_rel", "inst_footprint", "deliv_surge", "vwap_ctrl_10", "close_vs_vwap",
        "quiet_accum", "pead_proxy", "deliv_x_clv", "coil_x_deliv",
    ]
    rk_feats = [c for c in liq.columns if c.startswith("rk_")]
    mac_feats = [
        "b50", "b200", "b50_chg5", "b50_chg10", "nsei_e50_dist", "nsei_e200_dist",
        "mid_e200_dist", "sc_e200_dist", "mn_ratio_e50", "mn_roc20", "sec_b50", "sec_disp",
        "vix_level", "vix_pct252", "vix_chg5", "crude_ret21", "usdinr_ret21", "tnx_chg21",
    ]
    feats = base_feats + rk_feats + mac_feats

    uniq_dates = np.array(sorted(liq["date"].unique()))
    te_all_m = (liq["date"] >= pd.Timestamp("2018-01-01")).values
    oos = liq.loc[te_all_m, [
        "date", "d_id", "s_id", "symbol", "adj_high", "adj_close", "atr14", "natr14",
        "is_circuit_locked", "g4_on", "avg_turn20", "deliv_5d",
        "fwd_ret10", "fwd_ret20", "fwd_ret40",
    ]].copy()

    pcols = ["p_b40", "p_mon40", "p_mon20", "p_mon10", "p_radj20"]
    for pc in pcols:
        oos[pc] = np.nan

    for yr in TEST_YEARS:
        ys, ye = pd.Timestamp(f"{yr}-01-01"), pd.Timestamp(f"{yr}-12-31")
        fi = int(np.searchsorted(uniq_dates, np.datetime64(ys)))
        pc_idx = max(0, fi - PURGE_DAYS)
        tr_dates = set(uniq_dates[:pc_idx + 1][::4])
        tr_m = (liq["date"].isin(tr_dates) & liq["_train_anom_free"] & (liq["g4_on"] == 1) & liq["ry_fwd40"].notna()).values
        if tr_m.sum() < 2000:
            tr_m = (liq["date"].isin(tr_dates) & liq["_train_anom_free"] & liq["ry_fwd20"].notna()).values
        tr = liq.loc[tr_m]
        te_m = ((oos["date"] >= ys) & (oos["date"] <= ye)).values
        te_idx = oos.index[te_m]
        X_tr = tr[feats].values.astype(np.float32)
        X_te = liq.loc[te_idx, feats].values.astype(np.float32)

        def _bag_reg(y_arr):
            pred = np.zeros(len(X_te), dtype=np.float64)
            ok = np.isfinite(y_arr)
            for sd in SEEDS:
                m = HistGradientBoostingRegressor(
                    max_iter=130, max_leaf_nodes=31, min_samples_leaf=200,
                    learning_rate=0.05, l2_regularization=12.0, random_state=sd + yr * 7,
                )
                m.fit(X_tr[ok], y_arr[ok])
                pred += m.predict(X_te)
            return (pred / len(SEEDS)).astype(np.float32)

        def _bag_cls(y_arr):
            pred = np.zeros(len(X_te), dtype=np.float64)
            for sd in SEEDS:
                m = HistGradientBoostingClassifier(
                    max_iter=130, max_leaf_nodes=31, min_samples_leaf=200,
                    learning_rate=0.05, l2_regularization=12.0, random_state=sd + yr * 13,
                )
                m.fit(X_tr, y_arr)
                pred += m.predict_proba(X_te)[:, 1]
            return (pred / len(SEEDS)).astype(np.float32)

        oos.loc[te_idx, "p_b40"] = _bag_reg(tr["ry_fwd40"].values)
        oos.loc[te_idx, "p_radj20"] = _bag_reg(tr["ry_radj20"].values)
        oos.loc[te_idx, "p_mon40"] = _bag_cls(tr["y_mon40"].values)
        oos.loc[te_idx, "p_mon20"] = _bag_cls(tr["y_mon20"].values)
        oos.loc[te_idx, "p_mon10"] = _bag_cls(tr["y_mon10"].values)
        print(f"    Year {yr} (train<={str(uniq_dates[pc_idx])[:10]}, n_tr={len(tr):6,})")

    print(f"    3-seed bagged training completed in {time.time() - t0:.1f}s")
    return oos


def make_cands(df: pd.DataFrame, mask: np.ndarray, col: str, head_n: int = 20) -> dict:
    sub = df.loc[mask, ["d_id", "s_id", "adj_close", "atr14", col]].dropna(subset=[col]).sort_values(["d_id", col], ascending=[True, False])
    out = {}
    for did, grp in sub.groupby("d_id", sort=False):
        t = grp.head(head_n)
        out[int(did)] = list(zip(t["s_id"].values.astype(int), t["adj_close"].values.astype(float), t["atr14"].values.astype(float)))
    return out


def sim(D: dict, cands: dict, start_d: str, end_d: str, cfg: dict) -> dict:
    dates = D["dates"]
    g4 = D["g4"]
    o_m, h_m, l_m, c_m = D["o"], D["h"], D["l"], D["c"]
    e10_m, e15_m, e20_m = D["e10"], D["e15"], D["e20"]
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
    tier_w = cfg.get("tier_w", None)         # e.g. (0.50, 0.30, 0.20)
    trail = cfg.get("trail", "e20")          # "e10", "e15", "e20"
    max_hold = cfg.get("max_hold", None)     # e.g. 15 or 20
    dm_days = cfg.get("dm_days", None)       # dead-money cut day (e.g. 7)
    dm_min = float(cfg.get("dm_min", 0.01))  # min gain (+1%) to survive dead-money cut
    tp_pct = cfg.get("tp_pct", None)         # optional partial TP
    t1_frac = float(cfg.get("t1_frac", 0.0))
    t1_be = bool(cfg.get("t1_be", False))
    pyr_gain = cfg.get("pyr_gain", None)     # optional +35% add-on at >= pyr_gain (e.g. 0.10)
    sl_atr = float(cfg.get("sl_atr", 2.5))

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

        is_bear = not g4[d]
        max_slots_today = slots if g4[d] else 0

        still_open = []
        held = set()
        for p in positions:
            sid = p["sid"]
            px_o, px_h, px_c, locked = o_m[d, sid], h_m[d, sid], c_m[d, sid], lock_m[d, sid]
            if np.isnan(px_c):
                p["miss"] += 1
                if p["miss"] >= 10:
                    gross = p["qty"] * p["last_c"] * 0.99
                    proc = gross * (1.0 - fee) - dp_fee
                    cash += proc
                    fy_pnl += proc - p["cost_rem"]
                    trades.append(((proc - p["cost_rem"] + p["realized"]) / p["cost_orig"] * 100.0, d - p["ent_d"]))
                    continue
                still_open.append(p); held.add(sid); continue

            if anom_m[d, sid] or (p["last_c"] > 0 and abs(float(px_c) / p["last_c"] - 1.0) > 0.35):
                proc = p["qty"] * p["last_c"] * (1.0 - fee) - dp_fee
                cash += proc
                fy_pnl += proc - p["cost_rem"]
                trades.append(((proc - p["cost_rem"] + p["realized"]) / p["cost_orig"] * 100.0, d - p["ent_d"]))
                continue

            p["miss"] = 0
            p["last_c"] = float(px_c)
            if p["pend_exit"]:
                if not locked:
                    proc = p["qty"] * float(px_o) * (1.0 - slip) * (1.0 - fee) - dp_fee
                    cash += proc
                    fy_pnl += proc - p["cost_rem"]
                    trades.append(((proc - p["cost_rem"] + p["realized"]) / p["cost_orig"] * 100.0, d - p["ent_d"]))
                    continue
                still_open.append(p); held.add(sid); continue

            hd = d - p["ent_d"]
            gain = float(px_c) / p["avg_px"] - 1.0

            # Optional pyramiding (+35% once when winning & above E10 in Bull)
            if (
                pyr_gain is not None and not p["pyramided"] and not locked and g4[d]
                and hd >= 3 and gain >= pyr_gain and not np.isnan(e10_m[d, sid]) and px_c > e10_m[d, sid]
            ):
                add_amt = min(cash, p["cost_orig"] * 0.35)
                if add_amt >= 2000.0:
                    add_px = float(px_c) * (1.0 + slip)
                    add_q = (add_amt * (1.0 - fee)) / add_px
                    p["avg_px"] = (p["qty"] * p["avg_px"] + add_q * add_px) / (p["qty"] + add_q)
                    p["qty"] += add_q
                    p["cost_rem"] += add_amt
                    p["cost_orig"] += add_amt
                    p["sl"] = max(p["sl"], p["avg_px"] * 0.98)
                    cash -= add_amt
                    p["pyramided"] = True

            do_exit = False
            exit_px = float(px_c) * (1.0 - slip)

            if px_c <= p["sl"]:
                do_exit = True
            elif tp_pct is not None and t1_frac > 0.0 and not p["t1_done"]:
                tp_px = p["avg_px"] * (1.0 + tp_pct)
                if not np.isnan(px_h) and float(px_h) >= tp_px:
                    fill_t1 = max(tp_px, float(px_o)) if (not np.isnan(px_o) and float(px_o) > tp_px) else tp_px
                    qs = p["qty"] * t1_frac
                    cs = p["cost_rem"] * t1_frac
                    proc = qs * fill_t1 * (1.0 - fee) - dp_fee
                    cash += proc
                    p["realized"] += (proc - cs)
                    fy_pnl += (proc - cs)
                    p["qty"] -= qs
                    p["cost_rem"] -= cs
                    p["t1_done"] = True
                    if t1_be:
                        p["sl"] = max(p["sl"], p["avg_px"] * 1.006)

            if not do_exit:
                if is_bear and hd >= 3 and not np.isnan(e10_m[d, sid]) and px_c < e10_m[d, sid]:
                    do_exit = True
                elif dm_days is not None and hd >= dm_days and gain < dm_min and not p["t1_done"]:
                    do_exit = True
                elif max_hold is not None and hd >= max_hold:
                    do_exit = True
                elif trail == "e10" and hd >= 3 and not np.isnan(e10_m[d, sid]) and px_c < e10_m[d, sid]:
                    do_exit = True
                elif trail == "e15" and hd >= 4 and not np.isnan(e15_m[d, sid]) and px_c < e15_m[d, sid]:
                    do_exit = True
                elif trail == "e20" and hd >= 5 and not np.isnan(e20_m[d, sid]) and px_c < e20_m[d, sid]:
                    do_exit = True

            if do_exit:
                if locked:
                    p["pend_exit"] = True
                    still_open.append(p); held.add(sid)
                else:
                    proc = p["qty"] * exit_px * (1.0 - fee) - dp_fee
                    cash += proc
                    fy_pnl += proc - p["cost_rem"]
                    trades.append(((proc - p["cost_rem"] + p["realized"]) / p["cost_orig"] * 100.0, hd))
            else:
                still_open.append(p); held.add(sid)

        positions = still_open
        eq_pre = cash + sum(p["qty"] * p["last_c"] for p in positions)

        if max_slots_today > 0 and len(positions) < max_slots_today:
            for sid, sig_c, sig_atr in pend:
                if len(positions) >= max_slots_today or sid in held:
                    continue
                px_o, px_c = o_m[d, sid], c_m[d, sid]
                if np.isnan(px_o) or np.isnan(px_c) or lock_m[d, sid] or anom_m[d, sid]:
                    continue
                if sig_c > 0 and ((float(px_c) / sig_c - 1.0) * 100.0) > 9.0:
                    continue
                fill_px = float(px_c) * (1.0 + slip)
                if tier_w is not None:
                    w = tier_w[min(len(positions), len(tier_w) - 1)]
                    budget = min(cash, eq_pre * w)
                else:
                    budget = min(cash, eq_pre / max(1, max_slots_today))
                if budget < 2000.0:
                    continue
                qty = (budget * (1.0 - fee)) / fill_px
                cash -= budget
                positions.append({
                    "sid": sid, "qty": qty, "avg_px": fill_px, "cost_orig": budget, "cost_rem": budget,
                    "realized": 0.0, "t1_done": False, "pyramided": False,
                    "sl": fill_px - sl_atr * sig_atr, "ent_d": d,
                    "last_c": float(px_c), "miss": 0, "pend_exit": False,
                })
                held.add(sid)

        eq_curve[si] = cash + sum(p["qty"] * p["last_c"] for p in positions)
        pend = []
        if d < d1 and max_slots_today > 0 and d in cands:
            for item in cands[d]:
                if item[0] not in held:
                    pend.append(item)

    if apply_stcg and fy_pnl > 0:
        cash -= fy_pnl * 0.20
        eq_curve[-1] -= fy_pnl * 0.20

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
    return {
        "eq": round(float(eq_curve[-1])), "cagr": round(cagr, 1), "dd": round(max_dd, 1),
        "sh": round(sh, 2), "wr": round(np.mean([x > 0 for x in rets]) * 100.0, 1) if rets else 0.0,
        "pf": _pf(rets), "pf_nt5": _pf(rets[:-5]) if len(rets) > 8 else _pf(rets),
        "n": len(rets), "hold": round(float(np.mean([t[1] for t in trades])), 1) if trades else 0.0,
        "m_med": round(float(mr.median()), 1), "m_pos": round(float((mr > 0).mean() * 100.0), 1),
        "m_ge10": round(float((mr >= 10.0).mean() * 100.0), 1),
    }


def main():
    t_s = time.time()
    D = build_panel()
    oos = train_bagged_wf(D)
    oos.to_parquet(PREDS_PARQUET, index=False)

    def _rk(c):
        return oos.groupby("date")[c].rank(pct=True)

    # Check individual OOS daily mean ICs!
    print("\n[3/4] === 3-SEED BAGGED OOS DAILY MEAN RANK IC (2018-2026) ===")
    for pc, tgt in [("p_b40", "fwd_ret40"), ("p_radj20", "fwd_ret20"), ("p_mon40", "fwd_ret40"), ("p_mon20", "fwd_ret20"), ("p_mon10", "fwd_ret10")]:
        sb = oos[oos["g4_on"] == 1][["date", pc, tgt]].dropna()
        ics = [spearmanr(g[pc], g[tgt]).statistic for _, g in sb.groupby("date") if len(g) >= 30]
        ics = [x for x in ics if np.isfinite(x)]
        print(f"  {pc:12s} vs {tgt:9s} (Bull): {np.mean(ics):+.4f}")

    # Clean Equal-Weight Composite Scores (zero cherry-picked weights!)
    oos["s_b40_m40"] = ((_rk("p_b40") + _rk("p_mon40")) / 2.0).astype("float32")
    oos["s_m10_m20"] = ((_rk("p_mon10") + _rk("p_mon20")) / 2.0).astype("float32")
    oos["s_m20_m40"] = ((_rk("p_mon20") + _rk("p_mon40")) / 2.0).astype("float32")
    oos["s_all_mon"] = ((_rk("p_mon10") + _rk("p_mon20") + _rk("p_mon40")) / 3.0).astype("float32")
    oos["s_super_bag"] = ((_rk("p_b40") + _rk("p_mon40") + _rk("p_mon20") + _rk("p_radj20")) / 4.0).astype("float32")
    oos["s_power3"] = ((_rk("p_b40") + _rk("p_mon40") + _rk("p_mon20")) / 3.0).astype("float32")

    m_ok = (~oos["is_circuit_locked"]).values & oos["atr14"].notna().values & (oos["d_id"].values >= 0)
    pools = {
        "b40_m40": make_cands(oos, m_ok, "s_b40_m40", 20),
        "m10_m20": make_cands(oos, m_ok, "s_m10_m20", 20),
        "m20_m40": make_cands(oos, m_ok, "s_m20_m40", 20),
        "all_mon": make_cands(oos, m_ok, "s_all_mon", 20),
        "super_bag": make_cands(oos, m_ok, "s_super_bag", 20),
        "power3": make_cands(oos, m_ok, "s_power3", 20),
        "m20_only": make_cands(oos, m_ok, "p_mon20", 20),
        "m10_only": make_cands(oos, m_ok, "p_mon10", 20),
    }

    tests = [
        # Multi-horizon bagged signal comparison (3S, E20, GoldTrend)
        ("BAG3: B40+M40 (50/50) | E20, 3S", "b40_m40", {}),
        ("BAG3: M10 only (fast) | E20, 3S", "m10_only", {}),
        ("BAG3: M20 only (swing)| E20, 3S", "m20_only", {}),
        ("BAG3: M10+M20 (fast)  | E20, 3S", "m10_m20", {}),
        ("BAG3: M20+M40 (swing) | E20, 3S", "m20_m40", {}),
        ("BAG3: AllMon (10/20/40)| E20, 3S", "all_mon", {}),
        ("BAG3: Power3(B40,M40,M20)| E20, 3S", "power3", {}),
        ("BAG3: SuperBag4       | E20, 3S", "super_bag", {}),
        # True Swing Exit / Horizon Tests on Power3 & B40+M40
        ("SWING: B40+M40 | E10 trail (fast!)", "b40_m40", {"trail": "e10"}),
        ("SWING: B40+M40 | E15 trail", "b40_m40", {"trail": "e15"}),
        ("SWING: B40+M40 | Max 15D + E20", "b40_m40", {"max_hold": 15}),
        ("SWING: B40+M40 | Max 20D + E20", "b40_m40", {"max_hold": 20}),
        ("SWING: B40+M40 | DeadCut D7 <+1%", "b40_m40", {"dm_days": 7, "dm_min": 0.01}),
        ("SWING: B40+M40 | Tier 50/30/20", "b40_m40", {"tier_w": (0.50, 0.30, 0.20)}),
        ("SWING: B40+M40 | Pyramid +35%@+10%", "b40_m40", {"pyr_gain": 0.10}),
        ("SWING: B40+M40 | Half@+7%+BE+E20", "b40_m40", {"tp_pct": 0.07, "t1_frac": 0.5, "t1_be": True}),
        ("SWING: B40+M40 | 4S + E20", "b40_m40", {"slots": 4}),
        ("SWING: B40+M40 | 2S + E20", "b40_m40", {"slots": 2}),
        ("SWING: Power3  | Tier 50/30/20", "power3", {"tier_w": (0.50, 0.30, 0.20)}),
        ("SWING: Power3  | Pyramid +35%@+10%", "power3", {"pyr_gain": 0.10}),
        ("SWING: Power3  | Half@+7%+BE+E20", "power3", {"tp_pct": 0.07, "t1_frac": 0.5, "t1_be": True}),
        ("SWING: Power3  | E15 + Tier 50/30/20", "power3", {"trail": "e15", "tier_w": (0.50, 0.30, 0.20)}),
        ("SWING: Power3  | 4S + E20", "power3", {"slots": 4}),
        ("SWING: M20+M40 | Half@+7%+BE+E20", "m20_m40", {"tp_pct": 0.07, "t1_frac": 0.5, "t1_be": True}),
        ("SWING: M20+M40 | Pyramid +35%@+10%", "m20_m40", {"pyr_gain": 0.10}),
        # Torture test (0.35% slip & REAL Rs20k + DP + STCG)
        ("TORT: B40+M40 | 0.35% slip, E20", "b40_m40", {"slip": 0.0035}),
        ("TORT: B40+M40 | Rs20k+DP+STCG (E20)", "b40_m40", {"start_cap": 20000, "dp_fee": 15.93, "stcg": True}),
        ("TORT: B40+M40 | Rs20k+Half@7%+DP+STCG", "b40_m40", {"tp_pct": 0.07, "t1_frac": 0.5, "t1_be": True, "start_cap": 20000, "dp_fee": 15.93, "stcg": True}),
        ("TORT: Power3  | Rs20k+DP+STCG (E20)", "power3", {"start_cap": 20000, "dp_fee": 15.93, "stcg": True}),
        ("TORT: AllMon  | Rs20k+DP+STCG (E20)", "all_mon", {"start_cap": 20000, "dp_fee": 15.93, "stcg": True}),
    ]

    print("\n[4/4] === PHASE 9 BAGGED SWING AMPLIFIER (2018-2026, ZERO LOOKAHEAD, GOLDBEES>E50 IDLE) ===")
    hdr = f"{'Strategy':37s} | {'CAGR':>6s} {'DD':>6s} {'Sh':>4s} {'WR':>5s} {'PF':>4s} {'NT5':>4s} {'Hold':>5s} | {'MoMed':>5s} {'%Pos':>5s} {'%>10':>5s} | {'F18-19':>6s} {'F20-22':>6s} {'F23-26':>6s}"
    print(hdr)
    print("-" * len(hdr))
    res = []
    for lbl, pk, cfg in tests:
        r9 = sim(D, pools[pk], "2018-01-01", "2026-11-27", cfg)
        fa = sim(D, pools[pk], "2018-01-01", "2019-12-31", cfg)
        fb = sim(D, pools[pk], "2020-01-01", "2022-12-31", cfg)
        fc = sim(D, pools[pk], "2023-01-01", "2026-11-27", cfg)
        print(
            f"{lbl:37s} | {r9['cagr']:+5.1f}% {r9['dd']:5.1f}% {r9['sh']:4.2f} {r9['wr']:4.1f}% {r9['pf']:4.2f} {r9['pf_nt5']:4.2f} {r9['hold']:4.1f}d | "
            f"{r9['m_med']:+4.1f}% {r9['m_pos']:4.1f}% {r9['m_ge10']:4.1f}% | {fa['cagr']:+5.1f}% {fb['cagr']:+5.1f}% {fc['cagr']:+5.1f}%"
        )
        res.append({"label": lbl, "y9": r9, "f18_19": fa, "f20_22": fb, "f23_26": fc})

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"runtime_sec": round(time.time() - t_s, 1), "results": res}, f, indent=2)
    print(f"\nSaved Phase 9 -> {OUT_JSON} ({time.time() - t_s:.1f}s)")


if __name__ == "__main__":
    main()
