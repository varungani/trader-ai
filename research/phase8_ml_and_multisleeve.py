"""
Phase 8: Leak-Free Walk-Forward ML Cross-Sectional Discovery & Multi-Sleeve Engine (2018-2026)

Upgrades vs Phase 5-7:
  1. ZERO lookahead: completely removes `_anom_fwd60` (.shift(-60)) entry filter.
     Handles impossible corporate-action jumps (>35% single-day unadjusted discontinuity)
     causally on open positions (marks neutral at last valid close).
  2. Rich causal feature set (~50 features): price/momentum, short-term reversal (RSI-2, Z-20),
     Bhavcopy delivery microstructure (deliv_5d, dpt_rel, ticket_rel, inst_footprint, VWAP ctrl),
     liquidity/volatility (Amihud, VCP ATR ratio), macro/regime (India VIX, Crude, USDINR, US10Y,
     Smallcap/Midcap/Nifty trends & breadth), and stationary cross-sectional daily ranks.
  3. Expanding-window walk-forward ML (2018-2026) with a 45-trading-day purge gap:
       - Ridge (CS-rank linear baseline)
       - HistGradientBoostingRegressor (Bull 20D rank, Bull 40D rank, Bear 10D rank, Uncond 20D)
       - HistGradientBoostingClassifier (Clean Right-Tail Monster: fwd40 >= +20% & min_low20 > -8%)
  4. Orthogonal sleeves tested independently and combined:
       - Pure ML Momentum Discovery (no S2 rule gate) & ML-ranked S2
       - Bear-regime mean-reversion / capitulation-absorption sleeve
       - Real NSE Defensive ETF Rotation (GOLDBEES / MON100 / SILVERBEES trend-gated vs LIQUIDBEES)
       - Inverse-ATR risk-parity sizing & concentration tests (2S / 3S / 4S / 5S)
  5. Honest reporting: 2018-2026 full, 3 rolling folds (18-19, 20-22, 23-26), noTop5 PF,
     Hard-Years PF (18,19,22,25,26), Sharpe, Calmar, yearly returns, and post-20% STCG estimate.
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
from sklearn.linear_model import Ridge

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAKE_DIR = os.path.join(ROOT, "data", "research_lake")
OUT_JSON = os.path.join(LAKE_DIR, "phase8_ml_and_multisleeve.json")
PREDS_PARQUET = os.path.join(LAKE_DIR, "phase8_oos_preds.parquet")

TEST_YEARS = list(range(2018, 2027))
PURGE_DAYS = 45


def _compute_rsi(series: pd.Series, period: int) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def build_causal_data() -> dict:
    """Build full causal feature panel, OHLC execution matrices, macro regimes, and ETF prices."""
    t0 = time.time()
    print("[1/5] Loading 10Y NSE parquet lake & macro series...")
    df_raw = pd.read_parquet(os.path.join(LAKE_DIR, "nse_10y_clean.parquet"))
    macro = pd.read_parquet(os.path.join(LAKE_DIR, "macro_10y.parquet"))

    # Extract real tradeable defensive/global ETFs separately BEFORE stripping ETFs from equity pool
    etf_syms = ["GOLDBEES", "SILVERBEES", "MON100", "NIFTYBEES", "LIQUIDBEES"]
    df_etf = df_raw[df_raw["symbol"].isin(etf_syms) & (df_raw["series"] == "EQ")].copy()
    df_etf = df_etf.sort_values(["symbol", "date"]).drop_duplicates(subset=["symbol", "date"], keep="last")

    # Equity pool: EQ + BE for continuity (entries strictly restricted to EQ!)
    is_re = df_raw["symbol"].str.contains(r"-RE\d*$", regex=True, na=False)
    is_etf = df_raw["symbol"].str.contains(r"ETF|BEES|GOLD|NIFTY|GILT|LIQUID|SDL|BHARAT22|SENSEX", regex=True, na=False)
    df = df_raw[df_raw["series"].isin(["EQ", "BE"]) & (~is_re) & (~is_etf)].copy()
    df = df.sort_values(["symbol", "date", "series"]).drop_duplicates(subset=["symbol", "date"], keep="first").reset_index(drop=True)
    del df_raw

    cal = pd.DatetimeIndex(sorted(df["date"].unique()))
    n_all = len(cal)

    # ── Macro & Regime Matrix (strictly causal <= date d) ──
    def _m(sym: str) -> pd.Series:
        s = macro[macro["symbol"] == sym].set_index("date")["close"].sort_index()
        return s.reindex(cal).ffill()

    nsei = _m("^NSEI")
    mid100 = _m("^NSMIDCP")
    cnxsc = _m("^CNXSC")
    vix = _m("^INDIAVIX")
    crude = _m("CL=F")
    usdinr = _m("INR=X")
    tnx = _m("^TNX")

    nsei_e50 = nsei.ewm(span=50, adjust=False).mean()
    nsei_e200 = nsei.ewm(span=200, adjust=False).mean()
    mid_e200 = mid100.ewm(span=200, adjust=False).mean()
    sc_e200 = cnxsc.ewm(span=200, adjust=False).mean()
    mn_ratio = mid100 / nsei.replace(0.0, np.nan)
    mn_e50 = mn_ratio.ewm(span=50, adjust=False).mean()
    mn_roc20 = (mn_ratio / mn_ratio.shift(20) - 1.0) * 100.0

    # Sector momentum (average/dispersion across sectors as macro risk gauge)
    sec_syms = ["^NSEBANK", "^CNXIT", "^CNXAUTO", "^CNXPHARMA", "^CNXENERGY", "^CNXINFRA", "^CNXFMCG", "^CNXMETAL", "^CNXREALTY"]
    sec_rets = pd.DataFrame({s: _m(s).pct_change(21) * 100.0 for s in sec_syms if not _m(s).isna().all()})
    sec_above50 = pd.DataFrame({s: (_m(s) > _m(s).ewm(span=50, adjust=False).mean()).astype(float) for s in sec_syms if not _m(s).isna().all()})
    sec_breadth = sec_above50.mean(axis=1) * 100.0
    sec_disp = sec_rets.std(axis=1)

    # ETF matrices indexed on cal
    etf_close = df_etf.pivot(index="date", columns="symbol", values="adj_close").reindex(cal).ffill()
    etf_open = df_etf.pivot(index="date", columns="symbol", values="adj_open").reindex(cal).ffill()

    # ── Per-stock Causal Technical & Microstructure Features ──
    print(f"[2/5] Engineering causal features on {len(df):,} rows x {df['symbol'].nunique()} symbols...")
    g = df.groupby("symbol", group_keys=False)
    o = df["adj_open"].astype("float32")
    h = df["adj_high"].astype("float32")
    l = df["adj_low"].astype("float32")
    c = df["adj_close"].astype("float32")
    v = df["adj_volume"].astype("float32")
    vwap = df["adj_vwap"].where(df["adj_vwap"] > 0, c).astype("float32")
    prev_c = g["adj_close"].shift(1).astype("float32")

    ema10 = g["adj_close"].transform(lambda s: s.ewm(span=10, adjust=False).mean()).astype("float32")
    ema20 = g["adj_close"].transform(lambda s: s.ewm(span=20, adjust=False).mean()).astype("float32")
    ema50 = g["adj_close"].transform(lambda s: s.ewm(span=50, adjust=False).mean()).astype("float32")
    ema200 = g["adj_close"].transform(lambda s: s.ewm(span=200, adjust=False).mean()).astype("float32")

    df["ema10"] = ema10
    df["ema20"] = ema20
    df["ema50"] = ema50
    df["ema200"] = ema200
    df["above_ema50"] = (c > ema50)
    df["above_ema200"] = (c > ema200)
    df["stage2"] = (c > ema50) & (ema50 > ema200)

    # Breadth strictly on liquid EQ (point-in-time)
    liq_b = df[(df["series"] == "EQ") & (df["close"] >= 15.0) & (df["turnover_cr"] >= 0.5)]
    b50 = liq_b.groupby("date")["above_ema50"].mean().reindex(cal).ffill() * 100.0
    b200 = liq_b.groupby("date")["above_ema200"].mean().reindex(cal).ffill() * 100.0
    b50_chg5 = b50 - b50.shift(5)
    b50_chg10 = b50 - b50.shift(10)

    stealth_warn = ((mn_ratio < mn_e50) & (mn_roc20 < -1.5)) | ((b50 < 45.0) & (b50_chg10 < -3.0))
    g4_on = (mid100 >= mid_e200) & (b200 >= 40.0)
    g7_on = ~stealth_warn

    # Returns & momentum
    df["ret_1d"] = ((c / prev_c) - 1.0) * 100.0
    for k in (2, 3, 5, 10, 21, 63, 126, 252):
        df[f"ret_{k}d"] = g["adj_close"].pct_change(k).astype("float32") * 100.0
    df["comp_rs"] = (0.50 * df["ret_21d"] + 0.30 * df["ret_63d"] + 0.20 * df["ret_126d"]).astype("float32")
    df["rs_accel"] = (df["ret_21d"] - df["ret_63d"] / 3.0).astype("float32")
    df["mom_12_1"] = (df["ret_252d"] - df["ret_21d"]).astype("float32")

    df["dist_ema10"] = ((c / ema10) - 1.0) * 100.0
    df["dist_ema20"] = ((c / ema20) - 1.0) * 100.0
    df["dist_ema50"] = ((c / ema50) - 1.0) * 100.0
    df["dist_ema200"] = ((c / ema200) - 1.0) * 100.0

    # High/Low channels
    h252 = g["adj_high"].transform(lambda s: s.rolling(252, min_periods=180).max()).astype("float32")
    l252 = g["adj_low"].transform(lambda s: s.rolling(252, min_periods=180).min()).astype("float32")
    h63 = g["adj_high"].transform(lambda s: s.rolling(63, min_periods=40).max()).astype("float32")
    l63 = g["adj_low"].transform(lambda s: s.rolling(63, min_periods=40).min()).astype("float32")
    h20_prev = g["adj_high"].transform(lambda s: s.shift(1).rolling(20, min_periods=15).max()).astype("float32")

    df["pos_52w"] = ((c - l252) / (h252 - l252).replace(0.0, np.nan)).astype("float32")
    df["pos_63d"] = ((c - l63) / (h63 - l63).replace(0.0, np.nan)).astype("float32")
    df["dd_63h"] = ((c / h63) - 1.0) * 100.0
    df["hh20_brk"] = ((c / h20_prev) - 1.0) * 100.0

    # Up-day fraction & z-score / RSI-2 / RSI-14
    df["_up"] = (c > prev_c).astype("float32")
    df["up_frac_10"] = df.groupby("symbol")["_up"].transform(lambda s: s.rolling(10, min_periods=6).mean()).astype("float32")
    df["up_frac_20"] = df.groupby("symbol")["_up"].transform(lambda s: s.rolling(20, min_periods=12).mean()).astype("float32")

    sma20 = g["adj_close"].transform(lambda s: s.rolling(20, min_periods=15).mean()).astype("float32")
    std20 = g["adj_close"].transform(lambda s: s.rolling(20, min_periods=15).std()).astype("float32")
    df["z_close_20"] = ((c - sma20) / std20.replace(0.0, np.nan)).astype("float32")
    df["rsi2"] = g["adj_close"].transform(lambda s: _compute_rsi(s, 2)).astype("float32")
    df["rsi14"] = g["adj_close"].transform(lambda s: _compute_rsi(s, 14)).astype("float32")

    # Candlestick & gaps
    rng = (h - l).replace(0.0, np.nan)
    df["clv"] = ((c - l) / rng).astype("float32")
    df["upper_wick"] = ((h - np.maximum(o, c)) / rng).astype("float32")
    df["lower_wick"] = ((np.minimum(o, c) - l) / rng).astype("float32")
    df["gap_pct"] = ((o / prev_c) - 1.0) * 100.0
    df["intraday_ret"] = ((c / o) - 1.0) * 100.0

    # Volatility, compression & liquidity
    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1).astype("float32")
    df["_tr"] = tr
    atr5 = df.groupby("symbol")["_tr"].transform(lambda s: s.rolling(5, min_periods=3).mean()).astype("float32")
    atr14 = df.groupby("symbol")["_tr"].transform(lambda s: s.rolling(14, min_periods=10).mean()).astype("float32")
    atr20 = df.groupby("symbol")["_tr"].transform(lambda s: s.rolling(20, min_periods=12).mean()).astype("float32")
    df["atr14"] = atr14
    df["natr14"] = ((atr14 / c) * 100.0).astype("float32")
    df["vol_ratio_5_20"] = (atr5 / atr20.replace(0.0, np.nan)).astype("float32")

    avg_v20 = g["adj_volume"].transform(lambda s: s.rolling(20, min_periods=10).mean()).astype("float32")
    avg_trd20 = g["trades"].transform(lambda s: s.rolling(20, min_periods=10).mean()).astype("float32")
    df["rvol"] = (v / avg_v20.replace(0.0, np.nan)).astype("float32")
    df["trades_rvol"] = (df["trades"].astype("float32") / avg_trd20.replace(0.0, np.nan)).astype("float32")
    df["avg_turn20"] = g["turnover_cr"].transform(lambda s: s.rolling(20, min_periods=10).mean()).astype("float32")
    df["log_turn20"] = np.log1p(df["avg_turn20"].clip(lower=0.0)).astype("float32")

    df["_amihud"] = (df["ret_1d"].abs() / df["turnover_cr"].replace(0.0, np.nan)).clip(0, 50).astype("float32")
    df["amihud_20"] = df.groupby("symbol")["_amihud"].transform(lambda s: s.rolling(20, min_periods=10).mean()).astype("float32")

    # 20D Up-Vol vs Down-Vol (check whether ratio survives non-linear ML)
    df["_dn_vol"] = np.where(c < prev_c, v, 0.0).astype("float32")
    df["_up_vol"] = np.where(c > prev_c, v, 0.0).astype("float32")
    uv20 = df.groupby("symbol")["_up_vol"].transform(lambda s: s.rolling(20, min_periods=10).sum())
    dv20 = df.groupby("symbol")["_dn_vol"].transform(lambda s: s.rolling(20, min_periods=10).sum())
    df["vol_asym_20"] = (uv20 / (dv20 + 1e-6)).clip(0, 20).astype("float32")

    # Delivery & Institutional Microstructure (Bhavcopy edge!)
    df["deliv_pct"] = df["deliv_pct"].astype("float32")
    df["deliv_5d"] = df.groupby("symbol")["deliv_pct"].transform(lambda s: s.rolling(5, min_periods=3).mean()).astype("float32")
    df["deliv_20d"] = df.groupby("symbol")["deliv_pct"].transform(lambda s: s.rolling(20, min_periods=10).mean()).astype("float32")
    df["deliv_lift"] = (df["deliv_pct"] - df["deliv_20d"]).astype("float32")

    deliv_shares = df["deliv_qty"].where(df["deliv_qty"] > 0, df["volume"] * (df["deliv_pct"] / 100.0)).astype("float32")
    df["_dpt"] = np.where(df["trades"] > 0, deliv_shares / df["trades"], np.nan).astype("float32")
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

    # Forward labels (ONLY for training / OOS IC evaluation — strictly purged by PURGE_DAYS!)
    c_t1 = g["adj_close"].shift(-1).astype("float32")
    c_t11 = g["adj_close"].shift(-11).astype("float32")
    c_t21 = g["adj_close"].shift(-21).astype("float32")
    c_t41 = g["adj_close"].shift(-41).astype("float32")
    df["fwd_ret10"] = ((c_t11 / c_t1) - 1.0).astype("float32")
    df["fwd_ret20"] = ((c_t21 / c_t1) - 1.0).astype("float32")
    df["fwd_ret40"] = ((c_t41 / c_t1) - 1.0).astype("float32")
    # Forward 20-day minimum low (for triple-barrier monster classification inside training ONLY)
    min_l20 = g["adj_low"].transform(lambda s: s.shift(-2).rolling(20, min_periods=15).min().shift(-19)).astype("float32")
    df["fwd_mdd20"] = ((min_l20 / c_t1) - 1.0).astype("float32")
    # Flag training rows whose forward 41-day window crossed an unadjusted anomaly (NEVER used as a trading filter!)
    anom_f41 = g["is_unadjusted_anomaly"].transform(lambda s: s.shift(-1).rolling(41, min_periods=1).max().shift(-40).fillna(0)).astype("bool")
    df["_train_anom_free"] = ~anom_f41

    # Drop temp cols
    df.drop(columns=["_up", "_tr", "_dn_vol", "_up_vol", "_dpt", "_tkt", "_dcr", "_gt_vwap", "_amihud"], inplace=True)

    # Filter simulation/ML slice to 2016-06+ (warmup done) — keep all 2016-2026 for ML training, simulate 2018-2026
    macro_df = pd.DataFrame({
        "b50": b50,
        "b200": b200,
        "b50_chg5": b50_chg5,
        "b50_chg10": b50_chg10,
        "nsei_e50_dist": ((nsei / nsei_e50) - 1.0) * 100.0,
        "nsei_e200_dist": ((nsei / nsei_e200) - 1.0) * 100.0,
        "mid_e200_dist": ((mid100 / mid_e200) - 1.0) * 100.0,
        "sc_e200_dist": ((cnxsc / sc_e200) - 1.0) * 100.0,
        "mn_ratio_e50": ((mn_ratio / mn_e50) - 1.0) * 100.0,
        "mn_roc20": mn_roc20,
        "sec_breadth": sec_breadth,
        "sec_disp": sec_disp,
        "vix_level": vix,
        "vix_pct252": vix.rolling(252, min_periods=60).rank(pct=True),
        "vix_chg5": vix.pct_change(5) * 100.0,
        "crude_ret21": crude.pct_change(21) * 100.0,
        "usdinr_ret21": usdinr.pct_change(21) * 100.0,
        "tnx_chg21": tnx.diff(21),
        "mkt_ret5": nsei.pct_change(5) * 100.0,
        "mkt_ret21": nsei.pct_change(21) * 100.0,
        "g4_on": g4_on.astype(np.int8),
        "g7_on": g7_on.astype(np.int8),
    }, index=cal).astype("float32")

    df = df.merge(macro_df, left_on="date", right_index=True, how="left")

    # Compute cross-sectional percentile ranks strictly within each date `d` across liquid EQ
    liq_mask = (
        (df["series"] == "EQ")
        & df["close"].between(20.0, 8000.0)
        & (df["avg_turn20"] >= 2.0)
        & df["natr14"].notna()
        & df["pos_52w"].notna()
    )
    rk_cols = [
        "comp_rs", "ret_5d", "ret_21d", "ret_63d", "ret_126d", "pos_52w",
        "dist_ema200", "natr14", "avg_turn20", "deliv_pct", "deliv_5d",
        "deliv_lift", "dpt_rel", "ticket_rel", "inst_footprint", "deliv_surge",
        "rvol", "vwap_ctrl_10", "rsi2", "z_close_20", "vol_ratio_5_20",
        "amihud_20", "up_frac_10", "vol_asym_20", "close_vs_vwap",
    ]
    liq_df = df.loc[liq_mask].copy()
    for col in rk_cols:
        liq_df[f"rk_{col}"] = liq_df.groupby("date")[col].rank(pct=True).astype("float32")

    # Cross-sectional ranked targets (ONLY for training/IC evaluation)
    for tgt in ("fwd_ret10", "fwd_ret20", "fwd_ret40"):
        liq_df[f"ry_{tgt}"] = liq_df.groupby("date")[tgt].rank(pct=True).astype("float32")
    liq_df["y_sharpe20"] = (liq_df["fwd_ret20"].clip(-0.4, 0.8) / (liq_df["natr14"].clip(1.5, 10.0) / 100.0)).astype("float32")
    liq_df["y_monster40"] = ((liq_df["fwd_ret40"] >= 0.20) & (liq_df["fwd_mdd20"] > -0.08)).astype("int8")

    # Phase 7 S2 Baseline flags (STRICTLY NO _anom_fwd60!)
    liq_df["is_s2_brk"] = (
        liq_df["stage2"] & (liq_df["pos_52w"] >= 0.85) & liq_df["avg_turn20"].between(2.0, 75.0)
        & (liq_df["deliv_pct"] >= 50.0) & (liq_df["deliv_5d"] >= 52.0)
        & (~((liq_df["upper_wick"] >= 0.45) & (liq_df["gap_pct"] >= 3.0)))
    )
    liq_df["is_s2_ep"] = (
        (liq_df["ret_1d"] >= 4.5) & (liq_df["clv"] >= 0.65) & (liq_df["rvol"] >= 2.5)
        & (liq_df["deliv_pct"] >= 40.0) & (liq_df["ticket_rel"] >= 1.15)
        & liq_df["above_ema50"] & (liq_df["pos_52w"] >= 0.70) & liq_df["avg_turn20"].between(2.0, 100.0)
    )
    liq_df["is_s2"] = (liq_df["is_s2_brk"] | liq_df["is_s2_ep"]) & (~liq_df["is_circuit_locked"])
    liq_df["s2_bal_score"] = (
        liq_df["inst_footprint"].clip(0, 3.5).fillna(0) * 18.0
        + liq_df["deliv_5d"].clip(30, 80).fillna(30) * 0.7
        + liq_df["comp_rs"].clip(-20, 80).fillna(0) * 0.45
        + liq_df["pos_52w"].clip(0, 1).fillna(0) * 20.0
        - liq_df["natr14"].clip(1, 10).fillna(4) * 2.5
        + np.where(liq_df["is_s2_ep"], 12.0, 0.0)
    ).astype("float32")

    # Bear-regime capitulation/accumulation candidate score (100% causal rule)
    liq_df["is_bear_rev"] = (
        (~liq_df["is_circuit_locked"])
        & (liq_df["avg_turn20"] >= 5.0)
        & ((liq_df["rsi2"] <= 12.0) | (liq_df["ret_5d"] <= -7.0))
        & (liq_df["clv"] >= 0.35)
        & (liq_df["deliv_pct"] >= 45.0)
        & (liq_df["pos_52w"] >= 0.25)
    )
    liq_df["bear_rev_score"] = (
        (100.0 - liq_df["rsi2"].clip(0, 100)) * 0.4
        + (-liq_df["ret_5d"].clip(-30, 0)) * 1.2
        + liq_df["dpt_rel"].clip(0, 4).fillna(1.0) * 18.0
        + liq_df["deliv_pct"].clip(20, 90).fillna(40.0) * 0.35
        + liq_df["clv"].fillna(0.5) * 15.0
    ).astype("float32")

    # Build fast execution OHLC matrices on 2018-01-01 .. 2026-11-27 (using ALL EQ+BE rows for continuity!)
    sim_start = pd.Timestamp("2018-01-01")
    sim_dates = cal[cal >= sim_start]
    df_exec = df[df["date"] >= sim_start].copy()
    syms = np.sort(df_exec["symbol"].unique())
    sym_to_id = {s: i for i, s in enumerate(syms)}
    date_to_id = {d: i for i, d in enumerate(sim_dates)}
    df_exec["d_id"] = df_exec["date"].map(date_to_id).values
    df_exec["s_id"] = df_exec["symbol"].map(sym_to_id).values

    nD, nS = len(sim_dates), len(syms)
    o_mat = np.full((nD, nS), np.nan, dtype=np.float32)
    h_mat = np.full((nD, nS), np.nan, dtype=np.float32)
    l_mat = np.full((nD, nS), np.nan, dtype=np.float32)
    c_mat = np.full((nD, nS), np.nan, dtype=np.float32)
    e10_mat = np.full((nD, nS), np.nan, dtype=np.float32)
    e20_mat = np.full((nD, nS), np.nan, dtype=np.float32)
    e50_mat = np.full((nD, nS), np.nan, dtype=np.float32)
    lock_mat = np.zeros((nD, nS), dtype=bool)
    anom_mat = np.zeros((nD, nS), dtype=bool)

    di, si = df_exec["d_id"].values, df_exec["s_id"].values
    o_mat[di, si] = df_exec["adj_open"].values
    h_mat[di, si] = df_exec["adj_high"].values
    l_mat[di, si] = df_exec["adj_low"].values
    c_mat[di, si] = df_exec["adj_close"].values
    e10_mat[di, si] = df_exec["ema10"].values
    e20_mat[di, si] = df_exec["ema20"].values
    e50_mat[di, si] = df_exec["ema50"].values
    lock_mat[di, si] = df_exec["is_circuit_locked"].values
    anom_mat[di, si] = df_exec["is_unadjusted_anomaly"].values

    # Map d_id, s_id onto liq_df (only for >= 2018 rows; earlier rows are pure training history)
    liq_df["d_id"] = liq_df["date"].map(date_to_id).fillna(-1).astype("int32")
    liq_df["s_id"] = liq_df["symbol"].map(sym_to_id).fillna(-1).astype("int32")

    print(f"    Built liquid ML panel: {len(liq_df):,} rows | Exec tensors: {nD}d x {nS} syms in {time.time() - t0:.1f}s")
    return {
        "liq": liq_df,
        "cal": cal,
        "dates": sim_dates,
        "syms": syms,
        "g4": g4_on.reindex(sim_dates).fillna(False).values,
        "g7": g7_on.reindex(sim_dates).fillna(False).values,
        "macro": macro_df.reindex(sim_dates),
        "etf_close": etf_close.reindex(sim_dates),
        "etf_open": etf_open.reindex(sim_dates),
        "o": o_mat, "h": h_mat, "l": l_mat, "c": c_mat,
        "e10": e10_mat, "e20": e20_mat, "e50": e50_mat,
        "lock": lock_mat, "anom": anom_mat,
    }


def run_walk_forward_ml(D: dict) -> tuple[pd.DataFrame, dict]:
    """Expanding-window walk-forward ML with 45-trading-day purge gap before each test year."""
    print("[3/5] Running strictly leak-free walk-forward ML (2018-2026, 45d purge gap)...")
    t0 = time.time()
    liq = D["liq"]

    stock_feats = [
        "ret_1d", "ret_3d", "ret_5d", "ret_10d", "ret_21d", "ret_63d", "ret_126d", "ret_252d",
        "comp_rs", "rs_accel", "mom_12_1",
        "dist_ema10", "dist_ema20", "dist_ema50", "dist_ema200",
        "pos_52w", "pos_63d", "dd_63h", "hh20_brk", "up_frac_10", "up_frac_20",
        "rsi2", "rsi14", "z_close_20", "clv", "upper_wick", "lower_wick", "gap_pct", "intraday_ret",
        "natr14", "vol_ratio_5_20", "log_turn20", "amihud_20", "vol_asym_20",
        "deliv_pct", "deliv_5d", "deliv_20d", "deliv_lift", "dpt_rel", "ticket_rel",
        "inst_footprint", "deliv_surge", "rvol", "trades_rvol", "vwap_ctrl_10", "close_vs_vwap",
    ]
    rk_feats = [f for f in liq.columns if f.startswith("rk_")]
    macro_feats = [
        "b50", "b200", "b50_chg5", "b50_chg10", "nsei_e50_dist", "nsei_e200_dist",
        "mid_e200_dist", "sc_e200_dist", "mn_ratio_e50", "mn_roc20", "sec_breadth", "sec_disp",
        "vix_level", "vix_pct252", "vix_chg5", "crude_ret21", "usdinr_ret21", "tnx_chg21",
        "mkt_ret5", "mkt_ret21",
    ]
    all_feats = stock_feats + rk_feats + macro_feats
    ridge_feats = rk_feats

    all_dates = sorted(liq["date"].unique())
    date_pos = {d: i for i, d in enumerate(all_dates)}
    uniq_dates_arr = np.array(all_dates)

    # Hold OOS prediction columns strictly for test rows (2018-2026)
    test_mask_all = (liq["date"] >= pd.Timestamp("2018-01-01")).values
    oos_df = liq.loc[test_mask_all, [
        "date", "d_id", "s_id", "symbol", "adj_high", "adj_close", "atr14", "natr14",
        "is_circuit_locked", "is_s2", "s2_bal_score", "is_bear_rev", "bear_rev_score",
        "g4_on", "g7_on", "stage2", "pos_52w", "deliv_5d", "rsi2", "avg_turn20",
        "fwd_ret10", "fwd_ret20", "fwd_ret40", "ry_fwd_ret10", "ry_fwd_ret20", "ry_fwd_ret40",
        "y_monster40",
    ]].copy()

    pred_cols = [
        "p_ridge_bull20", "p_gbdt_uncond20", "p_gbdt_bull20",
        "p_gbdt_bull40", "p_gbdt_bear10", "p_gbdt_monster40",
    ]
    for pc in pred_cols:
        oos_df[pc] = np.nan

    feat_imp_accum = np.zeros(len(all_feats), dtype=np.float64)
    feat_imp_cnt = 0

    for yr in TEST_YEARS:
        yr_start = pd.Timestamp(f"{yr}-01-01")
        yr_end = pd.Timestamp(f"{yr}-12-31")
        # Purge strictly >= 45 trading days prior to first trading day of yr
        first_test_idx = int(np.searchsorted(uniq_dates_arr, np.datetime64(yr_start)))
        purge_cutoff_idx = max(0, first_test_idx - PURGE_DAYS)
        train_cutoff_dt = uniq_dates_arr[purge_cutoff_idx]

        # Sample every 3rd trading day in train for speed & lower label autocorrelation
        train_dates_keep = set(uniq_dates_arr[:purge_cutoff_idx + 1][::3])
        tr_m = (
            liq["date"].isin(train_dates_keep)
            & liq["_train_anom_free"]
            & liq["ry_fwd_ret20"].notna()
        ).values
        tr = liq.loc[tr_m]
        te_m = ((oos_df["date"] >= yr_start) & (oos_df["date"] <= yr_end)).values
        te_idx = oos_df.index[te_m]
        te_src = liq.loc[te_idx]

        X_tr = tr[all_feats].values.astype(np.float32)
        X_te = te_src[all_feats].values.astype(np.float32)
        Xr_tr = np.nan_to_num(tr[ridge_feats].values.astype(np.float32), nan=0.5)
        Xr_te = np.nan_to_num(te_src[ridge_feats].values.astype(np.float32), nan=0.5)

        tr_g4 = (tr["g4_on"].values == 1)
        tr_bear = ~tr_g4

        # 1. Ridge linear baseline (Bull-regime CS ranks -> fwd 20D rank)
        if tr_g4.sum() > 2000:
            ridge = Ridge(alpha=500.0)
            ridge.fit(Xr_tr[tr_g4], tr["ry_fwd_ret20"].values[tr_g4])
            oos_df.loc[te_idx, "p_ridge_bull20"] = ridge.predict(Xr_te).astype(np.float32)

        # 2. Unconditional GBDT (regime-aware via macro features -> fwd 20D rank)
        m_unc = HistGradientBoostingRegressor(
            max_iter=140, max_leaf_nodes=31, min_samples_leaf=250, learning_rate=0.05,
            l2_regularization=10.0, random_state=42 + yr,
        )
        m_unc.fit(X_tr, tr["ry_fwd_ret20"].values)
        oos_df.loc[te_idx, "p_gbdt_uncond20"] = m_unc.predict(X_te).astype(np.float32)

        # 3. Bull-only GBDT -> fwd 20D rank
        if tr_g4.sum() > 2000:
            m_b20 = HistGradientBoostingRegressor(
                max_iter=140, max_leaf_nodes=31, min_samples_leaf=200, learning_rate=0.05,
                l2_regularization=10.0, random_state=142 + yr,
            )
            m_b20.fit(X_tr[tr_g4], tr["ry_fwd_ret20"].values[tr_g4])
            oos_df.loc[te_idx, "p_gbdt_bull20"] = m_b20.predict(X_te).astype(np.float32)

        # 4. Bull-only GBDT -> fwd 40D rank (multi-week winners!)
        tr_b40 = tr_g4 & tr["ry_fwd_ret40"].notna().values
        if tr_b40.sum() > 2000:
            m_b40 = HistGradientBoostingRegressor(
                max_iter=140, max_leaf_nodes=31, min_samples_leaf=200, learning_rate=0.05,
                l2_regularization=15.0, random_state=242 + yr,
            )
            m_b40.fit(X_tr[tr_b40], tr["ry_fwd_ret40"].values[tr_b40])
            oos_df.loc[te_idx, "p_gbdt_bull40"] = m_b40.predict(X_te).astype(np.float32)

            # Right-Tail Monster Classifier: P(fwd40 >= +20% AND min_low20 > -8%)
            m_cls = HistGradientBoostingClassifier(
                max_iter=140, max_leaf_nodes=31, min_samples_leaf=200, learning_rate=0.05,
                l2_regularization=15.0, random_state=342 + yr,
            )
            m_cls.fit(X_tr[tr_b40], tr["y_monster40"].values[tr_b40])
            oos_df.loc[te_idx, "p_gbdt_monster40"] = m_cls.predict_proba(X_te)[:, 1].astype(np.float32)

        # 5. Bear-only GBDT -> fwd 10D rank (reversal + institutional absorption!)
        tr_br10 = tr_bear & tr["ry_fwd_ret10"].notna().values
        if tr_br10.sum() > 1500:
            m_br = HistGradientBoostingRegressor(
                max_iter=120, max_leaf_nodes=15, min_samples_leaf=200, learning_rate=0.05,
                l2_regularization=15.0, random_state=442 + yr,
            )
            m_br.fit(X_tr[tr_br10], tr["ry_fwd_ret10"].values[tr_br10])
            oos_df.loc[te_idx, "p_gbdt_bear10"] = m_br.predict(X_te).astype(np.float32)
        else:
            # Early 2018-2019 fold may have few bear days -> fallback to unconditional 10D
            tr_10 = tr["ry_fwd_ret10"].notna().values
            m_br = HistGradientBoostingRegressor(
                max_iter=100, max_leaf_nodes=15, min_samples_leaf=250, learning_rate=0.05,
                l2_regularization=15.0, random_state=442 + yr,
            )
            m_br.fit(X_tr[tr_10], tr["ry_fwd_ret10"].values[tr_10])
            oos_df.loc[te_idx, "p_gbdt_bear10"] = m_br.predict(X_te).astype(np.float32)

        # Log quick per-year OOS Spearman IC on G4 Bull days
        sub_b = oos_df.loc[te_idx]
        sb = sub_b[(sub_b["g4_on"] == 1) & sub_b["fwd_ret20"].notna()]
        sbr = sub_b[(sub_b["g4_on"] == 0) & sub_b["fwd_ret10"].notna()]
        ic_unc = spearmanr(sb["p_gbdt_uncond20"], sb["fwd_ret20"]).statistic if len(sb) > 50 else np.nan
        ic_b40 = spearmanr(sb["p_gbdt_bull40"], sb["fwd_ret40"].fillna(0)).statistic if len(sb) > 50 else np.nan
        ic_br = spearmanr(sbr["p_gbdt_bear10"], sbr["fwd_ret10"]).statistic if len(sbr) > 50 else np.nan
        print(f"    Year {yr} (train<={str(train_cutoff_dt)[:10]}, n_tr={len(tr):6,}, n_te={len(te_idx):6,}) | Bull20 IC={ic_unc:+.4f} Bull40 IC={ic_b40:+.4f} Bear10 IC={ic_br:+.4f}")

        # Quick feature correlation proxy against latest test preds (zero leakage into fit)
        if yr == 2026:
            X_imp = np.nan_to_num(X_te[::10], nan=0.0)
            p_imp = oos_df.loc[te_idx, "p_gbdt_bull20"].values[::10]
            # Univariate |corr| with model predictions tells which features drive GBDT splits
            corrs = []
            for j, fn in enumerate(all_feats):
                col_j = X_imp[:, j]
                if np.std(col_j) > 1e-9:
                    c_val = np.corrcoef(col_j, p_imp)[0, 1]
                    if np.isfinite(c_val):
                        corrs.append((fn, round(float(c_val), 4)))
            corrs.sort(key=lambda x: abs(x[1]), reverse=True)
            top_drivers_2026 = corrs[:20]

    # Compute overall OOS ICs (Bull vs Bear vs All)
    ic_summary = {}
    def _mean_daily_ic(sub: pd.DataFrame, score_col: str, tgt_col: str) -> float:
        ics = []
        s2 = sub[[ "date", score_col, tgt_col ]].dropna()
        for _, grp in s2.groupby("date"):
            if len(grp) >= 30:
                val = spearmanr(grp[score_col], grp[tgt_col]).statistic
                if np.isfinite(val):
                    ics.append(val)
        return round(float(np.mean(ics)), 4) if ics else 0.0

    for col in pred_cols + ["s2_bal_score"]:
        ic_summary[col] = {
            "all_20d": _mean_daily_ic(oos_df, col, "fwd_ret20"),
            "bull_20d": _mean_daily_ic(oos_df[oos_df["g4_on"] == 1], col, "fwd_ret20"),
            "bull_40d": _mean_daily_ic(oos_df[oos_df["g4_on"] == 1], col, "fwd_ret40"),
            "bear_10d": _mean_daily_ic(oos_df[oos_df["g4_on"] == 0], col, "fwd_ret10"),
        }

    # Build standardized ensemble score inside each date (mean rank across models)
    oos_df["p_ens_bull"] = (
        oos_df.groupby("date")["p_gbdt_bull20"].rank(pct=True) * 0.35
        + oos_df.groupby("date")["p_gbdt_bull40"].rank(pct=True) * 0.35
        + oos_df.groupby("date")["p_gbdt_monster40"].rank(pct=True) * 0.30
    ).astype("float32")
    oos_df["p_ens_blend"] = (
        oos_df.groupby("date")["p_gbdt_uncond20"].rank(pct=True) * 0.30
        + oos_df["p_ens_bull"] * 0.50
        + oos_df.groupby("date")["p_ridge_bull20"].rank(pct=True) * 0.20
    ).astype("float32")
    ic_summary["p_ens_bull"] = {
        "all_20d": _mean_daily_ic(oos_df, "p_ens_bull", "fwd_ret20"),
        "bull_20d": _mean_daily_ic(oos_df[oos_df["g4_on"] == 1], "p_ens_bull", "fwd_ret20"),
        "bull_40d": _mean_daily_ic(oos_df[oos_df["g4_on"] == 1], "p_ens_bull", "fwd_ret40"),
        "bear_10d": _mean_daily_ic(oos_df[oos_df["g4_on"] == 0], "p_ens_bull", "fwd_ret10"),
    }

    print(f"    Completed walk-forward ML in {time.time() - t0:.1f}s")
    print("\n=== OOS MEAN DAILY SPEARMAN RANK IC (2018-2026) ===")
    for k, v in ic_summary.items():
        print(f"  {k:20s} | All20={v['all_20d']:+.4f} | Bull20={v['bull_20d']:+.4f} | Bull40={v['bull_40d']:+.4f} | Bear10={v['bear_10d']:+.4f}")

    return oos_df, {"ic_summary": ic_summary, "top_drivers_2026": top_drivers_2026}


def build_cands_map(df: pd.DataFrame, mask: np.ndarray, score_col: str, head_n: int = 20) -> dict:
    sub = df.loc[mask, ["d_id", "s_id", "adj_high", "adj_close", "atr14", "natr14", score_col]].dropna(subset=[score_col]).copy()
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
            top[score_col].values.astype(float),
        ))
    return cands


def compute_idle_daily_return(D: dict, mode: str) -> np.ndarray:
    """
    Causal daily return earned on IDLE cash (strictly lagged signal from day d-1!):
      - 'cash0': 0%
      - 'rf6': 6% p.a. (LIQUIDBEES proxy)
      - 'gold_trend': GOLDBEES when GOLDBEES close[d-1] > EMA50[d-1], else 6% liquid
      - 'etf_mom': best of (GOLDBEES, MON100, SILVERBEES) available & > EMA50[d-1] by 63d ret, else 6% liquid
    """
    dates = D["dates"]
    nD = len(dates)
    rf_d = (1.06) ** (1.0 / 252.0) - 1.0
    if mode == "cash0":
        return np.zeros(nD, dtype=np.float64)
    if mode == "rf6":
        return np.full(nD, rf_d, dtype=np.float64)

    ec = D["etf_close"]
    rets = ec.pct_change().fillna(0.0).clip(-0.15, 0.15)
    e50 = ec.ewm(span=50, adjust=False).mean()
    mom63 = ec.pct_change(63)
    out = np.full(nD, rf_d, dtype=np.float64)

    if mode == "gold_trend" and "GOLDBEES" in ec.columns:
        sig = (ec["GOLDBEES"] > e50["GOLDBEES"]).shift(1).fillna(False).values
        gr = rets["GOLDBEES"].values
        # Apply small switch friction proxy (~0.18% each time sig flips)
        flips = np.abs(np.diff(sig.astype(int), prepend=0))
        out = np.where(sig, gr, rf_d) - flips * 0.0018
    elif mode == "etf_mom":
        cands_e = [x for x in ["GOLDBEES", "MON100", "SILVERBEES"] if x in ec.columns]
        prev_choice = "CASH"
        for i in range(1, nD):
            best_sym = "CASH"
            best_m = 0.0
            for sym in cands_e:
                cv = ec[sym].iloc[i - 1]
                ev = e50[sym].iloc[i - 1]
                mv = mom63[sym].iloc[i - 1]
                if pd.notna(cv) and pd.notna(ev) and pd.notna(mv) and cv > ev and mv > best_m:
                    best_m = float(mv)
                    best_sym = sym
            sw_cost = 0.0020 if best_sym != prev_choice else 0.0
            prev_choice = best_sym
            r_today = float(rets[best_sym].iloc[i]) if best_sym != "CASH" else rf_d
            out[i] = r_today - sw_cost
    return out


def simulate_portfolio(
    D: dict,
    cands_bull: dict | None,
    start_date: str,
    end_date: str,
    cfg: dict,
    cands_bear: dict | None = None,
) -> dict:
    """
    Leak-free daily event-driven portfolio simulator (zero _anom_fwd60!).
    Models: 0.20% slippage + 0.175% statutory fees each leg = 0.75% round-trip,
    circuit locks, causal corporate-action neutral exit on >35% single-day discontinuity,
    optional bear sleeve, and optional real NSE ETF idle-cash rotation.
    """
    dates = D["dates"]
    g4, g7 = D["g4"], D["g7"]
    o_mat, h_mat, l_mat, c_mat = D["o"], D["h"], D["l"], D["c"]
    e10_mat, e20_mat, e50_mat = D["e10"], D["e20"], D["e50"]
    lock_mat, anom_mat = D["lock"], D["anom"]

    idle_rets = compute_idle_daily_return(D, cfg.get("idle", "rf6"))
    mask_w = (dates >= pd.Timestamp(start_date)) & (dates <= pd.Timestamp(end_date))
    d_idxs = np.where(mask_w)[0]
    d0, d1 = int(d_idxs[0]), int(d_idxs[-1])

    cash = 100000.0
    positions: list[dict] = []
    pend_bull: list[tuple] = []
    pend_bear: list[tuple] = []
    trades: list[tuple[int, float, str]] = []
    eq_curve = np.zeros(len(d_idxs), dtype=np.float64)
    ca_exits = 0

    slots_bull = int(cfg.get("slots", 3))
    slots_bear = int(cfg.get("bear_slots", 0))
    regime_mode = cfg.get("regime", "G4")       # "G4", "NONE", "HYB_320"
    entry_mode = cfg.get("entry", "late_9")     # "late_9" or "next_close" or "next_open"
    trail_mode = cfg.get("trail", "e20")        # "e20", "10w", "e50", "runway_25"
    sizing = cfg.get("sizing", "equal")         # "equal", "inv_vol", "tier"
    bear_def = bool(cfg.get("bear_def", True))
    sl_atr = float(cfg.get("sl_atr", 2.5))
    min_hold_bull = int(cfg.get("min_hold_bull", 5))
    bear_max_hold = int(cfg.get("bear_max_hold", 10))
    bear_tp = float(cfg.get("bear_tp", 0.10))
    rebal_hold_days = int(cfg.get("rebal_hold", 0))  # if >0, max hold for direct ML rotation

    for step_i, d in enumerate(range(d0, d1 + 1)):
        if cash > 0:
            cash *= (1.0 + idle_rets[d])

        is_friday = (d + 1 >= len(dates)) or (dates[d].isocalendar()[1] != dates[d + 1].isocalendar()[1])
        is_deep_bear = not g4[d]

        if regime_mode == "NONE":
            max_bull_today = slots_bull
        elif regime_mode == "G4":
            max_bull_today = slots_bull if g4[d] else 0
        elif regime_mode == "HYB_320":
            max_bull_today = slots_bull if (g4[d] and g7[d]) else (max(1, slots_bull - 1) if g4[d] else 0)
        else:
            max_bull_today = slots_bull
        max_bear_today = slots_bear if is_deep_bear else 0

        # ── 1. Manage Open Positions ──
        still_open = []
        held_sids = set()
        for pos in positions:
            sid = pos["sid"]
            px_o, px_c, locked = o_mat[d, sid], c_mat[d, sid], lock_mat[d, sid]

            if np.isnan(px_c):
                pos["miss_cnt"] += 1
                if pos["miss_cnt"] >= 10:
                    exit_px = pos["last_valid_c"] * 0.990
                    proceeds = pos["qty"] * exit_px * (1.0 - 0.00175)
                    cash += proceeds
                    trades.append((pos["ent_yr"], (proceeds / pos["cost"] - 1.0) * 100.0, pos["sleeve"]))
                    continue
                still_open.append(pos)
                held_sids.add(sid)
                continue

            # Causal corporate-action discontinuity guard (impossible on NSE under 20% daily band!)
            if anom_mat[d, sid] or (pos["last_valid_c"] > 0 and abs(float(px_c) / pos["last_valid_c"] - 1.0) > 0.35):
                ca_exits += 1
                proceeds = pos["qty"] * pos["last_valid_c"] * (1.0 - 0.00175)
                cash += proceeds
                trades.append((pos["ent_yr"], (proceeds / pos["cost"] - 1.0) * 100.0, pos["sleeve"]))
                continue

            pos["miss_cnt"] = 0
            pos["last_valid_c"] = float(px_c)

            if pos["pending_exit"]:
                if not locked:
                    exit_px = float(px_o) * 0.9980
                    proceeds = pos["qty"] * exit_px * (1.0 - 0.00175)
                    cash += proceeds
                    trades.append((pos["ent_yr"], (proceeds / pos["cost"] - 1.0) * 100.0, pos["sleeve"]))
                    continue
                still_open.append(pos)
                held_sids.add(sid)
                continue

            held_days = d - pos["ent_d"]
            gain = float(px_c) / pos["ent_px"] - 1.0
            if gain >= 0.25:
                pos["unlocked"] = True

            do_exit = False
            if pos["sleeve"] == "BEAR":
                if px_c <= pos["sl"] or gain >= bear_tp or held_days >= bear_max_hold or (g4[d] and held_days >= 3):
                    do_exit = True
            else:
                if px_c <= pos["sl"]:
                    do_exit = True
                elif bear_def and is_deep_bear and held_days >= 3 and not np.isnan(e10_mat[d, sid]) and px_c < e10_mat[d, sid]:
                    do_exit = True
                elif rebal_hold_days > 0 and held_days >= rebal_hold_days:
                    do_exit = True
                elif trail_mode == "10w":
                    if is_friday and held_days >= 7 and not np.isnan(e50_mat[d, sid]) and px_c < e50_mat[d, sid]:
                        do_exit = True
                elif trail_mode == "e50":
                    if held_days >= min_hold_bull and not np.isnan(e50_mat[d, sid]) and px_c < e50_mat[d, sid]:
                        do_exit = True
                elif trail_mode == "runway_25":
                    if pos["unlocked"]:
                        if not np.isnan(e50_mat[d, sid]) and px_c < e50_mat[d, sid]:
                            do_exit = True
                    elif held_days >= min_hold_bull and not np.isnan(e20_mat[d, sid]) and px_c < e20_mat[d, sid]:
                        do_exit = True
                else:  # "e20"
                    if held_days >= min_hold_bull and not np.isnan(e20_mat[d, sid]) and px_c < e20_mat[d, sid]:
                        do_exit = True

            if do_exit:
                if locked:
                    pos["pending_exit"] = True
                    still_open.append(pos)
                    held_sids.add(sid)
                else:
                    exit_px = float(px_c) * 0.9980
                    proceeds = pos["qty"] * exit_px * (1.0 - 0.00175)
                    cash += proceeds
                    trades.append((pos["ent_yr"], (proceeds / pos["cost"] - 1.0) * 100.0, pos["sleeve"]))
            else:
                still_open.append(pos)
                held_sids.add(sid)

        positions = still_open
        cur_eq_pre = cash + sum(p["qty"] * p["last_valid_c"] for p in positions)
        bull_open = sum(1 for p in positions if p["sleeve"] == "BULL")
        bear_open = sum(1 for p in positions if p["sleeve"] == "BEAR")

        # ── 2. Enter Bull Sleeve ──
        if max_bull_today > 0 and bull_open < max_bull_today:
            for sid, piv, sig_c, sig_atr, sig_natr in pend_bull:
                if bull_open >= max_bull_today or sid in held_sids:
                    continue
                px_o, px_h, px_l, px_c = o_mat[d, sid], h_mat[d, sid], l_mat[d, sid], c_mat[d, sid]
                if np.isnan(px_o) or np.isnan(px_c) or lock_mat[d, sid] or anom_mat[d, sid]:
                    continue
                fill_px = None
                if entry_mode == "late_9":
                    rng_d = px_h - px_l
                    clv_d = (px_c - px_l) / rng_d if rng_d > 0 else 0.5
                    chg_d = (px_c / sig_c - 1.0) * 100.0 if sig_c > 0 else 0.0
                    if px_h >= piv and px_c >= piv and clv_d >= 0.60 and chg_d <= 9.0:
                        fill_px = float(px_c) * 1.0020
                elif entry_mode == "next_close":
                    chg_d = (px_c / sig_c - 1.0) * 100.0 if sig_c > 0 else 0.0
                    if chg_d <= 9.0:
                        fill_px = float(px_c) * 1.0020
                elif entry_mode == "next_open":
                    gap = (px_o / sig_c - 1.0) * 100.0 if sig_c > 0 else 0.0
                    if -4.0 <= gap <= 5.0:
                        fill_px = float(px_o) * 1.0020
                if fill_px is None:
                    continue

                if sizing == "inv_vol":
                    # Target ~1.0% risk per 1% daily ATR normalized vs 3.5% baseline, capped [0.4, 1.35]
                    base_b = cur_eq_pre / max(1, max_bull_today)
                    vol_mult = np.clip(3.5 / max(1.5, sig_natr), 0.55, 1.25)
                    slot_budget = min(cash, base_b * vol_mult)
                elif sizing == "tier":
                    tw = (0.45, 0.33, 0.22) if max_bull_today == 3 else (0.55, 0.45)
                    slot_budget = min(cash, cur_eq_pre * tw[min(bull_open, len(tw) - 1)])
                else:
                    slot_budget = min(cash, cur_eq_pre / max(1, max_bull_today))

                if slot_budget < 2000.0:
                    continue
                qty = slot_budget / (fill_px * 1.00175)
                cash -= slot_budget
                positions.append({
                    "sid": sid, "qty": qty, "ent_px": fill_px, "cost": slot_budget,
                    "sl": fill_px - sl_atr * sig_atr, "ent_d": d, "ent_yr": int(dates[d].year),
                    "last_valid_c": float(px_c), "miss_cnt": 0, "pending_exit": False,
                    "unlocked": False, "sleeve": "BULL",
                })
                held_sids.add(sid)
                bull_open += 1

        # ── 3. Enter Bear Sleeve (Mean-Reversion / Bear ML) ──
        if max_bear_today > 0 and bear_open < max_bear_today:
            bear_budget_frac = float(cfg.get("bear_cap_frac", 0.50))  # conservative max 50% equity in bear bounces!
            for sid, piv, sig_c, sig_atr, sig_natr in pend_bear:
                if bear_open >= max_bear_today or sid in held_sids:
                    continue
                px_o, px_h, px_l, px_c = o_mat[d, sid], h_mat[d, sid], l_mat[d, sid], c_mat[d, sid]
                if np.isnan(px_o) or np.isnan(px_c) or lock_mat[d, sid] or anom_mat[d, sid]:
                    continue
                chg_d = (px_c / sig_c - 1.0) * 100.0 if sig_c > 0 else 0.0
                if chg_d > 7.0:
                    continue
                fill_px = float(px_c) * 1.0020
                slot_budget = min(cash, (cur_eq_pre * bear_budget_frac) / max(1, max_bear_today))
                if slot_budget < 2000.0:
                    continue
                qty = slot_budget / (fill_px * 1.00175)
                cash -= slot_budget
                positions.append({
                    "sid": sid, "qty": qty, "ent_px": fill_px, "cost": slot_budget,
                    "sl": fill_px - 2.0 * sig_atr, "ent_d": d, "ent_yr": int(dates[d].year),
                    "last_valid_c": float(px_c), "miss_cnt": 0, "pending_exit": False,
                    "unlocked": False, "sleeve": "BEAR",
                })
                held_sids.add(sid)
                bear_open += 1

        eq_curve[step_i] = cash + sum(p["qty"] * p["last_valid_c"] for p in positions)
        pend_bull = []
        pend_bear = []
        if d < d1:
            if max_bull_today > 0 and cands_bull and d in cands_bull:
                for sid, sig_h, sig_c, sig_atr, sig_natr, _sc in cands_bull[d]:
                    if sid not in held_sids:
                        pend_bull.append((sid, sig_h * 1.002, sig_c, sig_atr, sig_natr))
            if max_bear_today > 0 and cands_bear and d in cands_bear:
                for sid, sig_h, sig_c, sig_atr, sig_natr, _sc in cands_bear[d]:
                    if sid not in held_sids:
                        pend_bear.append((sid, sig_h * 1.002, sig_c, sig_atr, sig_natr))

    # ── Metrics ──
    w_dates = dates[d0:d1 + 1]
    eq_s = pd.Series(eq_curve, index=w_dates)
    final_eq = float(eq_curve[-1])
    years_n = max(0.2, (w_dates[-1] - w_dates[0]).days / 365.25)
    cagr = ((final_eq / 100000.0) ** (1.0 / years_n) - 1.0) * 100.0
    max_dd = float(((eq_curve / np.maximum.accumulate(eq_curve) - 1.0) * 100.0).min())
    cal = abs(cagr / max_dd) if max_dd < 0 else 9.9
    dret = eq_s.pct_change().dropna()
    sh = float((dret.mean() / (dret.std() + 1e-12)) * np.sqrt(252))

    rets = [r for _, r, _ in trades]
    rs = sorted(rets)

    def _pf(arr):
        neg = abs(sum(x for x in arr if x <= 0))
        return round(sum(x for x in arr if x > 0) / neg, 2) if neg > 0 else 9.9

    def _sub_pf(keep_yrs: set[int]) -> float:
        sub = [r for y, r, _ in trades if y in keep_yrs]
        return _pf(sub) if sub else 0.0

    yr_rets = {}
    for y in range(w_dates[0].year, w_dates[-1].year + 1):
        se = eq_s[eq_s.index.year == y]
        if se.empty:
            continue
        pe = eq_s[eq_s.index.year < y]
        sv = float(pe.iloc[-1]) if not pe.empty else 100000.0
        yr_rets[str(y)] = round((float(se.iloc[-1]) / sv - 1.0) * 100.0, 1)

    return {
        "eq": round(final_eq), "cagr": round(cagr, 1), "dd": round(max_dd, 1),
        "cal": round(cal, 2), "sh": round(sh, 2),
        "wr": round(float(np.mean([x > 0 for x in rs]) * 100.0) if rs else 0.0, 1),
        "pf": _pf(rs), "pf_nt5": _pf(rs[:-5]) if len(rs) > 8 else _pf(rs),
        "n": len(rs), "ca_exits": ca_exits,
        "loto_no2021_pf": _sub_pf({2018, 2019, 2022, 2023, 2024, 2025, 2026}),
        "hard5_pf": _sub_pf({2018, 2019, 2022, 2025, 2026}),
        "years": yr_rets,
    }


def eval_cv(D: dict, label: str, cb: dict | None, cfg: dict, cbr: dict | None = None) -> dict:
    r_all = simulate_portfolio(D, cb, "2018-01-01", "2026-11-27", cfg, cbr)
    fa = simulate_portfolio(D, cb, "2018-01-01", "2019-12-31", cfg, cbr)
    fb = simulate_portfolio(D, cb, "2020-01-01", "2022-12-31", cfg, cbr)
    fc = simulate_portfolio(D, cb, "2023-01-01", "2026-11-27", cfg, cbr)
    print(
        f"{label:40s} | 9Y={r_all['cagr']:+5.1f}% DD={r_all['dd']:5.1f}% Sh={r_all['sh']:4.2f} "
        f"Cal={r_all['cal']:4.2f} PF={r_all['pf']:4.2f}(NT5:{r_all['pf_nt5']:4.2f}) N={r_all['n']:3d} | "
        f"F18-19:{fa['cagr']:+5.1f}% F20-22:{fb['cagr']:+5.1f}% F23-26:{fc['cagr']:+5.1f}% | "
        f"no2021:{r_all['loto_no2021_pf']:4.2f} H5:{r_all['hard5_pf']:4.2f}"
    )
    return {"label": label, "y9": r_all, "f18_19": fa, "f20_22": fb, "f23_26": fc}


def main():
    t_start = time.time()
    D = build_causal_data()
    oos, ml_meta = run_walk_forward_ml(D)

    # Save compact OOS predictions parquet (gitignored under research_lake) for fast iteration
    oos.to_parquet(PREDS_PARQUET, index=False)

    print("\n[4/5] Building candidate pools (zero _anom_fwd60!)...")
    m_base_ok = (~oos["is_circuit_locked"]).values & oos["atr14"].notna().values & (oos["d_id"].values >= 0)
    m_s2 = m_base_ok & oos["is_s2"].values
    m_s2_relaxed = m_base_ok & oos["stage2"].values & (oos["pos_52w"].values >= 0.75) & (oos["deliv_5d"].values >= 45.0)
    m_bear_rev = m_base_ok & oos["is_bear_rev"].values
    m_bear_ml = m_base_ok & (oos["avg_turn20"].values >= 5.0)

    c_s2_bal = build_cands_map(oos, m_s2, "s2_bal_score", 15)
    c_s2_ens = build_cands_map(oos, m_s2, "p_ens_bull", 15)
    c_s2_b40 = build_cands_map(oos, m_s2, "p_gbdt_bull40", 15)
    c_s2_mon = build_cands_map(oos, m_s2, "p_gbdt_monster40", 15)
    c_s2r_ens = build_cands_map(oos, m_s2_relaxed, "p_ens_bull", 20)

    c_ml_ridge = build_cands_map(oos, m_base_ok, "p_ridge_bull20", 20)
    c_ml_unc = build_cands_map(oos, m_base_ok, "p_gbdt_uncond20", 20)
    c_ml_b20 = build_cands_map(oos, m_base_ok, "p_gbdt_bull20", 20)
    c_ml_b40 = build_cands_map(oos, m_base_ok, "p_gbdt_bull40", 20)
    c_ml_mon = build_cands_map(oos, m_base_ok, "p_gbdt_monster40", 20)
    c_ml_ens = build_cands_map(oos, m_base_ok, "p_ens_bull", 20)
    c_ml_blend = build_cands_map(oos, m_base_ok, "p_ens_blend", 20)

    c_bear_rev = build_cands_map(oos, m_bear_rev, "bear_rev_score", 15)
    c_bear_ml = build_cands_map(oos, m_bear_ml, "p_gbdt_bear10", 15)

    print("\n[5/5] === HEAD-TO-HEAD WALK-FORWARD BACKTEST (2018-2026, ZERO LOOKAHEAD, 0.75% RT COST) ===")
    experiments = [
        # Baseline & S2 upgrades
        ("0. BASE EX1 (S2+BalRank, Late9, E20, 6%)", c_s2_bal, None, {"slots": 3, "regime": "G4", "entry": "late_9", "trail": "e20"}),
        ("1. S2 + ML_Ens Rank (Late9, E20)", c_s2_ens, None, {"slots": 3, "regime": "G4", "entry": "late_9", "trail": "e20"}),
        ("2. S2 + ML_Bull40 Rank (Late9, E20)", c_s2_b40, None, {"slots": 3, "regime": "G4", "entry": "late_9", "trail": "e20"}),
        ("3. S2 + ML_Monster40 Rank (Late9, E20)", c_s2_mon, None, {"slots": 3, "regime": "G4", "entry": "late_9", "trail": "e20"}),
        ("4. S2_Relaxed + ML_Ens (Late9, E20)", c_s2r_ens, None, {"slots": 3, "regime": "G4", "entry": "late_9", "trail": "e20"}),

        # PURE ML DISCOVERY (NO S2 rule gate!)
        ("5. PURE ML Ridge20 (Close, E20, 3S)", c_ml_ridge, None, {"slots": 3, "regime": "G4", "entry": "next_close", "trail": "e20"}),
        ("6. PURE ML GBDT_Unc20 (Close, E20, 3S)", c_ml_unc, None, {"slots": 3, "regime": "G4", "entry": "next_close", "trail": "e20"}),
        ("7. PURE ML GBDT_Bull20 (Close, E20, 3S)", c_ml_b20, None, {"slots": 3, "regime": "G4", "entry": "next_close", "trail": "e20"}),
        ("8. PURE ML GBDT_Bull40 (Close, E20, 3S)", c_ml_b40, None, {"slots": 3, "regime": "G4", "entry": "next_close", "trail": "e20"}),
        ("9. PURE ML Monster40 (Close, E20, 3S)", c_ml_mon, None, {"slots": 3, "regime": "G4", "entry": "next_close", "trail": "e20"}),
        ("10. PURE ML EnsBull (Close, E20, 3S)", c_ml_ens, None, {"slots": 3, "regime": "G4", "entry": "next_close", "trail": "e20"}),
        ("11. PURE ML EnsBull (Late9, E20, 3S)", c_ml_ens, None, {"slots": 3, "regime": "G4", "entry": "late_9", "trail": "e20"}),
        ("12. PURE ML EnsBull (Close, 10W, 3S)", c_ml_ens, None, {"slots": 3, "regime": "G4", "entry": "next_close", "trail": "10w"}),
        ("13. PURE ML EnsBull (Close, Run25, 3S)", c_ml_ens, None, {"slots": 3, "regime": "G4", "entry": "next_close", "trail": "runway_25"}),
        ("14. PURE ML EnsBull (Close, 5S, E20)", c_ml_ens, None, {"slots": 5, "regime": "G4", "entry": "next_close", "trail": "e20"}),
        ("15. PURE ML EnsBull (Close, 2S, E20)", c_ml_ens, None, {"slots": 2, "regime": "G4", "entry": "next_close", "trail": "e20"}),
        ("16. PURE ML EnsBull (NoRegime, 3S)", c_ml_ens, None, {"slots": 3, "regime": "NONE", "entry": "next_close", "trail": "e20"}),
        ("17. PURE ML EnsBlend (Close, E20, 4S)", c_ml_blend, None, {"slots": 4, "regime": "G4", "entry": "next_close", "trail": "e20"}),
        ("18. PURE ML Monster40 (Close, Run25, 3S)", c_ml_mon, None, {"slots": 3, "regime": "G4", "entry": "next_close", "trail": "runway_25"}),
        ("19. PURE ML Monster40 (InvVol, 3S)", c_ml_mon, None, {"slots": 3, "regime": "G4", "entry": "next_close", "trail": "e20", "sizing": "inv_vol"}),

        # Idle-Cash ETF Rotation (Real NSE CNC ETFs!)
        ("20. EX1 + GOLDBEES Trend Idle", c_s2_bal, None, {"slots": 3, "regime": "G4", "entry": "late_9", "trail": "e20", "idle": "gold_trend"}),
        ("21. EX1 + ETF Mom (Gold/Mon100/Silv)", c_s2_bal, None, {"slots": 3, "regime": "G4", "entry": "late_9", "trail": "e20", "idle": "etf_mom"}),
        ("22. S2+ML_Ens + ETF Mom Idle", c_s2_ens, None, {"slots": 3, "regime": "G4", "entry": "late_9", "trail": "e20", "idle": "etf_mom"}),
        ("23. PURE ML Ens + ETF Mom Idle", c_ml_ens, None, {"slots": 3, "regime": "G4", "entry": "next_close", "trail": "e20", "idle": "etf_mom"}),

        # Orthogonal Bear Sleeves (ONLY active when ~G4!)
        ("24. BEAR ONLY: Rule Rev (50% cap, 6%)", None, c_bear_rev, {"slots": 0, "bear_slots": 2, "bear_cap_frac": 0.50, "idle": "rf6"}),
        ("25. BEAR ONLY: ML Bear10 (50% cap, 6%)", None, c_bear_ml, {"slots": 0, "bear_slots": 2, "bear_cap_frac": 0.50, "idle": "rf6"}),
        ("26. EX1 + BEAR Rev (50%) + 6% Cash", c_s2_bal, c_bear_rev, {"slots": 3, "bear_slots": 2, "bear_cap_frac": 0.50, "regime": "G4", "entry": "late_9", "trail": "e20"}),
        ("27. EX1 + BEAR ML10 (50%) + ETF Mom", c_s2_bal, c_bear_ml, {"slots": 3, "bear_slots": 2, "bear_cap_frac": 0.50, "regime": "G4", "entry": "late_9", "trail": "e20", "idle": "etf_mom"}),
        ("28. S2+ML_Ens + BEAR Rev + ETF Mom", c_s2_ens, c_bear_rev, {"slots": 3, "bear_slots": 2, "bear_cap_frac": 0.50, "regime": "G4", "entry": "late_9", "trail": "e20", "idle": "etf_mom"}),
        ("29. PURE ML Ens + BEAR ML10 + ETF Mom", c_ml_ens, c_bear_ml, {"slots": 3, "bear_slots": 2, "bear_cap_frac": 0.50, "regime": "G4", "entry": "next_close", "trail": "e20", "idle": "etf_mom"}),
        ("30. PURE ML Mon40 + BEAR ML10 + ETF Mom", c_ml_mon, c_bear_ml, {"slots": 3, "bear_slots": 2, "bear_cap_frac": 0.50, "regime": "G4", "entry": "next_close", "trail": "e20", "idle": "etf_mom"}),
    ]

    results = []
    for lbl, cb, cbr, ecfg in experiments:
        results.append(eval_cv(D, lbl, cb, ecfg, cbr))

    print("\n=== YEAR-BY-YEAR BREAKDOWN (TOP 5 + BASELINE) ===")
    ranked = sorted(results, key=lambda r: (r["y9"]["sh"], r["y9"]["cagr"]), reverse=True)
    show = [results[0]] + [r for r in ranked[:6] if r["label"] != results[0]["label"]]
    for r in show:
        ys = " ".join(f"{y}:{v:+5.1f}%" for y, v in r["y9"]["years"].items())
        print(f"  {r['label']:40s} | {ys}")

    print("\n=== TOP 2026 GBDT_BULL20 FEATURE DRIVERS (|corr| with OOS preds) ===")
    for fn, cv in ml_meta["top_drivers_2026"]:
        print(f"  {fn:22s}: {cv:+.4f}")

    out_payload = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "runtime_sec": round(time.time() - t_start, 1),
        "ml_meta": ml_meta,
        "experiments": results,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out_payload, f, indent=2)
    print(f"\nSaved Phase 8 results -> {OUT_JSON} (total runtime {time.time() - t_start:.1f}s)")


if __name__ == "__main__":
    main()
