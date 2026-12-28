"""
TraderAI - Live Walk-Forward ML Signal Engine (Phase 10 Lean 5-Seed Bag + Phase 11B Breadth Thrust)
Loads the exported 5-seed bagged HistGradientBoosting bundle (`data/models/ml_b40_mon40_bag5.joblib`),
pulls the FULL liquid NSE EQ universe (`avg_turn20 >= ₹2.0 Cr`, `close` in `[20, 8000]`) directly from
official NSE Bhavcopy (`sec_bhavdata_full_*.csv` / `bhavcopy_recent.parquet`), and ranks across the
FULL market cross-section (matching Phase 10 / 11B training & backtest EXACTLY):
    ml_score = 0.50 * cs_rank(p_b40) + 0.50 * cs_rank(p_mon40)

Safety guarantees:
  - FAILS CLOSED if real Bhavcopy delivery data is unavailable or covers < min_bhav_symbols
    (prevents silently scoring with 11 NaN delivery features).
  - Safely defaults any missing feature column to NaN before inference.
  - Computes exact point-in-time `b50`, `b200`, `b50_chg5`, `b50_chg10` across the full liquid
    EQ download so Zweig Breadth Thrust (`G4 OR (b50_chg5 >= 7.0 AND b50 >= 30.0)`) is live & exact.
  - Computes live `GOLDBEES > EMA50` idle-cash signal.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL_PATH = os.path.join(ROOT, "data", "models", "ml_b40_mon40_bag5.joblib")
BHAV_PARQUET_PATH = os.path.join(ROOT, "data", "cache", "bhavcopy_recent.parquet")

MIN_BHAV_SYMBOLS_FAIL_CLOSED = 300
MIN_SCORED_SYMBOLS_FAIL_CLOSED = 200
MAX_BHAV_STALE_TRADING_DAYS = 5
YF_CHUNK_SIZE = 250

_MODEL_CACHE: Optional[dict] = None
_LIVE_REGIME_CACHE: Optional[Tuple[str, float, Dict[str, Any]]] = None


def load_ml_bundle(model_path: str = DEFAULT_MODEL_PATH) -> Optional[dict]:
    """Lazily load and cache the 5-seed bagged ML bundle."""
    global _MODEL_CACHE
    if _MODEL_CACHE is not None and model_path == DEFAULT_MODEL_PATH:
        return _MODEL_CACHE
    if not os.path.exists(model_path):
        logger.debug(f"ML bundle not found at {model_path}; skipping ML scoring.")
        return None
    try:
        import joblib
        bundle = joblib.load(model_path)
        if model_path == DEFAULT_MODEL_PATH:
            _MODEL_CACHE = bundle
        return bundle
    except Exception as e:
        logger.warning(f"Failed to load ML bundle {model_path}: {e}")
        return None


def _rsi(s: pd.Series, period: int) -> pd.Series:
    d = s.diff()
    ag = d.clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    al = (-d).clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    return 100.0 - (100.0 / (1.0 + ag / al.replace(0.0, np.nan)))


def compute_goldbees_signal(gold_df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """Return live GOLDBEES > EMA50 signal for idle-cash allocation."""
    try:
        if gold_df is None or gold_df.empty:
            from data.market_data import fetch_stock_history
            gold_df = fetch_stock_history("GOLDBEES.NS", period="1y", force_live=True)
        if gold_df is None or gold_df.empty or "Close" not in gold_df.columns:
            return {"idle_asset": "LIQUIDBEES", "gold_above_ema50": False, "gold_close": 0.0, "gold_ema50": 0.0}
        c = gold_df["Close"].dropna()
        if len(c) < 50:
            return {"idle_asset": "LIQUIDBEES", "gold_above_ema50": False, "gold_close": round(float(c.iloc[-1]), 2), "gold_ema50": 0.0}
        e50 = float(c.ewm(span=50, adjust=False).mean().iloc[-1])
        px = float(c.iloc[-1])
        above = px > e50
        return {
            "idle_asset": "GOLDBEES" if above else "LIQUIDBEES",
            "gold_above_ema50": bool(above),
            "gold_close": round(px, 2),
            "gold_ema50": round(e50, 2),
        }
    except Exception as e:
        logger.debug(f"GOLDBEES signal unavailable: {e}")
        return {"idle_asset": "LIQUIDBEES", "gold_above_ema50": False, "gold_close": 0.0, "gold_ema50": 0.0}


def compute_breadth_thrust_flag(
    g4_on: bool,
    b50_now: float,
    b50_chg5: float,
    min_chg5: float = 7.0,
    min_floor: float = 30.0,
) -> bool:
    """Zweig Breadth Thrust gate: G4 OR (5-session breadth50 surge >= +7% AND breadth50 >= 30%)."""
    if g4_on:
        return True
    if not (np.isfinite(b50_now) and np.isfinite(b50_chg5)):
        return False
    return bool(b50_chg5 >= min_chg5 and b50_now >= min_floor)


def _bhav_parquet_staleness_days() -> Tuple[Optional[str], int]:
    """Return `(max_date_str, trading_days_behind_today)` for `bhavcopy_recent.parquet`."""
    if not os.path.exists(BHAV_PARQUET_PATH):
        return None, 999
    try:
        from data.market_calendar import count_trading_days, get_ist_now
        dcol = pd.read_parquet(BHAV_PARQUET_PATH, columns=["date"])
        if dcol is None or dcol.empty:
            return None, 999
        max_dt = pd.to_datetime(dcol["date"]).max().date()
        today_d = get_ist_now().date()
        gap = max(0, int(count_trading_days(max_dt, today_d)))
        return max_dt.strftime("%Y-%m-%d"), gap
    except Exception as e:
        logger.debug(f"Bhavcopy staleness check failed: {e}")
        return None, 999


def _load_bhav_live_stats_with_meta(refresh_if_needed: bool = True) -> Tuple[Dict[str, Dict[str, float]], Optional[str], int]:
    """
    Compute exact 20D Bhavcopy delivery/trades/VWAP stats AND avg_turn20/close per NSE EQ symbol.
    Refreshes parquet cache via `get_bhavcopy_features()` if missing OR stale (>= 2 trading days behind).
    """
    max_date_str, stale_days = _bhav_parquet_staleness_days()
    if refresh_if_needed and (not os.path.exists(BHAV_PARQUET_PATH) or stale_days >= 2):
        try:
            from data.bhavcopy_delivery import get_bhavcopy_features
            get_bhavcopy_features(lookback_sessions=30)
            max_date_str, stale_days = _bhav_parquet_staleness_days()
        except Exception as e:
            logger.debug(f"Bhavcopy cache refresh skipped: {e}")

    if not os.path.exists(BHAV_PARQUET_PATH):
        return {}, max_date_str, stale_days
    try:
        df = pd.read_parquet(BHAV_PARQUET_PATH)
        if df is None or df.empty:
            return {}
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values(["symbol", "date"]).drop_duplicates(subset=["symbol", "date"], keep="last")
        g = df.groupby("symbol", group_keys=False)

        df["deliv_5d"] = g["deliv_pct"].transform(lambda s: s.rolling(5, min_periods=2).mean())
        df["deliv_20d"] = g["deliv_pct"].transform(lambda s: s.rolling(20, min_periods=5).mean())
        df["deliv_lift"] = df["deliv_pct"] - df["deliv_20d"]
        df["avg_turn20"] = g["turnover_cr"].transform(lambda s: s.rolling(20, min_periods=5).mean())

        deliv_sh = df["deliv_qty"].where(df["deliv_qty"] > 0, df["volume"] * (df["deliv_pct"] / 100.0))
        df["_dpt"] = np.where(df["trades"] > 0, deliv_sh / df["trades"], np.nan)
        df["_dpt_ma20"] = df.groupby("symbol")["_dpt"].transform(lambda s: s.rolling(20, min_periods=5).mean())
        df["dpt_rel"] = (df["_dpt"] / df["_dpt_ma20"].replace(0.0, np.nan)).clip(0, 10)
        df["inst_footprint"] = (df["deliv_pct"] / 50.0) * df["dpt_rel"].clip(0.2, 3.0)

        df["_tkt"] = np.where(df["trades"] > 0, (df["turnover_cr"] * 1e7) / df["trades"], np.nan)
        df["_tkt_ma20"] = df.groupby("symbol")["_tkt"].transform(lambda s: s.rolling(20, min_periods=5).mean())
        df["ticket_rel"] = (df["_tkt"] / df["_tkt_ma20"].replace(0.0, np.nan)).clip(0, 10)

        df["_dcr"] = df["turnover_cr"] * (df["deliv_pct"] / 100.0)
        df["_dcr_ma20"] = df.groupby("symbol")["_dcr"].transform(lambda s: s.rolling(20, min_periods=5).mean())
        df["deliv_surge"] = (df["_dcr"] / df["_dcr_ma20"].replace(0.0, np.nan)).clip(0, 20)

        df["_trd_ma20"] = df.groupby("symbol")["trades"].transform(lambda s: s.rolling(20, min_periods=5).mean())
        df["trades_rvol"] = (df["trades"] / df["_trd_ma20"].replace(0.0, np.nan)).clip(0, 20)

        if "vwap" in df.columns:
            vw = df["vwap"].where(df["vwap"] > 0, df["close"])
            df["_gt_vwap"] = (df["close"] >= vw).astype(float)
            df["vwap_ctrl_10"] = df.groupby("symbol")["_gt_vwap"].transform(lambda s: s.rolling(10, min_periods=3).mean())
            df["close_vs_vwap"] = (((df["close"] / vw) - 1.0) * 100.0).clip(-15, 15)
        else:
            df["vwap_ctrl_10"] = np.nan
            df["close_vs_vwap"] = np.nan

        latest = df.groupby("symbol", as_index=False).last()
        out: Dict[str, Dict[str, float]] = {}
        cols = (
            "close", "avg_turn20", "deliv_pct", "deliv_5d", "deliv_20d", "deliv_lift",
            "dpt_rel", "ticket_rel", "inst_footprint", "deliv_surge", "trades_rvol",
            "vwap_ctrl_10", "close_vs_vwap",
        )
        for row in latest.itertuples(index=False):
            rec = {}
            for col in cols:
                v = getattr(row, col, np.nan)
                rec[col] = float(v) if pd.notna(v) else np.nan
            out[str(row.symbol).upper().strip()] = rec
        return out, max_date_str, stale_days
    except Exception as e:
        logger.debug(f"Bhavcopy live ML stats skipped: {e}")
        return {}, max_date_str, stale_days


def _load_bhav_live_stats(refresh_if_needed: bool = True) -> Dict[str, Dict[str, float]]:
    """Backward-compatible helper returning only the Bhavcopy symbol stats map."""
    stats, _max_d, _stale = _load_bhav_live_stats_with_meta(refresh_if_needed=refresh_if_needed)
    return stats


def get_full_liquid_eq_tickers(
    bhav_stats: Dict[str, Dict[str, float]],
    min_price: float = 20.0,
    max_price: float = 8000.0,
    min_avg_turn20_cr: float = 2.0,
) -> List[str]:
    """Return ALL liquid NSE EQ tickers (`close` in [20, 8000], `avg_turn20 >= ₹2 Cr`) excluding ETFs/REs."""
    import re
    re_pat = re.compile(r"-RE\d*$")
    etf_pat = re.compile(r"ETF|BEES|GOLD|NIFTY|GILT|LIQUID|SDL|BHARAT22|SENSEX")
    out: List[str] = []
    for sym, st in bhav_stats.items():
        if re_pat.search(sym) or etf_pat.search(sym):
            continue
        px = st.get("close", np.nan)
        turn = st.get("avg_turn20", np.nan)
        if np.isfinite(px) and np.isfinite(turn) and min_price <= px <= max_price and turn >= min_avg_turn20_cr:
            out.append(f"{sym}.NS")
    return sorted(out)


def _fetch_macro_features(
    breadth_50: float,
    breadth_200: float,
    b50_chg5: float = np.nan,
    b50_chg10: float = np.nan,
) -> Tuple[Dict[str, float], bool]:
    """Fetch latest live macro features matching Phase 10's exact feature contract + live Midcap100>=200EMA flag."""
    from data.market_data import fetch_stock_history

    def _s(sym: str, period: str = "2y") -> pd.Series:
        try:
            df = fetch_stock_history(sym, period=period, force_live=True)
            if df is not None and not df.empty and "Close" in df.columns:
                return df["Close"].dropna()
        except Exception:
            pass
        return pd.Series(dtype=float)

    nsei = _s("^NSEI")
    mid100 = _s("^NSMIDCP")
    cnxsc = _s("^CNXSC")
    vix = _s("^INDIAVIX")
    crude = _s("CL=F")
    usdinr = _s("INR=X")
    tnx = _s("^TNX")

    def _ema_dist(s: pd.Series, span: int) -> float:
        if len(s) < min(span, 20):
            return np.nan
        e = float(s.ewm(span=span, adjust=False).mean().iloc[-1])
        return ((float(s.iloc[-1]) / e) - 1.0) * 100.0 if e > 0 else np.nan

    def _pct_ret(s: pd.Series, k: int) -> float:
        if len(s) <= k:
            return np.nan
        prev = float(s.iloc[-1 - k])
        return ((float(s.iloc[-1]) / prev) - 1.0) * 100.0 if prev > 0 else np.nan

    mid_e200_dist = _ema_dist(mid100, 200)
    mid_above_200 = bool(np.isfinite(mid_e200_dist) and mid_e200_dist >= 0.0)

    mn_ratio_e50 = np.nan
    mn_roc20 = np.nan
    if len(mid100) >= 60 and len(nsei) >= 60:
        al = pd.concat([mid100.rename("m"), nsei.rename("n")], axis=1).ffill().dropna()
        if len(al) >= 55:
            mr = al["m"] / al["n"].replace(0.0, np.nan)
            me = float(mr.ewm(span=50, adjust=False).mean().iloc[-1])
            mn_ratio_e50 = ((float(mr.iloc[-1]) / me) - 1.0) * 100.0 if me > 0 else np.nan
            mn_roc20 = ((float(mr.iloc[-1]) / float(mr.iloc[-21])) - 1.0) * 100.0 if len(mr) >= 21 else np.nan

    sec_syms = ["^NSEBANK", "^CNXIT", "^CNXAUTO", "^CNXPHARMA", "^CNXENERGY", "^CNXINFRA", "^CNXFMCG", "^CNXMETAL", "^CNXREALTY"]
    sec_abv, sec_r21 = [], []
    for ss in sec_syms:
        ser = _s(ss, period="1y")
        if len(ser) >= 55:
            sec_abv.append(1.0 if float(ser.iloc[-1]) > float(ser.ewm(span=50, adjust=False).mean().iloc[-1]) else 0.0)
            sec_r21.append(_pct_ret(ser, 21))
    sec_breadth = float(np.mean(sec_abv) * 100.0) if sec_abv else np.nan
    sec_disp = float(np.nanstd(sec_r21)) if sec_r21 else np.nan

    vix_lvl = float(vix.iloc[-1]) if len(vix) else np.nan
    vix_pct = float(vix.tail(252).rank(pct=True).iloc[-1]) if len(vix) >= 60 else np.nan
    vix_chg5 = _pct_ret(vix, 5)
    tnx_chg21 = float(tnx.iloc[-1] - tnx.iloc[-22]) if len(tnx) >= 22 else np.nan

    feats = {
        "b50": float(breadth_50),
        "b200": float(breadth_200),
        "b50_chg5": float(b50_chg5) if np.isfinite(b50_chg5) else np.nan,
        "b50_chg10": float(b50_chg10) if np.isfinite(b50_chg10) else np.nan,
        "nsei_e50_dist": _ema_dist(nsei, 50),
        "nsei_e200_dist": _ema_dist(nsei, 200),
        "mid_e200_dist": mid_e200_dist,
        "sc_e200_dist": _ema_dist(cnxsc, 200),
        "mn_ratio_e50": mn_ratio_e50,
        "mn_roc20": mn_roc20,
        "sec_breadth": sec_breadth,
        "sec_disp": sec_disp,
        "vix_level": vix_lvl,
        "vix_pct252": vix_pct,
        "vix_chg5": vix_chg5,
        "crude_ret21": _pct_ret(crude, 21),
        "usdinr_ret21": _pct_ret(usdinr, 21),
        "tnx_chg21": tnx_chg21,
        "mkt_ret5": _pct_ret(nsei, 5),
        "mkt_ret21": _pct_ret(nsei, 21),
    }
    return feats, mid_above_200


def _compute_stock_row(ticker: str, df: pd.DataFrame, bhav: Dict[str, float]) -> Optional[Tuple[Dict[str, Any], pd.Series, pd.Series]]:
    if df is None or df.empty or len(df) < 190:
        return None
    df = df.copy()
    df.columns = [str(c).title() for c in df.columns]
    if "Close" not in df.columns:
        return None
    df = df.dropna(subset=["Close"])
    if len(df) < 190:
        return None

    c = df["Close"].astype(float)
    o = df["Open"].astype(float) if "Open" in df.columns else c
    h = df["High"].astype(float) if "High" in df.columns else c
    l = df["Low"].astype(float) if "Low" in df.columns else c
    v = df["Volume"].astype(float).fillna(0.0) if "Volume" in df.columns else pd.Series(0.0, index=c.index)

    price = float(c.iloc[-1])
    if not (20.0 <= price <= 8000.0):
        return None

    turn_cr = (v * c) / 1e7
    avg_turn20 = float(turn_cr.tail(20).mean()) if len(turn_cr) >= 10 else 0.0
    if avg_turn20 < 2.0:
        return None

    prev_c = c.shift(1)

    def _ret(k: int) -> float:
        return float(((c.iloc[-1] / c.iloc[-1 - k]) - 1.0) * 100.0) if len(c) > k and c.iloc[-1 - k] > 0 else np.nan

    ret_1d, ret_3d, ret_5d, ret_10d = _ret(1), _ret(3), _ret(5), _ret(10)
    ret_21d, ret_63d, ret_126d, ret_252d = _ret(21), _ret(63), _ret(126), _ret(252)
    comp_rs = 0.50 * ret_21d + 0.30 * ret_63d + 0.20 * ret_126d if np.isfinite(ret_126d) else np.nan
    rs_accel = ret_21d - ret_63d / 3.0 if (np.isfinite(ret_21d) and np.isfinite(ret_63d)) else np.nan
    mom_12_1 = ret_252d - ret_21d if (np.isfinite(ret_252d) and np.isfinite(ret_21d)) else np.nan

    ema10_s = c.ewm(span=10, adjust=False).mean()
    ema20_s = c.ewm(span=20, adjust=False).mean()
    ema50_s = c.ewm(span=50, adjust=False).mean()
    ema200_s = c.ewm(span=200, adjust=False).mean()
    ema10, ema20, ema50, ema200 = float(ema10_s.iloc[-1]), float(ema20_s.iloc[-1]), float(ema50_s.iloc[-1]), float(ema200_s.iloc[-1])

    h252 = float(h.tail(252).max())
    l252 = float(l.tail(252).min())
    h63 = float(h.tail(63).max())
    l63 = float(l.tail(63).min())
    h20_prev = float(h.iloc[-21:-1].max()) if len(h) >= 21 else h63
    pos_52w = (price - l252) / (h252 - l252) if h252 > l252 else np.nan
    pos_63d = (price - l63) / (h63 - l63) if h63 > l63 else np.nan
    if not np.isfinite(pos_52w):
        return None

    up_s = (c > prev_c).astype(float)
    up_frac_10 = float(up_s.tail(10).mean())
    up_frac_20 = float(up_s.tail(20).mean())

    sma20 = float(c.tail(20).mean())
    std20 = float(c.tail(20).std())
    z_close_20 = (price - sma20) / std20 if std20 > 0 else np.nan
    rsi2 = float(_rsi(c, 2).iloc[-1])
    rsi14 = float(_rsi(c, 14).iloc[-1])

    cur_o, cur_h, cur_l = float(o.iloc[-1]), float(h.iloc[-1]), float(l.iloc[-1])
    rng = cur_h - cur_l
    clv = (price - cur_l) / rng if rng > 0 else np.nan
    upper_wick = (cur_h - max(cur_o, price)) / rng if rng > 0 else np.nan
    lower_wick = (min(cur_o, price) - cur_l) / rng if rng > 0 else np.nan
    prev_px = float(c.iloc[-2]) if len(c) >= 2 else price
    gap_pct = ((cur_o / prev_px) - 1.0) * 100.0 if prev_px > 0 else np.nan
    intraday_ret = ((price / cur_o) - 1.0) * 100.0 if cur_o > 0 else np.nan

    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr5 = float(tr.tail(5).mean())
    atr14 = float(tr.tail(14).mean())
    atr20 = float(tr.tail(20).mean())
    natr14 = (atr14 / price) * 100.0 if price > 0 else np.nan
    vol_ratio_5_20 = atr5 / atr20 if atr20 > 0 else np.nan
    if not np.isfinite(natr14) or atr14 <= 0:
        return None

    avg_v20 = float(v.tail(20).mean())
    rvol = float(v.iloc[-1]) / avg_v20 if avg_v20 > 0 else np.nan
    daily_abs_r = c.pct_change().abs() * 100.0
    amihud_20 = float((daily_abs_r / turn_cr.replace(0.0, np.nan)).clip(0, 50).tail(20).mean())

    up_vol = float((v * (c > prev_c).astype(float)).tail(20).sum())
    dn_vol = float((v * (c < prev_c).astype(float)).tail(20).sum())
    vol_asym_20 = float(np.clip(up_vol / (dn_vol + 1e-6), 0, 20))

    high_5d = float(h.tail(5).max())
    pivot_buy_stop = round(round((high_5d * 1.0015) / 0.05) * 0.05, 2)

    row = {
        "ticker": ticker,
        "name": ticker.replace(".NS", ""),
        "current_price": round(price, 2),
        "atr14": round(atr14, 2),
        "pivot_buy_stop": pivot_buy_stop,
        "max_buy_zone": round(round((pivot_buy_stop * 1.025) / 0.05) * 0.05, 2),
        "stop_loss": round(max(price - 2.5 * atr14, price * 0.85), 2),
        "target_price": round(price * 10.0, 2),
        "avg_turn20": avg_turn20,
        "avg_value_cr": round(avg_turn20, 2),
        "ret_1d": ret_1d, "ret_3d": ret_3d, "ret_5d": ret_5d, "ret_10d": ret_10d,
        "ret_21d": ret_21d, "ret_63d": ret_63d, "ret_126d": ret_126d, "ret_252d": ret_252d,
        "comp_rs": comp_rs, "rs_accel": rs_accel, "mom_12_1": mom_12_1,
        "dist_ema10": ((price / ema10) - 1.0) * 100.0 if ema10 > 0 else np.nan,
        "dist_ema20": ((price / ema20) - 1.0) * 100.0 if ema20 > 0 else np.nan,
        "dist_ema50": ((price / ema50) - 1.0) * 100.0 if ema50 > 0 else np.nan,
        "dist_ema200": ((price / ema200) - 1.0) * 100.0 if ema200 > 0 else np.nan,
        "pos_52w": pos_52w, "pos_63d": pos_63d,
        "dd_63h": ((price / h63) - 1.0) * 100.0 if h63 > 0 else np.nan,
        "hh20_brk": ((price / h20_prev) - 1.0) * 100.0 if h20_prev > 0 else np.nan,
        "up_frac_10": up_frac_10, "up_frac_20": up_frac_20,
        "rsi2": rsi2, "rsi14": rsi14, "z_close_20": z_close_20,
        "clv": clv, "upper_wick": upper_wick, "lower_wick": lower_wick,
        "gap_pct": gap_pct, "intraday_ret": intraday_ret,
        "natr14": natr14, "vol_ratio_5_20": vol_ratio_5_20,
        "log_turn20": float(np.log1p(max(0.0, avg_turn20))),
        "amihud_20": amihud_20, "vol_asym_20": vol_asym_20,
        "deliv_pct": bhav.get("deliv_pct", np.nan),
        "deliv_5d": bhav.get("deliv_5d", np.nan),
        "deliv_20d": bhav.get("deliv_20d", np.nan),
        "deliv_lift": bhav.get("deliv_lift", np.nan),
        "dpt_rel": bhav.get("dpt_rel", np.nan),
        "ticket_rel": bhav.get("ticket_rel", np.nan),
        "inst_footprint": bhav.get("inst_footprint", np.nan),
        "deliv_surge": bhav.get("deliv_surge", np.nan),
        "rvol": rvol,
        "trades_rvol": bhav.get("trades_rvol", np.nan),
        "vwap_ctrl_10": bhav.get("vwap_ctrl_10", np.nan),
        "close_vs_vwap": bhav.get("close_vs_vwap", np.nan),
    }
    abv50_tail = (c > ema50_s).tail(15).astype(float)
    abv200_tail = (c > ema200_s).tail(15).astype(float)
    return row, abv50_tail, abv200_tail


def refresh_live_ml_regime(
    tickers: Optional[List[str]] = None,
    force: bool = False,
    cache_ttl_sec: int = 300,
) -> Dict[str, Any]:
    """
    Compute SAME-DAY (d) G4 (`Midcap100 >= 200EMA` & `B200 >= 40%`) and Zweig Breadth Thrust
    (`G4 OR (b50_chg5 >= 7.0 AND b50 >= 30.0)`) live at 15:15-15:25 IST so Hawk execution
    never relies on yesterday's (d-1) `latest_scan.json` snapshot.
    """
    import time
    from data.market_calendar import get_ist_now

    global _LIVE_REGIME_CACHE
    now_ist = get_ist_now()
    today_str = now_ist.strftime("%Y-%m-%d")
    now_ts = time.time()
    if (
        not force
        and tickers is None
        and _LIVE_REGIME_CACHE is not None
        and _LIVE_REGIME_CACHE[0] == today_str
        and (now_ts - _LIVE_REGIME_CACHE[1]) < cache_ttl_sec
    ):
        return dict(_LIVE_REGIME_CACHE[2])

    bhav_stats, bhav_as_of, bhav_stale_days = _load_bhav_live_stats_with_meta(refresh_if_needed=True)
    target_tickers = list(tickers) if tickers else get_full_liquid_eq_tickers(bhav_stats)
    if len(target_tickers) < (50 if tickers is None else 1):
        return {
            "ml_status": "FAIL_CLOSED_EMPTY_UNIVERSE",
            "universe_count": 0,
            "as_of_date": today_str,
            "as_of_time": now_ist.strftime("%H:%M IST"),
            "source": "LIVE_SAME_DAY",
        }

    try:
        import yfinance as yf
        from data.market_data import fetch_stock_history

        mid_df = fetch_stock_history("^NSMIDCP", period="2y", force_live=True)
        mid_above_200 = False
        if mid_df is not None and not mid_df.empty and "Close" in mid_df.columns:
            mc = mid_df["Close"].dropna()
            if len(mc) >= 200:
                mid_above_200 = bool(float(mc.iloc[-1]) >= float(mc.ewm(span=200, adjust=False).mean().iloc[-1]))

        b50_list: List[pd.Series] = []
        b200_list: List[pd.Series] = []
        for i in range(0, len(target_tickers), YF_CHUNK_SIZE):
            chunk = target_tickers[i : i + YF_CHUNK_SIZE]
            try:
                data = yf.download(
                    chunk,
                    period="1y",
                    interval="1d",
                    group_by="ticker",
                    auto_adjust=True,
                    progress=False,
                    threads=True,
                )
            except Exception as chunk_err:
                logger.debug(f"Live regime YF chunk {i} failed: {chunk_err}")
                continue
            if data is None or data.empty:
                continue
            multi = isinstance(data.columns, pd.MultiIndex)
            for t in chunk:
                try:
                    if multi:
                        if t not in data.columns.get_level_values(0):
                            continue
                        sub = data[t]
                    else:
                        sub = data if len(chunk) == 1 else pd.DataFrame()
                    if sub.empty or "Close" not in sub.columns:
                        continue
                    cs = sub["Close"].dropna().astype(float)
                    if len(cs) < 200:
                        continue
                    e50 = cs.ewm(span=50, adjust=False).mean()
                    e200 = cs.ewm(span=200, adjust=False).mean()
                    b50_list.append((cs > e50).tail(15).astype(float))
                    b200_list.append((cs > e200).tail(15).astype(float))
                except Exception:
                    continue

        min_cov = MIN_SCORED_SYMBOLS_FAIL_CLOSED if tickers is None else 1
        if len(b50_list) < min_cov:
            return {
                "ml_status": "FAIL_CLOSED_LOW_COVERAGE",
                "universe_count": len(b50_list),
                "as_of_date": today_str,
                "as_of_time": now_ist.strftime("%H:%M IST"),
                "source": "LIVE_SAME_DAY",
            }

        b50_hist = (pd.concat(b50_list, axis=1).mean(axis=1) * 100.0).dropna()
        b200_hist = (pd.concat(b200_list, axis=1).mean(axis=1) * 100.0).dropna()
        live_b50 = float(b50_hist.iloc[-1])
        live_b200 = float(b200_hist.iloc[-1])
        b50_chg5 = float(live_b50 - b50_hist.iloc[-6]) if len(b50_hist) >= 6 else np.nan
        b50_chg10 = float(live_b50 - b50_hist.iloc[-11]) if len(b50_hist) >= 11 else np.nan

        g4_on = bool(mid_above_200 and live_b200 >= 40.0)
        thrust_on = compute_breadth_thrust_flag(g4_on, live_b50, b50_chg5, min_chg5=7.0, min_floor=30.0)

        out = {
            "ml_status": "OK",
            "source": "LIVE_SAME_DAY",
            "as_of_date": today_str,
            "as_of_time": now_ist.strftime("%H:%M IST"),
            "universe_mode": "FULL_LIQUID_EQ_GE2CR" if tickers is None else "CUSTOM",
            "universe_count": int(len(b50_list)),
            "bhavcopy_symbols": int(len(bhav_stats)),
            "bhavcopy_as_of": bhav_as_of,
            "bhavcopy_stale_days": int(bhav_stale_days),
            "b50_pct": round(live_b50, 1),
            "b200_pct": round(live_b200, 1),
            "b50_chg5_pct": round(b50_chg5, 2) if np.isfinite(b50_chg5) else None,
            "b50_chg10_pct": round(b50_chg10, 2) if np.isfinite(b50_chg10) else None,
            "midcap100_above_200ema": bool(mid_above_200),
            "g4_not_deep_bear": bool(g4_on),
            "thrust_on": bool(thrust_on),
            "thrust_only_active": bool((not g4_on) and thrust_on),
        }
        if tickers is None:
            _LIVE_REGIME_CACHE = (today_str, now_ts, dict(out))
        return out
    except Exception as e:
        logger.warning(f"Live same-day ML regime refresh failed cleanly: {e}")
        return {
            "ml_status": "ERROR",
            "error": str(e),
            "universe_count": 0,
            "as_of_date": today_str,
            "as_of_time": now_ist.strftime("%H:%M IST"),
            "source": "LIVE_SAME_DAY",
        }


def score_ml_candidates_with_regime(
    tickers: Optional[List[str]] = None,
    breadth_50: float = 50.0,
    breadth_200: float = 50.0,
    limit: int = 20,
    model_path: str = DEFAULT_MODEL_PATH,
    require_bhavcopy: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Score the FULL liquid NSE EQ universe (`avg_turn20 >= ₹2 Cr` from Bhavcopy) using Phase 10's
    5-seed bagged B40+Mon40 bundle, and return `(top_candidates, ml_regime_dict)`.

    Fails closed (returns `([], {'ml_status': 'FAIL_CLOSED_NO_BHAVCOPY'})`) when real Bhavcopy
    delivery coverage is unavailable or stale (`> MAX_BHAV_STALE_TRADING_DAYS`) and `require_bhavcopy=True`.
    """
    bundle = load_ml_bundle(model_path)
    if not bundle:
        return [], {"ml_status": "MISSING_MODEL", "universe_count": 0}

    bhav_stats = _load_bhav_live_stats(refresh_if_needed=True)
    bhav_as_of, bhav_stale_days = _bhav_parquet_staleness_days()
    if require_bhavcopy and len(bhav_stats) < MIN_BHAV_SYMBOLS_FAIL_CLOSED:
        logger.warning(
            f"ML engine fail-closed: only {len(bhav_stats)} Bhavcopy symbols (< {MIN_BHAV_SYMBOLS_FAIL_CLOSED}). "
            "Skipping ML shortlist to avoid NaN delivery degradation."
        )
        return [], {
            "ml_status": "FAIL_CLOSED_NO_BHAVCOPY",
            "bhavcopy_symbols": len(bhav_stats),
            "bhavcopy_as_of": bhav_as_of,
            "bhavcopy_stale_days": int(bhav_stale_days),
            "universe_count": 0,
        }
    if require_bhavcopy and bhav_stale_days > MAX_BHAV_STALE_TRADING_DAYS:
        logger.warning(
            f"ML engine fail-closed: Bhavcopy cache stale ({bhav_as_of}, {bhav_stale_days} trading days behind)."
        )
        return [], {
            "ml_status": "FAIL_CLOSED_STALE_BHAVCOPY",
            "bhavcopy_symbols": len(bhav_stats),
            "bhavcopy_as_of": bhav_as_of,
            "bhavcopy_stale_days": int(bhav_stale_days),
            "universe_count": 0,
        }

    # Always prefer FULL liquid NSE EQ universe from Bhavcopy (matches Phase 10/11B training!)
    target_tickers = list(tickers) if tickers else get_full_liquid_eq_tickers(bhav_stats)
    if not target_tickers:
        return [], {"ml_status": "EMPTY_UNIVERSE", "universe_count": 0}

    try:
        import yfinance as yf
        from config import TICKER_TO_SECTOR

        bhav_frames: List[Tuple[str, pd.DataFrame]] = []
        for i in range(0, len(target_tickers), YF_CHUNK_SIZE):
            chunk = target_tickers[i : i + YF_CHUNK_SIZE]
            try:
                data = yf.download(
                    chunk,
                    period="2y",
                    interval="1d",
                    group_by="ticker",
                    auto_adjust=True,
                    progress=False,
                    threads=True,
                )
            except Exception as chunk_err:
                logger.debug(f"YF chunk {i} failed: {chunk_err}")
                continue
            if data is None or data.empty:
                continue
            multi = isinstance(data.columns, pd.MultiIndex)
            for t in chunk:
                try:
                    if multi:
                        if t not in data.columns.get_level_values(0):
                            continue
                        sub = data[t].dropna(how="all")
                    else:
                        sub = data.dropna(how="all") if len(chunk) == 1 else pd.DataFrame()
                    if not sub.empty:
                        bhav_frames.append((t, sub))
                except Exception:
                    continue

        rows = []
        b50_series_list = []
        b200_series_list = []
        for t, sub in bhav_frames:
            sym = t.upper().replace(".NS", "").replace(".BO", "")
            res = _compute_stock_row(t, sub, bhav_stats.get(sym, {}))
            if res is not None:
                r, s50, s200 = res
                rows.append(r)
                b50_series_list.append(s50)
                b200_series_list.append(s200)

        if len(rows) < (MIN_SCORED_SYMBOLS_FAIL_CLOSED if require_bhavcopy else 20):
            logger.warning(f"ML engine fail-closed: only {len(rows)} valid liquid rows scored.")
            return [], {"ml_status": "FAIL_CLOSED_LOW_COVERAGE", "universe_count": len(rows)}

        # Compute exact full-universe breadth50/200 & 5D/10D breadth deltas directly from downloaded EQ series!
        b50_df = pd.concat(b50_series_list, axis=1)
        b200_df = pd.concat(b200_series_list, axis=1)
        b50_hist = (b50_df.mean(axis=1) * 100.0).dropna()
        b200_hist = (b200_df.mean(axis=1) * 100.0).dropna()

        live_b50 = float(b50_hist.iloc[-1]) if len(b50_hist) else float(breadth_50)
        live_b200 = float(b200_hist.iloc[-1]) if len(b200_hist) else float(breadth_200)
        b50_chg5 = float(live_b50 - b50_hist.iloc[-6]) if len(b50_hist) >= 6 else np.nan
        b50_chg10 = float(live_b50 - b50_hist.iloc[-11]) if len(b50_hist) >= 11 else np.nan

        macro_vals, mid_above_200 = _fetch_macro_features(live_b50, live_b200, b50_chg5, b50_chg10)
        g4_on = bool(mid_above_200 and live_b200 >= 40.0)
        thrust_on = compute_breadth_thrust_flag(g4_on, live_b50, b50_chg5, min_chg5=7.0, min_floor=30.0)

        df = pd.DataFrame(rows)
        for k, v in macro_vals.items():
            df[k] = float(v) if (v is not None and np.isfinite(v)) else np.nan

        for col in bundle.get("rk_cols", []):
            df[f"rk_{col}"] = df[col].rank(pct=True).astype("float32") if col in df.columns else np.nan

        # Safely default any missing model feature column to NaN
        all_feats = list(bundle.get("all_feats", []))
        for feat in all_feats:
            if feat not in df.columns:
                df[feat] = np.nan

        X = df[all_feats].values.astype(np.float32)
        p_b40 = np.mean([m.predict(X) for m in bundle["b40_models"]], axis=0)
        p_mon = np.mean([m.predict_proba(X)[:, 1] for m in bundle["mon_models"]], axis=0)

        df["ml_p_b40"] = p_b40
        df["ml_p_mon40"] = p_mon
        s_gbdt = 0.50 * df["ml_p_b40"].rank(pct=True) + 0.50 * df["ml_p_mon40"].rank(pct=True)

        ridge_model = bundle.get("ridge_model")
        w_ridge = float(bundle.get("w_ridge", 0.0) or 0.0)
        if ridge_model is not None and w_ridge > 0.0:
            p_ridge = ridge_model.predict(X)
            df["ml_p_ridge"] = p_ridge
            df["ml_score"] = (
                (1.0 - w_ridge) * s_gbdt.rank(pct=True) + w_ridge * df["ml_p_ridge"].rank(pct=True)
            ) * 100.0
        else:
            df["ml_p_ridge"] = np.nan
            df["ml_score"] = s_gbdt * 100.0
        df = df.sort_values("ml_score", ascending=False).head(limit)

        out: List[Dict[str, Any]] = []
        for row in df.to_dict("records"):
            t = row["ticker"]
            out.append({
                "ticker": t,
                "name": t.replace(".NS", ""),
                "action": "WATCHLIST",
                "final_score": round(float(row["ml_score"]), 2),
                "ml_score": round(float(row["ml_score"]), 2),
                "ml_p_b40": round(float(row["ml_p_b40"]), 4),
                "ml_p_mon40": round(float(row["ml_p_mon40"]), 4),
                "ml_p_ridge": round(float(row["ml_p_ridge"]), 4) if pd.notna(row.get("ml_p_ridge")) else None,
                "s2_bal_score": round(float(row["ml_score"]), 2),
                "setup_pattern": "ML_BAG5_B40_MON40",
                "pattern": "ML_BAG5_B40_MON40",
                "readiness": "🤖 ML TOP-RANKED (Full-EQ GBDT+Ridge)" if (ridge_model is not None and w_ridge > 0.0) else "🤖 ML TOP-RANKED (Full-EQ 5-Seed Bag)",
                "sector": TICKER_TO_SECTOR.get(t, "General"),
                "current_price": row["current_price"],
                "pivot_buy_stop": row["pivot_buy_stop"],
                "max_buy_zone": row["max_buy_zone"],
                "stop_loss": row["stop_loss"],
                "target_price": row["target_price"],
                "atr14": row["atr14"],
                "natr14": round(float(row["natr14"]), 2),
                "avg_value_cr": row["avg_value_cr"],
                "deliv_5d": round(float(row["deliv_5d"]), 1) if pd.notna(row.get("deliv_5d")) else 0.0,
                "composite_rs": round(float(row["comp_rs"]), 2) if pd.notna(row.get("comp_rs")) else 0.0,
                "clv": round(float(row["clv"]), 3) if pd.notna(row.get("clv")) else 0.5,
                "market_breadth_pct": round(live_b50, 1),
                "tier": "TIER_ML_BAG5",
            })

        from data.market_calendar import get_ist_now
        now_ist = get_ist_now()
        ml_regime = {
            "ml_status": "OK",
            "source": "FULL_SCAN",
            "as_of_date": now_ist.strftime("%Y-%m-%d"),
            "as_of_time": now_ist.strftime("%H:%M IST"),
            "universe_mode": "FULL_LIQUID_EQ_GE2CR",
            "universe_count": int(len(rows)),
            "bhavcopy_symbols": int(len(bhav_stats)),
            "bhavcopy_as_of": bhav_as_of,
            "bhavcopy_stale_days": int(bhav_stale_days),
            "b50_pct": round(live_b50, 1),
            "b200_pct": round(live_b200, 1),
            "b50_chg5_pct": round(b50_chg5, 2) if np.isfinite(b50_chg5) else None,
            "b50_chg10_pct": round(b50_chg10, 2) if np.isfinite(b50_chg10) else None,
            "midcap100_above_200ema": bool(mid_above_200),
            "g4_not_deep_bear": bool(g4_on),
            "thrust_on": bool(thrust_on),
            "thrust_only_active": bool((not g4_on) and thrust_on),
        }
        return out, ml_regime
    except Exception as e:
        logger.warning(f"ML live scoring failed cleanly: {e}")
        return [], {"ml_status": "ERROR", "error": str(e), "universe_count": 0}


def score_ml_candidates(
    tickers: Optional[List[str]] = None,
    breadth_50: float = 50.0,
    breadth_200: float = 50.0,
    limit: int = 20,
    model_path: str = DEFAULT_MODEL_PATH,
    require_bhavcopy: bool = True,
) -> List[Dict[str, Any]]:
    """Backward-compatible wrapper returning only the ranked candidate list."""
    cands, _ = score_ml_candidates_with_regime(
        tickers=tickers,
        breadth_50=breadth_50,
        breadth_200=breadth_200,
        limit=limit,
        model_path=model_path,
        require_bhavcopy=require_bhavcopy,
    )
    return cands
