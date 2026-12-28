"""
TraderAI - Official NSE Bhavcopy Delivery & Microstructure Feature Pipeline
Fetches daily sec_bhavdata_full_{DDMMYYYY}.csv from NSE archives with local disk caching
and computes Phase 7 institutional delivery signals per NSE equity symbol:
  - deliv_pct: Latest session NSE delivery %
  - deliv_5d: 5-session rolling average delivery %
  - deliv_per_trade_rel: Today's (deliv_qty / trades) vs 20D baseline
  - inst_footprint: (deliv_pct / 50.0) * clip(deliv_per_trade_rel, 0.2, 3.0)
  - ticket_rel: Average Rs/trade vs 20D baseline
  - deliv_surge: Delivery turnover (Rs Cr) vs 20D baseline
"""
from __future__ import annotations

import concurrent.futures
import io
import logging
import os
import threading
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import requests

from data.market_calendar import get_ist_now, is_trading_day

logger = logging.getLogger(__name__)

_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
_PARQUET_CACHE = os.path.join(_CACHE_DIR, "bhavcopy_recent.parquet")
_MEM_LOCK = threading.Lock()
_MEM_FEATURES: tuple[str, dict[str, dict]] | None = None

_NSE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "text/csv,text/plain,*/*",
    "Referer": "https://www.nseindia.com/",
}


def _normalize_sym(ticker_or_sym: str) -> str:
    return str(ticker_or_sym or "").upper().replace(".NS", "").replace(".BO", "").strip()


def _recent_trading_dates(lookback_sessions: int = 30) -> List[str]:
    """Return up to `lookback_sessions` NSE trading date strings YYYY-MM-DD ascending ending <= today IST."""
    today_d = get_ist_now().date()
    dates: List[str] = []
    cur = today_d
    # Look back up to 65 calendar days to cover holidays/weekends
    for _ in range(65):
        if is_trading_day(cur)[0]:
            dates.append(cur.strftime("%Y-%m-%d"))
            if len(dates) >= lookback_sessions:
                break
        cur = cur - timedelta(days=1)
    dates.reverse()
    return dates


def _download_sec_bhav_day(date_str: str, timeout: int = 10) -> Optional[pd.DataFrame]:
    """Download single day sec_bhavdata_full_{DDMMYYYY}.csv from official NSE archives."""
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    url = f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{dt.strftime('%d%m%Y')}.csv"
    try:
        resp = requests.get(url, headers=_NSE_HEADERS, timeout=timeout)
        if resp.status_code != 200 or len(resp.content) < 1000:
            return None
        df = pd.read_csv(io.BytesIO(resp.content))
        df.columns = [str(c).strip().upper() for c in df.columns]
        if "SYMBOL" not in df.columns or "SERIES" not in df.columns:
            return None
        df["SYMBOL"] = df["SYMBOL"].astype(str).str.strip()
        df["SERIES"] = df["SERIES"].astype(str).str.strip()
        df = df[df["SERIES"] == "EQ"].copy()
        if df.empty:
            return None

        for col in ("CLOSE_PRICE", "TTL_TRD_QNTY", "TURNOVER_LACS", "NO_OF_TRADES", "DELIV_QTY", "DELIV_PER"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            else:
                df[col] = np.nan

        out = pd.DataFrame({
            "date": pd.Timestamp(date_str),
            "symbol": df["SYMBOL"],
            "close": df["CLOSE_PRICE"].astype("float64"),
            "volume": df["TTL_TRD_QNTY"].fillna(0.0).astype("float64"),
            "turnover_cr": (df["TURNOVER_LACS"].fillna(0.0) / 100.0).astype("float64"),
            "trades": df["NO_OF_TRADES"].fillna(0.0).astype("float64"),
            "deliv_qty": df["DELIV_QTY"].fillna(0.0).astype("float64"),
            "deliv_pct": df["DELIV_PER"].astype("float64"),
        })
        out = out.dropna(subset=["deliv_pct"]).reset_index(drop=True)
        return out if not out.empty else None
    except Exception as e:
        logger.debug(f"Bhavcopy fetch failed {date_str}: {e}")
        return None


def compute_bhavcopy_feature_map(df_bhav: pd.DataFrame) -> Dict[str, dict]:
    """Compute Phase 7 institutional Bhavcopy features per NSE symbol from stacked daily Bhavcopy rows."""
    if df_bhav is None or df_bhav.empty:
        return {}

    df = df_bhav.sort_values(["symbol", "date"]).drop_duplicates(subset=["symbol", "date"], keep="last").reset_index(drop=True)
    # Vectorized rolling stats over stacked recent window (~25-30 sessions)
    g = df.groupby("symbol", group_keys=False)
    df["deliv_5d"] = g["deliv_pct"].transform(lambda s: s.rolling(5, min_periods=2).mean())

    deliv_shares = df["deliv_qty"].where(df["deliv_qty"] > 0, df["volume"] * (df["deliv_pct"] / 100.0))
    df["_dpt"] = np.where(df["trades"] > 0, deliv_shares / df["trades"], np.nan)
    df["_dpt_ma20"] = df.groupby("symbol")["_dpt"].transform(lambda s: s.rolling(20, min_periods=5).mean())
    df["deliv_per_trade_rel"] = df["_dpt"] / df["_dpt_ma20"].replace(0.0, np.nan)

    df["_tkt"] = np.where(df["trades"] > 0, (df["turnover_cr"] * 1e7) / df["trades"], np.nan)
    df["_tkt_ma20"] = df.groupby("symbol")["_tkt"].transform(lambda s: s.rolling(20, min_periods=5).mean())
    df["ticket_rel"] = df["_tkt"] / df["_tkt_ma20"].replace(0.0, np.nan)

    df["_dcr"] = df["turnover_cr"] * (df["deliv_pct"] / 100.0)
    df["_dcr_ma20"] = df.groupby("symbol")["_dcr"].transform(lambda s: s.rolling(20, min_periods=5).mean())
    df["deliv_surge"] = df["_dcr"] / df["_dcr_ma20"].replace(0.0, np.nan)

    dpt_clipped = df["deliv_per_trade_rel"].fillna(1.0).clip(0.2, 3.0)
    df["inst_footprint"] = (df["deliv_pct"] / 50.0) * dpt_clipped

    latest_rows = df.groupby("symbol", as_index=False).last()
    out: Dict[str, dict] = {}
    for row in latest_rows.itertuples(index=False):
        dp = float(row.deliv_pct) if pd.notna(row.deliv_pct) else 50.0
        d5 = float(row.deliv_5d) if pd.notna(row.deliv_5d) else dp
        dpt_r = float(row.deliv_per_trade_rel) if pd.notna(row.deliv_per_trade_rel) else 1.0
        tkt_r = float(row.ticket_rel) if pd.notna(row.ticket_rel) else 1.0
        ds = float(row.deliv_surge) if pd.notna(row.deliv_surge) else 1.0
        inst_f = float(row.inst_footprint) if pd.notna(row.inst_footprint) else (dp / 50.0)
        out[str(row.symbol)] = {
            "bhav_date": pd.Timestamp(row.date).strftime("%Y-%m-%d"),
            "deliv_pct": round(dp, 2),
            "deliv_5d": round(d5, 2),
            "deliv_per_trade_rel": round(dpt_r, 3),
            "inst_footprint": round(inst_f, 3),
            "ticket_rel": round(tkt_r, 3),
            "deliv_surge": round(ds, 3),
            "bhav_turnover_cr": round(float(row.turnover_cr), 2),
            "has_real_delivery": True,
        }
    return out


def get_bhavcopy_features(lookback_sessions: int = 25, force_refresh: bool = False) -> Dict[str, dict]:
    """
    Return latest official NSE Bhavcopy microstructure map keyed by NSE symbol (e.g. 'DIVISLAB').
    Uses local parquet cache + incremental fetch for missing recent dates; degrades cleanly if offline.
    """
    global _MEM_FEATURES
    target_dates = _recent_trading_dates(lookback_sessions=lookback_sessions)
    if not target_dates:
        return {}
    cache_tag = target_dates[-1]

    with _MEM_LOCK:
        if not force_refresh and _MEM_FEATURES is not None and _MEM_FEATURES[0] == cache_tag and _MEM_FEATURES[1]:
            return _MEM_FEATURES[1]

    os.makedirs(_CACHE_DIR, exist_ok=True)
    cached_df = pd.DataFrame()
    if os.path.exists(_PARQUET_CACHE):
        try:
            cached_df = pd.read_parquet(_PARQUET_CACHE)
            cached_df["date"] = pd.to_datetime(cached_df["date"])
        except Exception:
            cached_df = pd.DataFrame()

    existing_dates = set(cached_df["date"].dt.strftime("%Y-%m-%d").unique()) if not cached_df.empty else set()
    missing = [d for d in target_dates if d not in existing_dates]

    fetched_frames: List[pd.DataFrame] = []
    if missing:
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            for res in pool.map(_download_sec_bhav_day, missing):
                if res is not None and not res.empty:
                    fetched_frames.append(res)

    if fetched_frames:
        new_df = pd.concat(fetched_frames, ignore_index=True)
        combined = pd.concat([cached_df, new_df], ignore_index=True) if not cached_df.empty else new_df
        min_keep = pd.Timestamp(target_dates[0])
        combined = (
            combined[combined["date"] >= min_keep]
            .sort_values(["symbol", "date"])
            .drop_duplicates(subset=["symbol", "date"], keep="last")
            .reset_index(drop=True)
        )
        try:
            combined.to_parquet(_PARQUET_CACHE, index=False)
        except Exception as e:
            logger.debug(f"Could not save Bhavcopy parquet cache: {e}")
        cached_df = combined

    fmap = compute_bhavcopy_feature_map(cached_df)
    if fmap:
        with _MEM_LOCK:
            _MEM_FEATURES = (cache_tag, fmap)
    return fmap
