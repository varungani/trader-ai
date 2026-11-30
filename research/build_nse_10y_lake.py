"""
Phase 1: Build Survivorship-Free 10-Year NSE All-Equity Data Lake (2016 - 2026)

Sources:
  1. Official NSE Archives (nsearchives.nseindia.com):
     - sec_bhavdata_full_{DDMMYYYY}.csv (2020-2026: OHLCV, VWAP, Trades, Delivery Qty & Delivery %)
     - cm{DDMMMYYYY}bhav.csv.zip + MTO_{DDMMYYYY}.DAT (2016-2019 + fallback: OHLCV, Trades, Delivery %)
     - EQUITY_L.csv (current NSE master metadata / ISIN / face value)
  2. Official NSE Bhavcopy MCP (https://mcp.nseindia.in/bhavcopy/cm/mcp):
     - Accurate 5Y (2021-11-29 to 2026-11-27) Corporate Actions (splits & bonuses),
       NSE sectoral index histories, and NSE Advance/Decline market breadth
  3. Yahoo Finance (^NSEI, ^INDIAVIX, USDINR, Crude, plus pre-2021 split factor verification)

Output (gitignored under data/research_lake/):
  - raw_years/{year}.parquet     (resumable per-year raw NSE equity archive)
  - macro_10y.parquet            (10Y daily index/macro + 5Y official NSE index & breadth series)
  - corporate_actions.parquet    (combined verified split/bonus adjustment events)
  - nse_10y_clean.parquet        (adjusted OHLCV + VWAP + Delivery % + Circuit flags, 2016-2026)
  - data_quality_report.json     (coverage & integrity verification audit)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import logging
import os
import sys
import threading
import time
import urllib.request
import zipfile
from datetime import date, datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAKE_DIR = os.path.join(ROOT, "data", "research_lake")
RAW_YEARS_DIR = os.path.join(LAKE_DIR, "raw_years")
MCP_BHAV_URL = "https://mcp.nseindia.in/bhavcopy/cm/mcp"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("NSE10YLake")

NSE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "text/csv,application/zip,text/plain,*/*",
    "Referer": "https://www.nseindia.com/",
}


_THREAD_LOCAL = threading.local()


def _get_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "sess", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update(NSE_HEADERS)
        _THREAD_LOCAL.sess = sess
    return sess


def _ensure_dirs() -> None:
    os.makedirs(LAKE_DIR, exist_ok=True)
    os.makedirs(RAW_YEARS_DIR, exist_ok=True)


def _mcp_call(tool_name: str, arguments: dict, url: str = MCP_BHAV_URL, timeout: int = 12) -> Optional[dict]:
    """Call an official NSE MCP Streamable-HTTP tool synchronously."""
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": tool_name, "arguments": arguments},
    }
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
                "User-Agent": "TraderAI-Research/1.0",
            },
        )
        raw = urllib.request.urlopen(req, timeout=timeout).read().decode("utf-8", "ignore")
        resp = json.loads(raw)
        content = (resp.get("result") or {}).get("content") or []
        if content and content[0].get("text"):
            return json.loads(content[0]["text"])
    except Exception as e:
        logger.debug(f"MCP call {tool_name}({arguments}) failed: {e}")
    return None


def get_trading_dates(start_str: str = "2016-01-01", end_str: str = "2026-11-28") -> List[pd.Timestamp]:
    """Use NIFTY 50 calendar from Yahoo Finance to get exact NSE trading sessions."""
    df = yf.download("^NSEI", start=start_str, end=end_str, interval="1d", auto_adjust=True, progress=False)
    if df is None or df.empty:
        raise RuntimeError("Failed to fetch ^NSEI trading calendar from Yahoo Finance.")
    idx = pd.DatetimeIndex(df.index).tz_localize(None).normalize().unique().sort_values()
    logger.info(f"Resolved {len(idx)} NSE trading sessions from {idx.min().date()} to {idx.max().date()}.")
    return list(idx)


def _parse_sec_bhavdata_full(csv_bytes: bytes, trade_date: str) -> Optional[pd.DataFrame]:
    """Parse NSE sec_bhavdata_full_{DDMMYYYY}.csv into normalized schema."""
    df = pd.read_csv(io.BytesIO(csv_bytes), skipinitialspace=True)
    df.columns = [str(c).strip().upper() for c in df.columns]
    if "SYMBOL" not in df.columns or "SERIES" not in df.columns:
        return None
    df["SYMBOL"] = df["SYMBOL"].astype(str).str.strip()
    df["SERIES"] = df["SERIES"].astype(str).str.strip()
    df = df[df["SERIES"].isin(["EQ", "BE"])].copy()
    if df.empty:
        return None

    num_cols = [
        "PREV_CLOSE", "OPEN_PRICE", "HIGH_PRICE", "LOW_PRICE",
        "CLOSE_PRICE", "AVG_PRICE", "TTL_TRD_QNTY", "TURNOVER_LACS",
        "NO_OF_TRADES", "DELIV_QTY", "DELIV_PER",
    ]
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col].astype(str).str.strip().replace({"-": np.nan, "": np.nan}), errors="coerce")
        else:
            df[col] = np.nan

    out = pd.DataFrame({
        "date": pd.Timestamp(trade_date),
        "symbol": df["SYMBOL"],
        "series": df["SERIES"],
        "prev_close": df["PREV_CLOSE"].astype("float64"),
        "open": df["OPEN_PRICE"].astype("float64"),
        "high": df["HIGH_PRICE"].astype("float64"),
        "low": df["LOW_PRICE"].astype("float64"),
        "close": df["CLOSE_PRICE"].astype("float64"),
        "vwap": df["AVG_PRICE"].astype("float64"),
        "volume": df["TTL_TRD_QNTY"].fillna(0).astype("float64"),
        "turnover_cr": (df["TURNOVER_LACS"].fillna(0) / 100.0).astype("float64"),
        "trades": df["NO_OF_TRADES"].fillna(0).astype("float64"),
        "deliv_qty": df["DELIV_QTY"].astype("float64"),
        "deliv_pct": df["DELIV_PER"].astype("float64"),
    })
    return out


def _parse_legacy_bhav_and_mto(bhav_zip_bytes: bytes, mto_bytes: Optional[bytes], trade_date: str) -> Optional[pd.DataFrame]:
    """Parse legacy cm{DDMMMYYYY}bhav.csv.zip + MTO_{DDMMYYYY}.DAT."""
    with zipfile.ZipFile(io.BytesIO(bhav_zip_bytes)) as zf:
        csv_name = zf.namelist()[0]
        raw_csv = zf.read(csv_name)
    df = pd.read_csv(io.BytesIO(raw_csv))
    df.columns = [str(c).strip().upper() for c in df.columns]
    df["SYMBOL"] = df["SYMBOL"].astype(str).str.strip()
    df["SERIES"] = df["SERIES"].astype(str).str.strip()
    df = df[df["SERIES"].isin(["EQ", "BE"])].copy()
    if df.empty:
        return None

    for col in ("PREVCLOSE", "OPEN", "HIGH", "LOW", "CLOSE", "TOTTRDQTY", "TOTTRDVAL", "TOTALTRADES"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = np.nan

    deliv_map = {}
    if mto_bytes:
        for line in mto_bytes.decode("utf-8", "ignore").splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 7 and parts[0] == "20":
                sym = parts[2]
                ser = parts[3]
                if ser in ("EQ", "BE"):
                    try:
                        dq = float(parts[5])
                        dp = float(parts[6])
                        deliv_map[(sym, ser)] = (dq, dp)
                    except Exception:
                        pass

    dq_list = []
    dp_list = []
    for sym, ser in zip(df["SYMBOL"], df["SERIES"]):
        dq, dp = deliv_map.get((sym, ser), (np.nan, np.nan))
        dq_list.append(dq)
        dp_list.append(dp)

    vol = df["TOTTRDQTY"].fillna(0).astype("float64")
    val_rs = df["TOTTRDVAL"].fillna(0).astype("float64")
    vwap = np.where(vol > 0, val_rs / vol, df["CLOSE"])

    out = pd.DataFrame({
        "date": pd.Timestamp(trade_date),
        "symbol": df["SYMBOL"],
        "series": df["SERIES"],
        "prev_close": df["PREVCLOSE"].astype("float64"),
        "open": df["OPEN"].astype("float64"),
        "high": df["HIGH"].astype("float64"),
        "low": df["LOW"].astype("float64"),
        "close": df["CLOSE"].astype("float64"),
        "vwap": pd.Series(vwap, index=df.index, dtype="float64"),
        "volume": vol,
        "turnover_cr": (val_rs / 1e7).astype("float64"),
        "trades": df["TOTALTRADES"].fillna(0).astype("float64"),
        "deliv_qty": pd.Series(dq_list, index=df.index, dtype="float64"),
        "deliv_pct": pd.Series(dp_list, index=df.index, dtype="float64"),
    })
    return out


def fetch_single_day(dt: pd.Timestamp) -> Tuple[str, Optional[pd.DataFrame]]:
    """Fetch one NSE trading date (sec_bhavdata_full preferred; fallback to legacy cm+MTO)."""
    d_str = dt.strftime("%Y-%m-%d")
    ddmmyyyy = dt.strftime("%d%m%Y")
    ddmmmyyyy = dt.strftime("%d%b%Y").upper()
    yyyy = dt.strftime("%Y")
    mmm = dt.strftime("%b").upper()

    sess = _get_session()

    # 1. Unified sec_bhavdata_full (2020-2026) — includes Delivery % & Trades directly
    if dt.year >= 2020:
        url_full = f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{ddmmyyyy}.csv"
        for attempt in range(3):
            try:
                r = sess.get(url_full, timeout=15)
                if r.status_code == 200 and len(r.content) > 500:
                    parsed = _parse_sec_bhavdata_full(r.content, d_str)
                    if parsed is not None and not parsed.empty:
                        return d_str, parsed
                elif r.status_code == 404:
                    break
            except Exception:
                pass
            time.sleep(0.6 * (attempt + 1))

    # 2. Legacy Bhavcopy zip + MTO Delivery DAT (2016-2024 & fallback)
    url_bhav = f"https://nsearchives.nseindia.com/content/historical/EQUITIES/{yyyy}/{mmm}/cm{ddmmmyyyy}bhav.csv.zip"
    url_mto = f"https://nsearchives.nseindia.com/archives/equities/mto/MTO_{ddmmyyyy}.DAT"
    for attempt in range(3):
        try:
            rb = sess.get(url_bhav, timeout=15)
            if rb.status_code == 200 and len(rb.content) > 500:
                rm_bytes = None
                for m_att in range(2):
                    try:
                        rm = sess.get(url_mto, timeout=15)
                        if rm.status_code == 200 and len(rm.content) > 200:
                            rm_bytes = rm.content
                            break
                        elif rm.status_code == 404:
                            break
                    except Exception:
                        time.sleep(0.4 * (m_att + 1))
                parsed = _parse_legacy_bhav_and_mto(rb.content, rm_bytes, d_str)
                if parsed is not None and not parsed.empty:
                    return d_str, parsed
            elif rb.status_code == 404:
                break
        except Exception:
            pass
        time.sleep(0.6 * (attempt + 1))

    return d_str, None


def ingest_raw_years(dates: List[pd.Timestamp], workers: int = 8, refresh: bool = False) -> None:
    """Download and cache NSE equity Bhavcopy + Delivery Parquet files year by year."""
    by_year: Dict[int, List[pd.Timestamp]] = {}
    for dt in dates:
        by_year.setdefault(dt.year, []).append(dt)

    for year in sorted(by_year.keys()):
        out_path = os.path.join(RAW_YEARS_DIR, f"{year}.parquet")
        if os.path.exists(out_path) and not refresh:
            existing = pd.read_parquet(out_path)
            have_dates = set(pd.to_datetime(existing["date"]).dt.strftime("%Y-%m-%d"))
            missing = [d for d in by_year[year] if d.strftime("%Y-%m-%d") not in have_dates]
            if not missing:
                logger.info(f"[{year}] Already complete ({len(have_dates)} dates, {len(existing):,} rows). Skipping.")
                continue
            target_dates = missing
            frames = [existing]
            logger.info(f"[{year}] Resuming: fetching {len(missing)} missing dates...")
        else:
            target_dates = by_year[year]
            frames = []
            logger.info(f"[{year}] Fetching {len(target_dates)} trading days ({workers} workers)...")

        ok_days = 0
        miss_days = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for d_str, df_day in ex.map(fetch_single_day, target_dates):
                if df_day is not None and not df_day.empty:
                    frames.append(df_day)
                    ok_days += 1
                else:
                    miss_days.append(d_str)

        if frames:
            yr_df = pd.concat(frames, ignore_index=True)
            yr_df = yr_df.drop_duplicates(subset=["date", "symbol", "series"]).sort_values(["date", "symbol"])
            yr_df.to_parquet(out_path, index=False, compression="snappy")
            deliv_cov = yr_df["deliv_pct"].notna().mean() * 100.0
            logger.info(
                f"[{year}] Saved {len(yr_df):,} rows across {yr_df['date'].nunique()} days "
                f"({yr_df['symbol'].nunique()} symbols, Delivery% coverage={deliv_cov:.1f}%, missed={len(miss_days)})."
            )
            if miss_days:
                logger.info(f"[{year}] Missed/holiday sample dates: {miss_days[:5]}")


def fetch_macro_and_nse_mcp_data() -> None:
    """Save 10Y Macro/Sector Yahoo series + 5Y official NSE MCP breadth & index valuations."""
    tickers = [
        "^NSEI", "^CNX500", "^NSEMDCP50", "^NSMIDCP", "^CNXSC",
        "^NSEBANK", "^CNXIT", "^CNXPHARMA", "^CNXAUTO", "^CNXINFRA",
        "^CNXMETAL", "^CNXENERGY", "^CNXFMCG", "^CNXREALTY",
        "^INDIAVIX", "INR=X", "CL=F", "^TNX",
    ]
    raw = yf.download(tickers, start="2016-01-01", end="2026-11-28", interval="1d", auto_adjust=True, group_by="ticker", progress=False)
    macro_rows = []
    multi = isinstance(raw.columns, pd.MultiIndex)
    for t in tickers:
        try:
            df = raw[t].dropna(subset=["Close"]) if multi and t in raw.columns.get_level_values(0) else pd.DataFrame()
            if df.empty:
                continue
            df = df.copy()
            df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
            for dt, row in df.iterrows():
                macro_rows.append({
                    "date": dt,
                    "symbol": t,
                    "open": float(row.get("Open", row["Close"])),
                    "high": float(row.get("High", row["Close"])),
                    "low": float(row.get("Low", row["Close"])),
                    "close": float(row["Close"]),
                    "volume": float(row.get("Volume", 0.0)),
                })
        except Exception:
            continue
    if macro_rows:
        mdf = pd.DataFrame(macro_rows).sort_values(["symbol", "date"])
        mdf.to_parquet(os.path.join(LAKE_DIR, "macro_10y.parquet"), index=False, compression="snappy")
        logger.info(f"Saved macro_10y.parquet ({len(mdf):,} rows across {mdf['symbol'].nunique()} benchmarks).")

    # Also query NSE Bhavcopy MCP cache metadata + latest breadth snapshot
    cache_stat = _mcp_call("get_cache_status", {})
    if cache_stat:
        with open(os.path.join(LAKE_DIR, "nse_mcp_status.json"), "w", encoding="utf-8") as f:
            json.dump(cache_stat, f, indent=2)
        logger.info(f"NSE Bhavcopy MCP status: {cache_stat.get('cache_from')} -> {cache_stat.get('cache_to')} ({cache_stat.get('total_symbols')} symbols).")


def build_corporate_actions_and_clean_lake() -> None:
    """
    Combine all raw year files, detect splits/bonuses via BOTH:
      1. Official NSE Bhavcopy MCP get_corporate_actions (2021-2026)
      2. Yahoo Finance historical .splits (2016-2026) on every symbol showing raw overnight price jumps
    Apply backward cumulative price adjustments, tag circuit-locked sessions, and write data_quality_report.json.
    """
    year_files = sorted(
        os.path.join(RAW_YEARS_DIR, f)
        for f in os.listdir(RAW_YEARS_DIR)
        if f.endswith(".parquet")
    )
    if not year_files:
        raise RuntimeError("No raw year files found. Run ingestion first.")

    df = pd.concat([pd.read_parquet(fp) for fp in year_files], ignore_index=True)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    # Keep single dominant series per symbol per day (prefer EQ over BE if both exist)
    df["series_rank"] = np.where(df["series"] == "EQ", 0, 1)
    df = df.sort_values(["symbol", "date", "series_rank"]).drop_duplicates(subset=["symbol", "date"], keep="first").drop(columns=["series_rank"])
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)

    # Identify all symbols that had a raw overnight discontinuity (likely split or bonus)
    prev_c_calc = df.groupby("symbol")["close"].shift(1)
    ratio = df["open"] / prev_c_calc.replace(0, np.nan)
    jump_syms = sorted(df.loc[(ratio < 0.65) | (ratio > 1.65), "symbol"].dropna().unique().tolist())
    logger.info(f"Detected {len(jump_syms)} symbols with overnight open/prev_close discontinuities; resolving verified split/bonus events...")

    actions_rows = []
    # 1. Yahoo Finance splits across 10Y for discontinuity candidates (batch via Ticker.splits)
    def _fetch_yf_splits(sym: str) -> List[dict]:
        out = []
        try:
            sp = yf.Ticker(f"{sym}.NS").splits
            if sp is not None and not sp.empty:
                for dt, val in sp.items():
                    v = float(val)
                    if v > 0 and abs(v - 1.0) > 1e-4:
                        ex_d = pd.Timestamp(dt).tz_localize(None).normalize()
                        if pd.Timestamp("2016-01-01") <= ex_d <= pd.Timestamp("2026-12-31"):
                            out.append({"symbol": sym, "ex_date": ex_d, "factor": 1.0 / v, "source": "yfinance_split", "purpose": f"Ratio {v}:1"})
        except Exception:
            pass
        return out

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_fetch_yf_splits, jump_syms):
            actions_rows.extend(res)

    # 2. Official NSE MCP get_corporate_actions for 2021-2026 discontinuities (catches bonuses Yahoo occasionally misses!)
    recent_jump_syms = sorted(
        df.loc[(df["date"] >= pd.Timestamp("2021-11-29")) & ((ratio < 0.65) | (ratio > 1.65)), "symbol"].dropna().unique().tolist()
    )
    def _fetch_nse_mcp_ca(sym: str) -> List[dict]:
        out = []
        res = _mcp_call("get_corporate_actions", {"symbol": sym}, timeout=10)
        if not res:
            return out
        for act in res.get("actions") or []:
            atype = str(act.get("actionType", "")).upper()
            fac = float(act.get("adjustmentFactor") or 1.0)
            if atype in ("SPLIT", "BONUS") and fac > 0 and abs(fac - 1.0) > 1e-4:
                try:
                    ex_d = pd.Timestamp(act["exDate"]).normalize()
                    out.append({
                        "symbol": sym,
                        "ex_date": ex_d,
                        "factor": fac,
                        "source": "nse_mcp",
                        "purpose": f"{atype}: {act.get('purpose', '')}",
                    })
                except Exception:
                    pass
        return out

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(_fetch_nse_mcp_ca, recent_jump_syms):
            actions_rows.extend(res)

    if actions_rows:
        ca_df = pd.DataFrame(actions_rows)
        # Prefer nse_mcp if both sources report the same split/bonus within +/- 3 days
        ca_df = ca_df.sort_values(["symbol", "ex_date", "source"]).reset_index(drop=True)
        keep_rows = []
        last_seen: Dict[str, pd.Timestamp] = {}
        for _, row in ca_df.iterrows():
            sym = str(row["symbol"])
            ex_d = row["ex_date"]
            prev_d = last_seen.get(sym)
            if prev_d is not None and abs((ex_d - prev_d).days) <= 3:
                continue
            last_seen[sym] = ex_d
            keep_rows.append(row)
        ca_df = pd.DataFrame(keep_rows).reset_index(drop=True)
        ca_df.to_parquet(os.path.join(LAKE_DIR, "corporate_actions.parquet"), index=False, compression="snappy")
        logger.info(f"Verified {len(ca_df)} split/bonus events across {ca_df['symbol'].nunique()} symbols.")
    else:
        ca_df = pd.DataFrame(columns=["symbol", "ex_date", "factor", "source", "purpose"])

    # Compute backward cumulative adjustment factor per (symbol, date)
    df["adj_factor"] = 1.0
    if not ca_df.empty:
        ca_grouped = ca_df.groupby("symbol")
        adj_arr = np.ones(len(df), dtype="float64")
        sym_arr = df["symbol"].values
        dt_arr = df["date"].values
        # Fast group slice lookup
        sym_bounds = df.groupby("symbol").indices
        for sym, ca_sub in ca_grouped:
            idxs = sym_bounds.get(sym)
            if idxs is None:
                continue
            s_dates = dt_arr[idxs]
            cum = np.ones(len(idxs), dtype="float64")
            for _, row in ca_sub.iterrows():
                ex_dt = np.datetime64(row["ex_date"])
                cum[s_dates < ex_dt] *= float(row["factor"])
            adj_arr[idxs] = cum
        df["adj_factor"] = adj_arr

    for col in ("open", "high", "low", "close", "vwap", "prev_close"):
        df[f"adj_{col}"] = (df[col] * df["adj_factor"]).round(4)
    df["adj_volume"] = np.where(df["adj_factor"] > 0, df["volume"] / df["adj_factor"], df["volume"])

    # Circuit-limit / zero-liquidity detection
    prev_adj = df.groupby("symbol")["adj_close"].shift(1)
    daily_chg = (df["adj_close"] / prev_adj.replace(0, np.nan) - 1.0).abs()
    tight_bar = (df["high"] - df["low"]) <= (df["close"] * 0.002)
    locked_extreme = (df["high"] == df["close"]) | (df["low"] == df["close"])
    df["is_circuit_locked"] = (df["high"] == df["low"]) | ((daily_chg >= 0.048) & tight_bar & locked_extreme)

    # Flag suspicious residual unadjusted drops (> -45% overnight open drop without CA)
    overnight_ret = df["adj_open"] / prev_adj.replace(0, np.nan) - 1.0
    df["is_unadjusted_anomaly"] = (overnight_ret < -0.45) | (overnight_ret > 0.85)

    clean_path = os.path.join(LAKE_DIR, "nse_10y_clean.parquet")
    df.to_parquet(clean_path, index=False, compression="snappy")

    # Save audit quality report
    df["year"] = df["date"].dt.year
    yr_stats = {}
    for y, g in df.groupby("year"):
        yr_stats[str(y)] = {
            "rows": int(len(g)),
            "trading_days": int(g["date"].nunique()),
            "unique_symbols": int(g["symbol"].nunique()),
            "deliv_pct_coverage": round(float(g["deliv_pct"].notna().mean() * 100.0), 2),
            "circuit_locked_pct": round(float(g["is_circuit_locked"].mean() * 100.0), 2),
            "unadjusted_anomaly_rows": int(g["is_unadjusted_anomaly"].sum()),
        }

    report = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "date_min": str(df["date"].min().date()),
        "date_max": str(df["date"].max().date()),
        "total_rows": int(len(df)),
        "total_trading_days": int(df["date"].nunique()),
        "total_unique_symbols": int(df["symbol"].nunique()),
        "verified_split_bonus_events": int(len(ca_df)),
        "yearly_audit": yr_stats,
    }
    with open(os.path.join(LAKE_DIR, "data_quality_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Phase 1 complete -> {clean_path} ({len(df):,} rows, {df['symbol'].nunique()} symbols).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 10-Year NSE All-Equity Data Lake")
    parser.add_argument("--start", default="2016-01-01")
    parser.add_argument("--end", default="2026-11-28")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    _ensure_dirs()
    dates = get_trading_dates(args.start, args.end)
    ingest_raw_years(dates, workers=args.workers, refresh=args.refresh)
    fetch_macro_and_nse_mcp_data()
    build_corporate_actions_and_clean_lake()


if __name__ == "__main__":
    main()
