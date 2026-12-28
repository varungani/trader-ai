"""
TraderAI - Market Data Fetcher
Historical and live stock/commodity/index data via yfinance with robust local cache fallback.
"""
import os
import pickle
import time
import logging
import pandas as pd
from datetime import datetime, timedelta
import yfinance as yf

from data.market_calendar import get_ist_now

logger = logging.getLogger(__name__)

_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
_LOADED_CACHE: dict[str, pd.DataFrame] | None = None
_LIVE_COOLDOWN_UNTIL: float = 0.0
_CONSECUTIVE_NET_FAILS: int = 0
_NET_COOLDOWN_SEC: float = 60.0
_QUOTE_CACHE: dict[str, tuple[float, dict]] = {}
_QUOTE_CACHE_TTL_SEC = 15.0
_HISTORY_CACHE: dict[tuple[str, str], tuple[float, pd.DataFrame]] = {}
_HISTORY_CACHE_TTL_SEC = 60.0


def _live_network_allowed() -> bool:
    """Short cooldown circuit breaker (60s after 3 consecutive failures) instead of permanent latch."""
    return time.time() >= _LIVE_COOLDOWN_UNTIL


def _record_live_success() -> None:
    global _LIVE_COOLDOWN_UNTIL, _CONSECUTIVE_NET_FAILS
    _CONSECUTIVE_NET_FAILS = 0
    _LIVE_COOLDOWN_UNTIL = 0.0


def _record_live_failure() -> None:
    global _LIVE_COOLDOWN_UNTIL, _CONSECUTIVE_NET_FAILS
    _CONSECUTIVE_NET_FAILS += 1
    if _CONSECUTIVE_NET_FAILS >= 3:
        _LIVE_COOLDOWN_UNTIL = time.time() + _NET_COOLDOWN_SEC


def _load_all_caches() -> dict[str, pd.DataFrame]:
    """Load local historical market pickles for offline / resilient operations."""
    global _LOADED_CACHE
    if _LOADED_CACHE is not None:
        return _LOADED_CACHE
    merged: dict[str, pd.DataFrame] = {}
    for fn in [
        "benchmarks_5y.pkl",
        "benchmarks_10y.pkl",
        "universe_5y.pkl",
        "high_beta_universe.pkl",
        "universe_10y.pkl",
    ]:
        p = os.path.join(_CACHE_DIR, fn)
        if os.path.exists(p):
            try:
                with open(p, "rb") as f:
                    d = pickle.load(f)
                    if isinstance(d, dict):
                        for k, v in d.items():
                            if isinstance(v, pd.DataFrame) and not v.empty and k not in merged:
                                df = v.copy()
                                if isinstance(df.columns, pd.MultiIndex):
                                    df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
                                if "Close" in df.columns:
                                    df = df.dropna(subset=["Close"])
                                else:
                                    df = df.dropna(how="all")
                                if df.index.tz is not None:
                                    df.index = df.index.tz_localize(None)
                                merged[k] = df
            except Exception as e:
                logger.debug(f"Cache load skipped {fn}: {e}")
    _LOADED_CACHE = merged
    return _LOADED_CACHE


def _get_cached_history(ticker: str, period: str = "1y") -> pd.DataFrame:
    """Retrieve OHLCV DataFrame from local cache sliced to the requested period."""
    cache = _load_all_caches()
    df = cache.get(ticker)
    if df is None:
        if ticker.endswith(".NS"):
            df = cache.get(ticker.replace(".NS", ""))
        else:
            df = cache.get(f"{ticker}.NS")
    if df is None or df.empty:
        return pd.DataFrame()

    period_bars = {
        "1d": 2,
        "5d": 5,
        "1mo": 22,
        "3mo": 66,
        "6mo": 126,
        "1y": 252,
        "2y": 504,
        "5y": 1260,
    }
    bars = period_bars.get(period)
    if bars and len(df) > bars:
        return df.tail(bars).copy()
    return df.copy()


def fetch_stock_history(ticker: str, period: str = "1y", interval: str = "1d", force_live: bool = False) -> pd.DataFrame:
    """
    Fetch historical OHLCV data for a stock.
    Checks local high-resolution cache first for instantaneous offline/sandboxed performance,
    falling back to live Yahoo Finance if missing or if force_live is True.
    """
    if not force_live:
        cached = _get_cached_history(ticker, period=period)
        if not cached.empty:
            return cached

    if force_live:
        now_ts = time.time()
        cached_hist = _HISTORY_CACHE.get((ticker, f"{period}_{interval}"))
        if cached_hist and (now_ts - cached_hist[0]) < _HISTORY_CACHE_TTL_SEC:
            return cached_hist[1].copy()

    if _live_network_allowed():
        try:
            stock = yf.Ticker(ticker)
            df = stock.history(period=period, interval=interval)
            if df is not None and not df.empty:
                df = df.dropna(subset=["Close"])
                df.index = df.index.tz_localize(None) if df.index.tz else df.index
                _record_live_success()
                _HISTORY_CACHE[(ticker, f"{period}_{interval}")] = (time.time(), df.copy())
                return df
        except Exception as e:
            logger.debug(f"Live fetch failed for {ticker}: {e}, falling back to cache")
            _record_live_failure()

    # Final cache fallback
    cached = _get_cached_history(ticker, period=period)
    if not cached.empty:
        return cached

    logger.warning(f"No data returned for {ticker} (live and cache empty)")
    return pd.DataFrame()


def fetch_stock_info(ticker: str, force_live: bool = False) -> dict:
    """
    Fetch fundamental info for a stock (P/E, market cap, sector, etc.)
    Falls back to synthetic info from cached price action if live info is unavailable.
    """
    if force_live and _live_network_allowed():
        try:
            stock = yf.Ticker(ticker)
            info = stock.info
            if info and (info.get("currentPrice") or info.get("regularMarketPrice")):
                _record_live_success()
                return {
                    "symbol": ticker,
                    "name": info.get("longName", ticker.replace(".NS", "")),
                    "sector": info.get("sector", ""),
                    "industry": info.get("industry", ""),
                    "market_cap": info.get("marketCap", 0),
                    "pe_ratio": info.get("trailingPE", None),
                    "forward_pe": info.get("forwardPE", None),
                    "peg_ratio": info.get("pegRatio", None),
                    "price_to_book": info.get("priceToBook", None),
                    "roe": info.get("returnOnEquity", None),
                    "roce": info.get("returnOnAssets", None),
                    "debt_to_equity": info.get("debtToEquity", None),
                    "revenue_growth": info.get("revenueGrowth", None),
                    "earnings_growth": info.get("earningsGrowth", None),
                    "dividend_yield": info.get("dividendYield", None),
                    "current_price": info.get("currentPrice", info.get("regularMarketPrice", 0)),
                    "fifty_two_week_high": info.get("fiftyTwoWeekHigh", None),
                    "fifty_two_week_low": info.get("fiftyTwoWeekLow", None),
                    "avg_volume": info.get("averageVolume", 0),
                    "beta": info.get("beta", None),
                    "promoter_holding": info.get("heldPercentInsiders", None),
                }
        except Exception as e:
            logger.debug(f"Live info failed for {ticker}: {e}")
            _record_live_failure()

    # Fallback to cached history (do not fabricate synthetic fundamental ratios)
    df = _get_cached_history(ticker, period="1y")
    if not df.empty and "Close" in df.columns:
        last_close = float(df["Close"].iloc[-1])
        high_52w = float(df["High"].max()) if "High" in df.columns else last_close
        low_52w = float(df["Low"].min()) if "Low" in df.columns else last_close
        avg_vol = float(df["Volume"].tail(20).mean()) if "Volume" in df.columns else 0.0
        
        # Sector lookup from config
        try:
            from config import TICKER_TO_SECTOR
            sec = TICKER_TO_SECTOR.get(ticker, "General")
        except Exception:
            sec = "General"

        return {
            "symbol": ticker,
            "name": ticker.replace(".NS", ""),
            "sector": sec,
            "industry": sec,
            "market_cap": int(last_close * avg_vol * 100),
            "pe_ratio": None,
            "forward_pe": None,
            "peg_ratio": None,
            "price_to_book": None,
            "roe": None,
            "roce": None,
            "debt_to_equity": None,
            "revenue_growth": None,
            "earnings_growth": None,
            "dividend_yield": None,
            "current_price": round(last_close, 2),
            "fifty_two_week_high": round(high_52w, 2),
            "fifty_two_week_low": round(low_52w, 2),
            "avg_volume": int(avg_vol),
            "beta": None,
            "promoter_holding": None,
            "error": "Live fundamentals unavailable",
        }

    return {"symbol": ticker, "error": "No fundamental data available"}


def fetch_live_quote(ticker: str) -> dict:
    """
    Fetch latest price quote for a stock with a short 15s TTL in-memory cache
    so multi-track audits do not fire duplicate Yahoo Finance requests for the same symbol.
    Falls back to cached history's latest row if live fetch fails.
    """
    now_ts = time.time()
    cached_entry = _QUOTE_CACHE.get(ticker)
    if cached_entry and (now_ts - cached_entry[0]) < _QUOTE_CACHE_TTL_SEC:
        return dict(cached_entry[1])

    try:
        stock = yf.Ticker(ticker)
        fast_info = stock.fast_info
        if fast_info and fast_info.get("lastPrice"):
            quote = {
                "symbol": ticker,
                "price": fast_info.get("lastPrice", 0),
                "previous_close": fast_info.get("previousClose", 0),
                "open": fast_info.get("open", 0),
                "high": fast_info.get("dayHigh", 0),
                "low": fast_info.get("dayLow", 0),
                "day_high": fast_info.get("dayHigh", 0),
                "day_low": fast_info.get("dayLow", 0),
                "volume": fast_info.get("lastVolume", 0),
                "market_cap": fast_info.get("marketCap", 0),
                "quote_date": get_ist_now().strftime("%Y-%m-%d"),
            }
            _QUOTE_CACHE[ticker] = (now_ts, quote)
            return dict(quote)
    except Exception as e:
        logger.debug(f"Live fast_info failed for {ticker}: {e}")

    # Secondary live fallback: fetch 5d OHLCV bar directly from Yahoo before touching static pickle cache
    try:
        df_live = yf.Ticker(ticker).history(period="5d", interval="1d")
        if df_live is not None and not df_live.empty and "Close" in df_live.columns:
            last_dt = pd.Timestamp(df_live.index[-1]).date()
            if (get_ist_now().date() - last_dt).days <= 5:
                last_close = float(df_live["Close"].iloc[-1])
                prev_close = float(df_live["Close"].iloc[-2]) if len(df_live) > 1 else last_close
                open_px = float(df_live["Open"].iloc[-1]) if "Open" in df_live.columns else last_close
                high_px = float(df_live["High"].iloc[-1]) if "High" in df_live.columns else last_close
                low_px = float(df_live["Low"].iloc[-1]) if "Low" in df_live.columns else last_close
                vol = float(df_live["Volume"].iloc[-1]) if "Volume" in df_live.columns else 0.0
                quote = {
                    "symbol": ticker,
                    "price": round(last_close, 2),
                    "previous_close": round(prev_close, 2),
                    "open": round(open_px, 2),
                    "high": round(high_px, 2),
                    "low": round(low_px, 2),
                    "day_high": round(high_px, 2),
                    "day_low": round(low_px, 2),
                    "volume": int(vol),
                    "market_cap": int(last_close * vol * 50),
                    "quote_date": last_dt.strftime("%Y-%m-%d"),
                }
                _QUOTE_CACHE[ticker] = (now_ts, quote)
                return dict(quote)
    except Exception as e:
        logger.debug(f"Live 5d history fallback failed for {ticker}: {e}")

    df = _get_cached_history(ticker, period="5d")
    if not df.empty and "Close" in df.columns:
        last_dt = pd.Timestamp(df.index[-1]).date()
        is_stale_bar = (get_ist_now().date() - last_dt).days > 5
        if is_stale_bar:
            logger.warning(f"⚠️ Ignoring stale local cache ({last_dt}) for {ticker}; live quote unavailable.")
            return {"symbol": ticker, "error": "Quote unavailable (stale cache)", "is_stale": True, "quote_date": last_dt.strftime("%Y-%m-%d")}
        last_close = float(df["Close"].iloc[-1])
        prev_close = float(df["Close"].iloc[-2]) if len(df) > 1 else last_close
        open_px = float(df["Open"].iloc[-1]) if "Open" in df.columns else last_close
        high_px = float(df["High"].iloc[-1]) if "High" in df.columns else last_close
        low_px = float(df["Low"].iloc[-1]) if "Low" in df.columns else last_close
        vol = float(df["Volume"].iloc[-1]) if "Volume" in df.columns else 0.0
        return {
            "symbol": ticker,
            "price": round(last_close, 2),
            "previous_close": round(prev_close, 2),
            "open": round(open_px, 2),
            "high": round(high_px, 2),
            "low": round(low_px, 2),
            "day_high": round(high_px, 2),
            "day_low": round(low_px, 2),
            "volume": int(vol),
            "market_cap": int(last_close * vol * 50),
            "quote_date": last_dt.strftime("%Y-%m-%d"),
        }

    return {"symbol": ticker, "error": "Quote unavailable", "is_stale": True}


def fetch_index_data(index_symbol: str, period: str = "1y") -> pd.DataFrame:
    """
    Fetch historical data for a market index with matching ETF and cache fallbacks.
    Uses force_live=True (cached) so indices never stall on stale pickle snapshots.
    """
    df = fetch_stock_history(index_symbol, period=period, force_live=True)
    if df.empty:
        fallbacks = {
            "^NSEI": "NIFTYBEES.NS",
            "^NSEBANK": "BANKBEES.NS",
            "^CNXIT": "ITBEES.NS",
            "^CNXAUTO": "AUTOBEES.NS",
            "^CNXPHARMA": "PHARMABEES.NS",
            "^CNXENERGY": "CPSEETF.NS",
            "^CNXINFRA": "MID150BEES.NS",
        }
        fallback_sym = fallbacks.get(index_symbol)
        if fallback_sym:
            df = fetch_stock_history(fallback_sym, period=period, force_live=True)
    if df.empty:
        df = _get_cached_history(index_symbol, period=period)
    if df.empty and index_symbol == "^NSEI":
        df = _get_cached_history("^NSEI", period=period)
    return df


def fetch_commodity_data(commodity_symbol: str, period: str = "1y") -> pd.DataFrame:
    """
    Fetch historical data for a commodity with Gold/Silver ETF fallback.
    """
    df = fetch_stock_history(commodity_symbol, period=period)
    if df.empty:
        if commodity_symbol in ("GC=F", "GOLD"):
            df = fetch_stock_history("GOLDBEES.NS", period=period)
        elif commodity_symbol in ("SI=F", "SILVER"):
            df = fetch_stock_history("SILVERBEES.NS", period=period)
    return df


def batch_prefetch_quotes(tickers: list[str], ttl_sec: float = _QUOTE_CACHE_TTL_SEC) -> int:
    """
    Prefetch today's live OHLCV quotes in ONE parallel yf.download call and seed _QUOTE_CACHE.
    Eliminates 70+ serial HTTP requests during multi-track Hawk/EOD audits.
    """
    now_ts = time.time()
    unique = []
    seen = set()
    for t in tickers:
        if not t or t in seen:
            continue
        seen.add(t)
        cached = _QUOTE_CACHE.get(t)
        if not cached or (now_ts - cached[0]) >= ttl_sec:
            unique.append(t)

    if not unique or not _live_network_allowed():
        return 0

    try:
        data = yf.download(unique, period="5d", interval="1d", group_by="ticker", auto_adjust=True, progress=False, threads=True)
        _record_live_success()
    except Exception as e:
        logger.debug(f"Batch quote prefetch failed: {e}")
        _record_live_failure()
        return 0

    if data is None or data.empty:
        return 0

    seeded = 0
    multi = isinstance(data.columns, pd.MultiIndex)
    for t in unique:
        try:
            if multi:
                if t not in data.columns.get_level_values(0):
                    continue
                df = data[t].dropna(subset=["Close"])
            else:
                df = data.dropna(subset=["Close"]) if len(unique) == 1 else pd.DataFrame()
            if df is None or df.empty:
                continue
            df.columns = [str(c).title() for c in df.columns]
            last_dt = pd.Timestamp(df.index[-1]).date()
            is_stale_bar = (get_ist_now().date() - last_dt).days > 5
            last_close = float(df["Close"].iloc[-1])
            if last_close <= 0:
                continue
            prev_close = float(df["Close"].iloc[-2]) if len(df) > 1 else last_close
            open_px = float(df["Open"].iloc[-1]) if "Open" in df.columns else last_close
            high_px = float(df["High"].iloc[-1]) if "High" in df.columns else last_close
            low_px = float(df["Low"].iloc[-1]) if "Low" in df.columns else last_close
            vol = float(df["Volume"].iloc[-1]) if "Volume" in df.columns else 0.0
            quote = {
                "symbol": t,
                "price": last_close,
                "previous_close": prev_close,
                "open": open_px,
                "high": high_px,
                "low": low_px,
                "day_high": high_px,
                "day_low": low_px,
                "volume": int(vol) if pd.notna(vol) else 0,
                "market_cap": int(last_close * (vol if pd.notna(vol) else 0) * 50),
                "quote_date": last_dt.strftime("%Y-%m-%d"),
                "is_stale": is_stale_bar,
            }
            _QUOTE_CACHE[t] = (now_ts, quote)
            seeded += 1
        except Exception:
            continue
    return seeded


def fetch_batch_quotes(tickers: list[str]) -> list[dict]:
    """
    Fetch live quotes for multiple tickers efficiently via batch prefetch.
    """
    batch_prefetch_quotes(tickers)
    return [fetch_live_quote(t) for t in tickers]


def fetch_batch_history(tickers: list[str], period: str = "6mo") -> dict[str, pd.DataFrame]:
    """
    Fetch historical data for multiple tickers with per-ticker cache fallback.
    """
    result = {}
    try:
        data = yf.download(tickers, period=period, group_by="ticker", progress=False)
        for ticker in tickers:
            try:
                if len(tickers) == 1:
                    df = data.copy()
                else:
                    df = data[ticker].copy()
                df = df.dropna(how="all")
                if not df.empty and "Close" in df.columns:
                    result[ticker] = df
            except Exception:
                pass
    except Exception as e:
        logger.debug(f"Batch download failed: {e}")

    # Fill any missing tickers from individual / cache fetch
    for ticker in tickers:
        if ticker not in result or result[ticker].empty:
            df = fetch_stock_history(ticker, period=period)
            if not df.empty:
                result[ticker] = df
    return result
