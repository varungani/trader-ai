"""
Tests for Portfolio Manager.
Verifies loading, saving, upserting, and removing local holdings.
"""
import pytest
from portfolio.manager import load_portfolio, upsert_holding, remove_holding, portfolio_summary


def test_upsert_and_remove_holding():
    """Verify adding, updating, and removing a holding."""
    test_ticker = "UNITTEST.NS"
    
    # 1. Add holding
    upsert_holding(test_ticker, quantity=10, avg_price=100.0, current_price=110.0)
    port = load_portfolio()
    symbols = [h["symbol"] for h in port.get("holdings", [])]
    assert test_ticker in symbols
    
    holding = next(h for h in port["holdings"] if h["symbol"] == test_ticker)
    assert holding["quantity"] == 10
    assert holding["avg_price"] == 100.0
    assert holding["current_price"] == 110.0
    assert holding["pnl"] == 100.0
    assert holding["pnl_percent"] == 10.0
    
    # 2. Update holding
    upsert_holding(test_ticker, quantity=20, avg_price=100.0, current_price=120.0)
    port = load_portfolio()
    updated = next(h for h in port["holdings"] if h["symbol"] == test_ticker)
    assert updated["quantity"] == 20
    assert updated["market_value"] == 2400.0
    
    # 3. Remove holding
    remove_holding(test_ticker)
    port_after = load_portfolio()
    symbols_after = [h["symbol"] for h in port_after.get("holdings", [])]
    assert test_ticker not in symbols_after


def test_portfolio_summary_structure():
    """Verify portfolio summary dictionary contains required keys."""
    summary = portfolio_summary()
    assert isinstance(summary, dict)
    assert "total_value" in summary
    assert "holdings_count" in summary
    assert "total_pnl" in summary


def test_manual_portfolio_copilot_exit_ratchet_and_buy_checklist(tmp_path, monkeypatch):
    """Verify live advisor detects 20-EMA exits, +12%->+5% ratchet prompts, and Late9 buy checklist."""
    import json
    from datetime import datetime
    from zoneinfo import ZoneInfo
    import numpy as np
    import pandas as pd
    import portfolio.manager as pm
    import engine.strategies.implementations as impl_mod
    import engine.dual_tracker as dual_mod
    import data.market_calendar as cal_mod
    import data.market_data as mkt_mod

    test_port = str(tmp_path / "portfolio.json")
    fake_pkg = tmp_path / "portfolio" / "manager.py"
    fake_pkg.parent.mkdir(parents=True, exist_ok=True)
    fake_data_dir = tmp_path / "data"
    fake_data_dir.mkdir(parents=True, exist_ok=True)
    (fake_data_dir / "latest_scan.json").write_text(
        json.dumps(
            {
                "phase7_regime": {
                    "g4_not_deep_bear": True,
                    "g7_no_stealth_warn": True,
                    "breadth_50_pct": 60.0,
                    "breadth_200_pct": 62.0,
                },
                "market_breadth_pct": 60.0,
                "phase7_shortlist": [
                    {
                        "ticker": "BUYTEST.NS",
                        "name": "BUYTEST",
                        "final_score": 82.0,
                        "s2_bal_score": 88.0,
                        "current_price": 100.0,
                        "pivot_buy_stop": 99.0,
                        "max_buy_zone": 103.0,
                        "stop_loss": 93.0,
                        "clv": 0.85,
                        "rvol": 1.6,
                        "is_s2_clean_brk": True,
                        "tier": "TIER_1_STRIKE",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(pm, "PORTFOLIO_PATH", test_port)
    monkeypatch.setattr(pm, "__file__", str(fake_pkg))
    monkeypatch.setattr(
        cal_mod,
        "get_ist_now",
        lambda: datetime(2026, 12, 24, 15, 20, tzinfo=ZoneInfo("Asia/Kolkata")),
    )
    monkeypatch.setattr(
        dual_mod,
        "_load_tracker",
        lambda: {
            "phase7_ex1_3slot": {
                "pending_triggers": [],
                "pending_confirmations": [],
                "open_trades": [],
                "closed_trades": [],
            },
            "phase7_2slot_r12": {
                "pending_triggers": [],
                "pending_confirmations": [],
                "open_trades": [],
                "closed_trades": [],
            },
        },
    )
    monkeypatch.setattr(
        mkt_mod,
        "fetch_live_quote",
        lambda ticker, **kw: {
            "symbol": ticker,
            "price": 100.5,
            "open": 98.5,
            "high": 101.0,
            "low": 98.0,
            "prev_close": 99.0,
            "volume": 150000,
            "quote_date": "2026-12-24",
            "is_stale": False,
            "source": "mock",
        },
    )

    pm.update_portfolio_settings(corpus=20000.0, active_track="phase7_ex1_3slot")
    pm.upsert_holding("TRAILEXIT.NS", quantity=5, avg_price=1000.0, current_price=960.0, purchase_date="2026-12-10", stop_loss=920.0)

    # Synthetic 1y history where 20-EMA is ~1000 and current price is 960 -> triggers 20-EMA exit
    idx = pd.bdate_range("2026-06-01", periods=60)
    hist_df = pd.DataFrame({"Close": np.full(60, 1005.0)}, index=idx)
    monkeypatch.setattr(impl_mod, "_fetch_fresh_position_quote", lambda t, ed, td: (False, {}, 960.0, 970.0, 975.0, 955.0))
    monkeypatch.setattr(impl_mod, "_get_live_history_series", lambda t, period, cpx, td: hist_df.copy())

    adv = pm.refresh_and_advise_portfolio(strategy_track="phase7_ex1_3slot", refresh_quotes=True)
    assert len(adv["holding_advisories"]) == 1
    assert "SELL AT 15:20 (< Daily 20-EMA)" in adv["holding_advisories"][0]["action"]
    assert adv["free_slots"] == 2
    assert adv["slot_budget"] > 6000.0
    assert any(b.get("symbol") == "BUYTEST.NS" for b in adv["buy_checklist"])

    # Test Track 18 ratchet prompt when peak >= +12% and SL still below +5%
    pm.upsert_holding("RATCHET.NS", quantity=5, avg_price=1000.0, current_price=1110.0, purchase_date="2026-12-10", stop_loss=930.0, highest_since_entry=1130.0)
    monkeypatch.setattr(impl_mod, "_fetch_fresh_position_quote", lambda t, ed, td: (False, {}, 1110.0, 1090.0, 1130.0, 1080.0))
    adv18 = pm.refresh_and_advise_portfolio(strategy_track="phase7_2slot_r12", refresh_quotes=True)
    r_adv = next(h for h in adv18["holding_advisories"] if h["symbol"] == "RATCHET.NS")
    assert "RAISE SL TO ₹1,050.00 (+5%)" in r_adv["action"]

    # Record manual sell and verify banked P&L updates cleanly
    after_sell = pm.record_manual_exit("TRAILEXIT.NS", exit_price=1050.0)
    assert all(h["symbol"] != "TRAILEXIT.NS" for h in after_sell["holdings"])
    assert after_sell["realized_pnl"] > 200.0
    assert len(after_sell["closed_trades"]) == 1


def test_bhavcopy_recent_trading_dates_skips_holidays_and_weekends(monkeypatch):
    """Verify _recent_trading_dates inspects is_trading_day(cur)[0], not tuple truthiness."""
    from datetime import date, datetime
    from zoneinfo import ZoneInfo
    import data.bhavcopy_delivery as bd

    holidays = {date(2026, 12, 25)}
    monkeypatch.setattr(bd, "get_ist_now", lambda: datetime(2026, 12, 28, 15, 0, tzinfo=ZoneInfo("Asia/Kolkata")))
    monkeypatch.setattr(
        bd,
        "is_trading_day",
        lambda d: (False, "Weekend") if d.weekday() >= 5 else ((False, "Holiday") if d in holidays else (True, "Open")),
    )
    dates = bd._recent_trading_dates(5)
    assert len(dates) == 5
    parsed = [datetime.strptime(d.replace("-", ""), "%Y%m%d").date() for d in dates]
    assert date(2026, 12, 25) not in parsed
    assert all(d.weekday() < 5 for d in parsed)


def test_market_data_circuit_breaker_and_no_fake_fundamentals(monkeypatch):
    """Verify circuit breaker doesn't latch permanently, quote cache TTL=15s, and fallback omits fake ratios."""
    import pandas as pd
    import data.market_data as mkt

    monkeypatch.setattr(mkt, "_CONSECUTIVE_NET_FAILS", 0)
    monkeypatch.setattr(mkt, "_LIVE_COOLDOWN_UNTIL", 0.0)
    assert mkt._QUOTE_CACHE_TTL_SEC == 15.0
    assert mkt._live_network_allowed() is True

    # Two transient failures must NOT disable live fetches
    mkt._record_live_failure()
    mkt._record_live_failure()
    assert mkt._live_network_allowed() is True

    # Third consecutive failure trips temporary cooldown, cleared on success
    mkt._record_live_failure()
    assert mkt._live_network_allowed() is False
    mkt._record_live_success()
    assert mkt._live_network_allowed() is True

    # Offline fundamental fallback omits fabricated 22.5/16.5 ratios
    monkeypatch.setattr(mkt, "_LIVE_COOLDOWN_UNTIL", 9e12)
    info = mkt.fetch_stock_info("TESTFAIL.NS")
    assert info.get("pe_ratio") is None
    assert info.get("roe") is None
    assert "error" in info

    # batch_prefetch_quotes attaches quote_date and is_stale in cached quote
    monkeypatch.setattr(mkt, "_LIVE_COOLDOWN_UNTIL", 0.0)
    monkeypatch.setattr(mkt, "_CONSECUTIVE_NET_FAILS", 0)
    monkeypatch.setattr(mkt, "_QUOTE_CACHE", {})
    idx = pd.date_range("2026-12-23", periods=2)
    fake_df = pd.DataFrame(
        {"Open": [100.0, 101.0], "High": [102.0, 103.0], "Low": [99.0, 100.0], "Close": [101.0, 102.5], "Volume": [1000, 1200]},
        index=idx,
    )
    monkeypatch.setattr(mkt.yf, "download", lambda *a, **kw: fake_df)
    count = mkt.batch_prefetch_quotes(["AAA.NS"])
    assert count == 1
    q = mkt.fetch_live_quote("AAA.NS")
    assert q["quote_date"] == "2026-12-24"
    assert isinstance(q["is_stale"], bool)

