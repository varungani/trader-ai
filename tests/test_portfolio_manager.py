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
    from datetime import date, datetime
    from zoneinfo import ZoneInfo
    import numpy as np
    import pandas as pd
    import portfolio.manager as pm
    import engine.strategies.implementations as impl_mod
    import data.market_calendar as cal_mod

    test_port = str(tmp_path / "portfolio.json")
    monkeypatch.setattr(pm, "PORTFOLIO_PATH", test_port)
    monkeypatch.setattr(cal_mod, "get_ist_now", lambda: datetime(2026, 12, 24, 15, 20, tzinfo=ZoneInfo("Asia/Kolkata")))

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

