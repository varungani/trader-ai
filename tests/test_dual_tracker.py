"""Tests for Core 4 Dual Tracker persistence, market hours rules, cash conservation, and Position MTM."""
from __future__ import annotations

import os
import sys
from datetime import date, datetime
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from engine.dual_tracker import (
    _load_tracker,
    _save_tracker,
    _default_tracker_state,
    compute_dual_summary,
)


@pytest.fixture(autouse=True)
def isolate_tracker_file(tmp_path, monkeypatch):
    import engine.dual_tracker as dt
    test_tracker_path = str(tmp_path / "dual_tracker.json")
    monkeypatch.setattr(dt, "TRACKER_FILE", test_tracker_path)
    return test_tracker_path


def test_core4_tracker_structure_and_aliases():
    data = _load_tracker()
    for key in ("phase7_ex1_3slot", "phase7_2slot_r12", "ml_b40_m40_e20_3slot", "ml_b40_m40_thrust_3slot"):
        assert key in data
        assert "open_trades" in data[key]
        assert "pending_confirmations" in data[key]

    summary = compute_dual_summary(data)
    for alias in ("track_17", "track_18", "track_19", "track_20"):
        assert alias in summary
        assert summary[alias]["win_rate"] == 0.0
        assert summary[alias]["profit_factor"] == 1.0


def test_save_tracker_creates_core4_state_files(tmp_path, monkeypatch):
    import engine.dual_tracker as dt
    monkeypatch.setattr(dt, "TRACKER_FILE", str(tmp_path / "dual_tracker.json"))
    _save_tracker(_default_tracker_state())
    for fname in (
        "dual_tracker.json",
        "track_phase7_ex1_3slot.json",
        "track_phase7_2slot_r12.json",
        "track_ml_b40_m40_e20_3slot.json",
        "track_ml_b40_m40_thrust_3slot.json",
    ):
        assert (tmp_path / fname).exists(), f"Missing {fname}"


def test_can_trigger_breakout_market_rules():
    from engine.dual_tracker import _can_trigger_breakout
    tz = ZoneInfo("Asia/Kolkata")

    can_exec, ts = _can_trigger_breakout("2026-11-16", force_market_open=True)
    assert can_exec is True and len(ts) >= 10

    with patch("engine.strategies.base.get_ist_now", return_value=datetime(2026, 11, 23, 8, 5, tzinfo=tz)):
        assert _can_trigger_breakout("2026-11-22", force_market_open=False)[0] is False

    with patch("engine.strategies.base.get_ist_now", return_value=datetime(2026, 11, 25, 19, 0, tzinfo=tz)):
        assert _can_trigger_breakout("2026-11-23", force_market_open=False)[0] is False

    with patch("engine.strategies.base.get_ist_now", return_value=datetime(2026, 11, 25, 10, 15, tzinfo=tz)):
        ok, ts_live = _can_trigger_breakout("2026-11-23", force_market_open=False)
        assert ok is True and ts_live == "2026-11-25 10:15"


def test_free_cash_conservation_equation_with_closed_and_partial_trades():
    mock_track = {
        "capital": 20000.0,
        "open_trades": [
            {"ticker": "ACTIVE.NS", "shares": 100, "allocated_rupees": 5000.0, "realized_pnl_inr": 500.0, "pnl_rupees": 200.0}
        ],
        "closed_trades": [
            {"ticker": "WIN.NS", "net_pnl_inr": 4000.0},
            {"ticker": "LOSS.NS", "net_pnl_inr": -1500.0},
        ],
        "aborted_trades": [],
        "pending_confirmations": [],
    }
    summary = compute_dual_summary({"updated_at": "2026-11-22 10:00:00", "phase7_ex1_3slot": mock_track})
    t17 = summary["track_17"]
    assert t17["realized_pnl_inr"] == 3000.0
    assert t17["capital_deployed"] == 5000.0
    assert t17["cash_free"] == 18000.0
    assert round(t17["cash_free"] + t17["capital_deployed"], 2) == round(20000.0 + t17["realized_pnl_inr"], 2)


def test_days_held_uses_trading_days():
    from data.market_calendar import count_trading_days
    assert count_trading_days("2026-11-13", "2026-11-16") == 1


def test_day0_pre_entry_dip_and_actual_drop():
    from engine.domain.models import Position
    pos = Position(
        ticker="INTRADAY.NS", entry_date="2026-11-23", shortlist_date="2026-11-22",
        fill_date="2026-11-23 11:30", entry_price=100.0, current_price=101.0,
        stop_loss=96.0, target_price=112.0, breakeven_lock=105.0,
        shares=100, allocated_rupees=10000.0, days_held=0,
    )
    pos.update_quote(cur_px=101.0, high_px=102.0, low_px=95.0, today=date(2026, 11, 23))
    is_closed, _, _ = pos.evaluate_exit(high_px=102.0, low_px=95.0, cur_px=101.0)
    assert not is_closed

    pos.update_quote(cur_px=95.0, high_px=100.0, low_px=95.0, today=date(2026, 11, 23))
    is_closed2, reason2, exit_px2 = pos.evaluate_exit(high_px=100.0, low_px=95.0, cur_px=95.0)
    assert is_closed2 and "STOP_LOSS_HIT" in reason2 and exit_px2 < 96.0
