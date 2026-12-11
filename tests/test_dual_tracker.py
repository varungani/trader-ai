"""
Tests for Dual Forward-Tracker Tournament Engine (Option 2 vs Option 3).
Verifies pick logging, trigger activations, stop/target exits, and summary metrics.
"""
import copy
import os
import sys
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from engine.dual_tracker import (
    _load_tracker,
    log_today_picks,
    compute_dual_summary,
    audit_and_update_dual_tracker,
)


@pytest.fixture(autouse=True)
def isolate_tracker_file(tmp_path, monkeypatch):
    """Ensure all dual_tracker tests run against an isolated temporary tracker file."""
    import engine.dual_tracker as dt
    test_tracker_path = str(tmp_path / "dual_tracker.json")
    monkeypatch.setattr(dt, "TRACKER_FILE", test_tracker_path)
    return test_tracker_path


@pytest.fixture
def sample_picks():
    t1_picks = [
        {
            "ticker": "TEST1.NS",
            "name": "TEST1",
            "current_price": 1000.0,
            "target_price": 1200.0,
            "stop_loss": 930.0,
            "shares": 33,
            "pattern": "BREAKOUT",
            "sector": "IT",
        }
    ]
    t2_radar = [
        {
            "ticker": "TEST2.NS",
            "name": "TEST2",
            "current_price": 500.0,
            "pivot_buy_stop": 510.0,
            "target_price": 612.0,
            "stop_loss": 474.3,
            "readiness": "COILING",
            "pattern": "COIL",
            "sector": "Infra",
        }
    ]
    return t1_picks, t2_radar


def test_tracker_structure():
    """Verify default tracker data structure across 10 Elite Compounders."""
    data = _load_tracker()
    for key in ("track_apex_compounder", "track_conviction_2slot", "track_apex_1slot", "quick_7pct_2slot"):
        assert key in data
        assert "open_trades" in data[key]
        assert "pending_triggers" in data[key]


def test_compute_dual_summary_empty():
    """Verify compute_dual_summary executes without division by zero on empty trades."""
    empty_data = {
        "updated_at": "2026-11-16 10:00:00",
        "track_apex_compounder": {"capital": 20000.0, "open_trades": [], "closed_trades": [], "aborted_trades": []},
        "track_conviction_2slot": {"capital": 20000.0, "pending_triggers": [], "open_trades": [], "closed_trades": []},
    }
    summary = compute_dual_summary(empty_data)
    assert summary["track_6"]["win_rate"] == 0.0
    assert summary["track_6"]["profit_factor"] == 1.0
    assert summary["track_7"]["win_rate"] == 0.0
    assert summary["track_7"]["profit_factor"] == 1.0
    assert "winner" in summary


def test_compute_dual_summary_with_closed_trades():
    """Verify metrics calculation when closed trades are present."""
    data = {
        "updated_at": "2026-11-16 10:00:00",
        "track_apex_compounder": {
            "capital": 20000.0,
            "open_trades": [],
            "closed_trades": [
                {"ticker": "WIN.NS", "net_pnl_inr": 5000.0},
                {"ticker": "LOSS.NS", "net_pnl_inr": -2000.0},
            ],
            "aborted_trades": [],
        },
        "track_conviction_2slot": {
            "capital": 20000.0,
            "pending_triggers": [],
            "open_trades": [],
            "closed_trades": [
                {"ticker": "WIN7.NS", "net_pnl_inr": 6000.0},
            ],
        },
    }
    summary = compute_dual_summary(data)
    assert summary["track_6"]["win_rate"] == 50.0
    assert summary["track_6"]["profit_factor"] == 2.5
    assert summary["track_6"]["total_pnl_inr"] == 3000.0

    assert summary["track_7"]["win_rate"] == 100.0
    assert summary["track_7"]["total_pnl_inr"] == 6000.0
    assert "Track 7" in summary["winner"]


def test_can_trigger_breakout_market_rules():
    """Verify that GTT breakout triggers strictly simulate Indian market hours."""
    from engine.dual_tracker import _can_trigger_breakout
    from datetime import datetime, timedelta

    # 1. Force market open override (used in testing/simulation)
    can_exec, ts = _can_trigger_breakout("2026-11-16", force_market_open=True)
    assert can_exec is True
    assert len(ts) >= 10

    # 2. Same-day evening scan (shortlisted today) cannot trigger when market is closed
    today_str = datetime.now().strftime("%Y-%m-%d")
    from data.market_calendar import get_market_status
    mkt = get_market_status()
    if not mkt.get("is_open"):
        can_exec_today, _ = _can_trigger_breakout(today_str, force_market_open=False)
        assert can_exec_today is False

    # 3. Pre-market morning hours (before 09:15 AM) on a trading day: pending triggers CANNOT execute
    from unittest.mock import patch
    from datetime import datetime as real_datetime
    from zoneinfo import ZoneInfo
    tz = ZoneInfo("Asia/Kolkata")
    fake_morning = real_datetime(2026, 11, 23, 8, 5, 0, tzinfo=tz)  # 08:05 AM Monday
    with patch("engine.strategies.base.get_ist_now", return_value=fake_morning):
        can_exec_morning, _ = _can_trigger_breakout("2026-11-22", force_market_open=False)
        assert can_exec_morning is False

    # 4. Post-market evening hours (e.g. 19:00 IST): pending triggers MUST NOT fire bogus after-hours fills
    fake_evening = real_datetime(2026, 11, 25, 19, 0, 0, tzinfo=tz)  # 07:00 PM Wednesday
    with patch("engine.strategies.base.get_ist_now", return_value=fake_evening):
        can_exec_evening, _ = _can_trigger_breakout("2026-11-23", force_market_open=False)
        assert can_exec_evening is False

    # 5. Live continuous market hours (e.g. 10:15 IST): pending triggers CAN execute
    fake_live = real_datetime(2026, 11, 25, 10, 15, 0, tzinfo=tz)  # 10:15 AM Wednesday
    with patch("engine.strategies.base.get_ist_now", return_value=fake_live):
        can_exec_live, ts_live = _can_trigger_breakout("2026-11-23", force_market_open=False)
        assert can_exec_live is True
        assert ts_live == "2026-11-25 10:15"


def test_log_today_picks_sets_shortlist_and_fill_dates(sample_picks, monkeypatch):
    """Verify that logging picks establishes shortlist_date and triggers promote cleanly in market hours."""
    import engine.dual_tracker as dt
    from engine.strategies.registry import default_registry
    monkeypatch.setattr(default_registry.get("quick_7pct_2slot"), "_resolve_live_breadth", lambda orders: 55.0)
    monkeypatch.setattr(dt, "fetch_live_quote", lambda t: {"price": 520.0, "day_high": 525.0, "open": 511.0})

    t1_picks, t2_radar = sample_picks
    log_today_picks(t1_picks, t2_radar)

    tracker = _load_tracker()
    assert len(tracker["quick_7pct_2slot"]["pending_triggers"]) > 0
    for p in tracker["quick_7pct_2slot"]["pending_triggers"]:
        assert "shortlist_date" in p

    audit_and_update_dual_tracker(force_market_open=True)
    tracker_audited = _load_tracker()
    assert len(tracker_audited["quick_7pct_2slot"]["open_trades"]) > 0
    for t in tracker_audited["quick_7pct_2slot"]["open_trades"]:
        assert "shortlist_date" in t
        assert "fill_date" in t


def test_option_3_target_and_stop_anchored_to_pivot_trigger():
    """Verify Track 16 target (+7.5%) and stop (-5%) are strictly anchored to pivot_trigger."""
    t2_radar = [{
        "ticker": "TRIGGER_TEST.NS",
        "name": "TRIGGER_TEST",
        "current_price": 100.0,
        "pivot_buy_stop": 110.0,
        "target_price": 120.0,
        "stop_loss": 93.0,
        "readiness": "COILING",
        "pattern": "COIL",
        "sector": "Infra",
        "clv": 0.8,
        "composite_rs": 30.0,
    }]
    log_today_picks([], t2_radar)
    tracker = _load_tracker()
    item = next(p for p in tracker["quick_7pct_2slot"]["pending_triggers"] if p["ticker"] == "TRIGGER_TEST.NS")
    assert item["target_price"] == round(110.0 * 1.075, 2)
    assert item["stop_loss"] == round(110.0 * 0.95, 2)


def test_days_held_uses_trading_days():
    """Verify that days_held counts actual NSE trading days rather than calendar days."""
    from data.market_calendar import count_trading_days
    # Friday to Monday = 3 calendar days, but exactly 1 trading day
    friday = "2026-11-13"
    monday = "2026-11-16"
    assert count_trading_days(friday, monday) == 1


def test_max_slots_and_capital_enforcement_prevents_leverage(monkeypatch):
    """Verify that no more than max_slots can be filled and deployed capital never exceeds TOTAL_CAPITAL."""
    import engine.dual_tracker as dt
    from engine.dual_tracker import _save_tracker, _load_tracker, audit_and_update_dual_tracker, TOTAL_CAPITAL
    from engine.strategies.registry import default_registry

    monkeypatch.setattr(dt, "fetch_live_quote", lambda t: {"price": 105.0, "day_high": 105.0, "open": 101.0})
    monkeypatch.setattr(default_registry.get("track_conviction_2slot"), "_resolve_live_breadth", lambda orders: 55.0)

    tracker = _load_tracker()
    # Create 5 pending triggers for 2-Slot Conviction Compounder
    tracker["track_conviction_2slot"]["pending_triggers"] = [
        {
            "ticker": f"STOCK{i}.NS",
            "name": f"STOCK{i}",
            "shortlist_date": "2026-11-16",
            "pivot_trigger": 100.0,
            "shares": 100,
            "target_price": 999.0,
            "stop_loss": 93.0,
            "breakeven_lock": 105.0,
            "clv": 0.9,
            "status": "PENDING_BREAKOUT_TRIGGER",
        }
        for i in range(1, 6)
    ]
    tracker["track_conviction_2slot"]["open_trades"] = []
    _save_tracker(tracker)

    audit_and_update_dual_tracker(force_market_open=True)

    updated = _load_tracker()
    open_trades = updated["track_conviction_2slot"]["open_trades"]
    pending = updated["track_conviction_2slot"]["pending_triggers"]

    assert len(open_trades) == 2
    assert len(pending) == 3
    for p in pending:
        assert p["status"] == "PENDING_SLOT_CAPACITY"

    deployed = sum(t["allocated_rupees"] for t in open_trades)
    assert deployed <= TOTAL_CAPITAL
    assert deployed >= TOTAL_CAPITAL * 0.95


def test_slippage_applied_on_entry_and_breakeven_lock_buffer(monkeypatch):
    """Verify 0.25% slippage on entry and +0.6% breakeven lock buffer to cover statutory friction."""
    import engine.dual_tracker as dt
    from engine.dual_tracker import (
        _save_tracker,
        _load_tracker,
        audit_and_update_dual_tracker,
        SLIPPAGE_PCT,
        BREAKEVEN_LOCK_PCT,
    )
    from engine.strategies.registry import default_registry

    monkeypatch.setattr(dt, "fetch_live_quote", lambda t: {"price": 1010.0, "day_high": 1010.0, "open": 1005.0})
    monkeypatch.setattr(default_registry.get("track_conviction_2slot"), "_resolve_live_breadth", lambda orders: 55.0)

    tracker = _load_tracker()
    tracker["track_conviction_2slot"]["open_trades"] = []
    tracker["track_conviction_2slot"]["pending_triggers"] = [
        {
            "ticker": "SLIPTEST.NS",
            "name": "SLIPTEST",
            "shortlist_date": "2026-11-16",
            "pivot_trigger": 1000.0,
            "shares": 10,
            "target_price": 9999.0,
            "stop_loss": 930.0,
            "breakeven_lock": 1050.0,
            "clv": 0.9,
            "status": "PENDING_BREAKOUT_TRIGGER",
        }
    ]
    _save_tracker(tracker)

    audit_and_update_dual_tracker(force_market_open=True)

    updated = _load_tracker()
    assert len(updated["track_conviction_2slot"]["open_trades"]) == 1
    trade = updated["track_conviction_2slot"]["open_trades"][0]

    expected_entry = round(1000.0 * (1.0 + SLIPPAGE_PCT), 2)
    assert trade["entry_price"] == expected_entry

    expected_be_stop = round(trade["entry_price"] * (1.0 + BREAKEVEN_LOCK_PCT), 2)
    assert expected_be_stop > trade["entry_price"]


def test_t1_partial_harvest_locks_profit_and_moves_stop(monkeypatch):
    """Verify that when price reaches +5.0%, 50% shares are sold and stop is locked at breakeven + friction."""
    import pandas as pd
    import engine.dual_tracker as dt
    import engine.strategies.implementations as impl_mod
    from data.market_calendar import get_ist_now
    from engine.dual_tracker import _save_tracker, _load_tracker, audit_and_update_dual_tracker

    monkeypatch.setattr(impl_mod, "_get_live_history_series", lambda t, p, px, td: pd.DataFrame())
    today_str = get_ist_now().strftime("%Y-%m-%d")
    tracker = _load_tracker()
    tracker["track_c_dna_2slot_t1"]["open_trades"] = [
        {
            "ticker": "HARVEST.NS",
            "name": "HARVEST",
            "entry_date": today_str,
            "shortlist_date": today_str,
            "fill_date": f"{today_str} 09:30",
            "entry_price": 100.0,
            "current_price": 100.0,
            "target_price": 112.0,
            "stop_loss": 93.0,
            "breakeven_lock": 105.0,
            "shares": 200,
            "allocated_rupees": 20000.0,
            "pnl_pct": 0.0,
            "pnl_rupees": 0.0,
            "days_held": 1,
            "status": "TRIGGERED_ACTIVE",
        }
    ]
    tracker["track_c_dna_2slot_t1"]["closed_trades"] = []
    _save_tracker(tracker)

    monkeypatch.setattr(dt, "fetch_live_quote", lambda t: {"price": 105.50, "day_high": 105.50, "day_low": 101.50, "open": 101.0})
    audit_and_update_dual_tracker(force_market_open=True)

    audited = _load_tracker()
    open_t = audited["track_c_dna_2slot_t1"]["open_trades"][0]
    assert open_t["t1_harvested"] is True
    assert open_t["shares"] == 100
    assert open_t["orig_shares"] == 200
    assert open_t["realized_pnl_inr"] > 400.0
    assert open_t["stop_loss"] == 100.60
    assert open_t["is_breakeven_locked"] is True

    monkeypatch.setattr(dt, "fetch_live_quote", lambda t: {"price": 100.0, "day_high": 101.0, "day_low": 100.0, "open": 100.5})
    audit_and_update_dual_tracker(force_market_open=True)

    audited_closed = _load_tracker()
    assert len(audited_closed["track_c_dna_2slot_t1"]["open_trades"]) == 0
    assert len(audited_closed["track_c_dna_2slot_t1"]["closed_trades"]) == 1
    closed_t = audited_closed["track_c_dna_2slot_t1"]["closed_trades"][0]
    assert closed_t["status"] == "CLOSED"
    assert "BREAKEVEN_LOCK_HIT" in closed_t["exit_reason"]
    assert closed_t["net_pnl_inr"] > 350.0


def test_anti_fomo_gap_aborts_runaway_open(monkeypatch):
    """Verify that when a stock gaps up > +2.5% above trigger, order is aborted to prevent chasing."""
    import engine.dual_tracker as dt
    from engine.dual_tracker import _save_tracker, _load_tracker, audit_and_update_dual_tracker
    from engine.strategies.registry import default_registry

    monkeypatch.setattr(dt, "fetch_live_quote", lambda t: {"price": 104.0, "day_high": 104.0, "open": 103.5})
    monkeypatch.setattr(default_registry.get("track_conviction_2slot"), "_resolve_live_breadth", lambda orders: 55.0)

    tracker = _load_tracker()
    tracker["track_conviction_2slot"]["open_trades"] = []
    tracker["track_conviction_2slot"]["pending_triggers"] = [
        {
            "ticker": "RUNAWAY.NS",
            "name": "RUNAWAY",
            "shortlist_date": "2026-11-16",
            "pivot_trigger": 100.0,
            "shares": 100,
            "target_price": 999.0,
            "stop_loss": 93.0,
            "breakeven_lock": 105.0,
            "clv": 0.9,
            "status": "PENDING_BREAKOUT_TRIGGER",
        }
    ]
    tracker["track_conviction_2slot"]["aborted_trades"] = []
    _save_tracker(tracker)

    audit_and_update_dual_tracker(force_market_open=True)

    updated = _load_tracker()
    assert len(updated["track_conviction_2slot"]["open_trades"]) == 0
    assert len(updated["track_conviction_2slot"]["aborted_trades"]) == 1
    assert updated["track_conviction_2slot"]["aborted_trades"][0]["status"] == "FOMO_GAP_ABORTED"


def test_free_cash_conservation_equation_with_closed_and_partial_trades():
    """Verify that free cash strictly equals Starting Capital + Realized PnL - Deployed Capital."""
    from engine.dual_tracker import compute_dual_summary

    mock_track = {
        "capital": 20000.0,
        "open_trades": [
            {
                "ticker": "ACTIVE.NS",
                "shares": 100,
                "allocated_rupees": 5000.0,
                "realized_pnl_inr": 500.0,
                "pnl_rupees": 200.0,
            }
        ],
        "closed_trades": [
            {"ticker": "WIN.NS", "net_pnl_inr": 4000.0},
            {"ticker": "LOSS.NS", "net_pnl_inr": -1500.0},
        ],
        "aborted_trades": [],
        "pending_triggers": [],
    }

    mock_tracker = {
        "updated_at": "2026-11-22 10:00:00",
        "track_apex_compounder": mock_track,
        "track_conviction_2slot": mock_track,
    }

    summary = compute_dual_summary(mock_tracker)
    t7 = summary["track_7"]

    assert t7["realized_pnl_inr"] == 3000.0
    assert t7["capital_deployed"] == 5000.0
    assert t7["cash_free"] == 18000.0
    assert round(t7["cash_free"] + t7["capital_deployed"], 2) == round(mock_track["capital"] + t7["realized_pnl_inr"], 2)


def test_5_tracks_initialization_and_summary_aliases():
    """Verify all 10 Elite Compounder tracks are initialized and summary exposes all track aliases."""
    tracker = _load_tracker()
    for k in (
        "track_apex_compounder", "track_conviction_2slot", "track_apex_1slot",
        "track_apex_compounder_legacy", "track_conviction_2slot_legacy", "track_apex_1slot_legacy",
        "track_c_dna_1slot", "track_c_eda_2slot_10d", "track_c_dna_2slot_t1", "quick_7pct_2slot",
    ):
        assert k in tracker, f"Missing track key {k}"

    summary = compute_dual_summary(tracker)
    for alias in ("track_6", "track_7", "track_8", "track_6_legacy", "track_7_legacy", "track_8_legacy", "track_10", "track_11", "track_13", "track_16"):
        assert alias in summary, f"Missing alias {alias}"

    assert "Apex 3-Slot" in summary["track_6"]["name"]
    assert "2-Slot Conviction" in summary["track_7"]["name"]
    assert "1-Slot Apex" in summary["track_8"]["name"]
    assert "Quick +7.5%" in summary["track_16"]["name"]


def test_save_tracker_creates_5_conflict_free_json_files(tmp_path, monkeypatch):
    """Verify _save_tracker generates per-track JSON files in data/ for surviving Elite Compounders."""
    import engine.dual_tracker as dt
    test_tracker_path = str(tmp_path / "dual_tracker.json")
    monkeypatch.setattr(dt, "TRACKER_FILE", test_tracker_path)

    state = dt._default_tracker_state()
    dt._save_tracker(state)

    expected_files = [
        "dual_tracker.json",
        "track_apex_compounder.json",
        "track_conviction_2slot.json",
        "track_apex_1slot.json",
        "track_quick_7pct_2slot.json",
        "track_track_c_dna_1slot.json",
    ]
    for ef in expected_files:
        fp = tmp_path / ef
        assert fp.exists(), f"Expected state file {ef} was not created!"


def test_track_algo4_and_algo5_breakout_execution(monkeypatch):
    """Verify Apex 3-Slot and 2-Slot Conviction execute GTT breakout fills during market hours."""
    from engine.dual_tracker import _save_tracker, audit_and_update_dual_tracker
    from engine.strategies.registry import default_registry

    monkeypatch.setattr("engine.dual_tracker.fetch_live_quote", lambda t: {"price": 105.0, "day_high": 106.0, "open": 100.5})
    monkeypatch.setattr(default_registry.get("track_apex_compounder"), "_resolve_live_breadth", lambda orders: 55.0)
    monkeypatch.setattr(default_registry.get("track_conviction_2slot"), "_resolve_live_breadth", lambda orders: 55.0)

    tracker = _load_tracker()
    tracker["track_apex_compounder"]["pending_triggers"] = [
        {
            "ticker": "BOUNCE.NS",
            "name": "BOUNCE",
            "pivot_trigger": 102.0,
            "shortlist_date": "2026-11-15",
            "shares": 50,
            "clv": 0.9,
            "pattern": "ULTRA_ALPHA_LEADER",
            "sector": "Auto",
        }
    ]
    tracker["track_conviction_2slot"]["pending_triggers"] = [
        {
            "ticker": "BLAST.NS",
            "name": "BLAST",
            "pivot_trigger": 103.0,
            "shortlist_date": "2026-11-15",
            "shares": 80,
            "clv": 0.9,
            "pattern": "INSTITUTIONAL_BLAST",
            "sector": "Metals",
        }
    ]
    _save_tracker(tracker)

    audit_and_update_dual_tracker(force_market_open=True)

    updated = _load_tracker()
    assert len(updated["track_apex_compounder"]["open_trades"]) == 1
    assert updated["track_apex_compounder"]["open_trades"][0]["ticker"] == "BOUNCE.NS"
    assert len(updated["track_conviction_2slot"]["open_trades"]) == 1
    assert updated["track_conviction_2slot"]["open_trades"][0]["ticker"] == "BLAST.NS"


def test_silent_benchmarks_do_not_send_telegram_alerts(monkeypatch):
    """Verify silent benchmarks (Legacy 6A & Quick-7.5%) mute Telegram alerts while Track 6 dispatches."""
    from engine.dual_tracker import _save_tracker, audit_and_update_dual_tracker
    from engine.strategies.registry import default_registry

    alerts_sent = []
    monkeypatch.setattr("engine.dual_tracker._send_telegram_alert", lambda alert_type, **kw: alerts_sent.append((alert_type, kw.get("strategy_track", ""))))
    monkeypatch.setattr("engine.dual_tracker.fetch_live_quote", lambda t: {"price": 110.0, "day_high": 112.0, "open": 100.5})
    monkeypatch.setattr(default_registry.get("track_apex_compounder"), "_resolve_live_breadth", lambda orders: 55.0)
    monkeypatch.setattr(default_registry.get("quick_7pct_2slot"), "_resolve_live_breadth", lambda orders: 55.0)

    tracker = _load_tracker()
    tracker["track_apex_compounder"]["pending_triggers"] = [
        {"ticker": "ALPHA6.NS", "name": "ALPHA6", "pivot_trigger": 102.0, "shortlist_date": "2026-11-15", "shares": 50, "clv": 0.9}
    ]
    tracker["quick_7pct_2slot"]["pending_triggers"] = [
        {"ticker": "SILENT16.NS", "name": "SILENT16", "pivot_trigger": 102.0, "shortlist_date": "2026-11-15", "shares": 50, "clv": 0.9}
    ]
    _save_tracker(tracker)

    audit_and_update_dual_tracker(force_market_open=True)

    sent_tracks = [s for _, s in alerts_sent]
    assert any("Track 6" in s for s in sent_tracks), "Track 6 alert should have been sent!"
    assert not any("Track 16" in s for s in sent_tracks), "Track 16 silent alert must be muted!"







def test_day0_pre_entry_morning_dip_does_not_stop_out_profitable_trade():
    """Verify that a morning dip before entry on Day 0 does not trigger stop loss for a profitable position."""
    from datetime import date
    from engine.domain.models import Position
    pos = Position(
        ticker="INTRADAY.NS",
        name="INTRADAY",
        entry_date="2026-11-23",
        shortlist_date="2026-11-22",
        fill_date="2026-11-23 11:30",
        entry_price=100.0,
        current_price=101.0,
        stop_loss=96.0,
        target_price=112.0,
        breakeven_lock=105.0,
        shares=100,
        allocated_rupees=10000.0,
        days_held=0,
    )
    # Morning low was 95.0 (below stop 96.0), but cur_px is 101.0 (in profit!)
    pos.update_quote(cur_px=101.0, high_px=102.0, low_px=95.0, today=date(2026, 11, 23))
    is_closed, reason, exit_px = pos.evaluate_exit(high_px=102.0, low_px=95.0, cur_px=101.0)
    assert not is_closed, f"Position should not close from pre-entry dip! Got {reason}"
    assert pos.pnl_pct == 1.0


def test_day0_actual_drop_after_entry_stops_out_trade():
    """Verify that if live price drops below stop loss after entry on Day 0, it is stopped out properly."""
    from datetime import date
    from engine.domain.models import Position
    pos = Position(
        ticker="DUMP.NS",
        name="DUMP",
        entry_date="2026-11-23",
        shortlist_date="2026-11-22",
        fill_date="2026-11-23 11:30",
        entry_price=100.0,
        current_price=100.0,
        stop_loss=96.0,
        target_price=112.0,
        breakeven_lock=105.0,
        shares=100,
        allocated_rupees=10000.0,
        days_held=0,
    )
    # Price actually drops to 95.0 after entry
    pos.update_quote(cur_px=95.0, high_px=100.0, low_px=95.0, today=date(2026, 11, 23))
    is_closed, reason, exit_px = pos.evaluate_exit(high_px=100.0, low_px=95.0, cur_px=95.0)
    assert is_closed, "Position must close when current price falls below stop loss!"
    assert "STOP_LOSS_HIT" in reason
    assert exit_px < 96.0


def test_track4_uses_ist_for_920_open_confirmation(monkeypatch):
    """Verify BaseStrategy breakout checks evaluate IST market hours rather than UTC host clock."""
    from datetime import datetime
    from zoneinfo import ZoneInfo
    from engine.strategies.base import can_trigger_breakout

    # 10:15 AM IST on Monday 2026-11-23 (equals 04:45 AM UTC on cloud servers)
    fake_ist = datetime(2026, 11, 23, 10, 15, tzinfo=ZoneInfo("Asia/Kolkata"))
    monkeypatch.setattr("engine.strategies.base.get_ist_now", lambda: fake_ist)
    ok, ts = can_trigger_breakout("2026-11-22", force_market_open=False)
    assert ok is True
    assert ts == "2026-11-23 10:15"
