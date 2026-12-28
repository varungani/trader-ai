"""
Layer 1: Deterministic Invariant Tests (TraderAI Core 4)
Verifies core quantitative invariants on every commit:
  1. Hand-computed Indian statutory friction golden values down to the exact paisa.
  2. Conservative Stop-First intrabar exit ordering.
  3. T1 harvest same-bar low guard + overnight gap-down fill realism.
  4. Stale cache quote protection (never triggers bogus stop losses).
  5. Live dual_tracker.json allocation/share sanity.
"""
from __future__ import annotations

import json
import os
from datetime import date

import pandas as pd
import pytest

from config import TOURNAMENT_CONFIG
from data.costs import compute_indian_delivery_costs
from engine.domain.models import Position


def test_friction_golden_values_exact_paisa():
    c1 = compute_indian_delivery_costs(buy_price=100.0, sell_price=100.30, quantity=330, slippage_pct=0.0)
    assert c1.gross_pnl_rupees == 99.00
    assert c1.stt_rupees == 66.10
    assert c1.stamp_duty_rupees == 4.95
    assert c1.exchange_charges_rupees == 2.28
    assert c1.sebi_charges_rupees == 0.07
    assert c1.gst_rupees == 0.42
    assert c1.dp_charges_rupees == 15.93
    assert c1.total_friction_rupees == 89.75
    assert c1.net_pnl_rupees == 9.25

    c2 = compute_indian_delivery_costs(buy_price=100.0, sell_price=100.0, quantity=200, slippage_pct=0.0)
    assert c2.total_friction_rupees == 60.61
    assert c2.net_pnl_rupees == -60.61

    c3 = compute_indian_delivery_costs(buy_price=100.0, sell_price=96.0, quantity=200, slippage_pct=0.0)
    assert c3.total_friction_rupees == 59.77
    assert c3.net_pnl_rupees == -859.77
    assert c3.stcg_tax_rupees == 0.0


def test_intrabar_exit_ordering_stop_first_conservative():
    pos = Position(
        ticker="CONFLICT.NS", entry_date="2026-11-16", fill_date="2026-11-16 10:00",
        entry_price=100.0, current_price=100.0, target_price=107.5, stop_loss=95.0,
        breakeven_lock=105.0, shares=100, allocated_rupees=10000.0, days_held=1,
    )
    is_closed, reason, _ = pos.evaluate_exit(high_px=115.0, low_px=94.0, cur_px=100.0)
    assert is_closed and "STOP_LOSS" in reason and "TARGET" not in reason


def test_t1_harvest_same_bar_ignores_stale_earlier_low_but_respects_gap_down(monkeypatch):
    monkeypatch.setattr("engine.domain.models.count_trading_days", lambda s, e: 2)
    pos = Position(
        ticker="LUMAXTECH.NS", entry_date="2026-11-26", fill_date="2026-11-26 09:20",
        entry_price=2392.47, current_price=2327.80, target_price=2679.57,
        stop_loss=2296.77, breakeven_lock=2512.09, shares=4, orig_shares=4,
        allocated_rupees=9569.88, days_held=2,
    )
    pos.process_t1_harvest(high_px=2537.80, cur_px=2499.30)
    assert pos.t1_harvested is True and pos.shares == 2 and pos.is_breakeven_locked is True
    closed, _, _ = pos.check_stop_breach(low_px=2327.80, cur_px=2499.30, open_px=2327.80, ignore_session_low=True)
    assert closed is False

    closed2, _, exit_px2 = pos.check_stop_breach(low_px=2190.0, cur_px=2210.0, open_px=2200.0, slippage_pct=0.0025)
    assert closed2 is True and exit_px2 == round(2200.0 * (1.0 - 0.0025), 2)


def test_spec_to_table_consistency():
    tracker_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "dual_tracker.json")
    if not os.path.exists(tracker_path):
        pytest.skip("dual_tracker.json not found")
    with open(tracker_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    for trk_key, trk in data.items():
        if not isinstance(trk, dict) or "open_trades" not in trk:
            continue
        cap = float(trk.get("capital") or TOURNAMENT_CONFIG["total_capital"])
        realized = sum(float(c.get("net_pnl_inr", 0.0)) for c in trk.get("closed_trades", []))
        eff_cap = max(cap, cap + realized)
        for t in trk.get("open_trades", []):
            assert int(t.get("shares", 0)) > 0
            assert float(t.get("allocated_rupees", 0.0)) <= eff_cap * 1.02


def test_stale_cache_quote_never_false_triggers_stop_loss(tmp_path, monkeypatch):
    import engine.dual_tracker as dt
    import engine.strategies.implementations as impl_mod

    monkeypatch.setattr(dt, "TRACKER_FILE", str(tmp_path / "dual_tracker.json"))
    monkeypatch.setattr("engine.domain.models.count_trading_days", lambda s, e: 1)
    monkeypatch.setattr(impl_mod, "fetch_stock_history", lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr(impl_mod.Phase7BaseStrategy, "_resolve_g4_not_deep_bear", staticmethod(lambda: True))

    tracker = dt._default_tracker_state()
    tracker["phase7_ex1_3slot"]["open_trades"] = [
        {
            "ticker": "CYIENT.NS", "name": "CYIENT", "shortlist_date": "2026-12-11",
            "fill_date": "2026-12-14 09:30", "entry_date": "2026-12-14",
            "entry_price": 1445.76, "current_price": 1465.20, "target_price": 14457.60,
            "stop_loss": 1341.20, "shares": 6, "orig_shares": 6,
            "allocated_rupees": 8674.56, "status": "TRIGGERED_ACTIVE", "days_held": 1,
        }
    ]
    dt._save_tracker(tracker)

    monkeypatch.setattr(impl_mod, "fetch_live_quote", lambda t: {"symbol": t, "error": "Quote unavailable", "is_stale": True})
    dt.audit_and_update_dual_tracker(force_market_open=True)
    assert len(dt._load_tracker()["phase7_ex1_3slot"]["open_trades"]) == 1

    monkeypatch.setattr(impl_mod, "fetch_live_quote", lambda t: {"symbol": t, "price": 1155.5, "open": 1124.0, "day_low": 1109.5, "quote_date": "2026-11-20"})
    dt.audit_and_update_dual_tracker(force_market_open=True)
    res2 = dt._load_tracker()["phase7_ex1_3slot"]
    assert len(res2["open_trades"]) == 1 and len(res2["closed_trades"]) == 0
    assert res2["open_trades"][0]["current_price"] == 1465.20
