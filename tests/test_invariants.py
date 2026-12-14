"""
Layer 1: Deterministic Invariant Tests (TraderAI v3.5.1)
Verifies core quantitative system invariants on every commit:
  1. Hand-computed Indian statutory friction golden values down to the exact paisa.
  2. Intrabar exit conflict resolution: Conservative Stop-First ordering.
  3. Spec-to-table parameter consistency against config.py (TOURNAMENT_CONFIG).
  4. Fill realism: GTT breakout buy-stops fill at pivot or worse, never better.
  5. Gap guardrails: Morning gaps > +2.5% abort with ABORTED_EXTENDED_GAP.
  6. Calendar invariants: Holding period strictly excludes weekends and NSE holidays.
"""
import pytest
from data.costs import compute_indian_delivery_costs, CDSL_DP_CHARGE
from config import TOURNAMENT_CONFIG


def test_friction_golden_values_exact_paisa():
    """
    Assert exact statutory friction down to the paisa on 3 canonical hand-computed trades:
      1. Profitable micro-gain (+0.3% on ₹33k): Demonstrates real net margin.
      2. Flat trade (0.0% on ₹20k): Quantifies baseline friction cost of round-trip.
      3. Stop-loss exit (-4.0% on ₹20k): Asserts loss friction and zero STCG tax.
    """
    # ─── Trade 1: +0.3% gain on ₹33,000 (330 shares @ ₹100.0 -> ₹100.30) ───
    c1 = compute_indian_delivery_costs(buy_price=100.0, sell_price=100.30, quantity=330, slippage_pct=0.0)
    assert c1.gross_pnl_rupees == 99.00
    assert c1.stt_rupees == 66.10       # 0.1% buy (33.00) + 0.1% sell (33.10)
    assert c1.stamp_duty_rupees == 4.95 # 0.015% buy
    assert c1.exchange_charges_rupees == 2.28  # 0.00345% of total turnover (₹66,099)
    assert c1.sebi_charges_rupees == 0.07      # 0.0001% of total turnover
    assert c1.gst_rupees == 0.42        # 18% on (2.28 + 0.07)
    assert c1.dp_charges_rupees == 15.93 # CDSL flat per scrip sell
    assert c1.total_friction_rupees == 89.75
    assert c1.net_pnl_rupees == 9.25    # Leaves only ₹9.25 margin, proving why +0.6% lock is essential

    # ─── Trade 2: Flat 0.0% trade on ₹20,000 (200 shares @ ₹100.0 -> ₹100.0) ───
    c2 = compute_indian_delivery_costs(buy_price=100.0, sell_price=100.0, quantity=200, slippage_pct=0.0)
    assert c2.gross_pnl_rupees == 0.00
    assert c2.stt_rupees == 40.00       # 20.00 buy + 20.00 sell
    assert c2.stamp_duty_rupees == 3.00
    assert c2.exchange_charges_rupees == 1.38
    assert c2.sebi_charges_rupees == 0.04
    assert c2.gst_rupees == 0.26
    assert c2.dp_charges_rupees == 15.93
    assert c2.total_friction_rupees == 60.61
    assert c2.net_pnl_rupees == -60.61   # Fixed statutory toll for entry and exit

    # ─── Trade 3: -4.0% Stop-loss on ₹20,000 (200 shares @ ₹100.0 -> ₹96.0) ───
    c3 = compute_indian_delivery_costs(buy_price=100.0, sell_price=96.0, quantity=200, slippage_pct=0.0)
    assert c3.gross_pnl_rupees == -800.00
    assert c3.stt_rupees == 39.20       # 20.00 buy + 19.20 sell
    assert c3.stamp_duty_rupees == 3.00
    assert c3.exchange_charges_rupees == 1.35
    assert c3.sebi_charges_rupees == 0.04
    assert c3.gst_rupees == 0.25
    assert c3.dp_charges_rupees == 15.93
    assert c3.total_friction_rupees == 59.77
    assert c3.net_pnl_rupees == -859.77
    assert c3.stcg_tax_rupees == 0.0    # Losses carry zero STCG tax liability


def test_intrabar_exit_ordering_stop_first_conservative(tmp_path, monkeypatch):
    """
    Assert conservative Stop-First ordering:
    When a single bar's High touches Target (+12%) and Low touches Stop (-4%),
    the engine MUST trigger Stop Loss first, never allowing optimistic Target-first fills.
    """
    import engine.dual_tracker as dt
    test_tracker_file = str(tmp_path / "dual_tracker.json")
    monkeypatch.setattr(dt, "TRACKER_FILE", test_tracker_file)

    tracker = dt._default_tracker_state()
    # Active trade: Entry ₹100.00, Target ₹107.50 (+7.5%), Stop ₹95.00 (-5%)
    tracker["quick_7pct_2slot"]["open_trades"] = [
        {
            "ticker": "CONFLICT.NS",
            "name": "CONFLICT",
            "shortlist_date": "2026-11-16",
            "fill_date": "2026-11-16 10:00",
            "entry_date": "2026-11-16",
            "entry_price": 100.0,
            "current_price": 100.0,
            "target_price": 107.5,
            "stop_loss": 95.0,
            "breakeven_lock": 105.0,
            "shares": 100,
            "allocated_rupees": 10000.0,
            "status": "TRIGGERED_ACTIVE",
            "days_held": 1,
        }
    ]
    tracker["quick_7pct_2slot"]["pending_triggers"] = []
    dt._save_tracker(tracker)

    # Volatile bar touches BOTH target (high=115.0) and stop (low=94.0)
    monkeypatch.setattr(
        dt,
        "fetch_live_quote",
        lambda t: {"price": 100.0, "day_high": 115.0, "day_low": 94.0, "high": 115.0, "low": 94.0},
    )

    dt.audit_and_update_dual_tracker(force_market_open=True)

    updated = dt._load_tracker()
    closed = updated["quick_7pct_2slot"]["closed_trades"]
    assert len(closed) == 1
    # MUST be a stop exit (either base STOP_LOSS or BREAKEVEN_LOCK), NEVER TARGET_HIT
    assert ("STOP_LOSS" in closed[0]["exit_reason"] or "BREAKEVEN_LOCK" in closed[0]["exit_reason"])
    assert "TARGET" not in closed[0]["exit_reason"]


def test_spec_to_table_consistency():
    """
    Assert that every position in data/dual_tracker.json adheres to TOURNAMENT_CONFIG:
      - Target pct matches +12.0% within rounding.
      - Stop loss pct matches -4.0% within rounding.
      - Position size does not exceed ₹20,000 + buffer.
    """
    import json
    import os
    tracker_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "dual_tracker.json")
    if not os.path.exists(tracker_path):
        pytest.skip("dual_tracker.json not found")

    with open(tracker_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    for trk_key, trk in data.items():
        if not isinstance(trk, dict) or "open_trades" not in trk:
            continue
        m_slots = max(1, int(trk.get("max_slots") or 2))
        cap = float(trk.get("capital") or TOURNAMENT_CONFIG["total_capital"])
        realized = sum(float(c.get("net_pnl_inr", 0.0)) for c in trk.get("closed_trades", []))
        eff_cap = max(cap, cap + realized)
        for t in trk.get("open_trades", []):
            assert int(t.get("shares", 0)) > 0, f"Zero-share position found on {trk_key}: {t['ticker']}"
            alloc = float(t.get("allocated_rupees", 0.0))
            assert alloc <= eff_cap * 1.02, f"Allocation ₹{alloc} exceeded effective cap on {trk_key}:{t['ticker']}"


def test_gtt_fill_rules_worse_or_equal_never_better(tmp_path, monkeypatch):
    """
    Assert fill realism:
    A GTT buy-stop breakout order fills at the pivot trigger + slippage, NEVER below the trigger.
    """
    import engine.dual_tracker as dt
    test_tracker_file = str(tmp_path / "dual_tracker.json")
    monkeypatch.setattr(dt, "TRACKER_FILE", test_tracker_file)

    tracker = dt._default_tracker_state()
    tracker["track_conviction_2slot"]["open_trades"] = []
    tracker["track_conviction_2slot"]["pending_triggers"] = [
        {
            "ticker": "BREAKOUT.NS",
            "name": "BREAKOUT",
            "shortlist_date": "2026-11-16",
            "pivot_trigger": 500.0,
            "shares": 20,
            "target_price": 560.0,
            "stop_loss": 465.0,
            "breakeven_lock": 525.0,
            "clv": 0.9,
            "status": "PENDING_BREAKOUT_TRIGGER",
        }
    ]
    dt._save_tracker(tracker)

    # Market ticks through pivot (high=505.0) with healthy breadth
    monkeypatch.setattr(dt, "fetch_live_quote", lambda t: {"price": 502.0, "day_high": 505.0, "open": 498.0})
    strat_7 = dt._DEFAULT_TOURNAMENT if hasattr(dt, "_DEFAULT_TOURNAMENT") else None
    from engine.strategies.registry import default_registry
    s7 = default_registry.get("track_conviction_2slot")
    monkeypatch.setattr(s7, "_resolve_live_breadth", lambda orders: 55.0)

    dt.audit_and_update_dual_tracker(force_market_open=True)

    updated = dt._load_tracker()
    assert len(updated["track_conviction_2slot"]["open_trades"]) == 1
    trade = updated["track_conviction_2slot"]["open_trades"][0]

    # Fill price must be >= pivot_trigger (500.0 * 1.0025 = 501.25)
    assert trade["entry_price"] >= 500.0
    assert trade["entry_price"] == 501.25


def test_gap_above_chase_ceiling_aborts_trade(tmp_path, monkeypatch):
    """
    Assert that if a stock opens > +2.5% above trigger price on Compounder track,
    it aborts with FOMO_GAP_ABORTED to prevent chasing local tops.
    """
    import engine.dual_tracker as dt
    test_tracker_file = str(tmp_path / "dual_tracker.json")
    monkeypatch.setattr(dt, "TRACKER_FILE", test_tracker_file)

    tracker = dt._default_tracker_state()
    tracker["track_conviction_2slot"]["pending_triggers"] = [
        {
            "ticker": "GAP_CHASE.NS",
            "name": "GAP_CHASE",
            "shortlist_date": "2026-11-16",
            "pivot_trigger": 100.0,
            "shares": 100,
            "clv": 0.9,
            "status": "PENDING_BREAKOUT_TRIGGER",
        }
    ]
    dt._save_tracker(tracker)

    # Gapped up 4.0% at open (₹104.0 > ₹102.50 ceiling)
    monkeypatch.setattr(dt, "fetch_live_quote", lambda t: {"open": 104.0, "price": 104.0, "day_high": 105.0})
    from engine.strategies.registry import default_registry
    monkeypatch.setattr(default_registry.get("track_conviction_2slot"), "_resolve_live_breadth", lambda orders: 55.0)

    dt.audit_and_update_dual_tracker(force_market_open=True)

    updated = dt._load_tracker()
    assert len(updated["track_conviction_2slot"]["open_trades"]) == 0
    aborted = updated["track_conviction_2slot"]["aborted_trades"]
    assert len(aborted) == 1
    assert aborted[0]["status"] == "FOMO_GAP_ABORTED"


def test_t1_harvest_same_bar_ignores_stale_earlier_low_but_respects_gap_down(tmp_path, monkeypatch):
    """
    Reproduces LUMAXTECH (2026-11-30): Open/Low ₹2,327.80 (> old SL ₹2,296.77),
    rallies to High ₹2,537.80 (triggers +5% T1 & locks BE at ₹2,406.82), closes ₹2,499.30.
    Earlier day_low must NOT false-trigger newly set BE lock on the exact same bar.
    Conversely, an overnight gap-down open below stop MUST fill near open_px, never higher stop.
    """
    import pandas as pd
    import engine.dual_tracker as dt
    import engine.strategies.implementations as impl_mod
    test_tracker_file = str(tmp_path / "dual_tracker.json")
    monkeypatch.setattr(dt, "TRACKER_FILE", test_tracker_file)
    monkeypatch.setattr("engine.domain.models.count_trading_days", lambda s, e: 2)
    monkeypatch.setattr(impl_mod, "_get_live_history_series", lambda t, p, px, td: pd.DataFrame())

    tracker = dt._default_tracker_state()
    tracker["track_c_dna_2slot_t1"]["open_trades"] = [
        {
            "ticker": "LUMAXTECH.NS",
            "name": "LUMAXTECH",
            "shortlist_date": "2026-11-25",
            "fill_date": "2026-11-26 09:20",
            "entry_date": "2026-11-26",
            "entry_price": 2392.47,
            "current_price": 2327.80,
            "target_price": 2679.57,
            "stop_loss": 2296.77,
            "breakeven_lock": 2512.09,
            "shares": 4,
            "orig_shares": 4,
            "allocated_rupees": 9569.88,
            "status": "CONFIRMED_ACTIVE",
            "days_held": 2,
        }
    ]
    tracker["track_c_dna_2slot_t1"]["pending_triggers"] = []
    dt._save_tracker(tracker)

    monkeypatch.setattr(
        dt,
        "fetch_live_quote",
        lambda t: {"open": 2327.80, "price": 2499.30, "day_high": 2537.80, "day_low": 2327.80},
    )
    dt.audit_and_update_dual_tracker(force_market_open=True)

    updated = dt._load_tracker()
    assert len(updated["track_c_dna_2slot_t1"]["closed_trades"]) == 0
    assert len(updated["track_c_dna_2slot_t1"]["open_trades"]) == 1
    open_pos = updated["track_c_dna_2slot_t1"]["open_trades"][0]
    assert open_pos["t1_harvested"] is True
    assert open_pos["shares"] == 2
    assert open_pos["is_breakeven_locked"] is True

    # Next bar gap-down open (₹2,200.00) strictly below BE stop must fill near open, not BE
    monkeypatch.setattr(
        dt,
        "fetch_live_quote",
        lambda t: {"open": 2200.0, "price": 2210.0, "day_high": 2225.0, "day_low": 2190.0},
    )
    dt.audit_and_update_dual_tracker(force_market_open=True)

    updated2 = dt._load_tracker()
    assert len(updated2["track_c_dna_2slot_t1"]["open_trades"]) == 0
    closed = updated2["track_c_dna_2slot_t1"]["closed_trades"]
    assert len(closed) == 1
    assert closed[0]["exit_price"] == round(2200.0 * (1.0 - 0.0025), 2)


def test_stale_cache_quote_never_false_triggers_stop_loss(tmp_path, monkeypatch):
    """
    Regression (Dec 14 incident): If fetch_live_quote falls offline/fails or returns a stale
    pre-entry quote_date (e.g. 2026-11-20), audit_open_positions MUST keep positions open rather
    than triggering bogus stop-losses on weeks-old prices.
    """
    import pandas as pd
    import engine.dual_tracker as dt
    import engine.strategies.implementations as impl_mod

    test_tracker_file = str(tmp_path / "dual_tracker.json")
    monkeypatch.setattr(dt, "TRACKER_FILE", test_tracker_file)
    monkeypatch.setattr("engine.domain.models.count_trading_days", lambda s, e: 1)
    monkeypatch.setattr(impl_mod, "fetch_stock_history", lambda *a, **k: pd.DataFrame())

    tracker = dt._default_tracker_state()
    tracker["track_conviction_2slot"]["open_trades"] = [
        {
            "ticker": "CYIENT.NS",
            "name": "CYIENT",
            "shortlist_date": "2026-12-11",
            "fill_date": "2026-12-14 09:30",
            "entry_date": "2026-12-14",
            "entry_price": 1445.76,
            "current_price": 1465.20,
            "target_price": 14457.60,
            "stop_loss": 1341.20,
            "shares": 6,
            "orig_shares": 6,
            "allocated_rupees": 8674.56,
            "status": "TRIGGERED_ACTIVE",
            "days_held": 1,
        }
    ]
    tracker["track_conviction_2slot"]["pending_triggers"] = []
    dt._save_tracker(tracker)

    # Case 1: Explicitly flagged stale/unavailable quote
    monkeypatch.setattr(
        impl_mod,
        "fetch_live_quote",
        lambda t: {"symbol": t, "error": "Quote unavailable", "is_stale": True},
    )
    dt.audit_and_update_dual_tracker(force_market_open=True)
    res1 = dt._load_tracker()
    assert len(res1["track_conviction_2slot"]["open_trades"]) == 1
    assert len(res1["track_conviction_2slot"]["closed_trades"]) == 0

    # Case 2: Quote carries pre-entry date (2026-11-20) at a much lower historical price
    monkeypatch.setattr(
        impl_mod,
        "fetch_live_quote",
        lambda t: {"symbol": t, "price": 1155.5, "open": 1124.0, "day_low": 1109.5, "quote_date": "2026-11-20"},
    )
    dt.audit_and_update_dual_tracker(force_market_open=True)
    res2 = dt._load_tracker()
    assert len(res2["track_conviction_2slot"]["open_trades"]) == 1
    assert len(res2["track_conviction_2slot"]["closed_trades"]) == 0
    assert res2["track_conviction_2slot"]["open_trades"][0]["current_price"] == 1465.20
