"""Hermetic unit tests for aligned Phase 10/11B Full-EQ ML swing tracks (Track 19 G4 & Track 20 C1T Thrust + Real GOLDBEES ETF Sleeve)."""
from __future__ import annotations

import os
from datetime import date, datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import engine.ml_signal_engine as ml_mod
import engine.strategies.implementations as impl_mod
from data.costs import compute_indian_delivery_costs
from engine.domain.models import PortfolioAccount
from engine.execution.tournament_service import TournamentService
from engine.ml_signal_engine import (
    compute_breadth_thrust_flag,
    compute_goldbees_signal,
    score_ml_candidates,
    score_ml_candidates_with_regime,
)
from engine.strategies.registry import StrategyRegistry


def _cash_invariant_ok(acc: PortfolioAccount) -> bool:
    realized_closed = sum(float(t.get("net_pnl_inr", 0.0)) for t in acc.closed_trades)
    realized_partial = sum(p.realized_pnl_inr for p in acc.positions)
    deployed = sum(p.allocated_rupees for p in acc.positions)
    expected_free = round(acc.capital + realized_closed + realized_partial - deployed, 2)
    return abs(acc.get_free_cash() - expected_free) <= 0.02 and acc.get_free_cash() >= -0.02


def test_ml_tracks_registered_and_isolated():
    reg = StrategyRegistry.create_default()
    svc = TournamentService(reg)
    svc.initialize_default()

    assert "ml_b40_m40_e20_3slot" in svc.accounts
    assert "ml_b40_m40_thrust_3slot" in svc.accounts
    assert "ml_b40_m40_max20_3slot" not in svc.accounts
    assert svc.accounts["ml_b40_m40_e20_3slot"].max_slots == 3
    assert svc.accounts["ml_b40_m40_thrust_3slot"].max_slots == 3

    # Non-ML radar must NOT leak into ML tracks
    svc.log_today_picks(
        tier1_picks=[{"ticker": "NONML1.NS", "current_price": 500.0}],
        tier2_radar=[{"ticker": "NONML2.NS", "current_price": 600.0}],
        ml_shortlist=[],
    )
    assert len(svc.accounts["ml_b40_m40_e20_3slot"].pending_confirmations) == 0
    assert len(svc.accounts["ml_b40_m40_thrust_3slot"].pending_confirmations) == 0

    # ML candidates route cleanly with ml_regime & goldbees_signal persisted in extra_meta
    svc.log_today_picks(
        tier1_picks=[],
        tier2_radar=[],
        ml_shortlist=[
            {"ticker": "MLTOP.NS", "current_price": 400.0, "atr14": 12.0, "ml_score": 98.5, "s2_bal_score": 98.5},
        ],
        goldbees_signal={"idle_asset": "GOLDBEES", "gold_above_ema50": True, "gold_close": 103.5, "gold_ema50": 98.0},
        ml_regime={"ml_status": "OK", "universe_count": 1450, "g4_not_deep_bear": False, "thrust_on": True},
    )
    assert len(svc.accounts["ml_b40_m40_e20_3slot"].pending_confirmations) == 1
    assert len(svc.accounts["ml_b40_m40_thrust_3slot"].pending_confirmations) == 1
    assert svc.extra_meta["goldbees_signal"]["idle_asset"] == "GOLDBEES"
    assert svc.extra_meta["ml_regime"]["thrust_on"] is True

    summary = svc.compute_summary()
    assert "track_19" in summary and summary["track_19"]["pending_count"] == 1
    assert "track_20" in summary and summary["track_20"]["pending_count"] == 1
    assert summary["ml_regime"]["universe_count"] == 1450


def test_thrust_differentiates_track20_from_track19_and_daycap(monkeypatch):
    tz = ZoneInfo("Asia/Kolkata")
    monkeypatch.setattr(impl_mod, "get_ist_now", lambda: datetime(2026, 12, 24, 15, 20, tzinfo=tz))
    monkeypatch.setattr(impl_mod, "can_trigger_breakout", lambda sd, fm=False: (True, "2026-12-24 15:20"))
    monkeypatch.setattr(impl_mod.MLBag5BaseStrategy, "_load_live_ml_regime_json", staticmethod(lambda: {}))

    reg = StrategyRegistry.create_default()
    s19 = reg.get("ml_b40_m40_e20_3slot")
    s20 = reg.get("ml_b40_m40_thrust_3slot")
    assert s19 is not None and s20 is not None
    assert s19.use_thrust is False and s20.use_thrust is True

    # G4=False, BUT Zweig Breadth Thrust ON (b50=36%, b50_chg5=+8.2%)
    thrust_only_reg = {
        "ml_status": "OK",
        "g4_not_deep_bear": False,
        "thrust_on": True,
        "b50_pct": 36.0,
        "b50_chg5_pct": 8.2,
    }
    monkeypatch.setattr(impl_mod.MLBag5BaseStrategy, "_load_latest_scan_json", staticmethod(lambda: {"ml_regime": thrust_only_reg}))
    monkeypatch.setattr(
        impl_mod,
        "fetch_live_quote",
        lambda t: {"price": 112.0 if t == "RUNAWAY.NS" else 204.0, "day_high": 206.0, "day_low": 199.0},
    )

    cands = [
        {"ticker": "RUNAWAY.NS", "current_price": 100.0, "atr14": 3.0, "ml_score": 99.0, "s2_bal_score": 99.0},
        {"ticker": "GOODML.NS", "current_price": 200.0, "atr14": 6.0, "ml_score": 95.0, "s2_bal_score": 95.0},
    ]

    acc19 = PortfolioAccount(name="T19", capital=20000.0, max_slots=3, slot_capital=6666.67)
    s19.log_picks(acc19, [], cands, "2026-12-24", True, datetime(2026, 12, 24, 10, 0).time())
    s19.audit_pending(acc19, "2026-12-24", date(2026, 12, 24))
    assert len(acc19.positions) == 0
    assert all(p.status == "PENDING_G4_GOLD_IDLE" for p in acc19.pending_confirmations)

    acc20 = PortfolioAccount(name="T20", capital=20000.0, max_slots=3, slot_capital=6666.67)
    s20.log_picks(acc20, [], cands, "2026-12-24", True, datetime(2026, 12, 24, 10, 0).time())
    s20.audit_pending(acc20, "2026-12-24", date(2026, 12, 24))
    assert len(acc20.aborted_trades) == 1 and acc20.aborted_trades[0]["ticker"] == "RUNAWAY.NS"
    assert len(acc20.positions) == 1 and acc20.positions[0].ticker == "GOODML.NS"

    # Both G4=False AND thrust_on=False blocks Track 20 as well
    monkeypatch.setattr(
        impl_mod.MLBag5BaseStrategy,
        "_load_latest_scan_json",
        staticmethod(lambda: {"ml_regime": {"g4_not_deep_bear": False, "thrust_on": False}}),
    )
    acc20_blk = PortfolioAccount(name="T20B", capital=20000.0, max_slots=3, slot_capital=6666.67)
    s20.log_picks(acc20_blk, [], cands, "2026-12-24", True, datetime(2026, 12, 24, 10, 0).time())
    s20.audit_pending(acc20_blk, "2026-12-24", date(2026, 12, 24))
    assert len(acc20_blk.positions) == 0
    assert all(p.status == "PENDING_THRUST_GOLD_IDLE" for p in acc20_blk.pending_confirmations)


def test_real_goldbees_sleeve_hysteresis_etf_fee_trim_and_cash_conservation(monkeypatch):
    tz = ZoneInfo("Asia/Kolkata")
    monkeypatch.setattr(impl_mod, "get_ist_now", lambda: datetime(2026, 12, 10, 15, 20, tzinfo=tz))
    monkeypatch.setattr(impl_mod, "can_trigger_breakout", lambda sd, fm=False: (True, "2026-12-11 15:20"))
    monkeypatch.setattr(impl_mod.MLBag5BaseStrategy, "_load_live_ml_regime_json", staticmethod(lambda: {}))
    monkeypatch.setattr(
        impl_mod.MLBag5BaseStrategy,
        "_load_latest_scan_json",
        staticmethod(lambda: {"ml_regime": {"g4_not_deep_bear": False, "thrust_on": False}}),
    )

    reg = StrategyRegistry.create_default()
    s19 = reg.get("ml_b40_m40_e20_3slot")
    assert s19 is not None

    idx = pd.bdate_range("2026-06-01", periods=80)
    gold_up = pd.DataFrame({"Close": np.linspace(85.0, 100.0, 80)}, index=idx)
    gold_dn = pd.DataFrame({"Close": np.linspace(115.0, 100.0, 80)}, index=idx)

    # 1. Bear mode + GOLDBEES > EMA50 * 1.01 -> parks idle ₹20k cash in real GOLDBEES.NS shares
    monkeypatch.setattr(impl_mod, "fetch_live_quote", lambda t: {"price": 100.0, "day_high": 100.5, "day_low": 99.5})
    monkeypatch.setattr(impl_mod, "_get_live_history_series", lambda t, p, px, td: gold_up.copy())

    acc = PortfolioAccount(name="T19Gold", capital=20000.0, max_slots=3, slot_capital=6666.67)
    s19.audit_open_positions(acc, "2026-12-10", date(2026, 12, 10))
    assert len(acc.positions) == 1
    assert acc.positions[0].ticker == "GOLDBEES.NS"
    assert acc.positions[0].pattern == "IDLE_GOLD_SLEEVE"
    assert acc.positions[0].shares == 199  # int(20000 // 100.20) = 199
    assert _cash_invariant_ok(acc)

    svc = TournamentService(reg)
    svc.accounts[s19.key] = acc
    st_t19 = svc.compute_summary()["track_19"]
    assert st_t19["equity_open_count"] == 0
    assert st_t19["gold_deployed"] > 19000.0

    # 2. Next day G4 turns ON + equity signal arrives -> trims GOLDBEES.NS to fund ~1/3 equity slot!
    monkeypatch.setattr(impl_mod, "get_ist_now", lambda: datetime(2026, 12, 11, 15, 20, tzinfo=tz))
    monkeypatch.setattr(
        impl_mod.MLBag5BaseStrategy,
        "_load_latest_scan_json",
        staticmethod(lambda: {"ml_regime": {"g4_not_deep_bear": True, "thrust_on": True}}),
    )
    monkeypatch.setattr(
        impl_mod,
        "fetch_live_quote",
        lambda t: {"price": 105.0 if t == "GOLDBEES.NS" else 200.0, "day_high": 202.0, "day_low": 198.0},
    )
    s19.log_picks(
        acc,
        [],
        [{"ticker": "MLBUY.NS", "current_price": 200.0, "atr14": 6.0, "ml_score": 99.0, "s2_bal_score": 99.0}],
        "2026-12-11",
        True,
        datetime(2026, 12, 11, 10, 0).time(),
    )
    s19.audit_pending(acc, "2026-12-11", date(2026, 12, 11))
    eq_pos = [p for p in acc.positions if p.pattern != "IDLE_GOLD_SLEEVE"]
    gp_pos = [p for p in acc.positions if p.pattern == "IDLE_GOLD_SLEEVE"]
    assert len(eq_pos) == 1 and eq_pos[0].ticker == "MLBUY.NS"
    assert len(gp_pos) == 1 and gp_pos[0].shares < 199
    assert eq_pos[0].allocated_rupees >= 6000.0
    assert _cash_invariant_ok(acc)

    # 3. Within <5 trading days (Dec 14), even if GOLDBEES < EMA50 * 0.99, min-hold blocks whipsaw exit!
    monkeypatch.setattr(impl_mod, "get_ist_now", lambda: datetime(2026, 12, 14, 15, 20, tzinfo=tz))
    monkeypatch.setattr(impl_mod, "_fetch_fresh_position_quote", lambda t, ed, td: (False, {}, 98.0 if t == "GOLDBEES.NS" else 202.0, 99.0, 100.0, 97.5))
    monkeypatch.setattr(impl_mod, "fetch_live_quote", lambda t: {"price": 98.0, "day_high": 99.0, "day_low": 97.5})
    monkeypatch.setattr(impl_mod, "_get_live_history_series", lambda t, p, px, td: gold_dn.copy() if t == "GOLDBEES.NS" else gold_up.copy())
    s19.audit_open_positions(acc, "2026-12-14", date(2026, 12, 14))
    assert len([p for p in acc.positions if p.pattern == "IDLE_GOLD_SLEEVE"]) == 1

    # 4. After >=5 trading days (Dec 21), GOLDBEES < EMA50 * 0.99 liquidates cleanly back to cash with ETF fees!
    monkeypatch.setattr(impl_mod, "get_ist_now", lambda: datetime(2026, 12, 21, 15, 20, tzinfo=tz))
    s19.audit_open_positions(acc, "2026-12-21", date(2026, 12, 21))
    assert len([p for p in acc.positions if p.pattern == "IDLE_GOLD_SLEEVE"]) == 0
    gold_closes = [t for t in acc.closed_trades if t["exit_reason"] == "GOLD_SLEEVE_EMA50_EXIT"]
    assert len(gold_closes) == 1
    assert _cash_invariant_ok(acc)

    # 5. Cooldown (<5 trading days after Dec 21 EMA50 exit) blocks immediate Dec 23 re-entry even above band!
    monkeypatch.setattr(impl_mod, "get_ist_now", lambda: datetime(2026, 12, 23, 15, 20, tzinfo=tz))
    monkeypatch.setattr(impl_mod, "fetch_live_quote", lambda t: {"price": 100.0, "day_high": 100.5, "day_low": 99.5})
    monkeypatch.setattr(impl_mod, "_get_live_history_series", lambda t, p, px, td: gold_up.copy())
    s19.audit_open_positions(acc, "2026-12-23", date(2026, 12, 23))
    assert len([p for p in acc.positions if p.pattern == "IDLE_GOLD_SLEEVE"]) == 0


def test_etf_stt_same_day_regime_and_fail_closed_staleness(monkeypatch, tmp_path):
    # 1. ETF STT (0% buy / 0.001% sell) vs equity delivery STT (0.1%/leg)
    eq_c = compute_indian_delivery_costs(100.0, 100.0, quantity=200, slippage_pct=0.0, is_etf=False)
    etf_c = compute_indian_delivery_costs(100.0, 100.0, quantity=200, slippage_pct=0.0, is_etf=True)
    assert eq_c.stt_rupees == 40.0
    assert etf_c.stt_rupees == 0.20
    assert etf_c.total_friction_rupees < eq_c.total_friction_rupees - 35.0

    # 2. Same-day live ml_live_regime.json beats yesterday's latest_scan.json; stale scan fails closed!
    reg = StrategyRegistry.create_default()
    s19 = reg.get("ml_b40_m40_e20_3slot")
    s20 = reg.get("ml_b40_m40_thrust_3slot")

    monkeypatch.setattr(impl_mod.MLBag5BaseStrategy, "_load_live_ml_regime_json", staticmethod(lambda: {}))
    monkeypatch.setattr(
        impl_mod.MLBag5BaseStrategy,
        "_load_latest_scan_json",
        staticmethod(lambda: {"generated_at": "2026-12-24 15:43 IST", "ml_regime": {"as_of_date": "2026-12-24", "g4_not_deep_bear": True, "thrust_on": True}}),
    )
    assert s19._resolve_entry_regime_ok(today_str="2026-12-28") is False
    assert s20._resolve_entry_regime_ok(today_str="2026-12-28") is False

    monkeypatch.setattr(
        impl_mod.MLBag5BaseStrategy,
        "_load_live_ml_regime_json",
        staticmethod(lambda: {"ml_status": "OK", "as_of_date": "2026-12-28", "g4_not_deep_bear": False, "thrust_on": True}),
    )
    assert s19._resolve_entry_regime_ok(today_str="2026-12-28") is False
    assert s20._resolve_entry_regime_ok(today_str="2026-12-28") is True

    # 3. Missing latest_scan.json fails closed on Phase7BaseStrategy._resolve_g4_not_deep_bear
    orig_exists = os.path.exists
    monkeypatch.setattr(os.path, "exists", lambda p: False if str(p).endswith("latest_scan.json") else orig_exists(p))
    assert impl_mod.Phase7BaseStrategy._resolve_g4_not_deep_bear() is False

    # 4. Bhavcopy missing / sparse & stale fail-closed guards
    monkeypatch.setattr(ml_mod, "_load_bhav_live_stats", lambda refresh_if_needed=True: {"TCS": {"close": 3500.0, "avg_turn20": 500.0}})
    monkeypatch.setattr(ml_mod, "_bhav_parquet_staleness_days", lambda: ("2026-12-28", 0))
    cands, reg_info = score_ml_candidates_with_regime(require_bhavcopy=True)
    assert cands == []
    assert reg_info["ml_status"] == "FAIL_CLOSED_NO_BHAVCOPY"

    big_stats = {f"SYM{i}": {"close": 100.0, "avg_turn20": 10.0} for i in range(400)}
    monkeypatch.setattr(ml_mod, "_load_bhav_live_stats", lambda refresh_if_needed=True: big_stats)
    monkeypatch.setattr(ml_mod, "_bhav_parquet_staleness_days", lambda: ("2026-12-16", 7))
    cands2, reg_info2 = score_ml_candidates_with_regime(require_bhavcopy=True)
    assert cands2 == []
    assert reg_info2["ml_status"] == "FAIL_CLOSED_STALE_BHAVCOPY"

    # 5. Missing model file handled gracefully
    missing = str(tmp_path / "does_not_exist.joblib")
    assert score_ml_candidates(["TCS.NS"], model_path=missing) == []

    # 6. Pure helper checks
    assert compute_breadth_thrust_flag(False, 32.0, 7.5) is True
    assert compute_breadth_thrust_flag(False, 28.0, 9.0) is False
    assert compute_breadth_thrust_flag(False, 40.0, 4.0) is False
    assert compute_breadth_thrust_flag(True, 10.0, -5.0) is True

    idx = pd.bdate_range("2026-01-01", periods=80)
    assert compute_goldbees_signal(pd.DataFrame({"Close": np.linspace(80.0, 110.0, 80)}, index=idx))["idle_asset"] == "GOLDBEES"
    assert compute_goldbees_signal(pd.DataFrame({"Close": np.linspace(110.0, 80.0, 80)}, index=idx))["idle_asset"] == "LIQUIDBEES"

    # 7. Verify production bundle embeds Ridge(5000) 80/20 blend cleanly and infers offline
    prod_bundle = ml_mod.load_ml_bundle()
    assert prod_bundle is not None
    assert prod_bundle.get("ridge_model") is not None
    assert abs(float(prod_bundle.get("w_ridge", 0.0)) - 0.20) < 1e-6
    X_rnd = np.random.randn(50, len(prod_bundle["all_feats"])).astype(np.float32)
    assert np.isfinite(prod_bundle["ridge_model"].predict(X_rnd)).all()
