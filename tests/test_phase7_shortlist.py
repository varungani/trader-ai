"""Tests for Phase 7 S2+R1 Bhavcopy Shortlist and G4/G7 Macro Regime Detector."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis.macro import compute_phase7_regime
from data import bhavcopy_delivery as bd
from engine import screener as scr


def _make_bhav_df() -> pd.DataFrame:
    dates = pd.bdate_range("2026-10-15", periods=20)
    rows = []
    for i, d in enumerate(dates):
        is_last = i == len(dates) - 1
        deliv_pct = 70.0 if is_last else 50.0
        deliv_qty = 200000.0 if is_last else 100000.0
        trades = 1000.0
        turnover_cr = 15.0 if is_last else 5.0
        rows.append(
            {
                "date": d,
                "symbol": "TESTCO",
                "close": 250.0 + i,
                "volume": 300000.0,
                "turnover_cr": turnover_cr,
                "trades": trades,
                "deliv_qty": deliv_qty,
                "deliv_pct": deliv_pct,
            }
        )
    return pd.DataFrame(rows)


def _make_ohlcv(
    periods: int = 260,
    start_px: float = 100.0,
    end_px: float = 200.0,
    last_open: float | None = None,
    last_high: float | None = None,
    last_low: float | None = None,
    last_close: float | None = None,
    base_vol: float = 200000.0,
    last_vol: float | None = None,
) -> pd.DataFrame:
    idx = pd.bdate_range("2025-11-01", periods=periods)
    closes = np.linspace(start_px, end_px, periods)
    opens = closes * 0.995
    highs = closes * 1.01
    lows = closes * 0.985
    vols = np.full(periods, base_vol, dtype=float)
    if last_open is not None:
        opens[-1] = last_open
    if last_high is not None:
        highs[-1] = last_high
    if last_low is not None:
        lows[-1] = last_low
    if last_close is not None:
        closes[-1] = last_close
    if last_vol is not None:
        vols[-1] = last_vol
    return pd.DataFrame(
        {"Open": opens, "High": highs, "Low": lows, "Close": closes, "Volume": vols},
        index=idx,
    )


def test_bhavcopy_feature_map_rolling_metrics_and_empty():
    assert bd.compute_bhavcopy_feature_map(pd.DataFrame()) == {}

    fmap = bd.compute_bhavcopy_feature_map(_make_bhav_df())
    assert "TESTCO" in fmap
    feat = fmap["TESTCO"]
    assert feat["has_real_delivery"] is True
    assert feat["deliv_pct"] == 70.0
    # 4 prior days at 50% + latest day at 70% -> 5-day rolling avg = 54.0
    assert feat["deliv_5d"] == 54.0
    # Today deliv/trade jumped vs 20D prior mean (~100 -> 200)
    assert feat["deliv_per_trade_rel"] > 1.8
    assert feat["ticket_rel"] > 2.5
    assert feat["inst_footprint"] > 2.0
    assert feat["deliv_surge"] > 3.0


def test_bhavcopy_offline_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr(bd, "_PARQUET_CACHE", str(tmp_path / "missing.parquet"))
    monkeypatch.setattr(bd, "_MEM_FEATURES", None)
    monkeypatch.setattr(bd, "_download_sec_bhav_day", lambda date_str, timeout=10: None)
    assert bd.get_bhavcopy_features(lookback_sessions=5, force_refresh=True) == {}


def test_phase7_regime_states(monkeypatch):
    idx = pd.bdate_range("2025-01-01", periods=260)
    rising = pd.DataFrame({"Close": np.linspace(100.0, 160.0, 260)}, index=idx)
    nifty_flat = pd.DataFrame({"Close": np.full(260, 100.0)}, index=idx)
    falling = pd.DataFrame({"Close": np.linspace(160.0, 90.0, 260)}, index=idx)

    # 1. BULL: G4 True & G7 True
    monkeypatch.setattr(
        "analysis.macro.fetch_index_data",
        lambda sym, period="2y": rising if sym == "^NSMIDCP" else nifty_flat,
    )
    bull = compute_phase7_regime(breadth_50_pct=62.0, breadth_200_pct=58.0, breadth_50_10d_chg=2.0)
    assert bull["regime_state"] == "BULL"
    assert bull["g4_not_deep_bear"] is True
    assert bull["g7_no_stealth_warn"] is True
    assert (bull["recommended_slots_ex1"], bull["recommended_slots_ex8"]) == (3, 3)

    # 2. CAUTION_CHOP: G4 True but Breadth50 cracks (<45% & 10d chg < -3%)
    chop = compute_phase7_regime(breadth_50_pct=41.0, breadth_200_pct=52.0, breadth_50_10d_chg=-5.5)
    assert chop["regime_state"] == "CAUTION_CHOP"
    assert chop["g4_not_deep_bear"] is True
    assert chop["g7_no_stealth_warn"] is False
    assert (chop["recommended_slots_ex1"], chop["recommended_slots_ex8"]) == (3, 2)

    # 3. DEEP_BEAR: G4 False via breadth200 < 40%
    bear_b = compute_phase7_regime(breadth_50_pct=35.0, breadth_200_pct=36.0, breadth_50_10d_chg=-4.0)
    assert bear_b["regime_state"] == "DEEP_BEAR"
    assert (bear_b["recommended_slots_ex1"], bear_b["recommended_slots_ex8"]) == (0, 0)

    # 4. DEEP_BEAR: G4 False via Midcap100 < 200-EMA
    monkeypatch.setattr(
        "analysis.macro.fetch_index_data",
        lambda sym, period="2y": falling if sym == "^NSMIDCP" else nifty_flat,
    )
    bear_m = compute_phase7_regime(breadth_50_pct=55.0, breadth_200_pct=55.0, breadth_50_10d_chg=0.0)
    assert bear_m["regime_state"] == "DEEP_BEAR"
    assert bear_m["midcap100_above_200ema"] is False
    assert (bear_m["recommended_slots_ex1"], bear_m["recommended_slots_ex8"]) == (0, 0)


def test_select_phase7_shortlist_and_s2_r1_filters(monkeypatch):
    # Clean Stage-2 Breakout (qualifies S2)
    clean_df = _make_ohlcv(start_px=100.0, end_px=210.0, base_vol=400000.0, last_vol=700000.0)
    # Gap + Upper Wick Trap (same uptrend, but last bar gaps +4% with upper wick > 0.45 -> excluded)
    prev_c = float(_make_ohlcv(start_px=100.0, end_px=210.0)["Close"].iloc[-2])
    trap_df = _make_ohlcv(
        start_px=100.0,
        end_px=210.0,
        last_open=prev_c * 1.04,
        last_high=prev_c * 1.12,
        last_low=prev_c * 1.02,
        last_close=prev_c * 1.045,  # upper wick = 0.075 / 0.10 = 0.75
        base_vol=400000.0,
        last_vol=700000.0,
    )
    # Episodic Pivot candidate (strong 1D surge + high RVOL + ticket_rel, even with deliv_5d < 52)
    ep_prev = float(_make_ohlcv(start_px=120.0, end_px=180.0)["Close"].iloc[-2])
    ep_df = _make_ohlcv(
        start_px=120.0,
        end_px=180.0,
        last_open=ep_prev * 1.03,
        last_high=ep_prev * 1.07,
        last_low=ep_prev * 1.02,
        last_close=ep_prev * 1.065,  # +6.5% 1D, CLV = 0.90
        base_vol=300000.0,
        last_vol=1100000.0,          # RVOL > 3.0
    )

    nifty_df = _make_ohlcv(start_px=20000.0, end_px=21000.0, base_vol=1e7)

    history_map = {
        "CLEANBRK.NS": clean_df,
        "TRAPWICK.NS": trap_df,
        "EPLEADER.NS": ep_df,
        "^NSEI": nifty_df,
    }
    bhav_map = {
        "CLEANBRK": {
            "deliv_pct": 58.0,
            "deliv_5d": 56.0,
            "deliv_per_trade_rel": 1.35,
            "inst_footprint": 1.56,
            "ticket_rel": 1.25,
            "deliv_surge": 1.4,
            "has_real_delivery": True,
        },
        "TRAPWICK": {
            "deliv_pct": 60.0,
            "deliv_5d": 57.0,
            "deliv_per_trade_rel": 1.4,
            "inst_footprint": 1.6,
            "ticket_rel": 1.3,
            "deliv_surge": 1.5,
            "has_real_delivery": True,
        },
        "EPLEADER": {
            "deliv_pct": 44.0,
            "deliv_5d": 45.0,
            "deliv_per_trade_rel": 1.9,
            "inst_footprint": 2.4,
            "ticket_rel": 1.55,
            "deliv_surge": 2.2,
            "has_real_delivery": True,
        },
    }

    monkeypatch.setattr(scr.yf, "download", lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr("data.market_data._get_cached_history", lambda t, period="1y": history_map.get(t, pd.DataFrame()))
    monkeypatch.setattr("data.market_data.fetch_stock_history", lambda t, period="1y", force_live=False: history_map.get(t, pd.DataFrame()))
    monkeypatch.setattr("data.bhavcopy_delivery.get_bhavcopy_features", lambda lookback_sessions=25: bhav_map)
    monkeypatch.setattr("analysis.sector_rs.compute_sector_rs", lambda *a, **k: {})

    rows = scr.pre_screen(["CLEANBRK.NS", "TRAPWICK.NS", "EPLEADER.NS"], return_all=True)
    by_ticker = {r["ticker"]: r for r in rows}

    assert scr.pre_screen.last_breadth_200_pct == 100.0
    assert by_ticker["CLEANBRK.NS"]["is_s2_clean_brk"] is True
    assert by_ticker["TRAPWICK.NS"]["is_s2_clean_brk"] is False
    assert by_ticker["EPLEADER.NS"]["is_s2_ep"] is True

    shortlist = scr.select_phase7_shortlist(rows, limit=10)
    short_tickers = [r["ticker"] for r in shortlist]
    assert "TRAPWICK.NS" not in short_tickers
    assert set(short_tickers) == {"CLEANBRK.NS", "EPLEADER.NS"}
    # Ranked strictly descending by R1 s2_bal_score
    assert shortlist[0]["s2_bal_score"] >= shortlist[1]["s2_bal_score"]


def test_phase7_ex1_and_ex8_execution_regime_and_runway_trails(monkeypatch):
    from datetime import date, datetime
    from zoneinfo import ZoneInfo
    import engine.strategies.base as base_mod
    import engine.strategies.implementations as impl_mod
    from engine.domain.models import PortfolioAccount, Position
    from engine.execution.tournament_service import TournamentService
    from engine.strategies.registry import default_registry

    ex1 = default_registry.get("phase7_ex1_20ema_3slot")
    ex8 = default_registry.get("phase7_ex8_hyb_tier_50ema")
    assert ex1 is not None and ex8 is not None
    assert ex1.is_silent is True and ex8.is_silent is True

    # Verify TournamentService routes ONLY phase7_shortlist into Tracks 14 & 15
    svc = TournamentService(default_registry)
    svc.initialize_default()
    p7_cands = [
        {"ticker": "P7A.NS", "current_price": 500.0, "cur_high": 505.0, "atr14": 15.0, "s2_bal_score": 115.0, "is_s2_shortlist": True},
        {"ticker": "P7B.NS", "current_price": 400.0, "cur_high": 402.0, "atr14": 10.0, "s2_bal_score": 95.0, "is_s2_shortlist": True},
        {"ticker": "P7C.NS", "current_price": 300.0, "cur_high": 301.0, "atr14": 8.0, "s2_bal_score": 85.0, "is_s2_shortlist": True},
    ]
    svc.log_today_picks(
        tier1_picks=[{"ticker": "NON_S2.NS", "current_price": 200.0}],
        tier2_radar=[],
        phase7_shortlist=p7_cands,
        phase7_regime={"regime_state": "CAUTION_CHOP", "g4_not_deep_bear": True, "g7_no_stealth_warn": False},
    )
    summary = svc.compute_summary()
    assert summary["track_14"]["pending_count"] == 3
    assert summary["track_15"]["pending_count"] == 3
    assert summary["phase7_regime"]["regime_state"] == "CAUTION_CHOP"
    assert [t["ticker"] for t in summary["track_14"]["pending_triggers"]] == ["P7A.NS", "P7B.NS", "P7C.NS"]

    # Check late_9 timing block (before 15:10 IST) vs fill (>= 15:10 IST) & CAUTION_CHOP 2-slot cap on EX8
    ist = ZoneInfo("Asia/Kolkata")
    monkeypatch.setattr(base_mod, "can_trigger_breakout", lambda d, f=False: (True, "2026-12-01 15:15"))
    monkeypatch.setattr(impl_mod, "can_trigger_breakout", lambda d, f=False: (True, "2026-12-01 15:15"))
    monkeypatch.setattr(
        impl_mod,
        "fetch_live_quote",
        lambda t: {"price": 510.0, "day_high": 512.0, "day_low": 495.0}
        if t == "P7A.NS"
        else ({"price": 410.0, "day_high": 411.0, "day_low": 395.0} if t == "P7B.NS" else {"price": 305.0, "day_high": 306.0, "day_low": 295.0}),
    )

    acc8 = svc.accounts[ex8.key]
    monkeypatch.setattr(impl_mod, "get_ist_now", lambda: datetime(2026, 12, 1, 11, 0, tzinfo=ist))
    ex8.audit_pending(acc8, "2026-12-01", date(2026, 12, 1), force_market_open=False)
    assert len(acc8.positions) == 0
    assert acc8.pending_triggers[0].status == "AWAITING_LATE9_SESSION"

    monkeypatch.setattr(impl_mod, "get_ist_now", lambda: datetime(2026, 12, 1, 15, 15, tzinfo=ist))
    monkeypatch.setattr(ex8, "_resolve_phase7_regime", lambda force_market_open=False: {"regime_state": "CAUTION_CHOP", "g4_not_deep_bear": True, "g7_no_stealth_warn": False})
    ex8.audit_pending(acc8, "2026-12-01", date(2026, 12, 1), force_market_open=False)
    # CAUTION_CHOP caps EX8 to 2 slots (45% + 33% tier sizing) while leaving 3rd pending
    assert len(acc8.positions) == 2
    assert len(acc8.pending_triggers) == 1
    assert acc8.positions[0].allocated_rupees > acc8.positions[1].allocated_rupees
    assert acc8.positions[0].stop_loss == round(acc8.positions[0].entry_price - 2.5 * 15.0, 2)

    # EX8 +25% Runway Unlock keeps trade alive below 20-EMA as long as above 50-EMA
    acc_run = PortfolioAccount(name="EX8", capital=100000.0, max_slots=3)
    pos = Position(
        ticker="RUNNER.NS",
        entry_date="2026-11-01",
        entry_price=100.0,
        stop_loss=85.0,
        shares=200,
        allocated_rupees=20000.0,
        days_held=15,
    )
    acc_run.positions.append(pos)
    hist_idx = pd.bdate_range("2026-08-01", periods=60)
    # Uptrend to 140 then mild pullback to 126: below 20-EMA (~132), above 50-EMA (~115)
    closes = np.concatenate([np.linspace(90.0, 140.0, 52), np.linspace(138.0, 126.0, 8)])
    monkeypatch.setattr(impl_mod, "_get_live_history_series", lambda t, p, px, td: pd.DataFrame({"Close": closes}, index=hist_idx))
    monkeypatch.setattr(impl_mod, "fetch_live_quote", lambda t: {"price": 126.0, "day_high": 128.0, "day_low": 124.0})
    monkeypatch.setattr(ex8, "_resolve_phase7_regime", lambda force_market_open=False: {"regime_state": "BULL", "g4_not_deep_bear": True, "g7_no_stealth_warn": True})

    ex8.audit_open_positions(acc_run, "2026-12-01", date(2026, 12, 1))
    assert pos.runway_unlocked is True
    assert len(acc_run.positions) == 1  # Stayed in trade because > 50-EMA

    # Same pullback DOES exit EX1 on Daily 20-EMA trail once held >= 5 days
    acc_ex1 = PortfolioAccount(name="EX1", capital=100000.0, max_slots=3)
    acc_ex1.positions.append(
        Position(
            ticker="RUNNER.NS",
            entry_date="2026-11-01",
            entry_price=100.0,
            stop_loss=85.0,
            shares=200,
            allocated_rupees=20000.0,
            days_held=15,
        )
    )
    monkeypatch.setattr(ex1, "_resolve_phase7_regime", lambda force_market_open=False: {"regime_state": "BULL", "g4_not_deep_bear": True, "g7_no_stealth_warn": True})
    ex1.audit_open_positions(acc_ex1, "2026-12-01", date(2026, 12, 1))
    assert len(acc_ex1.positions) == 0
    assert acc_ex1.closed_trades[0]["exit_reason"] == "DAILY_20EMA_TRAIL"


def test_fetch_index_data_uses_force_live_and_track16_quick_7pct(monkeypatch):
    from datetime import date
    import data.market_data as md
    import engine.strategies.implementations as impl_mod
    from engine.domain.models import PortfolioAccount, Position
    from engine.strategies.registry import default_registry

    called_flags = []
    idx = pd.bdate_range("2026-11-01", periods=5)
    monkeypatch.setattr(
        md,
        "fetch_stock_history",
        lambda sym, period="1y", interval="1d", force_live=False: (
            called_flags.append((sym, force_live)) or pd.DataFrame({"Close": [25000.0] * 5}, index=idx)
        ),
    )
    out = md.fetch_index_data("^NSEI", period="2y")
    assert not out.empty
    assert called_flags == [("^NSEI", True)]

    # Verify Track 16 (+7.5% Target & Rotate on ₹20k corpus, no 72h churn bleed)
    t16 = default_registry.get("quick_7pct_2slot")
    assert t16 is not None
    assert t16.is_silent is True
    assert t16.slot_capital == 10000.0
    assert t16.target_pct == 0.075
    assert t16.enable_velocity_kill is False

    acc = PortfolioAccount(name=t16.name, capital=20000.0, max_slots=2, slot_capital=10000.0)
    acc.positions.append(
        Position(
            ticker="QUICKWIN.NS",
            entry_date="2026-12-01",
            entry_price=100.0,
            target_price=107.5,
            stop_loss=95.0,
            shares=100,
            allocated_rupees=10000.0,
            days_held=2,
        )
    )
    # Day 4 flat (+0.5%): must NOT churn out on 72h velocity kill
    monkeypatch.setattr(impl_mod, "fetch_live_quote", lambda t: {"price": 100.5, "day_high": 101.0, "day_low": 99.5})
    t16.audit_open_positions(acc, "2026-12-07", date(2026, 12, 7))
    assert len(acc.positions) == 1

    # Breakout reaches +7.5% target -> full 100% exit & rotate
    monkeypatch.setattr(impl_mod, "fetch_live_quote", lambda t: {"price": 107.8, "day_high": 108.0, "day_low": 102.0})
    t16.audit_open_positions(acc, "2026-12-08", date(2026, 12, 8))
    assert len(acc.positions) == 0
    assert len(acc.closed_trades) == 1
    assert "TARGET_HIT (+7.5% Rotate)" in acc.closed_trades[0]["exit_reason"]
    assert acc.closed_trades[0]["net_pnl_inr"] > 650.0


