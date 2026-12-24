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


def test_phase7_ex1_and_r12_late9_and_ratchet(monkeypatch):
    """Verify Track 17 (EX1 Late9+20EMA) & Track 18 (R12 Late9+10W+12->5% Ratchet)."""
    from datetime import date, datetime, time as dtime
    from zoneinfo import ZoneInfo
    import engine.strategies.implementations as impl_mod
    from engine.execution.tournament_service import TournamentService
    from engine.strategies.registry import default_registry

    t17 = default_registry.get("phase7_ex1_3slot")
    t18 = default_registry.get("phase7_2slot_r12")
    assert t17 is not None and t18 is not None
    assert (t17.max_slots, t18.max_slots) == (3, 2)

    svc = TournamentService(default_registry)
    svc.initialize_default()
    summary = svc.compute_summary()
    assert "track_17" in summary and "track_18" in summary

    # Queue from phase7_shortlist (sorted by s2_bal_score)
    svc.log_today_picks(
        tier1_picks=[],
        tier2_radar=[],
        phase7_shortlist=[
            {"ticker": "LOWSCORE.NS", "current_price": 500.0, "pivot_buy_stop": 505.0, "atr14": 10.0, "s2_bal_score": 80.0, "composite_rs": 12.0},
            {"ticker": "LEADER.NS", "current_price": 500.0, "pivot_buy_stop": 505.0, "atr14": 10.0, "s2_bal_score": 96.0, "composite_rs": 20.0},
        ],
        phase7_regime={"g4_not_deep_bear": True},
    )
    acc18 = svc.accounts["phase7_2slot_r12"]
    assert len(acc18.pending_confirmations) == 2
    assert acc18.pending_confirmations[0].ticker == "LEADER.NS"
    assert acc18.pending_confirmations[0].stop_loss == 480.0  # 505 - 2.5 * 10

    # Late9 gating: mock 11:00 IST (too early) vs 15:20 IST (valid)
    tz = ZoneInfo("Asia/Kolkata")
    monkeypatch.setattr(impl_mod, "can_trigger_breakout", lambda sd, force=False: (True, "2026-12-24 15:20"))
    monkeypatch.setattr(t18, "_resolve_g4_not_deep_bear", lambda: True)
    monkeypatch.setattr(impl_mod, "fetch_live_quote", lambda t: {"price": 512.0, "day_high": 515.0, "day_low": 500.0})

    monkeypatch.setattr(impl_mod, "get_ist_now", lambda: datetime(2026, 12, 24, 11, 0, tzinfo=tz))
    acc18.pending_confirmations[0].scheduled_date = "2026-12-24"
    acc18.pending_confirmations[1].scheduled_date = "2026-12-24"
    t18.audit_pending(acc18, "2026-12-24", date(2026, 12, 24))
    assert len(acc18.positions) == 0  # Blocked before 15:15 IST

    # At 15:20 IST with CLV = (512-500)/(515-500) = 0.80 >= 0.60 and day_chg = +2.4% <= 9% -> fills!
    monkeypatch.setattr(impl_mod, "get_ist_now", lambda: datetime(2026, 12, 24, 15, 20, tzinfo=tz))
    t18.audit_pending(acc18, "2026-12-24", date(2026, 12, 24))
    assert len(acc18.positions) == 2
    pos = acc18.positions[0]
    assert pos.ticker == "LEADER.NS"
    ent = pos.entry_price

    # Causal Ratchet (+12% -> +5% lock) in Track 18
    idx = pd.bdate_range("2026-06-01", periods=60)
    flat_hist = pd.DataFrame({"Close": np.full(60, ent * 1.15)}, index=idx)
    monkeypatch.setattr(impl_mod, "_get_live_history_series", lambda t, period, cpx, td: flat_hist.copy())
    # Bar hits +13% high -> raises SL to +5% at close (does not exit today)
    acc18.positions = [pos]
    pos.entry_date = "2026-12-10"
    monkeypatch.setattr(impl_mod, "fetch_live_quote", lambda t: {"price": ent * 1.11, "day_high": ent * 1.13, "day_low": ent * 1.08})
    t18.audit_open_positions(acc18, "2026-12-24", date(2026, 12, 24))
    assert len(acc18.positions) == 1
    assert acc18.positions[0].is_breakeven_locked is True
    assert acc18.positions[0].stop_loss == round(ent * 1.05, 2)

    # Also verify post-close log_picks schedules next trading day cleanly (tuple unpack)
    acc17 = svc.accounts["phase7_ex1_3slot"]
    acc17.pending_confirmations.clear()
    t17.log_picks(
        acc17,
        [],
        [{"ticker": "NEXTDAY.NS", "current_price": 400.0, "pivot_buy_stop": 404.0, "atr14": 8.0, "s2_bal_score": 90.0}],
        "2026-12-23",
        True,
        dtime(15, 35),
    )
    assert acc17.pending_confirmations[0].ticker == "NEXTDAY.NS"
    assert acc17.pending_confirmations[0].scheduled_date == "2026-12-24"

    # Next close falls below locked +5% floor -> closes with RATCHET_PROFIT_LOCK_HIT
    monkeypatch.setattr(impl_mod, "fetch_live_quote", lambda t: {"price": ent * 1.04, "day_high": ent * 1.08, "day_low": ent * 1.03})
    t18.audit_open_positions(acc18, "2026-12-28", date(2026, 12, 28))
    assert len(acc18.positions) == 0
    assert "RATCHET_PROFIT_LOCK_HIT" in acc18.closed_trades[0]["exit_reason"]
    assert acc18.closed_trades[0]["net_pnl_inr"] > 0



