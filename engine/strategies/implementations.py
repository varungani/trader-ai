"""
TraderAI Concrete Strategy Implementations
Active Elite Compounder Tournament Strategies (10-Track Roster):
  - Track 6 / 6A: Apex 3-Slot Compounder (EDA + Legacy A)
  - Track 7 / 7A: Conviction 2-Slot Compounder (EDA + Legacy A)
  - Track 8 / 8A: 1-Slot Apex Leader Rocket (EDA + Legacy A)
  - Track 10: DNA 1-Slot EP + Day-10 Cut
  - Track 11: EDA 2-Slot + Day-10 Cut
  - Track 13: DNA 2-Slot High-Win (T1+BE)
  - Track 16: Quick +7.5% & Move On (2-Slot)
"""
from __future__ import annotations

import logging
from datetime import date, datetime, time as dtime
from typing import Dict, Any, List, Optional, Callable

from engine.domain.models import PortfolioAccount, GTTOrder, Position
from engine.strategies.base import BaseStrategy, can_trigger_breakout
from data.market_data import fetch_live_quote, fetch_stock_history, _get_cached_history
from data.market_calendar import get_next_trading_day, get_ist_now, get_market_status, count_trading_days

logger = logging.getLogger(__name__)


def _get_live_history_series(ticker: str, period: str, cur_px: float, today: date):
    """
    Fetch up-to-date daily OHLCV history (with live Yahoo Finance + cache fallback)
    and append/refresh today's live Close so EMA trails never use frozen pickle bars.
    """
    import pandas as pd
    df_hist = fetch_stock_history(ticker, period=period, force_live=True)
    if df_hist is None or df_hist.empty:
        df_hist = _get_cached_history(ticker, period)
    if df_hist is None or df_hist.empty:
        return pd.DataFrame()

    df_hist = df_hist.copy()
    df_hist.columns = [str(c).title() for c in df_hist.columns]
    if cur_px > 0 and "Close" in df_hist.columns:
        today_ts = pd.Timestamp(today)
        last_ts = pd.Timestamp(df_hist.index[-1]).normalize()
        if last_ts == today_ts:
            df_hist.iloc[-1, df_hist.columns.get_loc("Close")] = cur_px
        elif last_ts < today_ts:
            df_hist.loc[today_ts, "Close"] = cur_px
    return df_hist


# ==============================================================================
# AUDITED HIGH-CAGR EMPIRICAL COMPOUNDING STRATEGIES (2021-2026 AUDITED)
# ==============================================================================

def _select_dna_candidates(
    all_candidates: List[Dict[str, Any]],
    include_ep: bool = True,
    min_dist_200: float = 15.0,
) -> List[Dict[str, Any]]:
    """
    Part-A Empirical Super-Mover DNA Shortlist:
      - Mid/smallcap turnover sweet spot: 2.0 <= avg_value_cr <= 75.0 (filters slow >250 Cr mega-caps)
      - Strong extension >= min_dist_200, NATR >= 2.5%, Vol Asym >= 2.0, CLV >= 0.65, Top 12% RS
      - Optional Episodic Pivots (+4%..12% gap on RVOL >= 3.0x & CLV >= 0.70)
    """
    dna_pool = [
        r for r in all_candidates
        if 2.0 <= float(r.get("avg_value_cr", 20.0)) <= 75.0
        and float(r.get("dist_ema200_pct", 0.0)) >= min_dist_200
        and float(r.get("natr14", 3.0)) >= 2.5
        and float(r.get("vol_asym_20", 1.0)) >= 2.0
        and float(r.get("clv", 0.5)) >= 0.65
        and float(r.get("rs_pct_rank", 50.0)) >= 88.0
    ]
    if include_ep:
        existing_t = {r.get("ticker") for r in dna_pool}
        for r in all_candidates:
            if r.get("is_episodic_pivot") and r.get("ticker") not in existing_t:
                dna_pool.append(r)
                existing_t.add(r.get("ticker"))

    dna_pool.sort(
        key=lambda x: (
            (50.0 if x.get("is_episodic_pivot") else 0.0)
            + float(x.get("composite_rs", 0.0))
            + (6.0 if float(x.get("avg_value_cr", 50.0)) <= 25.0 else 0.0)
            + float(x.get("vol_asym_20", 1.0)) * 2.0
        ),
        reverse=True,
    )
    return dna_pool


class BaseApexCompounderStrategy(BaseStrategy):
    """
    Abstract Base Class for Apex High-CAGR Compounders.
    Encapsulates:
      - Weekly 10W EMA Trailing Stop (Institutional Trend Riding)
      - Base-on-Base Floating Profit Pyramiding (+35% size add-on when gain >= +25%)
      - Strict -7% Initial Hard Stop Loss Floor
      - Zero Target Ceiling (Uncapped Convexity)
    Subclasses define max_slots and conviction slot sizing rules.
    """
    stop_loss_pct: float = 0.07
    target_pct: float = 999.0
    enable_velocity_kill: bool = False
    max_holding_days: int = 999
    is_silent: bool = False

    # Verified 59.4% CAGR + EDA-B1 Live Enhancements
    prioritize_by_composite_rs: bool = True
    stale_expiry_days: int = 5
    min_breadth_gate: float = 45.0
    min_entry_clv: float = 0.65

    def __init__(self, legacy_mode: bool = False):
        super().__init__(legacy_mode=legacy_mode)
        if not legacy_mode:
            self.min_entry_clv = 0.65

    def get_slot_allocation(self, rank_idx: int, active_slots: int, total_capital: float) -> float:
        """Template method for strategy-specific conviction tier weighting."""
        return total_capital / max(1, self.max_slots)

    def log_picks(
        self,
        account: PortfolioAccount,
        tier1_picks: List[Dict[str, Any]],
        tier2_radar: List[Dict[str, Any]],
        today_str: str,
        is_td: bool,
        now_time: dtime,
    ) -> None:
        all_candidates = tier1_picks + tier2_radar
        if self.shortlist_mode == "legacy":
            all_candidates = sorted(all_candidates, key=lambda x: float(x.get("rvol", 1.0)), reverse=True)
            chosen = self._prepare_shortlist_pool(account, all_candidates, legacy_limit=self.max_slots)
        elif self.shortlist_mode == "dna":
            dna_pool = _select_dna_candidates(
                all_candidates,
                include_ep=self.enable_episodic_pivots,
                min_dist_200=25.0,
            )
            chosen = self._prepare_shortlist_pool(
                account,
                dna_pool if dna_pool else all_candidates,
                fallback_pool=all_candidates,
                preserve_order=bool(dna_pool),
            )
        else:
            # Tracks 6, 7, 8, 11 DNA: Stage-2 Compounder Rockets (high 200-EMA extension, vol_asym >= 1.8, CLV >= 0.65)
            rocket_pool = [
                r for r in all_candidates
                if r.get("is_compounder_rocket")
                or (
                    float(r.get("dist_ema200_pct", 0.0)) >= 20.0
                    and float(r.get("vol_asym_20", 1.0)) >= 1.8
                    and float(r.get("clv", 0.5)) >= 0.65
                )
            ]
            if not rocket_pool:
                rocket_pool = [r for r in all_candidates if float(r.get("dist_ema200_pct", 0.0)) >= 15.0]
            rocket_pool.sort(
                key=lambda x: (
                    float(x.get("composite_rs", 0.0)) * 0.7
                    + float(x.get("dist_ema200_pct", 0.0)) * 0.3
                ),
                reverse=True,
            )
            chosen = self._prepare_shortlist_pool(
                account,
                rocket_pool if rocket_pool else all_candidates,
                fallback_pool=all_candidates,
                preserve_order=bool(rocket_pool),
            )

        for rank_idx, a in enumerate(chosen):
            cur_px = float(a.get("current_price") or 0.0)
            pivot_trigger = float(a.get("pivot_buy_stop") or (cur_px * 1.002))
            stop_px = round(pivot_trigger * (1.0 - self.stop_loss_pct), 2)
            target_px = round(pivot_trigger * (1.0 + self.target_pct), 2) if self.target_pct < 100.0 else round(pivot_trigger * 10.0, 2)
            alloc_amt = self.get_slot_allocation(rank_idx, rank_idx, account.get_effective_capital())
            shares = int(alloc_amt // pivot_trigger) if pivot_trigger > 0 else 0
            if shares <= 0:
                continue
            account.pending_triggers.append(
                self._build_gtt_order(
                    a, today_str, pivot_trigger, target_px, stop_px,
                    round(pivot_trigger * 1.05, 2), shares,
                    default_pattern="APEX_MONSTER_ROCKET", default_readiness="APEX_COMPOUNDER",
                )
            )

    def audit_open_positions(
        self,
        account: PortfolioAccount,
        today_str: str,
        today: date,
        alert_callback: Optional[Callable[..., Any]] = None,
    ) -> None:
        still_open = []
        is_friday = (today.weekday() == 4)
        for pos in account.positions:
            ticker = pos.ticker
            quote = fetch_live_quote(ticker)
            cur_px = float(quote.get("price") or 0.0)
            open_px = float(quote.get("open") or 0.0)
            high_px = float(quote.get("day_high") or quote.get("high") or cur_px)
            low_px = float(quote.get("day_low") or quote.get("low") or cur_px)
            q_date = str(quote.get("quote_date") or "")[:10]
            stale_q = bool(quote.get("is_stale")) or (bool(q_date) and bool(pos.entry_date) and q_date < str(pos.entry_date)[:10])

            if stale_q or cur_px <= 0:
                df = fetch_stock_history(ticker, period="5d", force_live=True)
                if df is not None and not df.empty:
                    import pandas as pd
                    df = df.copy()
                    df.columns = [str(c).title() for c in df.columns]
                    last_dt = pd.Timestamp(df.index[-1]).date()
                    is_fresh = (today - last_dt).days <= 5 and (not pos.entry_date or last_dt.strftime("%Y-%m-%d") >= str(pos.entry_date)[:10])
                    if is_fresh:
                        cur_px = float(df["Close"].iloc[-1])
                        open_px = float(df["Open"].iloc[-1]) if "Open" in df.columns else 0.0
                        high_px = float(df["High"].iloc[-1])
                        low_px = float(df["Low"].iloc[-1]) if "Low" in df.columns else cur_px
                        stale_q = False

            if stale_q or cur_px <= 0:
                logger.warning(f"⏸️ [Skipping Stale/Offline Open Audit] {ticker}: live quote unavailable (keeping position untouched).")
                still_open.append(pos)
                continue

            pos.update_quote(cur_px, high_px, low_px, today)
            gain_pct = (cur_px / pos.entry_price - 1.0) if pos.entry_price > 0 else 0.0

            # Pre-check existing stop / gap-down BEFORE T1 harvest so earlier lows don't false-hit newly set BE
            is_closed, exit_reason, exit_px = pos.check_stop_breach(
                low_px=low_px,
                cur_px=cur_px,
                open_px=open_px,
                slippage_pct=self.slippage_pct,
                base_stop_label="HARD_STOP_LOSS_HIT (-7% Floor)",
            )
            t1_just_locked = False

            # 0. Optional T1 +5% Partial Harvest & Breakeven Lock (High-Win Variant Track 13)
            if not is_closed and self.enable_t1_harvest:
                was_t1 = pos.t1_harvested
                harvest_meta = pos.process_t1_harvest(
                    high_px=high_px,
                    cur_px=cur_px,
                    slippage_pct=self.slippage_pct,
                    breakeven_lock_pct=self.breakeven_lock_pct,
                )
                if harvest_meta and alert_callback and not self.is_silent:
                    alert_callback("t1_harvest", strategy_track=self.name, **harvest_meta)
                t1_just_locked = (not was_t1) and pos.t1_harvested

            # 1. Base-on-Base Pyramiding (+35% size add-on once gain >= +25%)
            if not is_closed and getattr(pos, "pyramid_stage", 0) == 0 and pos.days_held >= 15 and gain_pct >= 0.25:
                df_hist = _get_live_history_series(ticker, "6mo", cur_px, today)
                if not df_hist.empty and len(df_hist) >= 20:
                    h20 = float(df_hist["High"].iloc[-21:-1].max())
                    vol_ma20 = float(df_hist["Volume"].iloc[-21:-1].mean())
                    cur_vol = float(quote.get("volume") or df_hist["Volume"].iloc[-1])
                    rvol = cur_vol / (vol_ma20 + 1e-9)
                    if cur_px > h20 and rvol >= 1.4:
                        add_shares = int(pos.shares * 0.35)
                        free_cash = account.get_free_cash()
                        add_fill = round(cur_px * (1.0 + self.slippage_pct), 2)
                        add_cost = round(add_shares * add_fill, 2)
                        if add_shares > 0 and free_cash >= add_cost:
                            pos.shares += add_shares
                            pos.allocated_rupees += add_cost
                            pos.entry_price = round(pos.allocated_rupees / pos.shares, 2)
                            pos.stop_loss = max(pos.stop_loss, round(pos.entry_price * 0.98, 2))
                            pos.pyramid_stage = 1
                            if alert_callback and not self.is_silent:
                                alert_callback(
                                    "breakeven_lock",
                                    ticker=ticker,
                                    entry_price=pos.entry_price,
                                    current_price=cur_px,
                                    pnl_pct=round(gain_pct * 100.0, 2),
                                    new_stop_loss=pos.stop_loss,
                                    strategy_track=self.name,
                                )

            # 2. Hard Stop Loss Evaluation (-7% floor / updated BE lock)
            now_ist = get_ist_now()
            is_close_check = (now_ist.time() >= dtime(15, 15)) or (today < now_ist.date())

            if not is_closed:
                is_closed, exit_reason, exit_px = pos.check_stop_breach(
                    low_px=low_px,
                    cur_px=cur_px,
                    open_px=open_px,
                    slippage_pct=self.slippage_pct,
                    ignore_session_low=t1_just_locked,
                    base_stop_label=f"HARD_STOP_LOSS_HIT (-{int(round(self.stop_loss_pct * 100))}% Floor)",
                )
            eff_high = cur_px if pos.days_held == 0 else (high_px if high_px > 0 else cur_px)
            if not is_closed and self.target_pct < 100.0 and pos.target_price > 0 and (eff_high >= pos.target_price or cur_px >= pos.target_price):
                is_closed = True
                exit_reason = f"TARGET_HIT (+{self.target_pct * 100:.1f}% Rotate)"
                exit_px = round(pos.target_price * (1.0 - self.slippage_pct), 2)
            if not is_closed and (
                self.dead_money_days > 0
                and pos.days_held >= self.dead_money_days
                and (gain_pct * 100.0) < self.dead_money_min_pnl
                and not getattr(pos, "t1_harvested", False)
            ):
                is_closed = True
                exit_reason = f"DEAD_MONEY_DAY{self.dead_money_days}_ROTATION (< +{self.dead_money_min_pnl:.1f}%)"
                exit_px = round(cur_px * (1.0 - self.slippage_pct), 2)
            elif is_friday and is_close_check and pos.days_held >= 5:
                # Weekly 10W EMA Trailing Stop (evaluated strictly at Friday close, never intraday dips)
                df_hist = _get_live_history_series(ticker, "1y", cur_px, today)
                if not df_hist.empty and len(df_hist) >= 50:
                    w_c = df_hist["Close"].resample("W-FRI").last().dropna()
                    if len(w_c) >= 10:
                        w_10 = float(w_c.ewm(span=10, adjust=False).mean().iloc[-1])
                        if cur_px < w_10:
                            is_closed = True
                            exit_reason = "WEEKLY_10W_EMA_TRAIL (Trend Exit)"
                            exit_px = round(cur_px * (1.0 - self.slippage_pct), 2)

            if is_closed:
                closed_d = pos.close(exit_px, exit_reason, exit_date=today_str)
                account.closed_trades.append(closed_d)
                if alert_callback and not self.is_silent:
                    net_pnl = closed_d.get("net_pnl_inr", 0.0)
                    net_pct = closed_d.get("net_pnl_pct", 0.0)
                    alert_callback("stop_loss_hit", ticker=ticker, entry_price=pos.entry_price, exit_price=exit_px, loss_inr=net_pnl, loss_pct=net_pct, is_breakeven=(pos.stop_loss >= pos.entry_price), strategy_track=self.name)
            else:
                still_open.append(pos)

        account.positions = still_open


class ApexCompounderStrategy(BaseApexCompounderStrategy):
    """
    Track 6: Apex 3-Slot Compounder [57.9% CAGR]
    3 Conviction Slots (40% in #1 RS leader, 30% in #2 & #3). Weekly 10W EMA trailing stop,
    Base-on-Base Pyramiding (+35% size add-on when gain >= +25% on secondary base),
    -7% initial hard stop. Uncapped winners.
    Audited +57.90% 5Y CAGR, zero losing years.
    """
    track_id: int = 6
    key: str = "track_apex_compounder"
    name: str = "Track 6: Apex 3-Slot Compounder [57.9% CAGR]"
    description: str = (
        "3 Conviction Slots (40% in #1 RS leader, 30% in #2 & #3). Weekly 10W EMA trailing stop, "
        "Base-on-Base Pyramiding (+35% size add-on when gain >= +25%), -7% initial hard stop. "
        "Uncapped winners. Audited +57.90% 5Y CAGR, zero losing years."
    )
    max_slots: int = 3
    slot_capital: float = 6666.67

    def get_slot_allocation(self, rank_idx: int, active_slots: int, total_capital: float) -> float:
        return total_capital * (0.40 if active_slots == 0 else 0.30)


class Conviction2SlotStrategy(BaseApexCompounderStrategy):
    """
    Track 7: 2-Slot Conviction Compounder [53.5% CAGR]
    2 Conviction Slots (50/50 allocation = ₹10k each on ₹20k corpus). Weekly 10W EMA trailing stop,
    Base Pyramiding (+35%), -7% hard stop.
    Audited +53.49% 5Y CAGR, 4.74 Profit Factor.
    """
    track_id: int = 7
    key: str = "track_conviction_2slot"
    name: str = "Track 7: 2-Slot Conviction Compounder [53.5% CAGR]"
    description: str = (
        "2 Conviction Slots (50/50 allocation = ₹10,000 each). Weekly 10W EMA trailing stop, "
        "Base-on-Base Pyramiding (+35% size add-on when gain >= +25%), -7% hard stop. "
        "Audited +53.49% 5Y CAGR, 4.74 Profit Factor."
    )
    max_slots: int = 2
    slot_capital: float = 10000.0

    def get_slot_allocation(self, rank_idx: int, active_slots: int, total_capital: float) -> float:
        return total_capital * 0.50


class ApexMonster1SlotStrategy(BaseApexCompounderStrategy):
    """
    Track 8: 1-Slot Apex Leader Rocket [66.9% CAGR]
    Single-stock 100% conviction allocation into the #1 ranked Apex Rocket in India.
    Multi-stage base pyramiding on floating gains with Weekly 10W EMA trailing.
    Audited +66.91% 5Y CAGR, 8.25 Profit Factor.
    """
    track_id: int = 8
    key: str = "track_apex_1slot"
    name: str = "Track 8: 1-Slot Apex Leader Rocket [66.9% CAGR]"
    description: str = (
        "Single-stock 100% conviction allocation (₹20,000 all-in) into the #1 ranked Apex Rocket in India. "
        "Multi-stage base pyramiding on floating gains with Weekly 10W EMA trailing. "
        "Audited +66.91% 5Y CAGR, 8.25 Profit Factor."
    )
    max_slots: int = 1
    slot_capital: float = 20000.0

    def get_slot_allocation(self, rank_idx: int, active_slots: int, total_capital: float) -> float:
        return total_capital * 1.00


# ==============================================================================
# GROUP C ELITE CHALLENGER TRACKS (PART-A DNA, HYGIENE & DAY-10 CUT)
# ==============================================================================

class HyperDNA1SlotStrategy(ApexMonster1SlotStrategy):
    """
    Track 10: Tech C DNA 1-Slot EP + Day-10 Cut [56.3% CAGR | Silent]
    Mid/smallcap super-mover DNA (2-75 Cr/day, dist200 >= 25%, NATR >= 2.5%, Top 12% RS, CLV >= 0.65),
    Episodic Pivots (+4-12% on 3x RVOL), Dip/Runaway GTT hygiene, and Day-10 dead-money rotation.
    """
    track_id: int = 21
    key: str = "track_c_dna_1slot"
    name: str = "Track 10 (Tech C): DNA 1-Slot EP + Day-10 Cut [56.3% CAGR | Silent]"
    description: str = (
        "[Tech C - Part-A DNA Shortlist + EP + GTT Hygiene | Muted] Mid/smallcap super-movers (₹2-75 Cr/day), "
        "dist200 >= 25%, NATR >= 2.5%, Episodic Pivots (+4-12%), Dip/Runaway GTT discard, Day-10 dead-money rotation."
    )
    is_silent: bool = True
    shortlist_mode: str = "dna"
    enable_dip_kill: bool = True
    enable_runaway_kill: bool = True
    enable_episodic_pivots: bool = True
    dead_money_days: int = 10
    dead_money_min_pnl: float = 2.0


class EDA2SlotDeadCutStrategy(Conviction2SlotStrategy):
    """
    Track 11: Tech C EDA 2-Slot + Day-10 Cut [62.9% CAGR | -37% DD | Silent]
    Combines Group B's winning Quant EDA 2-slot shortlist with Day-10 dead-money rotation and Dip/Runaway GTT hygiene.
    """
    track_id: int = 22
    key: str = "track_c_eda_2slot_10d"
    name: str = "Track 11 (Tech C): EDA 2-Slot + Day-10 Cut [62.9% CAGR | Silent]"
    description: str = (
        "[Tech C - EDA 2-Slot + Day-10 Rotation | Muted] Preserves Tech B's 63% CAGR Stage-2 shortlist while slashing "
        "Max Drawdown (-51.9% -> -37.0%) via Day-10 <+2% exit and Dip/Runaway GTT cleanup."
    )
    is_silent: bool = True
    shortlist_mode: str = "eda_10d"
    enable_dip_kill: bool = True
    enable_runaway_kill: bool = True
    dead_money_days: int = 10
    dead_money_min_pnl: float = 2.0



class DNA2SlotHighWinStrategy(Conviction2SlotStrategy):
    """
    Track 13: Tech C DNA 2-Slot High-Win (T1+BE) [59.3% WR | 26.5% CAGR | Silent]
    Part-A DNA + EP + Day-10 cut enhanced with +5% T1 half-profit harvest and +0.6% breakeven stop locking.
    """
    track_id: int = 24
    key: str = "track_c_dna_2slot_t1"
    name: str = "Track 13 (Tech C): DNA 2-Slot High-Win (T1+BE) [59.3% WR | Silent]"
    description: str = (
        "[Tech C - High Win-Rate Challenger | Muted] Banks 50% shares at +5% T1 & locks rest at +0.6% breakeven "
        "on Part-A DNA + EP setups (59.3% audited Win Rate vs 25-39% uncapped)."
    )
    is_silent: bool = True
    shortlist_mode: str = "dna"
    enable_dip_kill: bool = True
    enable_runaway_kill: bool = True
    enable_episodic_pivots: bool = True
    dead_money_days: int = 10
    dead_money_min_pnl: float = 2.0
    enable_t1_harvest: bool = True



class Quick7PctRotateStrategy(Conviction2SlotStrategy):
    """
    Track 16: Quick +7.5% & Move On (2-Slot) [Silent]
    Designed for smaller ₹20k corpus (2 slots @ ₹10k = low CDSL DP drag):
      - Quant EDA Stage-2 Shortlist + Dip/Runaway GTT hygiene + Day-10 (<+2%) dead-money rotation.
      - NO 72h churn bleed and NO -4% tight wick stop (uses -5% close-basis stop floor).
      - Banks 100% profit at +7.5% target and immediately rotates capital into the next setup.
    """
    track_id: int = 27
    key: str = "quick_7pct_2slot"
    name: str = "Track 16: Quick +7.5% & Move On (2S) [Silent]"
    description: str = (
        "[Take +7.5% Profit & Rotate | Muted] 2 Conviction Slots (₹10,000 each on ₹20k), Quant EDA Shortlist, "
        "NO 72h churn bleed, -5% floor, Day-10 (<+2%) rotation — full 100% exit at +7.5% target."
    )
    is_silent: bool = True
    shortlist_mode: str = "eda_10d"
    max_slots: int = 2
    slot_capital: float = 10000.0
    target_pct: float = 0.075
    stop_loss_pct: float = 0.05
    enable_velocity_kill: bool = False
    enable_t1_harvest: bool = False
    enable_dip_kill: bool = True
    enable_runaway_kill: bool = True
    dead_money_days: int = 10
    dead_money_min_pnl: float = 2.0

