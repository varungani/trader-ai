"""
TraderAI Concrete Strategy Implementations
The 5 audited algorithms implemented as clean, polymorphic BaseStrategy subclasses:
  - Track 1: Algo 4 - Confirmed 20-EMA Bounce Pivot [Alpha Leader]
  - Track 2: Algo 1 - Morning Ignition Thrust [Alpha Rocket]
  - Track 3: Algo 5 - High-RS 52W Breakaway Blast [Momentum Runner]
  - Track 4: Algo 2 - Minervini VCP Squeeze [Silent Benchmark]
  - Track 5: Algo 3 - Benchmark Velocity Sniper [Silent Benchmark]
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


class EMABouncePivotStrategy(BaseStrategy):
    """
    Track 1: Algo 4 - Confirmed 20-EMA Bounce Pivot [Alpha Leader]
    Tests 20-EMA on drying volume and triggers on break of prior high with RVOL >= 1.5x.
    Audited +75.0% 5Y CAGR, 67.6% Win Rate, -8.5% DD.
    """
    track_id: int = 1
    key: str = "track_algo4"
    name: str = "Track 1: Algo 4 - Confirmed 20-EMA Bounce Pivot [Alpha Leader]"
    description: str = (
        "Tests 20-day EMA on drying volume and triggers on break of prior high with RVOL >= 1.5x. "
        "Sells 50% at +5% T1, trails stop to breakeven (+0.6%), target +12%. Audited +75.0% 5Y CAGR, 67.6% Win Rate, -8.5% DD."
    )
    is_silent: bool = False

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
        if self.shortlist_mode == "eda":
            # Track 1 DNA: quiet 20-EMA / tight-coil pullback bounces (not extended gap-blasters)
            ema_pool = [
                r for r in all_candidates
                if ("20EMA" in str(r.get("pattern", "")).upper() or "SWEET_SPOT" in str(r.get("pattern", "")).upper())
                or (
                    "COIL" in str(r.get("pattern", "")).upper()
                    and float(r.get("rvol", 1.0)) <= 1.8
                    and float(r.get("clv", 0.5)) >= 0.50
                    and float(r.get("dist_ema200_pct", 0.0)) <= 30.0
                )
            ]
            ema_pool.sort(
                key=lambda x: (float(x.get("vol_asym_20", 1.0)) * 2.0 + float(x.get("composite_rs", 0.0))),
                reverse=True,
            )
            chosen = self._prepare_shortlist_pool(
                account,
                ema_pool if ema_pool else all_candidates,
                fallback_pool=all_candidates,
                preserve_order=bool(ema_pool),
            )
        else:
            pattern_pool = [r for r in all_candidates if "20EMA" in str(r.get("pattern", "")).upper() or "SWEET_SPOT" in str(r.get("pattern", "")).upper()]
            chosen = self._prepare_shortlist_pool(
                account,
                pattern_pool if pattern_pool else tier2_radar,
                fallback_pool=tier2_radar,
                legacy_limit=3,
            )

        for a in chosen:
            cur_px = float(a.get("current_price") or 0.0)
            pivot_trigger = float(a.get("pivot_buy_stop") or (cur_px * 1.002))
            target_px = round(pivot_trigger * (1.0 + self.target_pct), 2)
            stop_px = round(pivot_trigger * (1.0 - self.stop_loss_pct), 2)
            be_lock_px = round(pivot_trigger * (1.0 + self.breakeven_trigger_pct), 2)
            shares = int(self.slot_capital // pivot_trigger) if pivot_trigger > 0 else 0
            account.pending_triggers.append(
                self._build_gtt_order(
                    a, today_str, pivot_trigger, target_px, stop_px, be_lock_px, shares,
                    default_pattern="20EMA_SWEET_SPOT", default_readiness="PULLBACK_BOUNCE",
                )
            )


class MorningIgnitionStrategy(BaseStrategy):
    """
    Track 2: Algo 1 - Morning Ignition Thrust [Alpha Rocket]
    GTT Buy-Stop trigger at consolidation pivot resistance with 09:30 AM volume run-rate check.
    Audited +69.4% 5Y CAGR, 62.5% Win Rate.
    """
    track_id: int = 2
    key: str = "option_3"
    name: str = "Track 2: Algo 1 - Morning Ignition Thrust (Option 3) [Alpha Rocket]"
    description: str = (
        "GTT Buy-Stop trigger at consolidation pivot resistance with 09:30 AM volume run-rate check. "
        "Fills on breakout. Sells 50% at +5% T1 profit target, locks rest at breakeven + friction (+0.6%), trails runner with +12% target."
    )
    is_silent: bool = False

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
        if self.shortlist_mode == "eda":
            # Track 2 DNA: High-RVOL Morning Ignition Thrust (RVOL >= 1.5x, strong close CLV >= 0.65)
            ign_pool = [
                r for r in all_candidates
                if float(r.get("rvol", 1.0)) >= 1.5 and float(r.get("clv", 0.5)) >= 0.65
            ]
            ign_pool.sort(
                key=lambda x: (float(x.get("rvol", 1.0)) * 4.0 + float(x.get("composite_rs", 0.0))),
                reverse=True,
            )
            chosen = self._prepare_shortlist_pool(
                account,
                ign_pool if ign_pool else all_candidates,
                fallback_pool=all_candidates,
                preserve_order=bool(ign_pool),
            )
        else:
            chosen = self._prepare_shortlist_pool(account, tier2_radar, legacy_limit=max(len(tier2_radar), 20))
        for r in chosen:
            cur_px = float(r.get("current_price") or 0.0)
            pivot_trigger = float(r.get("pivot_buy_stop") or (cur_px * 1.002))
            target_px = round(pivot_trigger * (1.0 + self.target_pct), 2)
            if "stop_loss_pct" in r:
                stop_px = round(pivot_trigger * (1.0 - float(r["stop_loss_pct"]) / 100.0), 2)
            elif "stop_loss" in r and float(r["stop_loss"]) > cur_px:
                stop_px = float(r["stop_loss"])
            else:
                stop_px = round(pivot_trigger * (1.0 - self.stop_loss_pct), 2)

            be_lock_px = float(r.get("breakeven_lock") or round(pivot_trigger * (1.0 + self.breakeven_trigger_pct), 2))
            shares = int(self.slot_capital // pivot_trigger) if pivot_trigger > 0 else 0
            account.pending_triggers.append(
                self._build_gtt_order(
                    r, today_str, pivot_trigger, target_px, stop_px, be_lock_px, shares,
                    default_pattern="COIL", default_readiness="COILING",
                )
            )


class BreakawayBlastStrategy(BaseStrategy):
    """
    Track 3: Algo 5 - High-RS 52W Breakaway Blast [Momentum Runner]
    High-RS leaders within 10% of 52W High surging on morning gap with RVOL >= 2.0x.
    Audited +33.0% 5Y CAGR, 60.2% Win Rate.
    """
    track_id: int = 3
    key: str = "track_algo5"
    name: str = "Track 3: Algo 5 - High-RS 52W Breakaway Blast [Momentum Runner]"
    description: str = (
        "High-RS leaders within 10% of 52W High surging on morning gap with RVOL >= 2.0x. "
        "Sells 50% at +5% T1, trails stop to breakeven (+0.6%), target +12%. Audited +33.0% 5Y CAGR, 60.2% Win Rate."
    )
    is_silent: bool = False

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
        blast_pool = [
            r for r in all_candidates
            if "BLAST" in str(r.get("pattern", "")).upper()
            or "ULTRA" in str(r.get("pattern", "")).upper()
            or float(r.get("rvol", 1.0)) >= 2.0
        ]
        if self.shortlist_mode == "eda":
            blast_pool.sort(
                key=lambda x: (float(x.get("composite_rs", 0.0)), float(x.get("rvol", 1.0))),
                reverse=True,
            )
            chosen = self._prepare_shortlist_pool(
                account,
                blast_pool if blast_pool else all_candidates,
                fallback_pool=all_candidates,
                preserve_order=bool(blast_pool),
            )
        else:
            if not blast_pool:
                blast_pool = [r for r in all_candidates if float(r.get("rvol", 1.0)) >= 1.5]
            chosen = self._prepare_shortlist_pool(
                account,
                blast_pool if blast_pool else tier2_radar,
                fallback_pool=tier2_radar,
                legacy_limit=3,
            )

        for a in chosen:
            cur_px = float(a.get("current_price") or 0.0)
            pivot_trigger = float(a.get("pivot_buy_stop") or (cur_px * 1.002))
            target_px = round(pivot_trigger * (1.0 + self.target_pct), 2)
            stop_px = round(pivot_trigger * (1.0 - self.stop_loss_pct), 2)
            be_lock_px = round(pivot_trigger * (1.0 + self.breakeven_trigger_pct), 2)
            shares = int(self.slot_capital // pivot_trigger) if pivot_trigger > 0 else 0
            account.pending_triggers.append(
                self._build_gtt_order(
                    a, today_str, pivot_trigger, target_px, stop_px, be_lock_px, shares,
                    default_pattern="INSTITUTIONAL_BLAST", default_readiness="BLASTING",
                )
            )


class MinerviniVCPStrategy(BaseStrategy):
    """
    Track 4: Algo 2 - Minervini VCP Squeeze [Silent Benchmark]
    Checks open at 9:20 AM after VCP volatility contraction. Fills on normal open (-0.5% to +1.5%),
    aborts bad gap downs (<-1.5%). Banks 50% at +5% T1, locks rest at breakeven + friction (+0.6%), Target +12%. Muted alerts.
    """
    track_id: int = 4
    key: str = "option_2"
    name: str = "Track 4: Algo 2 - Minervini VCP Squeeze (Option 2) [Silent Benchmark]"
    description: str = (
        "Checks open at 9:20 AM after VCP volatility contraction. Fills on normal open (-0.5% to +1.5%), "
        "aborts bad gap downs (<-1.5%). Banks 50% at +5% T1, locks rest at breakeven + friction (+0.6%), Target +12%. Muted alerts."
    )
    is_silent: bool = True

    def log_picks(
        self,
        account: PortfolioAccount,
        tier1_picks: List[Dict[str, Any]],
        tier2_radar: List[Dict[str, Any]],
        today_str: str,
        is_td: bool,
        now_time: dtime,
    ) -> None:
        today_d = datetime.strptime(today_str, "%Y-%m-%d").date()
        if is_td and now_time < dtime(9, 20):
            scheduled_date = today_d
        else:
            scheduled_date, _ = get_next_trading_day(today_d)

        sched_str = scheduled_date.strftime("%Y-%m-%d")
        sched_disp = scheduled_date.strftime("%d %b")

        all_candidates = tier1_picks + tier2_radar
        if self.shortlist_mode == "eda":
            # Track 4 DNA: tight Minervini VCP contractions (COIL/VCP, calm RVOL, strong asymmetry & CLV)
            vcp_pool = [
                r for r in all_candidates
                if ("COIL" in str(r.get("pattern", "")).upper() or "VCP" in str(r.get("pattern", "")).upper())
                and float(r.get("rvol", 1.0)) < 2.2
                and float(r.get("vol_asym_20", 1.0)) >= 1.5
                and float(r.get("clv", 0.5)) >= 0.60
            ]
            vcp_pool.sort(
                key=lambda x: (
                    float(x.get("clv", 0.5)) * 10.0
                    + float(x.get("vol_asym_20", 1.0)) * 2.0
                    + float(x.get("composite_rs", 0.0))
                ),
                reverse=True,
            )
            chosen = self._prepare_shortlist_pool(
                account,
                vcp_pool if vcp_pool else all_candidates,
                fallback_pool=all_candidates,
                preserve_order=bool(vcp_pool),
            )
        else:
            chosen = self._prepare_shortlist_pool(account, tier1_picks, legacy_limit=max(len(tier1_picks), 5))
        for p in chosen:
            cur_px = float(p.get("current_price") or 0.0)
            target_px = float(p.get("target_price") or round(cur_px * (1.0 + self.target_pct), 2))
            stop_px = float(p.get("stop_loss") or round(cur_px * (1.0 - self.stop_loss_pct), 2))
            be_lock_px = float(p.get("breakeven_lock") or round(cur_px * (1.0 + self.breakeven_trigger_pct), 2))
            shares = int(p.get("shares") or (self.slot_capital // cur_px if cur_px > 0 else 0))

            account.pending_confirmations.append(
                self._build_gtt_order(
                    p, today_str, cur_px, target_px, stop_px, be_lock_px, shares,
                    default_pattern="BREAKOUT", default_readiness="VCP_OPEN_CONFIRM",
                    scheduled_date=sched_str, fill_date=f"Awaiting {sched_disp} 09:20",
                    status="AWAITING_920_OPEN",
                )
            )

    def audit_pending(
        self,
        account: PortfolioAccount,
        today_str: str,
        today: date,
        force_market_open: bool = False,
        alert_callback: Optional[Callable[..., Any]] = None,
    ) -> None:
        """Audits pending 9:20 AM confirmations strictly during live NSE hours."""
        now = get_ist_now()
        mkt = get_market_status(now)
        can_evaluate = force_market_open or (mkt.get("is_open", False) and now.time() >= dtime(9, 20))
        still_pending = []

        ordered_conf = list(account.pending_confirmations)
        if self.prioritize_by_composite_rs and ordered_conf:
            ordered_conf.sort(key=lambda x: float(getattr(x, "composite_rs", 0.0)), reverse=True)

        breadth_val = self._resolve_live_breadth(ordered_conf) if (self.min_breadth_gate > 0 and not force_market_open) else 50.0
        breadth_blocked = bool(self.min_breadth_gate > 0 and not force_market_open and breadth_val < self.min_breadth_gate)

        for pend in ordered_conf:
            sched_str = pend.scheduled_date or pend.shortlist_date or today_str
            try:
                sched_d = datetime.strptime(sched_str, "%Y-%m-%d").date()
            except Exception:
                sched_d = today

            if can_evaluate and (today >= sched_d or force_market_open):
                if breadth_blocked:
                    pend.status = "PENDING_BREADTH_SHIELD"
                    still_pending.append(pend)
                    continue
                ticker = pend.ticker
                scan_px = float(pend.scan_price)
                quote = fetch_live_quote(ticker)
                open_px = float(quote.get("open") or quote.get("price") or scan_px)
                if open_px <= 0:
                    df = _get_cached_history(ticker, "5d")
                    if not df.empty:
                        df.columns = [str(c).title() for c in df.columns]
                        open_px = float(df["Open"].iloc[-1])
                    else:
                        open_px = scan_px

                gap_pct = ((open_px - scan_px) / scan_px) * 100.0 if scan_px > 0 else 0.0

                if gap_pct < -1.5:
                    logger.info(f"🚫 [Track 4 Aborted] {ticker}: Gap down {gap_pct:.2f}% (Scan: ₹{scan_px:.2f}, Open: ₹{open_px:.2f})")
                    d_abort = pend.to_dict()
                    d_abort.update({
                        "abort_date": today_str,
                        "open_price": open_px,
                        "gap_pct": round(gap_pct, 2),
                        "status": "ABORTED_GAP_DOWN",
                        "reason": f"Bad gap down ({gap_pct:.2f}% < -1.5%). Capital preserved.",
                    })
                    account.aborted_trades.append(d_abort)
                elif gap_pct > 2.5:
                    logger.info(f"🚫 [Track 4 Aborted] {ticker}: Gapped up {gap_pct:+.2f}% beyond buy zone (+2.5% max). Chasing avoided.")
                    d_abort = pend.to_dict()
                    d_abort.update({
                        "abort_date": today_str,
                        "open_price": open_px,
                        "gap_pct": round(gap_pct, 2),
                        "status": "ABORTED_EXTENDED_GAP",
                        "reason": f"Extended beyond +2.5% buy zone (gapped {gap_pct:+.2f}%). Avoided chasing peak.",
                    })
                    account.aborted_trades.append(d_abort)
                else:
                    can_fill, fill_reason = account.can_fill_trade()
                    if not can_fill:
                        logger.info(f"⏳ [Track 4 Slot Queued] {ticker} @ ₹{open_px:.2f} awaiting free slot: {fill_reason}")
                        pend.status = "PENDING_SLOT_CAPACITY"
                        still_pending.append(pend)
                        continue

                    fill_px = round(open_px * (1.0 + self.slippage_pct), 2)
                    cash_free = account.get_free_cash()
                    slot_budget = min(self.slot_capital, cash_free)
                    shares = int(slot_budget // fill_px)
                    if shares <= 0:
                        pend.status = "PENDING_SLOT_CAPACITY"
                        still_pending.append(pend)
                        continue

                    allocated_rupees = round(shares * fill_px, 2)
                    stop_loss_px = round(fill_px * (1.0 - self.stop_loss_pct), 2)
                    target_px = round(fill_px * (1.0 + self.target_pct), 2)
                    be_lock_px = round(fill_px * (1.0 + self.breakeven_trigger_pct), 2)

                    pos = Position(
                        ticker=ticker,
                        name=pend.name,
                        shortlist_date=pend.shortlist_date,
                        fill_date=f"{today_str} 09:20",
                        entry_date=today_str,
                        entry_price=fill_px,
                        current_price=fill_px,
                        target_price=target_px,
                        stop_loss=stop_loss_px,
                        breakeven_lock=be_lock_px,
                        shares=shares,
                        allocated_rupees=allocated_rupees,
                        pattern=pend.pattern or "9:20_OPEN_CONFIRMATION",
                        sector=pend.sector or "General",
                        status="CONFIRMED_ACTIVE",
                        days_held=0,
                        gap_pct=round(gap_pct, 2),
                    )
                    account.positions.append(pos)
            else:
                still_pending.append(pend)

        account.pending_confirmations = still_pending


class VelocitySniperStrategy(BaseStrategy):
    """
    Track 5: Algo 3 - Benchmark Velocity Sniper [Silent Benchmark]
    GTT Pivot Breakout entry on Top High-RS leaders. Sells 50% at +5% T1, locks rest at breakeven,
    trails runner with +12% target, 72h Velocity Kill (< +1.5% after 3 days). Muted alerts.
    """
    track_id: int = 5
    key: str = "track_c"
    name: str = "Track 5: Algo 3 - Benchmark Velocity Sniper [Silent Benchmark]"
    description: str = (
        "GTT Pivot Breakout entry on Top High-RS leaders. Sells 50% at +5% T1, locks rest at breakeven, "
        "trails runner with +12% target, 72h Velocity Kill (< +1.5% after 3 days). Muted alerts."
    )
    is_silent: bool = True
    enable_velocity_kill: bool = True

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
        if self.shortlist_mode == "eda":
            # Track 5 DNA: Multi-Factor Institutional & Sector Leader Sniper (score + RS + Leading sector boost)
            sniper_pool = [
                r for r in all_candidates
                if float(r.get("clv", 0.5)) >= 0.55
                and (float(r.get("final_score", 0.0)) >= 70.0 or r.get("sector_status") == "LEADING")
            ]
            sniper_pool.sort(
                key=lambda x: (
                    float(x.get("final_score", 0.0)) * 0.5
                    + float(x.get("composite_rs", 0.0)) * 0.5
                    + (10.0 if x.get("sector_status") == "LEADING" else 0.0)
                ),
                reverse=True,
            )
            chosen = self._prepare_shortlist_pool(
                account,
                sniper_pool if sniper_pool else all_candidates,
                fallback_pool=all_candidates,
                preserve_order=bool(sniper_pool),
            )
        else:
            chosen = self._prepare_shortlist_pool(account, tier2_radar, fallback_pool=tier1_picks, legacy_limit=3)

        for c in chosen:
            cur_px = float(c.get("current_price") or 0.0)
            pivot_trigger = float(c.get("pivot_buy_stop") or cur_px)
            target_12 = round(pivot_trigger * (1.0 + self.target_pct), 2)
            if "stop_loss_pct" in c:
                stop_4 = round(pivot_trigger * (1.0 - float(c["stop_loss_pct"]) / 100.0), 2)
            elif "stop_loss" in c and float(c["stop_loss"]) > cur_px:
                stop_4 = float(c["stop_loss"])
            else:
                stop_4 = round(pivot_trigger * (1.0 - self.stop_loss_pct), 2)
            be_lock_px = float(c.get("breakeven_lock") or round(pivot_trigger * (1.0 + self.breakeven_trigger_pct), 2))
            shares = int(self.slot_capital // pivot_trigger) if pivot_trigger > 0 else 0
            account.pending_triggers.append(
                self._build_gtt_order(
                    c, today_str, pivot_trigger, target_12, stop_4, be_lock_px, shares,
                    default_pattern="BENCHMARK_SNIPER", default_readiness="COILING",
                )
            )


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
            if cur_px <= 0:
                df = _get_cached_history(ticker, "5d")
                if not df.empty:
                    df.columns = [str(c).title() for c in df.columns]
                    cur_px = float(df["Close"].iloc[-1])
                    open_px = float(df["Open"].iloc[-1]) if "Open" in df.columns else 0.0
                    high_px = float(df["High"].iloc[-1])
                    low_px = float(df["Low"].iloc[-1]) if "Low" in df.columns else cur_px
                else:
                    cur_px = pos.entry_price
                    high_px = pos.entry_price
                    low_px = pos.entry_price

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


class SuperchargedMonthlySwingStrategy(BaseStrategy):
    """
    Track 9: Active 1-to-2 Month Swing Engine [25.6% CAGR]
    4 Slots (₹5k each on ₹20k corpus). 15-45 day holding period, Day 21 Stagnation Cutoff (< +3% gain),
    and Daily 20-EMA trailing stop. Audited +25.59% 5Y CAGR, 32 trades/year.
    """
    track_id: int = 9
    key: str = "track_monthly_swing"
    name: str = "Track 9: Active 1-to-2 Month Swing Engine [25.6% CAGR]"
    description: str = (
        "4 Slots (₹5,000 each). 15-45 day holding period, Day 21 Stagnation Cutoff (< +3% gain), "
        "and Daily 20-EMA trailing stop. Audited +25.59% 5Y CAGR, 32 trades/year."
    )
    is_silent: bool = False
    max_slots: int = 4
    slot_capital: float = 5000.0
    stop_loss_pct: float = 0.07
    target_pct: float = 999.0
    enable_velocity_kill: bool = False
    max_holding_days: int = 60

    # Empirical Upgrades (EDA: 35.3% CAGR with Composite RS + Breadth >= 45%)
    prioritize_by_composite_rs: bool = True
    stale_expiry_days: int = 5
    min_breadth_gate: float = 45.0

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
        if self.shortlist_mode == "eda":
            # Track 9 DNA: Sustained Stage-2 Accumulation Swing (moderate extension 5-25%, strong volume asymmetry, non-spike RVOL)
            swing_pool = [
                r for r in all_candidates
                if 5.0 <= float(r.get("dist_ema200_pct", 0.0)) <= 25.0
                and float(r.get("vol_asym_20", 1.0)) >= 1.7
                and float(r.get("rvol", 1.0)) < 2.5
                and float(r.get("clv", 0.5)) >= 0.50
            ]
            swing_pool.sort(
                key=lambda x: (
                    float(x.get("vol_asym_20", 1.0)) * 3.0
                    + float(x.get("composite_rs", 0.0)) * 0.6
                    + (8.0 if x.get("sector_status") == "LEADING" else 0.0)
                ),
                reverse=True,
            )
            chosen = self._prepare_shortlist_pool(
                account,
                swing_pool if swing_pool else all_candidates,
                fallback_pool=all_candidates,
                preserve_order=bool(swing_pool),
            )
        else:
            chosen = self._prepare_shortlist_pool(account, all_candidates, legacy_limit=self.max_slots)

        for a in chosen:
            cur_px = float(a.get("current_price") or 0.0)
            pivot_trigger = float(a.get("pivot_buy_stop") or (cur_px * 1.002))
            stop_px = round(pivot_trigger * (1.0 - self.stop_loss_pct), 2)
            shares = int(self.slot_capital // pivot_trigger) if pivot_trigger > 0 else 0
            account.pending_triggers.append(
                self._build_gtt_order(
                    a, today_str, pivot_trigger, round(pivot_trigger * 10.0, 2), stop_px,
                    round(pivot_trigger * 1.03, 2), shares,
                    default_pattern="MONTHLY_POSITION_SWING", default_readiness="SWING_ROTATION",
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
        for pos in account.positions:
            ticker = pos.ticker
            quote = fetch_live_quote(ticker)
            cur_px = float(quote.get("price") or 0.0)
            open_px = float(quote.get("open") or 0.0)
            high_px = float(quote.get("day_high") or quote.get("high") or cur_px)
            low_px = float(quote.get("day_low") or quote.get("low") or cur_px)
            if cur_px <= 0:
                df = _get_cached_history(ticker, "5d")
                if not df.empty:
                    df.columns = [str(c).title() for c in df.columns]
                    cur_px = float(df["Close"].iloc[-1])
                    open_px = float(df["Open"].iloc[-1]) if "Open" in df.columns else 0.0
                    high_px = float(df["High"].iloc[-1])
                    low_px = float(df["Low"].iloc[-1]) if "Low" in df.columns else cur_px
                else:
                    cur_px = pos.entry_price
                    high_px = pos.entry_price
                    low_px = pos.entry_price

            pos.update_quote(cur_px, high_px, low_px, today)
            gain_pct = (cur_px / pos.entry_price - 1.0) * 100.0 if pos.entry_price > 0 else 0.0

            # 1. Hard Stop (including overnight gap-down fill realism)
            is_closed, exit_reason, exit_px = pos.check_stop_breach(
                low_px=low_px,
                cur_px=cur_px,
                open_px=open_px,
                slippage_pct=self.slippage_pct,
                base_stop_label="HARD_STOP_LOSS_HIT (-7% Floor)",
            )
            # 2. Day 21 Stagnation Cutoff (< +3% gain)
            if not is_closed and pos.days_held >= 21 and gain_pct < 3.0:
                is_closed = True
                exit_reason = "DAY21_STAGNATION_CUTOFF (Dead Money < +3%)"
                exit_px = round(cur_px * (1.0 - self.slippage_pct), 2)
            # 3. Daily 20-EMA Trail (evaluated near daily close >= 15:15 IST to avoid morning shakeouts)
            elif not is_closed and pos.days_held >= 5 and gain_pct >= 3.0 and (get_ist_now().time() >= dtime(15, 15) or today < get_ist_now().date()):
                df_hist = _get_live_history_series(ticker, "6mo", cur_px, today)
                if not df_hist.empty and len(df_hist) >= 25:
                    ema20 = float(df_hist["Close"].ewm(span=20, adjust=False).mean().iloc[-1])
                    if cur_px < ema20:
                        is_closed = True
                        exit_reason = "DAILY_20EMA_TRAIL (Swing Trend Exit)"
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


# ==============================================================================
# GROUP C CHALLENGER TRACKS (22-TRACK SYSTEM: PART-A DNA, HYGIENE & DAY-10 CUT)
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


class DNAMonthlySwingStrategy(SuperchargedMonthlySwingStrategy):
    """
    Track 12: Tech C DNA Monthly Swing [21.1% CAGR | 38.8% WR | Silent]
    Applies Part-A DNA mid-smallcap shortlist + Dip/Runaway GTT hygiene to the 4-slot 20-EMA swing engine.
    """
    track_id: int = 23
    key: str = "track_c_dna_monthly"
    name: str = "Track 12 (Tech C): DNA Monthly Swing [21.1% CAGR | Silent]"
    description: str = (
        "[Tech C - Part-A DNA Monthly Swing | Muted] ₹2-75 Cr/day high-RS swing leaders with Dip/Runaway GTT hygiene, "
        "Day-21 stagnation filter, and Daily 20-EMA trailing stop."
    )
    is_silent: bool = True
    shortlist_mode: str = "dna"
    enable_dip_kill: bool = True
    enable_runaway_kill: bool = True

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
        dna_pool = _select_dna_candidates(all_candidates, include_ep=False, min_dist_200=15.0)
        chosen = self._prepare_shortlist_pool(
            account,
            dna_pool if dna_pool else all_candidates,
            fallback_pool=all_candidates,
            preserve_order=bool(dna_pool),
        )
        for a in chosen:
            cur_px = float(a.get("current_price") or 0.0)
            pivot_trigger = float(a.get("pivot_buy_stop") or (cur_px * 1.002))
            stop_px = round(pivot_trigger * (1.0 - self.stop_loss_pct), 2)
            shares = int(self.slot_capital // pivot_trigger) if pivot_trigger > 0 else 0
            account.pending_triggers.append(
                self._build_gtt_order(
                    a, today_str, pivot_trigger, round(pivot_trigger * 10.0, 2), stop_px,
                    round(pivot_trigger * 1.03, 2), shares,
                    default_pattern="DNA_MONTHLY_SWING", default_readiness="SWING_ROTATION",
                )
            )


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


# ==============================================================================
# PHASE 7 SHADOW CHALLENGER TRACKS (S2+R1 BHAVCOPY SHORTLIST + G4/G7 REGIME)
# ==============================================================================

class BasePhase7DeliveryStrategy(BaseStrategy):
    """
    Phase 7 Empirical Shadow Strategy Base (S2 + R1 Real NSE Bhavcopy Shortlist):
      - Shortlist: True Stage-2 Clean Breakouts + Episodic Pivots sorted by R1 `s2_bal_score`.
      - Entry (`late_9`): Confirms near daily close (>= 15:10 IST) when high >= pivot,
        close >= pivot, CLV >= 0.60, and daily move <= +9.0%.
      - Risk: Initial floor `fill_price - 2.5 * atr14` (7% fallback), realized equity compounding.
      - Bear Defense: Exits on Daily 10-EMA close breach if G4 (`Not_DeepBear`) flips False after 3 days.
    """
    is_silent: bool = True
    shortlist_mode: str = "phase7"
    regime_mode: str = "G4"
    tier_weights: Optional[tuple[float, ...]] = None
    trail_mode: str = "e20"
    max_slots: int = 3
    slot_capital: float = 6666.67
    stop_loss_pct: float = 0.07
    target_pct: float = 999.0
    slippage_pct: float = 0.0020
    enable_velocity_kill: bool = False
    max_holding_days: int = 999
    min_entry_clv: float = 0.60
    max_late_day_chg_pct: float = 9.0

    def __init__(self, legacy_mode: bool = False):
        super().__init__(legacy_mode=legacy_mode)
        self.shortlist_mode = "phase7"
        self.is_silent = True
        self.min_breadth_gate = 0.0
        self.stale_expiry_days = 1
        self.min_entry_clv = 0.60
        self.slippage_pct = 0.0020

    def get_slot_allocation(self, rank_idx: int, active_slots: int, total_capital: float) -> float:
        if self.tier_weights:
            weight = self.tier_weights[min(active_slots, len(self.tier_weights) - 1)]
            return round(total_capital * weight, 2)
        return round(total_capital / max(1, self.max_slots), 2)

    @staticmethod
    def _resolve_phase7_regime(force_market_open: bool = False) -> Dict[str, Any]:
        """Resolve G4/G7 macro regime via pre_screen breadth or cached latest_scan.json."""
        if force_market_open:
            return {"regime_state": "BULL", "g4_not_deep_bear": True, "g7_no_stealth_warn": True}
        try:
            import json as _json
            import os as _os
            from engine.screener import pre_screen
            from analysis.macro import compute_phase7_regime

            b50 = getattr(pre_screen, "last_breadth_pct", None)
            b200 = getattr(pre_screen, "last_breadth_200_pct", None)
            if b50 is None or b200 is None:
                scan_file = _os.path.join(
                    _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))),
                    "data", "latest_scan.json",
                )
                if _os.path.exists(scan_file):
                    with open(scan_file, "r", encoding="utf-8") as f:
                        scan = _json.load(f)
                    if b50 is None:
                        b50 = scan.get("market_breadth_pct", 50.0)
                    if b200 is None:
                        b200 = scan.get("market_breadth_200_pct", 50.0)
            return compute_phase7_regime(
                breadth_50_pct=float(b50 if b50 is not None else 50.0),
                breadth_200_pct=float(b200 if b200 is not None else 50.0),
            )
        except Exception:
            return {"regime_state": "BULL", "g4_not_deep_bear": True, "g7_no_stealth_warn": True}

    def _effective_max_slots(self, regime: Dict[str, Any]) -> int:
        g4_ok = bool(regime.get("g4_not_deep_bear", True))
        g7_ok = bool(regime.get("g7_no_stealth_warn", True))
        if not g4_ok:
            return 0
        if self.regime_mode == "HYB_320":
            return self.max_slots if g7_ok else max(1, self.max_slots - 1)
        return self.max_slots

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
        s2_pool = [
            r for r in all_candidates
            if r.get("is_s2_shortlist") or r.get("is_s2_clean_brk") or r.get("is_s2_ep")
        ]
        src_pool = sorted(
            s2_pool if s2_pool else all_candidates,
            key=lambda x: (
                float(x.get("s2_bal_score", 0.0)),
                float(x.get("inst_footprint", 0.0)),
                float(x.get("composite_rs", 0.0)),
            ),
            reverse=True,
        )
        chosen = self._prepare_shortlist_pool(
            account,
            src_pool,
            fallback_pool=all_candidates,
            legacy_limit=15,
            preserve_order=True,
        )
        for rank_idx, a in enumerate(chosen):
            cur_px = float(a.get("current_price") or a.get("price") or 0.0)
            cur_high = float(a.get("cur_high") or 0.0)
            if cur_high > 0:
                pivot_trigger = round(round((cur_high * 1.002) / 0.05) * 0.05, 2)
            else:
                pivot_trigger = float(a.get("pivot_buy_stop") or round(cur_px * 1.002, 2))
            atr14 = float(a.get("atr14") or 0.0)
            stop_px = (
                round(pivot_trigger - 2.5 * atr14, 2)
                if atr14 > 0
                else round(pivot_trigger * (1.0 - self.stop_loss_pct), 2)
            )
            alloc_amt = self.get_slot_allocation(rank_idx, rank_idx, account.get_effective_capital())
            shares = int(alloc_amt // pivot_trigger) if pivot_trigger > 0 else 0
            order = self._build_gtt_order(
                a, today_str, pivot_trigger, round(pivot_trigger * 10.0, 2), stop_px,
                round(pivot_trigger * 1.25, 2), shares,
                default_pattern="PHASE7_S2_BREAKOUT", default_readiness="LATE9_CONFIRM",
                status="PENDING_LATE9_CONFIRM",
            )
            order.atr14 = atr14
            order.s2_bal_score = float(a.get("s2_bal_score") or 0.0)
            account.pending_triggers.append(order)

    def audit_pending(
        self,
        account: PortfolioAccount,
        today_str: str,
        today: date,
        force_market_open: bool = False,
        alert_callback: Optional[Callable[..., Any]] = None,
    ) -> None:
        now = get_ist_now()
        can_eval_late = force_market_open or (now.time() >= dtime(15, 10))
        regime = self._resolve_phase7_regime(force_market_open=force_market_open)
        active_max_slots = self._effective_max_slots(regime)

        still_pending: List[GTTOrder] = []
        ordered_pending = sorted(
            account.pending_triggers,
            key=lambda x: (float(getattr(x, "s2_bal_score", 0.0)), float(getattr(x, "composite_rs", 0.0))),
            reverse=True,
        )

        for pending in ordered_pending:
            ticker = pending.ticker
            trigger_px = float(pending.pivot_trigger)
            scan_px = float(pending.scan_price or trigger_px)
            shortlist_d = pending.shortlist_date or pending.log_date or today_str

            if self.stale_expiry_days > 0 and not force_market_open and shortlist_d:
                try:
                    if count_trading_days(shortlist_d, today) > self.stale_expiry_days:
                        continue
                except Exception:
                    pass

            can_exec, fill_ts = can_trigger_breakout(shortlist_d, force_market_open)
            if not (can_exec and can_eval_late):
                pending.status = "AWAITING_LATE9_SESSION"
                still_pending.append(pending)
                continue

            if active_max_slots <= 0 or len(account.positions) >= active_max_slots:
                pending.status = "REGIME_CASH_SHIELD" if active_max_slots <= 0 else "PENDING_SLOT_CAPACITY"
                still_pending.append(pending)
                continue

            quote = fetch_live_quote(ticker)
            cur_px = float(quote.get("price") or 0.0)
            high_px = float(quote.get("day_high") or quote.get("high") or cur_px)
            low_px = float(quote.get("day_low") or quote.get("low") or cur_px)
            if cur_px <= 0:
                df = _get_cached_history(ticker, "5d")
                if not df.empty:
                    df.columns = [str(c).title() for c in df.columns]
                    cur_px = float(df["Close"].iloc[-1])
                    high_px = float(df["High"].iloc[-1])
                    low_px = float(df["Low"].iloc[-1]) if "Low" in df.columns else cur_px

            if cur_px <= 0 or high_px < trigger_px or cur_px < trigger_px:
                still_pending.append(pending)
                continue

            clv_d = (cur_px - low_px) / (high_px - low_px) if high_px > low_px else 0.65
            day_chg_pct = ((cur_px / scan_px) - 1.0) * 100.0 if scan_px > 0 else 0.0
            if clv_d < self.min_entry_clv or day_chg_pct > self.max_late_day_chg_pct:
                pending.status = "FAILED_LATE9_QUALITY"
                still_pending.append(pending)
                continue

            fill_price = round(cur_px * (1.0 + self.slippage_pct), 2)
            cash_free = account.get_free_cash()
            active_cnt = len(account.positions)
            eff_capital = account.get_effective_capital()
            slot_budget = min(self.get_slot_allocation(active_cnt, active_cnt, eff_capital), cash_free)
            shares = int(slot_budget // fill_price)
            min_budget = max(500.0, account.capital * 0.05)
            if shares <= 0 or slot_budget < min_budget:
                pending.status = "PENDING_SLOT_CAPACITY"
                still_pending.append(pending)
                continue

            atr14 = float(getattr(pending, "atr14", 0.0) or 0.0)
            stop_px = (
                round(fill_price - 2.5 * atr14, 2)
                if atr14 > 0
                else round(fill_price * (1.0 - self.stop_loss_pct), 2)
            )
            account.positions.append(
                Position(
                    ticker=ticker,
                    name=pending.name,
                    shortlist_date=shortlist_d,
                    fill_date=fill_ts,
                    entry_date=fill_ts[:10],
                    entry_price=fill_price,
                    current_price=cur_px,
                    target_price=round(fill_price * 10.0, 2),
                    stop_loss=stop_px,
                    breakeven_lock=round(fill_price * 1.25, 2),
                    shares=shares,
                    allocated_rupees=round(shares * fill_price, 2),
                    pattern=pending.pattern or "PHASE7_S2_LATE9",
                    sector=pending.sector or "General",
                    status="TRIGGERED_ACTIVE",
                    days_held=0,
                )
            )

        account.pending_triggers = still_pending

    def audit_open_positions(
        self,
        account: PortfolioAccount,
        today_str: str,
        today: date,
        alert_callback: Optional[Callable[..., Any]] = None,
    ) -> None:
        regime = self._resolve_phase7_regime(force_market_open=False)
        is_deep_bear = not bool(regime.get("g4_not_deep_bear", True))
        near_close = (get_ist_now().time() >= dtime(15, 15)) or (today < get_ist_now().date())

        still_open: List[Position] = []
        for pos in account.positions:
            ticker = pos.ticker
            quote = fetch_live_quote(ticker)
            cur_px = float(quote.get("price") or 0.0)
            high_px = float(quote.get("day_high") or quote.get("high") or cur_px)
            low_px = float(quote.get("day_low") or quote.get("low") or cur_px)
            if cur_px <= 0:
                df = _get_cached_history(ticker, "5d")
                if not df.empty:
                    df.columns = [str(c).title() for c in df.columns]
                    cur_px = float(df["Close"].iloc[-1])
                    high_px = float(df["High"].iloc[-1])
                    low_px = float(df["Low"].iloc[-1]) if "Low" in df.columns else cur_px
                else:
                    cur_px = pos.entry_price
                    high_px = pos.entry_price
                    low_px = pos.entry_price

            pos.update_quote(cur_px, high_px, low_px, today)
            gain = (cur_px / pos.entry_price - 1.0) if pos.entry_price > 0 else 0.0
            if gain >= 0.25:
                pos.runway_unlocked = True

            do_exit = False
            exit_reason = ""
            if near_close:
                if cur_px <= pos.stop_loss:
                    do_exit = True
                    exit_reason = "ATR_STOP_LOSS_HIT (2.5x ATR)"
                else:
                    df_hist = _get_live_history_series(ticker, "6mo", cur_px, today)
                    if not df_hist.empty and "Close" in df_hist.columns:
                        close_s = df_hist["Close"]
                        if is_deep_bear and pos.days_held >= 3 and len(close_s) >= 10:
                            ema10 = float(close_s.ewm(span=10, adjust=False).mean().iloc[-1])
                            if cur_px < ema10:
                                do_exit = True
                                exit_reason = "BEAR_DEFENSE_10EMA_EXIT (G4 Deep Bear)"
                        if not do_exit and self.trail_mode == "runway_e50_25":
                            if pos.runway_unlocked and len(close_s) >= 50:
                                ema50 = float(close_s.ewm(span=50, adjust=False).mean().iloc[-1])
                                if cur_px < ema50:
                                    do_exit = True
                                    exit_reason = "RUNWAY_50EMA_TRAIL (+25% Unlocked)"
                            elif not pos.runway_unlocked and pos.days_held >= 5 and len(close_s) >= 20:
                                ema20 = float(close_s.ewm(span=20, adjust=False).mean().iloc[-1])
                                if cur_px < ema20:
                                    do_exit = True
                                    exit_reason = "DAILY_20EMA_TRAIL"
                        elif not do_exit and self.trail_mode == "e20":
                            if pos.days_held >= 5 and len(close_s) >= 20:
                                ema20 = float(close_s.ewm(span=20, adjust=False).mean().iloc[-1])
                                if cur_px < ema20:
                                    do_exit = True
                                    exit_reason = "DAILY_20EMA_TRAIL"

            if do_exit:
                exit_px = round(cur_px * (1.0 - self.slippage_pct), 2)
                closed_d = pos.close(exit_px, exit_reason, exit_date=today_str)
                account.closed_trades.append(closed_d)
            else:
                still_open.append(pos)

        account.positions = still_open


class Phase7EX1Strategy(BasePhase7DeliveryStrategy):
    """
    Track 14 (Phase 7 EX1): S2+R1 Bhavcopy Shortlist + G4 Regime + Late-9 Confirm + Daily 20-EMA [42.8% CAGR | Silent]
    """
    track_id: int = 25
    key: str = "phase7_ex1_20ema_3slot"
    name: str = "Track 14 (Phase 7 EX1): S2+R1 G4 20-EMA (3S) [42.8% CAGR | Silent]"
    description: str = (
        "[Phase 7 EX1 - Real Bhavcopy S2+R1 | Muted] G4 Macro Gate (3/0 slots), Late-9 Breakout Confirm "
        "(CLV>=0.60, <=+9% chg), 2.5x ATR Stop & Daily 20-EMA Trail (10-EMA Bear Defense)."
    )
    regime_mode: str = "G4"
    tier_weights: Optional[tuple[float, ...]] = None
    trail_mode: str = "e20"


class Phase7EX8Strategy(BasePhase7DeliveryStrategy):
    """
    Track 15 (Phase 7 EX8): S2+R1 Bhavcopy + G4/G7 Hybrid (3/2/0) + Tiered (45/33/22) + 50-EMA Runway [Silent]
    """
    track_id: int = 26
    key: str = "phase7_ex8_hyb_tier_50ema"
    name: str = "Track 15 (Phase 7 EX8): S2+R1 Hyb Tiered 50-EMA [37.4% CAGR | Silent]"
    description: str = (
        "[Phase 7 EX8 - Highest Risk-Adjusted Phase 7 | Muted] Hybrid G4+G7 Regime (3/2/0 slots), "
        "45/33/22% Conviction Tiers, Late-9 Confirm & 20-EMA -> 50-EMA Runway Unlock at +25%."
    )
    regime_mode: str = "HYB_320"
    tier_weights: Optional[tuple[float, ...]] = (0.45, 0.33, 0.22)
    trail_mode: str = "runway_e50_25"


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

