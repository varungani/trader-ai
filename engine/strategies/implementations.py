"""
TraderAI Concrete Strategy Implementations
Active Core 4 Tournament Roster:
  - Track 17 (Phase 7 EX1): S2+R1 3-Slot Late9 + Daily 20-EMA [Non-ML Baseline]
  - Track 18 (Phase 7 R12): S2+R1 2-Slot Late9 + 10W EMA + +12->5% Ratchet [Non-ML 20k Fit]
  - Track 19 (ML Bag5 G4):  Full-EQ 3-Slot + G4 Shield + 20-EMA + GOLDBEES ETF
  - Track 20 (ML Bag5 C1T): Full-EQ 3-Slot + Zweig Thrust + 20-EMA + GOLDBEES ETF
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


def _fetch_fresh_position_quote(ticker: str, entry_date: str, today: date):
    """Fetch fresh intraday/EOD bar for an open position, guarding against stale cache."""
    quote = fetch_live_quote(ticker)
    cur_px = float(quote.get("price") or 0.0)
    open_px = float(quote.get("open") or 0.0)
    high_px = float(quote.get("day_high") or quote.get("high") or cur_px)
    low_px = float(quote.get("day_low") or quote.get("low") or cur_px)
    q_date = str(quote.get("quote_date") or "")[:10]
    stale_q = bool(quote.get("is_stale")) or (bool(q_date) and bool(entry_date) and q_date < str(entry_date)[:10])

    if stale_q or cur_px <= 0:
        df = fetch_stock_history(ticker, period="5d", force_live=True)
        if df is not None and not df.empty:
            import pandas as pd
            df = df.copy()
            df.columns = [str(c).title() for c in df.columns]
            last_dt = pd.Timestamp(df.index[-1]).date()
            is_fresh = (today - last_dt).days <= 5 and (not entry_date or last_dt.strftime("%Y-%m-%d") >= str(entry_date)[:10])
            if is_fresh:
                cur_px = float(df["Close"].iloc[-1])
                open_px = float(df["Open"].iloc[-1]) if "Open" in df.columns else 0.0
                high_px = float(df["High"].iloc[-1])
                low_px = float(df["Low"].iloc[-1]) if "Low" in df.columns else cur_px
                stale_q = False

    return stale_q, quote, cur_px, open_px, high_px, low_px


# ==============================================================================

# PHASE 7 S2+R1 (BHAVCOPY DELIVERY + EP) + LATE9 CLOSING CONFIRMATION TRACKS
# ==============================================================================

class Phase7BaseStrategy(BaseStrategy):
    """
    Phase 7 Bhavcopy Institutional Delivery + Episodic Pivot Strategy Base:
      - Ranks strictly by R1 Balanced Institutional Score (`s2_bal_score`).
      - Uses G4 (`Not_DeepBear`) cash shield and Deep Bear `10-EMA` exit (`days >= 3`).
      - Executes `Late9` (`>= 15:15 IST`) closing confirmation (`close >= pivot`,
        `CLV >= 0.60`, `day_chg <= +9.0%`) in `account.pending_confirmations`.
      - Uses `2.5 * ATR14` initial close stop and subclass exit trails / causal ratchets.
    """
    shortlist_mode: str = "phase7"
    is_silent: bool = True
    stop_loss_pct: float = 0.07
    target_pct: float = 999.0
    stale_expiry_days: int = 5
    min_breadth_gate: float = 0.0
    min_entry_clv: float = 0.60
    max_entry_day_chg_pct: float = 9.0
    late_confirm_time: dtime = dtime(15, 15)
    trail_mode: str = "e20"   # "e20" or "10w"
    ratchets: tuple = ()      # e.g., ((0.12, 0.05),)

    @staticmethod
    def _resolve_g4_not_deep_bear() -> bool:
        """Resolve latest G4 (`Not_DeepBear`) state from latest_scan.json; fails closed (False) if unavailable."""
        try:
            import json
            import os
            root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            scan_path = os.path.join(root, "data", "latest_scan.json")
            if os.path.exists(scan_path):
                with open(scan_path, "r", encoding="utf-8") as f:
                    p7_reg = json.load(f).get("phase7_regime") or {}
                    if "g4_not_deep_bear" in p7_reg:
                        return bool(p7_reg["g4_not_deep_bear"])
        except Exception:
            pass
        return False

    @staticmethod
    def _compute_atr_stop(ref_px: float, atr14: float, fallback_pct: float) -> float:
        if atr14 > 0:
            return max(round(ref_px - 2.5 * atr14, 2), round(ref_px * 0.85, 2))
        return round(ref_px * (1.0 - fallback_pct), 2)

    def get_slot_allocation(self, rank_idx: int, active_slots: int, total_capital: float) -> float:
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
        pool = list(tier2_radar or []) + list(tier1_picks or [])
        pool.sort(
            key=lambda x: (
                float(x.get("s2_bal_score", 0.0)),
                float(x.get("composite_rs", 0.0)),
            ),
            reverse=True,
        )
        chosen = self._prepare_shortlist_pool(
            account,
            pool,
            fallback_pool=pool,
            preserve_order=True,
        )[:15]
        if not chosen:
            return

        base_d = datetime.strptime(today_str[:10], "%Y-%m-%d").date()
        is_post_close = (not is_td) or (now_time >= dtime(15, 30))
        sched_d = get_next_trading_day(base_d)[0].strftime("%Y-%m-%d") if is_post_close else today_str

        for a in chosen:
            cur_px = float(a.get("current_price") or 0.0)
            pivot_trigger = float(a.get("pivot_buy_stop") or (cur_px * 1.002))
            if pivot_trigger <= 0:
                continue
            atr14 = float(a.get("atr14") or 0.0)
            stop_px = self._compute_atr_stop(pivot_trigger, atr14, self.stop_loss_pct)
            target_px = round(pivot_trigger * 10.0, 2)
            alloc_amt = account.get_effective_capital() / max(1, self.max_slots)
            shares = int(alloc_amt // pivot_trigger)
            if shares <= 0:
                continue
            account.pending_confirmations.append(
                self._build_gtt_order(
                    a,
                    today_str,
                    pivot_trigger,
                    target_px,
                    stop_px,
                    round(pivot_trigger * 1.05, 2),
                    shares,
                    default_pattern="STAGE2_S2_BREAKOUT",
                    default_readiness="LATE9_CONFIRM",
                    scheduled_date=sched_d,
                    status="AWAITING_LATE9_CLOSE",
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
        ordered = sorted(
            list(account.pending_confirmations),
            key=lambda x: (float(getattr(x, "s2_bal_score", 0.0)), float(getattr(x, "composite_rs", 0.0))),
            reverse=True,
        )
        still_pending: List[GTTOrder] = []
        now_ist = get_ist_now()
        g4_ok = True if force_market_open else self._resolve_g4_not_deep_bear()
        in_late_window = force_market_open or (now_ist.time() >= self.late_confirm_time)

        for pending in ordered:
            ticker = pending.ticker
            trig_px = float(pending.pivot_trigger or 0.0)
            shortlist_d = pending.shortlist_date or pending.log_date or today_str
            sched_d = pending.scheduled_date or shortlist_d

            if self.stale_expiry_days > 0 and not force_market_open and shortlist_d:
                try:
                    if count_trading_days(shortlist_d, today) > self.stale_expiry_days:
                        continue
                except Exception:
                    pass

            if not force_market_open and sched_d and today_str < sched_d:
                still_pending.append(pending)
                continue

            can_exec, fill_ts = can_trigger_breakout(shortlist_d, force_market_open)
            if not (can_exec and in_late_window):
                still_pending.append(pending)
                continue

            if not g4_ok:
                pending.status = "PENDING_G4_BEAR_SHIELD"
                still_pending.append(pending)
                continue

            quote = fetch_live_quote(ticker)
            cur_px = float(quote.get("price") or 0.0)
            high_px = float(quote.get("day_high") or quote.get("high") or cur_px)
            low_px = float(quote.get("day_low") or quote.get("low") or cur_px)
            if cur_px <= 0 or trig_px <= 0:
                still_pending.append(pending)
                continue

            # Late9 confirmation: must hold >= pivot at close check, strong CLV >= 0.60, not overextended <= +9%
            if high_px < trig_px or cur_px < trig_px:
                still_pending.append(pending)
                continue

            if high_px > low_px > 0:
                live_clv = (cur_px - low_px) / (high_px - low_px)
                if live_clv < self.min_entry_clv:
                    pending.status = "PENDING_CLV_CONFIRMATION"
                    still_pending.append(pending)
                    continue

            scan_px = float(pending.scan_price or 0.0)
            if scan_px > 0 and self.max_entry_day_chg_pct is not None:
                day_chg_pct = ((cur_px / scan_px) - 1.0) * 100.0
                if day_chg_pct > self.max_entry_day_chg_pct:
                    pending.status = "ABORTED_EXTENDED_CLOSE"
                    d_abort = pending.to_dict()
                    d_abort.update({
                        "abort_date": today_str,
                        "abort_price": cur_px,
                        "abort_reason": f"Late9 +9% day-cap exceeded ({day_chg_pct:+.1f}%)",
                    })
                    account.aborted_trades.append(d_abort)
                    continue

            can_fill, _ = account.can_fill_trade()
            if not can_fill:
                pending.status = "PENDING_SLOT_CAPACITY"
                still_pending.append(pending)
                continue

            fill_price = round(cur_px * (1.0 + self.slippage_pct), 2)
            slot_budget = min(account.get_effective_capital() / max(1, self.max_slots), account.get_free_cash())
            shares = int(slot_budget // fill_price)
            if shares <= 0:
                pending.status = "PENDING_SLOT_CAPACITY"
                still_pending.append(pending)
                continue

            atr14 = float(getattr(pending, "atr14", 0.0))
            stop_px = self._compute_atr_stop(fill_price, atr14, self.stop_loss_pct)
            target_px = round(fill_price * 10.0, 2)
            pos = Position(
                ticker=ticker,
                name=pending.name,
                shortlist_date=shortlist_d,
                fill_date=fill_ts,
                entry_date=fill_ts[:10],
                entry_price=fill_price,
                current_price=cur_px,
                target_price=target_px,
                stop_loss=stop_px,
                breakeven_lock=round(fill_price * 1.05, 2),
                shares=shares,
                allocated_rupees=round(shares * fill_price, 2),
                pattern=pending.pattern or "STAGE2_S2_BREAKOUT",
                sector=pending.sector or "General",
                status="TRIGGERED_ACTIVE",
                days_held=0,
            )
            account.positions.append(pos)

        account.pending_confirmations = still_pending

    def audit_open_positions(
        self,
        account: PortfolioAccount,
        today_str: str,
        today: date,
        alert_callback: Optional[Callable[..., Any]] = None,
    ) -> None:
        still_open = []
        now_ist = get_ist_now()
        is_close_check = (now_ist.time() >= dtime(15, 15)) or (today < now_ist.date())
        is_friday = (today.weekday() == 4)
        g4_ok = self._resolve_g4_not_deep_bear()

        for pos in account.positions:
            ticker = pos.ticker
            stale_q, _quote, cur_px, _open_px, high_px, low_px = _fetch_fresh_position_quote(
                ticker, pos.entry_date, today
            )
            if stale_q or cur_px <= 0:
                still_open.append(pos)
                continue

            pos.update_quote(cur_px, high_px, low_px, today)
            is_closed = False
            exit_reason = ""
            exit_px = round(cur_px * (1.0 - self.slippage_pct), 2)

            if is_close_check:
                # 1. Pre-ratchet close stop check (causal: strictly before updating today's ratchet)
                if cur_px <= pos.stop_loss:
                    is_closed = True
                    exit_reason = "RATCHET_PROFIT_LOCK_HIT" if pos.is_breakeven_locked else "ATR_STOP_LOSS_HIT"
                else:
                    df_hist = _get_live_history_series(ticker, "1y", cur_px, today)
                    if not df_hist.empty and "Close" in df_hist.columns:
                        closes = df_hist["Close"].dropna()
                        if (not g4_ok) and pos.days_held >= 3 and len(closes) >= 10:
                            e10 = float(closes.ewm(span=10, adjust=False).mean().iloc[-1])
                            if cur_px < e10:
                                is_closed = True
                                exit_reason = "DEEP_BEAR_EMA10_EXIT"
                        if not is_closed and self.trail_mode == "e20" and pos.days_held >= 5 and len(closes) >= 20:
                            e20 = float(closes.ewm(span=20, adjust=False).mean().iloc[-1])
                            if cur_px < e20:
                                is_closed = True
                                exit_reason = "DAILY_20EMA_TRAIL (Trend Exit)"
                        elif not is_closed and self.trail_mode == "10w" and is_friday and pos.days_held >= 7 and len(closes) >= 50:
                            w_c = closes.resample("W-FRI").last().dropna()
                            if len(w_c) >= 10:
                                w_10 = float(w_c.ewm(span=10, adjust=False).mean().iloc[-1])
                                if cur_px < w_10:
                                    is_closed = True
                                    exit_reason = "WEEKLY_10W_EMA_TRAIL (Trend Exit)"

                # 2. Causal EOD profit ratchet update for next session
                if not is_closed and self.ratchets and pos.entry_price > 0 and pos.highest_since_entry > pos.entry_price:
                    peak_gain = (pos.highest_since_entry / pos.entry_price) - 1.0
                    for trig_g, lock_g in self.ratchets:
                        if peak_gain >= trig_g:
                            new_sl = round(pos.entry_price * (1.0 + lock_g), 2)
                            if new_sl > pos.stop_loss:
                                pos.stop_loss = new_sl
                                pos.is_breakeven_locked = True

            if is_closed:
                closed_d = pos.close(exit_px, exit_reason, exit_date=today_str)
                account.closed_trades.append(closed_d)
            else:
                still_open.append(pos)

        account.positions = still_open


class Phase7EX1Strategy(Phase7BaseStrategy):
    """
    Track 17 (Phase 7 EX1): S2+R1 3-Slot Late9 + 20EMA [42.8% 10Y CAGR | Silent]
    Audited 10Y +42.8% CAGR (-41.8% DD, LOTO PF 1.92, Blind 24-26 +29.6% CAGR).
    """
    track_id: int = 28
    key: str = "phase7_ex1_3slot"
    name: str = "Track 17 (Phase 7 EX1): S2+R1 3S Late9 + 20EMA [42.8% CAGR | Silent]"
    description: str = (
        "[Phase 7 Verified Frontier | Muted] 3 Equal Slots (₹6,667 on ₹20k), Bhavcopy Delivery S2+EP "
        "ranked by R1 s2_bal_score, G4 macro shield, Late9 (15:15 IST close) entry, 2.5x ATR stop, Daily 20EMA trail."
    )
    max_slots: int = 3
    slot_capital: float = 6666.67
    trail_mode: str = "e20"
    ratchets: tuple = ()


class Phase7_10WR12Strategy(Phase7BaseStrategy):
    """
    Track 18 (Phase 7 R12): S2+R1 2-Slot Late9 + 10W +12->5% Ratchet [34.5% on ₹20k | Silent]
    Tested ₹20k 2023-26 winner: ₹20k -> ₹63,608 (+34.5% CAGR, -24.1% MaxDD, 10Y PF 2.84).
    """
    track_id: int = 29
    key: str = "phase7_2slot_r12"
    name: str = "Track 18 (Phase 7 R12): S2+R1 2S Late9 + 10W +12->5% [34.5% on 20k | Silent]"
    description: str = (
        "[Phase 7 ₹20k Champion | Muted] 2 Equal Slots (₹10,000 on ₹20k), Bhavcopy Delivery S2+EP "
        "ranked by R1 s2_bal_score, G4 macro shield, Late9 (15:15 IST close) entry, +12%->+5% profit ratchet + Weekly 10W EMA."
    )
    max_slots: int = 2
    slot_capital: float = 10000.0
    trail_mode: str = "10w"
    ratchets: tuple = ((0.12, 0.05),)


# ==============================================================================
# PHASE 10 WALK-FORWARD ML 5-SEED BAGGED SWING STRATEGIES (B40 + MON40 + GOLD)
# ==============================================================================

class MLBag5BaseStrategy(Phase7BaseStrategy):
    """
    Phase 10 / 11B 5-Seed Bagged HistGradientBoosting Swing Strategy:
      - Scores the FULL liquid NSE EQ universe (`avg_turn20 >= ₹2.0 Cr`, close in [20, 8000])
        from real Bhavcopy delivery data (fails closed if Bhavcopy coverage is missing).
      - Ranks by 50/50 cross-sectional rank of:
          * B40   (40D return ranker)
          * Mon40 (P(fwd40 >= +20% AND min_low20 > -8%) clean right-tail classifier)
      - Entry regime gate:
          * Track 19 (`use_thrust=False`): G4 (`Not_DeepBear`: Midcap100 >= 200EMA & B200 >= 40%)
          * Track 20 C1T (`use_thrust=True`): Zweig Breadth Thrust (`G4 OR (b50_chg5 >= 7% AND b50 >= 30%)`)
      - Executes a REAL `GOLDBEES.NS` (`pattern="IDLE_GOLD_SLEEVE"`) idle-cash sleeve:
          * Buys `GOLDBEES.NS` at close (`>= 15:15 IST`) with idle free cash (`>= ₹2,000`) when `GOLDBEES > EMA50`.
          * Liquidates `GOLDBEES.NS` back to cash if `GOLDBEES < EMA50` at close.
          * Trims/sells `GOLDBEES.NS` automatically to fund qualifying equity entries.
          * `IDLE_GOLD_SLEEVE` never consumes an equity slot (`max_slots == 3`).
      - Enters equities at >= 15:15 IST close confirmation (`day_chg <= +9.0%`),
        2.5x ATR14 initial close stop (-15% floor), Deep Bear 10-EMA exit (days >= 3),
        Daily 20-EMA trail (days >= 5), and optional hard max-hold swing ceiling.
    """
    GOLD_TICKER: str = "GOLDBEES.NS"
    GOLD_PATTERN: str = "IDLE_GOLD_SLEEVE"
    GOLD_MIN_DEPLOY_INR: float = 2000.0
    GOLD_EMA_BAND: float = 0.01          # +1% buy / -1% sell EMA50 hysteresis (Phase 12B verified)
    GOLD_MIN_HOLD_DAYS: int = 5          # Min 5 trading days before EMA50 exit or re-entry

    shortlist_mode: str = "ml_bag5"
    is_silent: bool = True
    max_slots: int = 3
    slot_capital: float = 6666.67
    stale_expiry_days: int = 3
    max_entry_day_chg_pct: float = 9.0
    slippage_pct: float = 0.0020
    trail_mode: str = "e20"
    use_thrust: bool = False
    hard_max_hold_days: int = 0  # 0 = uncapped E20 trail

    @staticmethod
    def _load_latest_scan_json() -> Dict[str, Any]:
        try:
            import json
            import os
            root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            scan_path = os.path.join(root, "data", "latest_scan.json")
            if os.path.exists(scan_path):
                with open(scan_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    return data if isinstance(data, dict) else {}
        except Exception:
            pass
        return {}

    @staticmethod
    def _load_live_ml_regime_json() -> Dict[str, Any]:
        try:
            import json
            import os
            root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            p = os.path.join(root, "data", "ml_live_regime.json")
            if os.path.exists(p):
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    return data if isinstance(data, dict) else {}
        except Exception:
            pass
        return {}

    @classmethod
    def _resolve_ml_regime(cls, today_str: Optional[str] = None) -> Dict[str, Any]:
        """
        Prefer same-day `data/ml_live_regime.json` (written at >= 15:15 IST by Hawk/dual_tracker),
        falling back to `data/latest_scan.json["ml_regime"]` only when NOT stale (date >= today_str).
        Unstamped mocked dicts in unit tests are accepted hermetically.
        """
        live_reg = cls._load_live_ml_regime_json()
        if live_reg and live_reg.get("ml_status") == "OK":
            live_d = str(live_reg.get("as_of_date") or "")[:10]
            if (not today_str) or (not live_d) or (live_d >= today_str[:10]):
                return live_reg

        scan = cls._load_latest_scan_json()
        reg = scan.get("ml_regime")
        if not isinstance(reg, dict) or not reg:
            return {}

        if today_str:
            reg_d = str(reg.get("as_of_date") or scan.get("generated_at") or "")[:10]
            if len(reg_d) == 10 and reg_d[4] == "-" and reg_d < today_str[:10]:
                # Yesterday's (d-1) regime is stale — fail closed instead of lagging entries/exits by 1 day!
                logger.warning(f"ML regime stale ({reg_d} < {today_str[:10]}); failing closed.")
                return {}
        return reg

    @classmethod
    def _resolve_goldbees_signal(cls) -> Dict[str, Any]:
        sig = cls._load_latest_scan_json().get("goldbees_signal")
        if isinstance(sig, dict) and "gold_above_ema50" in sig:
            return sig
        return {"idle_asset": "LIQUIDBEES", "gold_above_ema50": False, "gold_close": 0.0, "gold_ema50": 0.0}

    def _resolve_entry_regime_ok(self, today_str: Optional[str] = None) -> bool:
        """Resolve same-day G4 (Track 19) or Zweig Breadth Thrust (Track 20 C1T); fails closed (False) if missing/stale."""
        ml_reg = self._resolve_ml_regime(today_str=today_str)
        if not self.use_thrust:
            if "g4_not_deep_bear" in ml_reg:
                return bool(ml_reg["g4_not_deep_bear"])
            return False

        if "thrust_on" in ml_reg:
            return bool(ml_reg["thrust_on"])
        if "g4_not_deep_bear" in ml_reg:
            from engine.ml_signal_engine import compute_breadth_thrust_flag
            b50 = ml_reg.get("b50_pct")
            chg5 = ml_reg.get("b50_chg5_pct")
            return compute_breadth_thrust_flag(
                bool(ml_reg["g4_not_deep_bear"]),
                float(b50) if b50 is not None else float("nan"),
                float(chg5) if chg5 is not None else float("nan"),
            )
        return False

    @classmethod
    def _get_gold_positions(cls, account: PortfolioAccount) -> List[Position]:
        return [p for p in account.positions if p.pattern == cls.GOLD_PATTERN]

    @classmethod
    def _get_equity_positions(cls, account: PortfolioAccount) -> List[Position]:
        return [p for p in account.positions if p.pattern != cls.GOLD_PATTERN]

    @classmethod
    def _total_account_equity(cls, account: PortfolioAccount) -> float:
        cash = account.get_free_cash()
        mtm = sum(
            (p.current_price if p.current_price > 0 else p.entry_price) * p.shares
            for p in account.positions
        )
        return max(0.0, round(cash + mtm, 2))

    def _sell_gold_shares(
        self,
        account: PortfolioAccount,
        shares_to_sell: int,
        cur_px: float,
        reason: str,
        today_str: str,
    ) -> float:
        """Sell full or partial GOLDBEES idle sleeve with exact friction and cash conservation."""
        import math
        from data.costs import compute_indian_delivery_costs

        gold_positions = self._get_gold_positions(account)
        if not gold_positions or shares_to_sell <= 0 or cur_px <= 0:
            return 0.0

        sold_total = 0
        exit_px = round(cur_px * (1.0 - self.slippage_pct), 2)
        remaining_to_sell = int(shares_to_sell)
        updated_positions: List[Position] = []

        for pos in account.positions:
            if pos.pattern != self.GOLD_PATTERN or remaining_to_sell <= 0:
                updated_positions.append(pos)
                continue

            sell_qty = min(remaining_to_sell, pos.shares)
            if sell_qty >= pos.shares:
                account.closed_trades.append(
                    pos.close(exit_px, reason, exit_date=today_str, is_etf=True, slippage_pct=0.0)
                )
            else:
                costs = compute_indian_delivery_costs(
                    buy_price=pos.entry_price,
                    sell_price=exit_px,
                    quantity=sell_qty,
                    slippage_pct=0.0,
                    is_etf=True,
                )
                part_pnl = round((exit_px - pos.entry_price) * sell_qty - costs.total_friction_rupees, 2)
                pos.realized_pnl_inr = round(pos.realized_pnl_inr + part_pnl, 2)
                pos.t1_friction_inr = round(pos.t1_friction_inr + costs.total_friction_rupees, 2)
                pos.shares -= sell_qty
                pos.allocated_rupees = round(pos.shares * pos.entry_price, 2)
                pos.current_price = cur_px
                pos.pnl_rupees = round((cur_px - pos.entry_price) * pos.shares, 2)
                pos.pnl_pct = round(((cur_px - pos.entry_price) / pos.entry_price) * 100.0, 2) if pos.entry_price > 0 else 0.0
                updated_positions.append(pos)
            sold_total += sell_qty
            remaining_to_sell -= sell_qty

        account.positions = updated_positions
        return float(math.floor(sold_total * exit_px * 100.0) / 100.0)

    def _fund_cash_from_gold(self, account: PortfolioAccount, target_cash: float, today_str: str) -> None:
        """Trim or liquidate IDLE_GOLD_SLEEVE so free cash can cover a qualifying equity slot."""
        import math

        free_cash = account.get_free_cash()
        if free_cash >= target_cash:
            return
        gold_positions = self._get_gold_positions(account)
        if not gold_positions:
            return

        quote = fetch_live_quote(self.GOLD_TICKER)
        gold_px = float(quote.get("price") or 0.0)
        if gold_px <= 0:
            gold_px = float(gold_positions[0].current_price or gold_positions[0].entry_price or 0.0)
        if gold_px <= 0:
            return

        shortfall = target_cash - free_cash
        est_net_per_sh = gold_px * (1.0 - self.slippage_pct) * 0.9995
        if est_net_per_sh <= 0:
            return
        total_gold_sh = sum(p.shares for p in gold_positions)
        shares_needed = min(total_gold_sh, int(math.ceil((shortfall + 25.0) / est_net_per_sh)))
        reason = "GOLD_LIQUIDATE_FOR_EQUITY_ENTRY" if shares_needed >= total_gold_sh else "GOLD_TRIM_FOR_EQUITY_ENTRY"
        self._sell_gold_shares(account, shares_needed, gold_px, reason, today_str)

    def _rebalance_gold_sleeve(self, account: PortfolioAccount, today_str: str, today: date) -> None:
        """At close check (>= 15:15 IST), hold GOLDBEES.NS with +/-1% EMA50 band & 5d min-hold hysteresis."""
        gold_positions = self._get_gold_positions(account)
        free_cash = account.get_free_cash()
        if not gold_positions and free_cash < self.GOLD_MIN_DEPLOY_INR:
            return

        quote = fetch_live_quote(self.GOLD_TICKER)
        gold_px = float(quote.get("price") or 0.0)
        if gold_px <= 0 and gold_positions:
            gold_px = float(gold_positions[0].current_price or gold_positions[0].entry_price or 0.0)
        if gold_px <= 0:
            return

        e50 = 0.0
        df_gold = _get_live_history_series(self.GOLD_TICKER, "1y", gold_px, today)
        if not df_gold.empty and "Close" in df_gold.columns:
            closes = df_gold["Close"].dropna()
            if len(closes) >= 50:
                e50 = float(closes.ewm(span=50, adjust=False).mean().iloc[-1])

        if gold_positions:
            # Gold -> Cash: require close < EMA50 * (1 - 1%) AND >= 5 trading days held
            gp = gold_positions[0]
            try:
                held_days = count_trading_days(gp.entry_date[:10], today)
            except Exception:
                held_days = int(gp.days_held or 0)
            below_band = (gold_px < e50 * (1.0 - self.GOLD_EMA_BAND)) if e50 > 0 else (
                not bool(self._resolve_goldbees_signal().get("gold_above_ema50", False))
            )
            if below_band and held_days >= self.GOLD_MIN_HOLD_DAYS:
                total_sh = sum(p.shares for p in gold_positions)
                self._sell_gold_shares(account, total_sh, gold_px, "GOLD_SLEEVE_EMA50_EXIT", today_str)
                return
            # Already holding gold above band (or within min-hold): top up any new idle cash >= ₹2k
            above_buy = (gold_px > e50 * (1.0 + self.GOLD_EMA_BAND)) if e50 > 0 else bool(
                self._resolve_goldbees_signal().get("gold_above_ema50", False)
            )
            if not above_buy:
                return
        else:
            # Cash -> Gold: require close > EMA50 * (1 + 1%) AND >= 5 trading days since last EMA50 exit
            above_buy = (gold_px > e50 * (1.0 + self.GOLD_EMA_BAND)) if e50 > 0 else bool(
                self._resolve_goldbees_signal().get("gold_above_ema50", False)
            )
            if not above_buy:
                return
            last_ema_exits = [
                str(t.get("exit_date") or "")[:10]
                for t in account.closed_trades
                if t.get("exit_reason") == "GOLD_SLEEVE_EMA50_EXIT" and t.get("exit_date")
            ]
            if last_ema_exits:
                try:
                    cooldown_d = count_trading_days(max(last_ema_exits), today)
                    if cooldown_d < self.GOLD_MIN_HOLD_DAYS:
                        return
                except Exception:
                    pass

        free_cash = account.get_free_cash()
        if free_cash < self.GOLD_MIN_DEPLOY_INR:
            return

        fill_px = round(gold_px * (1.0 + self.slippage_pct), 2)
        buy_shares = int(free_cash // fill_px)
        if buy_shares <= 0:
            return

        if gold_positions:
            gp = gold_positions[0]
            new_alloc = round(gp.allocated_rupees + buy_shares * fill_px, 2)
            new_shares = gp.shares + buy_shares
            gp.entry_price = round(new_alloc / new_shares, 4)
            gp.shares = new_shares
            gp.orig_shares = int(gp.orig_shares or 0) + buy_shares
            gp.allocated_rupees = new_alloc
            gp.current_price = gold_px
            gp.pnl_rupees = round((gold_px - gp.entry_price) * new_shares, 2)
            gp.pnl_pct = round(((gold_px - gp.entry_price) / gp.entry_price) * 100.0, 2) if gp.entry_price > 0 else 0.0
        else:
            account.positions.append(
                Position(
                    ticker=self.GOLD_TICKER,
                    name="GOLDBEES",
                    shortlist_date=today_str,
                    fill_date=f"{today_str} 15:20",
                    entry_date=today_str,
                    entry_price=fill_px,
                    current_price=gold_px,
                    target_price=0.0,
                    stop_loss=0.0,
                    breakeven_lock=0.0,
                    shares=buy_shares,
                    orig_shares=buy_shares,
                    allocated_rupees=round(buy_shares * fill_px, 2),
                    pattern=self.GOLD_PATTERN,
                    sector="Gold ETF",
                    status="IDLE_GOLD_ACTIVE",
                    days_held=0,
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
        ordered = sorted(
            list(account.pending_confirmations),
            key=lambda x: float(getattr(x, "s2_bal_score", 0.0)),
            reverse=True,
        )
        still_pending: List[GTTOrder] = []
        now_ist = get_ist_now()
        regime_ok = True if force_market_open else self._resolve_entry_regime_ok(today_str=today_str)
        in_late_window = force_market_open or (now_ist.time() >= self.late_confirm_time)

        for pending in ordered:
            ticker = pending.ticker
            shortlist_d = pending.shortlist_date or pending.log_date or today_str
            sched_d = pending.scheduled_date or shortlist_d

            if self.stale_expiry_days > 0 and not force_market_open and shortlist_d:
                try:
                    if count_trading_days(shortlist_d, today) > self.stale_expiry_days:
                        continue
                except Exception:
                    pass

            if not force_market_open and sched_d and today_str < sched_d:
                still_pending.append(pending)
                continue

            can_exec, fill_ts = can_trigger_breakout(shortlist_d, force_market_open)
            if not (can_exec and in_late_window):
                still_pending.append(pending)
                continue

            if not regime_ok:
                pending.status = "PENDING_THRUST_GOLD_IDLE" if self.use_thrust else "PENDING_G4_GOLD_IDLE"
                still_pending.append(pending)
                continue

            if len(self._get_equity_positions(account)) >= self.max_slots:
                pending.status = "PENDING_SLOT_CAPACITY"
                still_pending.append(pending)
                continue

            quote = fetch_live_quote(ticker)
            cur_px = float(quote.get("price") or 0.0)
            if cur_px <= 0:
                still_pending.append(pending)
                continue

            scan_px = float(pending.scan_price or 0.0)
            if scan_px > 0 and self.max_entry_day_chg_pct is not None:
                day_chg_pct = ((cur_px / scan_px) - 1.0) * 100.0
                if day_chg_pct > self.max_entry_day_chg_pct:
                    pending.status = "ABORTED_EXTENDED_CLOSE"
                    d_abort = pending.to_dict()
                    d_abort.update({
                        "abort_date": today_str,
                        "abort_price": cur_px,
                        "abort_reason": f"ML close +{self.max_entry_day_chg_pct:.0f}% day-cap exceeded ({day_chg_pct:+.1f}%)",
                    })
                    account.aborted_trades.append(d_abort)
                    continue

            fill_price = round(cur_px * (1.0 + self.slippage_pct), 2)
            # Match backtest sizing: total account equity (cash + equity MTM + gold MTM) / max_slots
            target_slot_budget = self._total_account_equity(account) / max(1, self.max_slots)
            if int(target_slot_budget // fill_price) <= 0:
                pending.status = "PENDING_SLOT_CAPACITY"
                still_pending.append(pending)
                continue
            if account.get_free_cash() < target_slot_budget:
                self._fund_cash_from_gold(account, target_slot_budget, today_str)

            slot_budget = min(target_slot_budget, account.get_free_cash())
            shares = int(slot_budget // fill_price)
            if shares <= 0:
                pending.status = "PENDING_SLOT_CAPACITY"
                still_pending.append(pending)
                continue

            atr14 = float(getattr(pending, "atr14", 0.0))
            stop_px = self._compute_atr_stop(fill_price, atr14, self.stop_loss_pct)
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
                    breakeven_lock=round(fill_price * 1.05, 2),
                    shares=shares,
                    allocated_rupees=round(shares * fill_price, 2),
                    pattern=pending.pattern or "ML_BAG5_B40_MON40",
                    sector=pending.sector or "General",
                    status="TRIGGERED_ACTIVE",
                    days_held=0,
                )
            )

        account.pending_confirmations = still_pending

    def audit_open_positions(
        self,
        account: PortfolioAccount,
        today_str: str,
        today: date,
        alert_callback: Optional[Callable[..., Any]] = None,
    ) -> None:
        still_open: List[Position] = []
        now_ist = get_ist_now()
        is_close_check = (now_ist.time() >= dtime(15, 15)) or (today < now_ist.date())
        regime_ok = self._resolve_entry_regime_ok(today_str=today_str)

        for pos in account.positions:
            stale_q, _quote, cur_px, _open_px, high_px, low_px = _fetch_fresh_position_quote(
                pos.ticker, pos.entry_date, today
            )
            if stale_q or cur_px <= 0:
                still_open.append(pos)
                continue

            pos.update_quote(cur_px, high_px, low_px, today)
            if pos.pattern == self.GOLD_PATTERN:
                still_open.append(pos)
                continue

            is_closed = False
            exit_reason = ""
            exit_px = round(cur_px * (1.0 - self.slippage_pct), 2)

            if is_close_check:
                if cur_px <= pos.stop_loss:
                    is_closed = True
                    exit_reason = "ATR_STOP_LOSS_HIT"
                elif self.hard_max_hold_days > 0 and pos.days_held >= self.hard_max_hold_days:
                    is_closed = True
                    exit_reason = f"SWING_TIME_CAP ({self.hard_max_hold_days}D)"
                else:
                    df_hist = _get_live_history_series(pos.ticker, "1y", cur_px, today)
                    if not df_hist.empty and "Close" in df_hist.columns:
                        closes = df_hist["Close"].dropna()
                        if (not regime_ok) and pos.days_held >= 3 and len(closes) >= 10:
                            e10 = float(closes.ewm(span=10, adjust=False).mean().iloc[-1])
                            if cur_px < e10:
                                is_closed = True
                                exit_reason = "BEAR_THRUST_EMA10_EXIT" if self.use_thrust else "DEEP_BEAR_EMA10_EXIT"
                        if not is_closed and pos.days_held >= 5 and len(closes) >= 20:
                            e20 = float(closes.ewm(span=20, adjust=False).mean().iloc[-1])
                            if cur_px < e20:
                                is_closed = True
                                exit_reason = "DAILY_20EMA_TRAIL (Trend Exit)"

            if is_closed:
                account.closed_trades.append(
                    pos.close(exit_px, exit_reason, exit_date=today_str, is_etf=False, slippage_pct=0.0)
                )
            else:
                still_open.append(pos)

        account.positions = still_open

        if is_close_check:
            self._rebalance_gold_sleeve(account, today_str, today)


class MLBag5E20Strategy(MLBag5BaseStrategy):
    """
    Track 19 (Phase 10 ML Full-EQ): 5-Seed B40+Mon40 3-Slot + E20 + Real GOLDBEES Sleeve [Silent]
    Scores FULL liquid NSE EQ universe (>= ₹2 Cr turnover), G4 regime gate, real GOLDBEES > EMA50 idle sleeve.
    """
    track_id: int = 30
    key: str = "ml_b40_m40_e20_3slot"
    name: str = "Track 19 (ML Bag5 Full-EQ): B40+Mon40 3S + G4 + Gold [Silent]"
    description: str = (
        "[Phase 10 Walk-Forward ML Full-EQ | Muted] 3 Equal Slots across full liquid NSE EQ (>=₹2 Cr/day), "
        "5-seed bagged HistGBDT (50% Bull40 ranker + 50% clean-monster40 classifier), G4 shield, "
        "2.5x ATR stop, 20-EMA trail, real GOLDBEES.NS > 50-EMA idle sleeve."
    )
    max_slots: int = 3
    slot_capital: float = 6666.67
    use_thrust: bool = False
    hard_max_hold_days: int = 0


class MLBag5ThrustStrategy(MLBag5BaseStrategy):
    """
    Track 20 (Phase 11B C1T): 5-Seed B40+Mon40 3-Slot + Zweig Breadth Thrust + Real GOLDBEES Sleeve [Silent]
    Replaces retired Max20D Track 20 with Phase 11B C1T (G4 OR b50_chg5 >= +7% & b50 >= 30%), no pyramid.
    """
    track_id: int = 31
    key: str = "ml_b40_m40_thrust_3slot"
    name: str = "Track 20 (ML Bag5 C1T): B40+Mon40 3S + Thrust + Gold [Silent]"
    description: str = (
        "[Phase 11B C1T Walk-Forward ML Full-EQ | Muted] 3 Equal Slots across full liquid NSE EQ (>=₹2 Cr/day), "
        "5-seed bagged HistGBDT (B40+Mon40) + Zweig Breadth Thrust (G4 OR b50_chg5 >= +7% & b50 >= 30%), "
        "2.5x ATR stop, 20-EMA trail, real GOLDBEES.NS > 50-EMA idle sleeve."
    )
    max_slots: int = 3
    slot_capital: float = 6666.67
    use_thrust: bool = True
    hard_max_hold_days: int = 0

