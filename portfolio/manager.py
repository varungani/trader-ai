"""
TraderAI - Portfolio Manager
Local JSON portfolio + optional Kotak Neo sync (read-only).
"""
from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PORTFOLIO_PATH, SECTOR_MAP, TICKER_TO_SECTOR

logger = logging.getLogger(__name__)


def _empty_portfolio() -> dict:
    return {
        "updated_at": datetime.now().isoformat(),
        "source": "local",
        "cash": 0.0,
        "corpus": 20000.0,
        "realized_pnl": 0.0,
        "active_track": "phase7_ex1_3slot",
        "holdings": [],
        "closed_trades": [],
    }


def load_portfolio() -> dict:
    """Load portfolio from disk; create empty file if missing."""
    os.makedirs(os.path.dirname(PORTFOLIO_PATH), exist_ok=True)
    if not os.path.exists(PORTFOLIO_PATH):
        data = _empty_portfolio()
        save_portfolio(data)
        return data
    try:
        with open(PORTFOLIO_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        logger.error(f"Failed to load portfolio: {e}")
        return _empty_portfolio()


def save_portfolio(data: dict) -> None:
    """Persist portfolio JSON."""
    os.makedirs(os.path.dirname(PORTFOLIO_PATH), exist_ok=True)
    data["updated_at"] = datetime.now().isoformat()
    with open(PORTFOLIO_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def upsert_holding(
    ticker: str,
    quantity: int,
    avg_price: float,
    current_price: Optional[float] = None,
    timeframe: str = "short_term",
    purchase_date: Optional[str] = None,
    stop_loss: Optional[float] = None,
    strategy_track: Optional[str] = None,
    highest_since_entry: Optional[float] = None,
) -> dict:
    """Add or update a local holding with timeframe bucket, purchase date, and stop loss."""
    data = load_portfolio()
    holdings = data.get("holdings", [])
    cur_px = current_price if current_price is not None else avg_price
    pnl = round((cur_px - avg_price) * quantity, 2)
    pnl_pct = round(((cur_px - avg_price) / avg_price * 100), 2) if avg_price else 0.0
    default_sl = round(avg_price * 0.93, 2) if avg_price else 0.0
    track_key = strategy_track or data.get("active_track") or "phase7_ex1_3slot"
    peak_px = max(float(avg_price or 0.0), float(cur_px or 0.0), float(highest_since_entry or 0.0))

    found = False
    for h in holdings:
        if h["symbol"] == ticker:
            h["quantity"] = quantity
            h["avg_price"] = avg_price
            h["current_price"] = cur_px
            h["market_value"] = round(cur_px * quantity, 2)
            h["pnl"] = pnl
            h["pnl_percent"] = pnl_pct
            if timeframe:
                h["timeframe"] = timeframe
            if purchase_date:
                h["purchase_date"] = purchase_date
            if stop_loss is not None and stop_loss > 0:
                h["stop_loss"] = round(float(stop_loss), 2)
            elif not h.get("stop_loss"):
                h["stop_loss"] = default_sl
            h["highest_since_entry"] = max(float(h.get("highest_since_entry") or 0.0), peak_px)
            if strategy_track:
                h["strategy_track"] = strategy_track
            found = True
            break
    if not found:
        holdings.append(
            {
                "symbol": ticker,
                "quantity": quantity,
                "avg_price": avg_price,
                "current_price": cur_px,
                "market_value": round(cur_px * quantity, 2),
                "pnl": pnl,
                "pnl_percent": pnl_pct,
                "timeframe": timeframe or "short_term",
                "purchase_date": purchase_date or datetime.now().strftime("%Y-%m-%d"),
                "stop_loss": round(float(stop_loss), 2) if (stop_loss is not None and stop_loss > 0) else default_sl,
                "highest_since_entry": peak_px,
                "strategy_track": track_key,
                "exchange": "NSE",
                "sector": TICKER_TO_SECTOR.get(ticker, "Unknown"),
            }
        )
    data["holdings"] = holdings
    data["source"] = data.get("source", "local")
    save_portfolio(data)
    return data


def update_portfolio_settings(
    corpus: Optional[float] = None,
    active_track: Optional[str] = None,
    realized_pnl: Optional[float] = None,
) -> dict:
    """Update real-money tracking settings (total added capital, active strategy track, realized P&L)."""
    data = load_portfolio()
    if corpus is not None:
        data["corpus"] = round(float(corpus), 2)
    if active_track is not None:
        data["active_track"] = str(active_track)
    if realized_pnl is not None:
        data["realized_pnl"] = round(float(realized_pnl), 2)
    save_portfolio(data)
    return data


def record_manual_exit(ticker: str, exit_price: float, exit_date: Optional[str] = None) -> dict:
    """Close a manual holding, deduct estimated statutory delivery friction, and book realized P&L."""
    from data.costs import compute_indian_delivery_costs

    data = load_portfolio()
    holdings = data.get("holdings", [])
    target = next((h for h in holdings if h.get("symbol") == ticker), None)
    if not target:
        return data

    qty = int(target.get("quantity") or 0)
    avg_px = float(target.get("avg_price") or 0.0)
    costs = compute_indian_delivery_costs(buy_price=avg_px, sell_price=float(exit_price), quantity=max(1, qty))
    net_pnl = round((float(exit_price) - avg_px) * qty - costs.total_friction_rupees, 2)
    net_pct = round(net_pnl / (avg_px * qty) * 100.0, 2) if (avg_px > 0 and qty > 0) else 0.0

    closed = data.setdefault("closed_trades", [])
    closed.append({
        "symbol": ticker,
        "quantity": qty,
        "entry_price": avg_px,
        "exit_price": round(float(exit_price), 2),
        "entry_date": target.get("purchase_date", ""),
        "exit_date": exit_date or datetime.now().strftime("%Y-%m-%d"),
        "net_pnl_inr": net_pnl,
        "net_pnl_pct": net_pct,
        "friction_inr": round(costs.total_friction_rupees, 2),
    })
    data["realized_pnl"] = round(float(data.get("realized_pnl") or 0.0) + net_pnl, 2)
    data["holdings"] = [h for h in holdings if h.get("symbol") != ticker]
    save_portfolio(data)
    return data


def remove_holding(ticker: str) -> dict:
    data = load_portfolio()
    data["holdings"] = [h for h in data.get("holdings", []) if h["symbol"] != ticker]
    save_portfolio(data)
    return data


def sync_from_kotak(totp: Optional[str] = None, prompt: bool = False) -> dict:
    """
    Connect to Kotak Neo (read-only) and replace local holdings with broker holdings.
    Preserves any existing timeframe bucket classifications previously set by user.
    """
    from data.broker import connect_broker, get_broker_portfolio_summary, is_configured

    if not is_configured():
        return {"ok": False, "error": "Kotak credentials missing in .env"}

    if not connect_broker(totp=totp, prompt=prompt):
        return {"ok": False, "error": "Broker login failed (check TOTP / credentials)"}

    # Preserve user's custom timeframe assignments for existing holdings
    existing_tfs = {
        h.get("symbol"): h.get("timeframe")
        for h in load_portfolio().get("holdings", [])
        if h.get("timeframe")
    }

    summary = get_broker_portfolio_summary()
    holdings = summary.get("holdings") or []
    enriched = []
    for h in holdings:
        item = dict(h)
        sym = h.get("symbol", "")
        item["sector"] = TICKER_TO_SECTOR.get(sym, "Unknown")
        item["timeframe"] = existing_tfs.get(sym, "short_term")
        enriched.append(item)

    data = {
        "updated_at": datetime.now().isoformat(),
        "source": "kotak_neo",
        "cash": 0.0,
        "broker_summary": {
            "total_invested": summary.get("total_invested"),
            "total_current_value": summary.get("total_current_value"),
            "total_pnl": summary.get("total_pnl"),
            "total_pnl_percent": summary.get("total_pnl_percent"),
            "holdings_count": summary.get("holdings_count"),
        },
        "holdings": enriched,
    }
    save_portfolio(data)
    return {"ok": True, "portfolio": data}


def portfolio_summary(data: Optional[dict] = None) -> dict:
    """Compute invested value, sector mix, timeframe distribution, concentration flags."""
    data = data or load_portfolio()
    holdings = data.get("holdings") or []
    if not holdings:
        return {
            "holdings_count": 0,
            "total_invested": 0,
            "total_current_value": 0,
            "total_value": 0,
            "total_pnl": 0,
            "total_pnl_percent": 0,
            "sector_weights": {},
            "timeframe_weights": {"long_term": 0.0, "mid_term": 0.0, "short_term": 0.0},
            "timeframe_values": {"long_term": 0.0, "mid_term": 0.0, "short_term": 0.0},
            "concentration_flags": [],
        }


    invested = 0.0
    current = 0.0
    sector_value = {}
    timeframe_value = {"long_term": 0.0, "mid_term": 0.0, "short_term": 0.0}

    for h in holdings:
        qty = float(h.get("quantity") or 0)
        avg = float(h.get("avg_price") or 0)
        px = float(h.get("current_price") or avg)
        inv = avg * qty
        cur = px * qty
        invested += inv
        current += cur
        sector = h.get("sector") or TICKER_TO_SECTOR.get(h.get("symbol", ""), "Unknown")
        sector_value[sector] = sector_value.get(sector, 0) + cur
        tf = h.get("timeframe") or "short_term"
        if tf in timeframe_value:
            timeframe_value[tf] += cur
        else:
            timeframe_value["short_term"] += cur

    pnl = current - invested
    sector_weights = {
        s: round(v / current * 100, 1) for s, v in sector_value.items() if current > 0
    }
    timeframe_weights = {
        k: round(v / current * 100, 1) for k, v in timeframe_value.items() if current > 0
    }

    flags = []
    for h in holdings:
        px = float(h.get("current_price") or h.get("avg_price") or 0)
        qty = float(h.get("quantity") or 0)
        weight = (px * qty / current * 100) if current else 0
        if weight > 10:
            flags.append(f"{h.get('symbol')} is {weight:.1f}% of portfolio (>10% cap)")
    for s, w in sector_weights.items():
        if w > 30:
            flags.append(f"Sector {s} is {w:.1f}% of portfolio (>30% cap)")

    return {
        "holdings_count": len(holdings),
        "total_invested": round(invested, 2),
        "total_current_value": round(current, 2),
        "total_value": round(current, 2),
        "total_pnl": round(pnl, 2),

        "total_pnl_percent": round(pnl / invested * 100, 2) if invested else 0,
        "sector_weights": sector_weights,
        "timeframe_weights": timeframe_weights,
        "timeframe_values": {k: round(v, 2) for k, v in timeframe_value.items()},
        "concentration_flags": flags,
        "source": data.get("source", "local"),
        "updated_at": data.get("updated_at"),
        "corpus": float(data.get("corpus") or 20000.0),
        "realized_pnl": float(data.get("realized_pnl") or 0.0),
        "active_track": data.get("active_track") or "phase7_ex1_3slot",
        "closed_trades": data.get("closed_trades") or [],
        "holdings": holdings,
    }


def held_tickers() -> list[str]:
    return [h["symbol"] for h in load_portfolio().get("holdings", []) if h.get("symbol")]


TRACK_COACH_PROFILES = {
    "phase7_ex1_3slot": {
        "label": "Track 17 (Phase 7 EX1 • 3-Slot Late9 + Daily 20-EMA)",
        "max_slots": 3,
        "trail": "e20",
        "entry": "late9",
        "ratchet_trig": 0.0,
        "ratchet_lock": 0.0,
    },
    "phase7_2slot_r12": {
        "label": "Track 18 (Phase 7 R12 • 2-Slot Late9 + 10W + +12→5% Ratchet)",
        "max_slots": 2,
        "trail": "10w",
        "entry": "late9",
        "ratchet_trig": 0.12,
        "ratchet_lock": 0.05,
    },
    "ml_b40_m40_thrust_3slot": {
        "label": "Track 20 (ML Bag5 C1T • Full-EQ 3-Slot + Thrust + 20-EMA + Gold)",
        "max_slots": 3,
        "trail": "e20",
        "entry": "late9",
        "ratchet_trig": 0.0,
        "ratchet_lock": 0.0,
    },
    "ml_b40_m40_e20_3slot": {
        "label": "Track 19 (ML Bag5 G4 • Full-EQ 3-Slot + G4 + 20-EMA + Gold)",
        "max_slots": 3,
        "trail": "e20",
        "entry": "late9",
        "ratchet_trig": 0.0,
        "ratchet_lock": 0.0,
    },
}


def refresh_and_advise_portfolio(
    strategy_track: Optional[str] = None,
    refresh_quotes: bool = True,
) -> dict:
    """
    Refresh manual Demat holdings with live market quotes, compute trailing EMAs,
    evaluate HOLD / SELL / RAISE STOP actions per the active strategy rules, and
    build today's actionable Buy Checklist for any remaining free slots.
    """
    from data.market_calendar import count_trading_days, get_ist_now
    from data.market_data import fetch_live_quote
    from engine.strategies.implementations import _fetch_fresh_position_quote, _get_live_history_series

    data = load_portfolio()
    track_key = strategy_track or data.get("active_track") or "phase7_ex1_3slot"
    prof = TRACK_COACH_PROFILES.get(track_key, TRACK_COACH_PROFILES["phase7_ex1_3slot"])

    now_ist = get_ist_now()
    today = now_ist.date()
    is_friday = today.weekday() == 4

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    scan_path = os.path.join(root, "data", "latest_scan.json")
    scan_data = {}
    if os.path.exists(scan_path):
        try:
            with open(scan_path, "r", encoding="utf-8") as f:
                scan_data = json.load(f)
        except Exception:
            scan_data = {}

    p7_regime = scan_data.get("phase7_regime") or {}
    g4_ok = bool(p7_regime.get("g4_not_deep_bear", True))
    breadth_50 = float(scan_data.get("market_breadth_pct") or p7_regime.get("breadth_50_pct") or 50.0)

    holdings = data.get("holdings") or []
    holding_advisories = []
    invested_total = 0.0
    market_total = 0.0
    dirty = False

    for h in holdings:
        sym = str(h.get("symbol") or "")
        qty = int(h.get("quantity") or 0)
        avg_px = float(h.get("avg_price") or 0.0)
        p_date = str(h.get("purchase_date") or today.strftime("%Y-%m-%d"))[:10]
        cur_px = float(h.get("current_price") or avg_px)
        high_px = cur_px
        low_px = cur_px

        if refresh_quotes and sym:
            stale_q, _q, live_px, _op, hi, lo = _fetch_fresh_position_quote(sym, p_date, today)
            if not stale_q and live_px > 0:
                cur_px = live_px
                high_px = hi if hi > 0 else live_px
                low_px = lo if lo > 0 else live_px
                h["current_price"] = round(cur_px, 2)
                h["market_value"] = round(cur_px * qty, 2)
                h["pnl"] = round((cur_px - avg_px) * qty, 2)
                h["pnl_percent"] = round(((cur_px / avg_px) - 1.0) * 100.0, 2) if avg_px > 0 else 0.0
                dirty = True

        peak_px = max(float(h.get("highest_since_entry") or 0.0), avg_px, high_px, cur_px)
        if peak_px > float(h.get("highest_since_entry") or 0.0):
            h["highest_since_entry"] = round(peak_px, 2)
            dirty = True

        sl_px = float(h.get("stop_loss") or round(avg_px * 0.93, 2))
        days_held = 0
        try:
            days_held = count_trading_days(p_date, today)
        except Exception:
            pass

        ema10_val = ema20_val = w10_val = None
        if refresh_quotes and sym:
            df_hist = _get_live_history_series(sym, "1y", cur_px, today)
            if df_hist is not None and not df_hist.empty and "Close" in df_hist.columns:
                closes = df_hist["Close"].dropna()
                if len(closes) >= 10:
                    ema10_val = round(float(closes.ewm(span=10, adjust=False).mean().iloc[-1]), 2)
                if len(closes) >= 20:
                    ema20_val = round(float(closes.ewm(span=20, adjust=False).mean().iloc[-1]), 2)
                if len(closes) >= 50:
                    w_c = closes.resample("W-FRI").last().dropna()
                    if len(w_c) >= 10:
                        w10_val = round(float(w_c.ewm(span=10, adjust=False).mean().iloc[-1]), 2)

        pnl_pct = ((cur_px / avg_px) - 1.0) * 100.0 if avg_px > 0 else 0.0
        peak_gain = ((peak_px / avg_px) - 1.0) if avg_px > 0 else 0.0
        action = "🟢 HOLD (Safe)"
        reason = "Above hard stop & trailing trend."

        if cur_px <= sl_px:
            action = "🔴 SELL (Stop Hit)"
            reason = f"Price ₹{cur_px:,.2f} <= Stop ₹{sl_px:,.2f}."
        elif (not g4_ok) and days_held >= 3 and ema10_val is not None and cur_px < ema10_val:
            action = "🔴 SELL AT 15:20 (DEEP_BEAR < 10EMA)"
            reason = f"G4 regime DEEP_BEAR & close ₹{cur_px:,.2f} < 10-EMA ₹{ema10_val:,.2f}."
        elif prof["trail"] == "e20" and days_held >= 5 and ema20_val is not None and cur_px < ema20_val:
            action = "🔴 SELL AT 15:20 (< Daily 20-EMA)"
            reason = f"Day {days_held} close ₹{cur_px:,.2f} < 20-EMA ₹{ema20_val:,.2f}."
        elif prof["trail"] == "10w" and is_friday and days_held >= 7 and w10_val is not None and cur_px < w10_val:
            action = "🔴 SELL FRI CLOSE (< 10W-EMA)"
            reason = f"Friday close ₹{cur_px:,.2f} < Weekly 10W-EMA ₹{w10_val:,.2f}."
        elif prof["ratchet_trig"] > 0 and peak_gain >= prof["ratchet_trig"]:
            ratchet_sl = round(avg_px * (1.0 + prof["ratchet_lock"]), 2)
            if ratchet_sl > sl_px:
                action = f"🟠 RAISE SL TO ₹{ratchet_sl:,.2f} (+{prof['ratchet_lock']*100:.0f}%)"
                reason = f"Peak reached +{peak_gain*100:.1f}% (>= +{prof['ratchet_trig']*100:.0f}%). Lock profit GTT SL!"

        invested_total += avg_px * qty
        market_total += cur_px * qty
        holding_advisories.append({
            "symbol": sym,
            "ticker": sym.replace(".NS", ""),
            "qty": qty,
            "avg_price": round(avg_px, 2),
            "current_price": round(cur_px, 2),
            "market_value": round(cur_px * qty, 2),
            "pnl_inr": round((cur_px - avg_px) * qty, 2),
            "pnl_pct": round(pnl_pct, 2),
            "stop_loss": round(sl_px, 2),
            "ema10": ema10_val,
            "ema20": ema20_val,
            "w10_ema": w10_val,
            "days_held": days_held,
            "action": action,
            "reason": reason,
        })

    if dirty:
        save_portfolio(data)

    corpus = float(data.get("corpus") or 20000.0)
    realized_pnl = float(data.get("realized_pnl") or 0.0)
    unrealized_pnl = round(market_total - invested_total, 2)
    eff_equity = round(max(corpus, corpus + realized_pnl + unrealized_pnl), 2)
    free_cash = round(corpus + realized_pnl - invested_total, 2)
    max_slots = int(prof["max_slots"])
    free_slots = max(0, max_slots - len(holdings))
    slot_budget = round(min(max(0.0, free_cash), eff_equity / max_slots), 2) if free_slots > 0 else 0.0

    # Build today's Buy Checklist from the selected track's pending queue / Phase 7 shortlist
    from engine.dual_tracker import _load_tracker
    tracker_raw = _load_tracker()
    trk = tracker_raw.get(track_key) or {}
    raw_queue = (
        list(trk.get("pending_confirmations") or [])
        if prof["entry"] == "late9"
        else list(trk.get("pending_triggers") or [])
    )
    if prof["entry"] == "late9" and not raw_queue:
        raw_queue = list(scan_data.get("phase7_shortlist") or [])

    held_syms = {str(h.get("symbol")) for h in holdings}
    buy_checklist = []
    entry_allowed = g4_ok if prof["entry"] == "late9" else (breadth_50 >= 45.0)
    block_reason = ""
    if not entry_allowed:
        block_reason = (
            f"G4 DEEP_BEAR active (Midcap100/Breadth200)"
            if prof["entry"] == "late9"
            else f"Breadth50 {breadth_50:.1f}% < 45% Shield"
        )

    sort_key = "s2_bal_score" if prof["entry"] == "late9" else "composite_rs"
    sorted_q = sorted(raw_queue, key=lambda x: float(x.get(sort_key) or x.get("composite_rs") or 0.0), reverse=True)

    for q in sorted_q[:8]:
        sym = str(q.get("ticker") or "")
        if not sym or sym in held_syms:
            continue
        trig = float(q.get("pivot_trigger") or q.get("pivot_buy_stop") or q.get("scan_price") or 0.0)
        scan_px = float(q.get("scan_price") or q.get("current_price") or trig)
        atr14 = float(q.get("atr14") or 0.0)
        cur_px = scan_px
        hi_px = lo_px = cur_px
        if refresh_quotes:
            qt = fetch_live_quote(sym)
            if float(qt.get("price") or 0.0) > 0 and not qt.get("is_stale"):
                cur_px = float(qt["price"])
                hi_px = float(qt.get("day_high") or qt.get("high") or cur_px)
                lo_px = float(qt.get("day_low") or qt.get("low") or cur_px)

        ref_px = cur_px if cur_px > 0 else trig
        qty_buy = int(slot_budget // ref_px) if (slot_budget > 0 and ref_px > 0) else 0
        rec_sl = (
            max(round(ref_px - 2.5 * atr14, 2), round(ref_px * 0.85, 2))
            if atr14 > 0
            else round(ref_px * 0.93, 2)
        )
        day_chg = ((cur_px / scan_px) - 1.0) * 100.0 if scan_px > 0 else 0.0
        clv = ((cur_px - lo_px) / (hi_px - lo_px)) if (hi_px > lo_px > 0) else 0.5

        if free_slots == 0:
            status = "⏸️ Slots Full"
        elif not entry_allowed:
            status = f"🛡️ {block_reason}"
        elif qty_buy <= 0:
            status = f"⏭️ > ₹{slot_budget:,.0f} Slot"
        elif prof["entry"] == "late9":
            if day_chg > 9.0:
                status = f"🚫 Extended ({day_chg:+.1f}% > +9%)"
            elif cur_px >= trig and clv >= 0.60:
                status = "🟢 READY AT 15:20 (CLV OK)"
            elif cur_px >= trig:
                status = f"🟡 Weak CLV ({clv:.2f} < 0.60)"
            else:
                status = f"⚪ Below Pivot ({((trig/cur_px)-1)*100:+.1f}%)"
        else:
            if day_chg > 2.5 and cur_px > trig * 1.025:
                status = "🚫 FOMO Gap (> +2.5%)"
            elif cur_px >= trig:
                status = "🔥 TRIGGERED"
            else:
                status = f"🎯 GTT @ ₹{trig:,.2f}"

        buy_checklist.append({
            "symbol": sym,
            "ticker": sym.replace(".NS", ""),
            "score": round(float(q.get(sort_key) or q.get("composite_rs") or 0.0), 1),
            "ltp": round(cur_px, 2),
            "pivot": round(trig, 2),
            "clv": round(clv, 2),
            "day_chg_pct": round(day_chg, 2),
            "qty": qty_buy,
            "est_cost": round(qty_buy * ref_px, 2),
            "rec_stop": rec_sl,
            "status": status,
        })

    return {
        "updated_at": now_ist.strftime("%Y-%m-%d %H:%M IST"),
        "track_key": track_key,
        "track_label": prof["label"],
        "max_slots": max_slots,
        "free_slots": free_slots,
        "corpus": round(corpus, 2),
        "realized_pnl": round(realized_pnl, 2),
        "unrealized_pnl": unrealized_pnl,
        "invested_total": round(invested_total, 2),
        "market_total": round(market_total, 2),
        "free_cash": free_cash,
        "eff_equity": eff_equity,
        "slot_budget": slot_budget,
        "g4_not_deep_bear": g4_ok,
        "regime_state": p7_regime.get("regime_state", "BULL" if g4_ok else "DEEP_BEAR"),
        "breadth_50_pct": round(breadth_50, 1),
        "entry_allowed": entry_allowed,
        "block_reason": block_reason,
        "holding_advisories": holding_advisories,
        "buy_checklist": buy_checklist,
        "closed_trades": data.get("closed_trades") or [],
    }
