"""
TraderAI - Apex High-Velocity Dashboard (v4.0 • 25-Track A/B/C + Phase 7 + Quick-7.5%)
Ultra-Clean, High-Velocity Indian Momentum Recommender & Automated Paper Tracker
- Tab 1: ⚡ Apex Picks, All-Track Shortlists (Tracks 1–16) & Radar
- Tab 2: 🛡️ Automated Live Paper Tracker (25-Track Tournament & Nightly Snapshots)
- Tab 3: 💼 Demat Holdings & Sizing (Kotak Sync, Holdings Management & Dynamic Sizing)
"""
from __future__ import annotations

import glob
import json
import logging
import os
import sys
from datetime import datetime

import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config import ALLOCATION_PROFILES, MONTHLY_STOCK_BUDGET
from portfolio.manager import (
    portfolio_summary,
    upsert_holding,
    remove_holding,
    sync_from_kotak,
)
from engine.apex_engine import run_apex_scan
from engine.dual_tracker import (
    audit_and_update_dual_tracker,
    log_today_picks,
    compute_dual_summary,
)
from data.market_calendar import get_market_status
from data.broker import is_configured

logging.basicConfig(level=logging.INFO)
st.set_page_config(
    page_title="TraderAI ⚡ Apex Super-Movers",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


def format_display_date(d_str: str) -> str:
    """Format dates/timestamps into clean human-readable tags like '16 Nov', '17 Nov 09:35', or '18 Nov (Market Hours)'."""
    if not d_str:
        return "—"
    try:
        s = str(d_str).strip()
        if "15:30" in s or "Intraday" in s or "Market Hours" in s:
            dt = datetime.strptime(s[:10], "%Y-%m-%d")
            return f"{dt.strftime('%d %b')} (Market Hours)"
        elif len(s) >= 16 and " " in s:
            dt = datetime.strptime(s[:16], "%Y-%m-%d %H:%M")
            return dt.strftime("%d %b %H:%M")
        elif len(s) >= 10:
            dt = datetime.strptime(s[:10], "%Y-%m-%d")
            return dt.strftime("%d %b")
    except Exception:
        pass
    return str(d_str)


def _format_target_cell(target_px: float, ref_px: float, fallback_pct: float | None = None) -> str:
    """Format price targets cleanly, masking 10x uncapped placeholder targets as EMA Trail."""
    if ref_px > 0 and target_px >= ref_px * 4.5:
        return "♾️ EMA Trail"
    if target_px <= 0:
        return "—"
    pct = ((target_px / ref_px) - 1.0) * 100.0 if ref_px > 0 else fallback_pct
    if pct is not None:
        return f"₹{target_px:,.2f} ({pct:+.1f}%)"
    return f"₹{target_px:,.2f}"


def _format_stop_cell(stop_px: float, ref_px: float, fallback_pct: float | None = None) -> str:
    """Format stop-loss cells cleanly with dynamic percentage."""
    if stop_px <= 0:
        return "—"
    pct = ((stop_px / ref_px) - 1.0) * 100.0 if ref_px > 0 else (
        -abs(fallback_pct) if fallback_pct is not None else None
    )
    if pct is not None:
        return f"₹{stop_px:,.2f} ({pct:+.1f}%)"
    return f"₹{stop_px:,.2f}"


def _load_recent_analytics_snapshots(limit: int = 10) -> list[dict]:
    """Load recent EOD snapshot analytics archived by evening_collector."""
    snap_dir = os.path.join(ROOT, "data", "analytics", "snapshots")
    files = sorted(glob.glob(os.path.join(snap_dir, "snapshot_*.json")), reverse=True)
    rows: list[dict] = []
    for fp in files[:limit]:
        try:
            with open(fp, "r", encoding="utf-8") as f:
                snap = json.load(f)
            summary = snap.get("summary") or {}
            tracks = summary.get("tracks") or {}
            if not tracks:
                continue
            best_key, best_trk = max(
                tracks.items(),
                key=lambda kv: float(kv[1].get("total_pnl_inr", 0.0)),
            )
            total_open = sum(int(v.get("open_count", 0)) for v in tracks.values())
            total_closed = sum(int(v.get("closed_count", 0)) for v in tracks.values())
            rows.append({
                "Date": format_display_date(snap.get("snapshot_date", "")),
                "Archived": snap.get("archived_at", "—"),
                "Tracks": len(tracks),
                "Active Open (All)": total_open,
                "Closed (All)": total_closed,
                "Leader Track": best_trk.get("name", best_key),
                "Leader P&L": f"₹{float(best_trk.get('total_pnl_inr', 0.0)):+,.2f} ({float(best_trk.get('total_pnl_pct', 0.0)):+.2f}%)",
            })
        except Exception:
            continue
    return rows


# ─── Top Header & Market Status ──────────────────────────────────────────────
h_col1, h_col2 = st.columns([3, 1])
with h_col1:
    st.title("TraderAI ⚡ Apex Super-Movers")
    st.caption("High-Velocity Indian Momentum Engine • 🇮🇳 NSE Cash Delivery (CNC Only) • 25-Track Paper Tournament (₹20k Corpus)")

with h_col2:
    m_status = get_market_status()
    if m_status.get("is_open"):
        st.success(f"🟢 **{m_status['badge']}** ({m_status['detail']})")
    else:
        st.info(f"⚪ **{m_status['badge']}** ({m_status['detail']})")

# ─── Minimalist Sidebar Controls ─────────────────────────────────────────────
PROFILE_SLOTS = {
    "apex_3slot": 3,
    "apex_2slot": 2,
    "balanced": 5,
    "growth": 4,
}

with st.sidebar:
    st.header("⚡ Trading Controls")

    swing_capital = st.number_input(
        "Active Capital (INR)",
        min_value=10000.0,
        value=float(os.getenv("SWING_CORPUS", "20000")),
        step=5000.0,
        format="%.0f",
        help="Total corpus split evenly across your active slots (e.g., ₹20,000 / 2 slots = ₹10k per trade)",
    )

    profile = st.selectbox(
        "Slot Mode (Risk Profile)",
        options=["apex_3slot", "apex_2slot", "balanced", "growth"],
        format_func=lambda k: ALLOCATION_PROFILES.get(k, {}).get("label", k),
        index=0,
        help="3-Slot (₹6.67k/trade) & 2-Slot (₹10k/trade) fit ₹20k best. 4/5-Slot split smaller tickets.",
    )
    active_slots = int(
        ALLOCATION_PROFILES.get(profile, {}).get("max_open_positions")
        or PROFILE_SLOTS.get(profile, 3)
    )

    universe = st.selectbox(
        "Universe",
        options=["nifty500", "high_beta_apex", "nifty50"],
        format_func=lambda u: {
            "nifty500": "⚡ Nifty 500 (Recommended — Mid/SmallCap Rockets)",
            "high_beta_apex": "🎯 Apex Super-Movers (High-Beta Leaders)",
            "nifty50": "🏛️ Nifty 50 (Large-Cap Bluechips Only)",
        }.get(u, u.upper()),
        index=0,
    )

    refresh_option = st.selectbox(
        "Live Price & Portfolio Refresh",
        options=["5m", "1m", "15m", "off"],
        format_func=lambda x: {
            "5m": "⚡ Every 5 Minutes (Active)",
            "1m": "🚀 Every 1 Minute (Ultra-Fast)",
            "15m": "⏱️ Every 15 Minutes",
            "off": "⏸️ Manual Only",
        }.get(x, x),
        index=0,
        help="Controls automatic page refresh cadence for live MTM & triggers",
    )
    refresh_seconds = {"1m": 60, "5m": 300, "15m": 900, "off": None}.get(refresh_option)

    run_btn = st.button("⚡ Run Live Market Scan", type="primary", use_container_width=True)

    with st.expander("💼 Demat & Broker Settings", expanded=False):
        sync_broker = st.checkbox("Sync Kotak Neo on Run", value=False)
        totp = ""
        if sync_broker:
            totp = st.text_input("Kotak TOTP (if needed)", type="password")
            if not is_configured():
                st.warning("Kotak keys missing in secrets / .env")

        st.divider()
        st.caption("Manual Demat Holding Entry:")
        m_tick = st.text_input("Ticker", value="TECHM.NS")
        m_q = st.number_input("Shares", min_value=1, value=10)
        m_px = st.number_input("Avg Price", min_value=0.0, value=1700.0)
        if st.button("Save Holding", use_container_width=True):
            clean_tick = m_tick.strip().upper()
            if clean_tick:
                if not clean_tick.endswith(".NS") and not clean_tick.endswith(".BO"):
                    clean_tick = f"{clean_tick}.NS"
                upsert_holding(clean_tick, int(m_q), float(m_px), timeframe="short_term")
                st.success(f"Saved {clean_tick} to Demat holdings!")

# Emit at most one auto-refresh tag (never when "off" / Manual Only is selected)
if refresh_seconds:
    st.markdown(f'<meta http-equiv="refresh" content="{refresh_seconds}">', unsafe_allow_html=True)


# ─── Cached Apex Scanner (Prevents Blocking App Load) ────────────────────────
@st.cache_data(ttl=900, show_spinner=False)
def get_cached_apex_scan(cap: float, slots: int, radar: int, univ: str) -> dict:
    """Cache full market scans for 15 minutes across user sessions."""
    return run_apex_scan(capital=cap, top_slots=slots, radar_slots=radar, universe_preset=univ)


@st.cache_data(ttl=15, show_spinner=False)
def get_fast_tournament_summary() -> dict:
    """Cached reader for all 25 tournament track queues and live positions."""
    return compute_dual_summary()


picks: list[dict] = []

# ─── Streamlined 3-Tab Interface ─────────────────────────────────────────────
tab_picks, tab_paper, tab_portfolio = st.tabs([
    "⚡ Today's Shortlists & Action Plan",
    "🛡️ Live Paper Tracker (Automated)",
    "💼 My Demat Portfolio & Sizing",
])

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1: APEX PICKS & RADAR (EXECUTION)
# ─────────────────────────────────────────────────────────────────────────────
with tab_picks:
    if run_btn:
        if sync_broker:
            sync_res = sync_from_kotak(totp=(totp.strip() or None), prompt=False)
            if sync_res.get("ok"):
                cnt = (sync_res.get("portfolio") or {}).get("broker_summary", {}).get("holdings_count", 0)
                st.session_state["kotak_sync_status"] = ("ok", f"Kotak Neo synced ({cnt} holdings).")
            else:
                st.session_state["kotak_sync_status"] = ("err", sync_res.get("error", "Kotak sync failed"))

        with st.spinner(f"Scanning {universe.upper()} ({active_slots} slots • ₹{swing_capital:,.0f}) for institutional volume, breakouts & relative strength…"):
            res = run_apex_scan(
                capital=swing_capital,
                top_slots=active_slots,
                radar_slots=20,
                universe_preset=universe,
                force_live=True,
            )
            st.session_state["brief"] = res
            t1_picks = res.get("picks") or res.get("top_picks") or []
            t2_radar = res.get("radar_watchlist") or []
            if t1_picks or t2_radar or res.get("dna_candidates") or res.get("phase7_shortlist"):
                log_today_picks(
                    t1_picks,
                    t2_radar,
                    dna_candidates=res.get("dna_candidates"),
                    phase7_shortlist=res.get("phase7_shortlist"),
                    phase7_regime=res.get("phase7_regime"),
                )
            try:
                latest_scan_path = os.path.join(ROOT, "data", "latest_scan.json")
                with open(latest_scan_path, "w", encoding="utf-8") as f:
                    json.dump(res, f, indent=2, default=str)
            except Exception:
                pass

    kotak_status = st.session_state.pop("kotak_sync_status", None)
    if kotak_status:
        if kotak_status[0] == "ok":
            st.success(f"💼 {kotak_status[1]}")
        else:
            st.warning(f"💼 Kotak Sync: {kotak_status[1]}")

    brief = st.session_state.get("brief")
    if not brief or not (brief.get("picks") or brief.get("top_picks")):
        latest_scan_path = os.path.join(ROOT, "data", "latest_scan.json")
        if os.path.exists(latest_scan_path):
            try:
                with open(latest_scan_path, "r", encoding="utf-8") as f:
                    cached_brief = json.load(f)
                if cached_brief and (cached_brief.get("picks") or cached_brief.get("top_picks")):
                    st.session_state["brief"] = cached_brief
                    brief = cached_brief
            except Exception:
                pass

    if not brief or not (brief.get("picks") or brief.get("top_picks")):
        with st.spinner("Loading live Apex market intelligence…"):
            res = get_cached_apex_scan(swing_capital, active_slots, 20, universe)
            st.session_state["brief"] = res
            brief = res
            t1_picks = res.get("picks") or res.get("top_picks") or []
            t2_radar = res.get("radar_watchlist") or []
            if t1_picks or t2_radar or res.get("dna_candidates") or res.get("phase7_shortlist"):
                log_today_picks(
                    t1_picks,
                    t2_radar,
                    dna_candidates=res.get("dna_candidates"),
                    phase7_shortlist=res.get("phase7_shortlist"),
                    phase7_regime=res.get("phase7_regime"),
                )

    picks = brief.get("picks") or brief.get("top_picks") or []
    radar = brief.get("radar_watchlist") or []
    dna_candidates = brief.get("dna_candidates") or []
    phase7_shortlist = brief.get("phase7_shortlist") or []
    phase7_regime = brief.get("phase7_regime") or {}
    rockets = brief.get("compounder_rockets") or []
    macro = brief.get("macro") or {
        "regime": brief.get("regime", "BULLISH"),
        "is_regime_gate_cleared": brief.get("nifty_cleared", True),
    }
    leading_secs = brief.get("leading_sectors") or []

    scan_univ = str(brief.get("universe") or "nifty500")
    scan_cap = float(brief.get("capital") or swing_capital)
    scan_slots = int(brief.get("slot_count") or len(picks) or active_slots)
    scan_time = brief.get("generated_at") or "Cached Snapshot"
    st.caption(
        f"📡 **Scan Snapshot:** `{scan_univ.upper()}` • Capital `₹{scan_cap:,.0f}` • Target Slots `{scan_slots}` • "
        f"Deployed `₹{float(brief.get('total_deployed') or 0.0):,.0f}` • Generated `{scan_time}`"
    )
    if (
        (brief.get("universe") and scan_univ != universe)
        or abs(scan_cap - float(swing_capital)) >= 1.0
    ):
        st.info(
            f"ℹ️ Sidebar controls (`{universe.upper()}`, `₹{swing_capital:,.0f}`) differ from this cached scan (`{scan_univ.upper()}`, `₹{scan_cap:,.0f}`). "
            "Click **⚡ Run Live Market Scan** in the sidebar to refresh the full universe scan."
        )

    # 1. Macro Regime, Live Market Breadth & Institutional Leading Sector Banner
    b_col1, b_col2, b_col3 = st.columns([1, 1, 2])
    with b_col1:
        regime = macro.get("regime", "BULLISH")
        reg_cleared = macro.get("is_regime_gate_cleared", True)
        if reg_cleared:
            st.metric("Market Climate", f"🟢 {regime}", "NIFTY Cleared (Longs Active)")
        else:
            st.metric("Market Climate", f"🛡️ {regime}", "NIFTY < 50 SMA (Selective Alpha)")

    with b_col2:
        breadth_val = float(brief.get("market_breadth_pct") or 50.0)
        if breadth_val >= 65.0:
            st.metric("NSE500 Breadth", f"🚀 {breadth_val:.1f}%", "Supercharger Regime (≥65%)")
        elif breadth_val >= 45.0:
            st.metric("NSE500 Breadth", f"🟢 {breadth_val:.1f}%", "Healthy Breadth Gate (≥45%)")
        else:
            st.metric("NSE500 Breadth", f"🛡️ {breadth_val:.1f}%", "Cash Shield Active (<45%)", delta_color="inverse")

    with b_col3:
        if leading_secs:
            st.write("**🏆 Current Leading Institutional Sectors (Tailwind Gate):**")
            scols = st.columns(min(3, len(leading_secs)))
            for i, s in enumerate(leading_secs[:3]):
                with scols[i]:
                    st.metric(
                        f"Rank #{s.get('sector_rank', i+1)}: {s.get('sector')}",
                        f"{s.get('composite_rs', 0):+.1f}% RS",
                        f"+{s.get('bonus_points', 0):.0f} pts ({s.get('status')})",
                    )

    st.divider()

    # 2. Tier 1: Scanner Breakout Cards (Dynamically sized to sidebar Slot Mode & Corpus)
    eff_slot_budget = float(swing_capital) / max(1, active_slots)
    shown_picks = picks[:active_slots] if picks else []
    slot_display_count = len(shown_picks) if shown_picks else active_slots
    per_slot_pct = round(100.0 / max(1, active_slots), 1)
    st.subheader(f"⚡ Tier 1: Top {active_slots}-Slot Breakout Cards (~₹{eff_slot_budget:,.0f}/slot • {per_slot_pct:.0f}% Each)")
    st.caption("Raw scanner top picks dynamically sized for your selected **Slot Mode** & **Active Capital**. See **Section 3** immediately below for the exact **per-track shortlists (`Tracks 1–16`)**.")

    if shown_picks:
        p_cols = st.columns(len(shown_picks))
        for idx, p in enumerate(shown_picks):
            with p_cols[idx]:
                with st.container(border=True):
                    st.markdown(f"### Slot {idx+1}: **{p.get('name', p['ticker'].replace('.NS', ''))}**")
                    st.caption(f"Pattern: **{p.get('pattern', 'BREAKOUT')}** | Sector: **{p.get('sector', 'General')}**")

                    cur_px = float(p.get("current_price") or 0.0)
                    pivot_trigger = float(p.get("pivot_buy_stop") or (cur_px * 1.002))
                    max_buy = float(p.get("max_buy_zone") or round(pivot_trigger * 1.025, 2))
                    target_px = float(p.get("target_price") or round(pivot_trigger * 1.12, 2))
                    stop_px = float(p.get("stop_loss") or round(pivot_trigger * 0.96, 2))
                    target_pct = float(
                        p.get("target_pct")
                        or (round(((target_px / pivot_trigger) - 1.0) * 100.0, 1) if pivot_trigger > 0 else 12.0)
                    )
                    stop_pct = float(
                        p.get("stop_loss_pct")
                        or (round(((pivot_trigger - stop_px) / pivot_trigger) * 100.0, 1) if pivot_trigger > 0 else 4.0)
                    )
                    rr_ratio = float(p.get("reward_risk") or 3.0)
                    dyn_shares = int(eff_slot_budget // pivot_trigger) if pivot_trigger > 0 else 0
                    dyn_alloc = dyn_shares * pivot_trigger

                    c_p1, c_p2 = st.columns(2)
                    c_p1.metric("Breakout Trigger (GTT)", f"₹{pivot_trigger:,.2f}", f"LTP ₹{cur_px:,.2f}")
                    c_p2.metric("Buy-Zone Max (Ceiling)", f"₹{max_buy:,.2f}", "Do Not Chase >")

                    c_t1, c_t2 = st.columns(2)
                    c_t1.metric(f"Target (+{target_pct:.1f}%)", f"₹{target_px:,.2f}", f"+{target_pct:.1f}%")
                    c_t2.metric(f"Stop Loss (-{stop_pct:.1f}%)", f"₹{stop_px:,.2f}", f"R:R {rr_ratio:.1f}:1", delta_color="inverse")

                    st.divider()
                    st.markdown("**Sized for Your Slot Budget:**")
                    if dyn_shares > 0:
                        st.write(f"• **{dyn_shares} shares** = **₹{dyn_alloc:,.2f}** (~{eff_slot_budget:,.0f} slot)")
                    else:
                        st.warning(f"⏭️ **0 shares on ₹{eff_slot_budget:,.0f} slot** — 1 share (`₹{pivot_trigger:,.0f}`) exceeds budget. Skip or use 2-Slot (`₹10k`).")
                    st.write(f"• **RVOL**: `{float(p.get('rvol', 1.0)):.2f}x` | **RS vs Nifty**: `{float(p.get('rs_vs_nifty', 0)):+.1f}%`")
                    st.write(f"• **Est Delivery**: `{float(p.get('est_delivery_pct', 50)):.1f}%` | **Comp RS**: `{float(p.get('composite_rs', 0)):+.1f}%`")

                    st.info("💡 **Rule**: Place **GTT Buy-Stop** at **Trigger** (`CNC`). If open > Buy-Zone Max, abort!")
    else:
        st.info("🛡️ No Tier-1 stocks cleared the strict momentum gate today. Capital preserved in cash.")

    st.divider()

    # 3. All-Track Shortlists & Pending GTTs Directly on Page 1 (Tracks 1–16)
    st.subheader("🎯 All-Track Shortlists & Ready-to-Place GTT Orders (Tracks 1–16)")
    st.caption(
        f"Direct view of what **every active strategy track** is tracking & queuing right now (sized for **₹{swing_capital:,.0f}** corpus). "
        "No need to hunt through Tab 2 subtabs."
    )
    tab1_summary = get_fast_tournament_summary()
    t1_trk_catalog = [
        ("Track 6: Apex 3-Slot", tab1_summary.get("track_apex_compounder", tab1_summary.get("track_6", {})), "3S • +20–25% / 10W EMA", True, True),
        ("Track 7: Conviction 2-Slot", tab1_summary.get("track_conviction_2slot", tab1_summary.get("track_7", {})), "2S • 50/50 Focused", True, True),
        ("Track 11: EDA 2-Slot 10D", tab1_summary.get("track_c_eda_2slot_10d", tab1_summary.get("track_11", {})), "2S • Day-10 <+2% Cut", True, True),
        ("Track 13: DNA 2-Slot T1+BE", tab1_summary.get("track_c_dna_2slot_t1", tab1_summary.get("track_13", {})), "2S • +5% 50% + BE", True, True),
        ("Track 14: Phase7 EX1 20EMA", tab1_summary.get("phase7_ex1_20ema_3slot", tab1_summary.get("track_14", {})), "3S • Bhavcopy S2+R1", True, True),
        ("Track 16: Quick +7.5% Rotate", tab1_summary.get("quick_7pct_2slot", tab1_summary.get("track_16", {})), "2S • +7.5% Full Exit", True, True),
        ("Track 1: Algo 4 (20-EMA)", tab1_summary.get("track_algo4", tab1_summary.get("track_1", {})), "5S • 20-EMA Pivot", True, False),
        ("Track 2: Algo 1 (Ignition)", tab1_summary.get("option_3", tab1_summary.get("track_2", {})), "5S • Morning Thrust", True, False),
        ("Track 3: Algo 5 (52W Blast)", tab1_summary.get("track_algo5", tab1_summary.get("track_3", {})), "5S • 52W Breakaway", True, False),
        ("Track 4: Algo 2 (VCP 9:20)", tab1_summary.get("option_2", tab1_summary.get("track_4", {})), "5S • 9:20 Open Rule", False, False),
        ("Track 5: Algo 3 (Sniper)", tab1_summary.get("track_c", tab1_summary.get("track_5", {})), "5S • 72h Vel Kill", True, False),
        ("Track 8: Apex 1-Slot", tab1_summary.get("track_apex_1slot", tab1_summary.get("track_8", {})), "1S • All-In Rocket", True, False),
        ("Track 9: Monthly Swing", tab1_summary.get("track_monthly_swing", tab1_summary.get("track_9", {})), "4S • 1–2M Swing", True, False),
        ("Track 10: DNA 1-Slot EP", tab1_summary.get("track_c_dna_1slot", tab1_summary.get("track_10", {})), "1S • EP + Day-10 Cut", True, False),
        ("Track 12: DNA Monthly", tab1_summary.get("track_c_dna_monthly", tab1_summary.get("track_12", {})), "4S • DNA + 20-EMA", True, False),
        ("Track 15: Phase7 EX8 50EMA", tab1_summary.get("phase7_ex8_hyb_tier_50ema", tab1_summary.get("track_15", {})), "3S/2S • Hyb Runway", True, False),
    ]

    filter_mode = st.radio(
        "Shortlist Filter",
        options=[
            "⭐ 2-Slot & 3-Slot Focus (Recommended for ₹20k)",
            "📋 All 16 Tracks (Full Consolidated View)",
            "🔎 Single Track Inspector",
        ],
        horizontal=True,
        key="tab1_shortlist_filter",
    )

    if filter_mode == "⭐ 2-Slot & 3-Slot Focus (Recommended for ₹20k)":
        selected_catalog = [row for row in t1_trk_catalog if row[4] or "Track 15" in row[0]]
    elif filter_mode == "🔎 Single Track Inspector":
        chosen_label = st.selectbox(
            "Select Track",
            options=[row[0] for row in t1_trk_catalog],
            key="tab1_single_track_sel",
        )
        selected_catalog = [row for row in t1_trk_catalog if row[0] == chosen_label]
    else:
        selected_catalog = t1_trk_catalog

    track_status_rows = []
    shortlist_rows = []
    for t_label, t_data, t_rule, is_gtt_track, _is_23s in selected_catalog:
        m_slots = max(1, int(t_data.get("max_slots") or 5))
        o_cnt = int(t_data.get("open_count") or 0)
        free_slots = max(0, m_slots - o_cnt)
        slot_cap_est = float(swing_capital) / m_slots
        open_names = ", ".join(o.get("ticker", "").replace(".NS", "") for o in (t_data.get("open_trades") or [])) or "—"

        queue = (t_data.get("pending_triggers") or []) if is_gtt_track else (t_data.get("pending_confirmations") or [])
        queue_sorted = sorted(queue, key=lambda x: float(x.get("composite_rs", x.get("s2_bal_score", 0.0))), reverse=True)

        track_status_rows.append({
            "Track": t_label,
            "Rule": t_rule,
            "Open / Max": f"{o_cnt}/{m_slots} ({free_slots} Free)",
            "Slot ₹": f"₹{slot_cap_est:,.0f}",
            "Queued": len(queue_sorted),
            "Active Holdings": open_names,
            "P&L": f"₹{float(t_data.get('total_pnl_inr', 0.0)):+,.0f} ({float(t_data.get('total_pnl_pct', 0.0)):+.2f}%)",
        })

        max_per_track = 12 if len(selected_catalog) == 1 else 6
        for q_item in queue_sorted[:max_per_track]:
            tick = str(q_item.get("ticker", "")).replace(".NS", "")
            trig = float(q_item.get("pivot_trigger") or q_item.get("scan_price") or 0.0)
            scan_px = float(q_item.get("scan_price") or trig)
            qty = int(slot_cap_est // trig) if trig > 0 else int(q_item.get("shares") or 0)
            max_chase = round(trig * (1.0 + float(q_item.get("max_gap_pct", 0.025))), 2) if trig > 0 else 0.0
            if qty <= 0:
                readiness = f"⏭️ >₹{slot_cap_est:,.0f} Slot"
            elif free_slots == 0:
                readiness = "⏸️ Slots Full (Backup)"
            elif not is_gtt_track:
                readiness = "👁️ 9:20 Open Confirm"
            else:
                readiness = "🔥 READY (Free Slot)"

            shortlist_rows.append({
                "Track": t_label,
                "Free": f"{free_slots}/{m_slots}",
                "Ticker": tick,
                "Scan Px": f"₹{scan_px:,.2f}",
                "GTT Trigger": f"₹{trig:,.2f}" if is_gtt_track else f"9:20 Open (~₹{scan_px:,.2f})",
                "Max Buy (+2.5%)": f"₹{max_chase:,.2f}" if is_gtt_track else f"₹{scan_px * 1.025:,.2f}",
                "Qty (₹20k)": qty,
                "Est Cost": f"₹{qty * trig:,.0f}" if qty > 0 else "₹0",
                "Target": _format_target_cell(float(q_item.get("target_price", 0.0)), trig),
                "Stop": _format_stop_cell(float(q_item.get("stop_loss", 0.0)), trig),
                "RS": f"{float(q_item.get('composite_rs', 0.0)):+.1f}%",
                "Status": readiness,
            })

    st.markdown("##### 📊 Track Capacity & Open Slots Summary")
    st.dataframe(pd.DataFrame(track_status_rows), use_container_width=True, hide_index=True)

    if shortlist_rows:
        st.markdown("##### 📋 Active Track Shortlist Queue (Ordered by Composite RS)")
        st.dataframe(pd.DataFrame(shortlist_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No pending shortlists queued across the selected track(s) right now.")

    with st.expander("🧭 Exact Daily Steps to Follow a 2-Slot or 3-Slot Track on ₹20,000", expanded=False):
        st.markdown(
            """
1. **Pick 1 Track to Follow Strictly:** For `₹20,000` with lower single-stock risk, pick **Track 6 (`3-Slot @ ₹6.67k`)**, **Track 14 (`EX1 3-Slot`)**, or a **`2-Slot @ ₹10k`** track (**Track 7**, **Track 11**, **Track 13**, or **Track 16 Quick +7.5%**).
2. **Check Evening Scan After 4:00 PM IST:** Check **Track Capacity** above — only look at tracks where **Free Slots > 0** (e.g. `1/2 Free`).
3. **Place Overnight GTT Buy-Stop (`CNC` Delivery):** Pick the top `🔥 READY (Free Slot)` ticker with `Qty > 0` inside your slot budget. Set GTT **Trigger** (`GTT Trigger` price) and Limit up to `+0.3%` (`< Max Buy (+2.5%)`). Never chase if tomorrow opens above **Max Buy (+2.5%)**!
4. **If Filled Live (9:15 AM – 3:30 PM IST):** Immediately set a **GTT OCO Exit** in your broker at the exact **Target** and **Stop** shown in the table (plus trail stop after +5% / 20-EMA if following Tracks 6/7/13/14).
            """
        )

    st.divider()

    # 4. Tier 2: High-Velocity Radar Watchlist (No Missed Runners)
    if radar:
        st.subheader("📡 Tier 2: Raw Scanner Coiled Watchlist (Feeds Tracks 1–3 & 5)")
        st.caption(f"Broader scanner backup list (sized below for your `{active_slots}`-slot `₹{eff_slot_budget:,.0f}` budget). Track-specific final queues live in Section 3 above.")

        radar_table = [
            {
                "Ticker": r["ticker"].replace(".NS", ""),
                "Shortlisted": format_display_date(r.get("shortlist_date", datetime.now().strftime("%Y-%m-%d"))),
                "Current Price": f"₹{float(r.get('current_price', 0.0)):,.2f}",
                "Pivot Trigger (GTT)": f"₹{float(r.get('pivot_buy_stop', 0.0)):,.2f}",
                f"Qty ({active_slots}S)": int(eff_slot_budget // float(r.get("pivot_buy_stop") or 1.0)) if float(r.get("pivot_buy_stop") or 0.0) > 0 else 0,
                "Buy-Zone Max": f"₹{float(r.get('max_buy_zone') or float(r.get('pivot_buy_stop', 0.0)) * 1.025):,.2f}",
                "GTT Target": _format_target_cell(float(r.get("target_price", 0.0)), float(r.get("pivot_buy_stop", 0.0)), r.get("target_pct")),
                "Stop Loss": _format_stop_cell(float(r.get("stop_loss", 0.0)), float(r.get("pivot_buy_stop", 0.0)), r.get("stop_loss_pct")),
                "Setup Stage": r.get("readiness", "COILING"),
                "Comp RS": f"{float(r.get('composite_rs', 0)):+.1f}%",
                "RVOL": f"{float(r.get('rvol', 1.0)):.2f}x",
            }
            for r in sorted(radar, key=lambda x: float(x.get("composite_rs", 0.0)), reverse=True)[:15]
        ]
        st.dataframe(pd.DataFrame(radar_table), use_container_width=True, hide_index=True)
        st.info("💡 **Execution Guide**: Place a **GTT Buy-Stop** order overnight in your broker app (Zerodha, Kotak Neo, Groww) at the **Pivot Trigger** under **CNC / Delivery**. The order will **ONLY execute during live market hours (09:15 AM – 03:30 PM IST)** if the price breaks above the trigger.")

    # 4B. Raw Signal Pools (Phase 7 Bhavcopy S2+R1, Group C DNA & Compounder Rockets)
    if phase7_shortlist or dna_candidates or rockets:
        p7_state = phase7_regime.get("regime_state", "BULL") if phase7_regime else "—"
        with st.expander(
            f"🔍 Raw Signal Pools — Phase 7 Bhavcopy S2+R1 ({len(phase7_shortlist)} • {p7_state}) | 🧬 Challenger DNA ({len(dna_candidates)}) & 🚀 Rockets ({len(rockets)})",
            expanded=False,
        ):
            st.caption("Dedicated pools scanned across the full universe: Phase 7 `S2+R1` feeds Tracks 14–15 (`EX1`/`EX8`); Group C feeds Tracks 10–13; Compounder Rockets feed Tracks 6–8.")
            p7_tab, dna_tab, rkt_tab = st.tabs(["🏛️ Phase 7 Bhavcopy S2+R1", "🧬 Part-A DNA & Episodic Pivots", "🚀 Stage-2 Compounder Rockets"])
            with p7_tab:
                if phase7_regime:
                    st.caption(
                        f"**G4/G7 Regime**: `{phase7_regime.get('regime_state', 'BULL')}` | "
                        f"Breadth200: `{phase7_regime.get('breadth_200_pct', 50.0):.1f}%` | "
                        f"Mid/Nifty 20D RoC: `{phase7_regime.get('mid_nifty_roc20_pct', 0.0):+.2f}%` | "
                        f"Slots (`EX1`/`EX8`): `{phase7_regime.get('recommended_slots_ex1', 3)}/{phase7_regime.get('recommended_slots_ex8', 3)}`"
                    )
                if phase7_shortlist:
                    df_p7 = pd.DataFrame([
                        {
                            "Ticker": d["ticker"].replace(".NS", ""),
                            "Type": "⚡ EP" if d.get("is_s2_ep") else "🟢 Clean Brk",
                            "S2 Bal Score": f"{float(d.get('s2_bal_score', 0.0)):.2f}",
                            "Price": f"₹{float(d.get('current_price', 0.0)):,.2f}",
                            "Pivot GTT": f"₹{float(d.get('pivot_buy_stop', 0.0)):,.2f}",
                            "Deliv %": f"{float(d.get('deliv_pct', 0.0)):.1f}%",
                            "Deliv 5D %": f"{float(d.get('deliv_5d', 0.0)):.1f}%",
                            "Inst Foot": f"{float(d.get('inst_footprint', 1.0)):.2f}x",
                            "Ticket Rel": f"{float(d.get('ticket_rel', 1.0)):.2f}x",
                            "52W Pos": f"{float(d.get('pos_52w', 0.85)):.2f}",
                            "Comp RS": f"{float(d.get('composite_rs', 0.0)):+.1f}%",
                            "Turn (Cr)": f"₹{float(d.get('avg_value_cr', 0.0)):.1f}",
                        }
                        for d in phase7_shortlist
                    ])
                    st.dataframe(df_p7, use_container_width=True, hide_index=True)
                else:
                    st.info("No Phase 7 Bhavcopy S2+R1 setups matched in this scan.")
            with dna_tab:
                if dna_candidates:
                    df_dna = pd.DataFrame([
                        {
                            "Ticker": d["ticker"].replace(".NS", ""),
                            "EP Pivot": "⚡ YES" if d.get("is_episodic_pivot") else "—",
                            "Price": f"₹{float(d.get('current_price', 0.0)):,.2f}",
                            "Pivot GTT": f"₹{float(d.get('pivot_buy_stop', 0.0)):,.2f}",
                            "Turnover (Cr)": f"₹{float(d.get('avg_value_cr', 0.0)):.1f} Cr",
                            "200EMA Ext": f"+{float(d.get('dist_ema200_pct', 0.0)):.1f}%",
                            "NATR14": f"{float(d.get('natr14', 0.0)):.2f}%",
                            "Vol Asym": f"{float(d.get('vol_asym_20', 1.0)):.2f}x",
                            "CLV": f"{float(d.get('clv', 0.5)):.2f}",
                            "RS Rank": f"{float(d.get('rs_pct_rank', 50.0)):.1f}%",
                            "Gap %": f"{float(d.get('gap_pct', 0.0)):+.2f}%",
                        }
                        for d in dna_candidates
                    ])
                    st.dataframe(df_dna, use_container_width=True, hide_index=True)
                else:
                    st.info("No Part-A DNA or Episodic Pivot candidates matched in this scan.")

            with rkt_tab:
                if rockets:
                    df_rkt = pd.DataFrame([
                        {
                            "Ticker": r.get("ticker", "").replace(".NS", ""),
                            "Sector": r.get("sector", "General"),
                            "Price": f"₹{float(r.get('price') or r.get('current_price') or 0.0):,.2f}",
                            "Pivot GTT": f"₹{float(r.get('pivot_buy_stop') or 0.0):,.2f}",
                            "Comp RS": f"{float(r.get('composite_rs', 0.0)):+.1f}%",
                            "200EMA Ext": f"+{float(r.get('dist_ema200_pct', 0.0)):.1f}%",
                            "Vol Asym": f"{float(r.get('vol_asym_20', 1.0)):.2f}x",
                            "CLV": f"{float(r.get('clv', 0.5)):.2f}",
                            "RVOL": f"{float(r.get('rvol', 1.0)):.2f}x",
                        }
                        for r in rockets
                    ])
                    st.dataframe(df_rkt, use_container_width=True, hide_index=True)
                else:
                    st.info("No Stage-2 Compounder Rockets flagged in this scan.")

    st.divider()

    # 4. 1-Click Fast Backtest
    with st.expander("⚡ 1-Click Backtest on Today's Shortlist", expanded=False):
        bcol1, bcol2, bcol3 = st.columns([2, 1, 1])
        with bcol1:
            p_period = st.selectbox("Lookback", ["6mo", "1y", "2y", "3y", "5y"], index=1, key="bt_lookback")
        with bcol2:
            p_cap = st.number_input("Capital (INR)", min_value=10000.0, value=float(swing_capital), step=10000.0, key="bt_cap")
        with bcol3:
            st.write("")
            st.write("")
            run_bt_btn = st.button("Run Simulation", type="primary", key="btn_run_bt")

        if run_bt_btn:
            p_tickers = [p["ticker"] for p in picks if p.get("ticker")]
            if not p_tickers and radar:
                p_tickers = [r["ticker"] for r in radar[:5] if r.get("ticker")]
            if not p_tickers:
                st.warning("No Tier-1 or Tier-2 tickers available to backtest. Run a live market scan first.")
            else:
                with st.spinner("Simulating strategy on shortlisted names…"):
                    from backtesting.engine import run_simple_backtest
                    bt_res = run_simple_backtest(
                        p_tickers,
                        period=p_period,
                        initial_capital=p_cap,
                        use_trailing_stop=False,
                        use_trend_filter=True,
                        allow_runners=True,
                    )
                    if bt_res.get("error"):
                        st.error(bt_res["error"])
                    else:
                        st.success(f"Simulation completed ({bt_res.get('start_date')} to {bt_res.get('end_date')})")
                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("Strategy Return", f"{bt_res.get('total_return', 0):+.2f}%")
                        m2.metric("Nifty Benchmark", f"{bt_res.get('benchmark_return', 0):+.2f}%")
                        m3.metric("Alpha", f"{bt_res.get('alpha', 0):+.2f}%")
                        m4.metric("Win Rate", f"{bt_res.get('win_rate', 0):.1f}%")

# ─────────────────────────────────────────────────────────────────────────────
# TAB 2: AUTOMATED LIVE PAPER TRACKER (25-TRACK A/B/C + PHASE 7 + TRACK 16)
# ─────────────────────────────────────────────────────────────────────────────
with tab_paper:
    st.subheader("🛡️ Automated Paper Testing Journal")
    st.caption("100% automated forward-tracking: All 25 tournament tracks (9 Quant EDA + 9 Legacy Twins + 4 DNA/EP + 2 Phase 7 + Track 16 Quick-7.5%) are paper-traded and audited automatically on a ₹20k corpus.")

    force_audit_clicked = False
    r_col1, r_col2 = st.columns([3, 1])
    with r_col2:
        if st.button("🔄 Force Audit Now", use_container_width=True):
            force_audit_clicked = True

    if force_audit_clicked:
        with st.spinner("Auditing live prices, GTT triggers & stops across all 25 tracks…"):
            dual_summary = audit_and_update_dual_tracker()
            st.cache_data.clear()
            st.rerun()
    else:
        dual_summary = get_fast_tournament_summary()

    t1 = dual_summary.get("track_algo4", dual_summary.get("track_1", {}))
    t2 = dual_summary.get("option_3", dual_summary.get("track_2", {}))
    t3 = dual_summary.get("track_algo5", dual_summary.get("track_3", {}))
    t4 = dual_summary.get("option_2", dual_summary.get("track_4", {}))
    t5 = dual_summary.get("track_c", dual_summary.get("track_5", {}))
    t6 = dual_summary.get("track_apex_compounder", dual_summary.get("track_6", {}))
    t7 = dual_summary.get("track_conviction_2slot", dual_summary.get("track_7", {}))
    t8 = dual_summary.get("track_apex_1slot", dual_summary.get("track_8", {}))
    t9 = dual_summary.get("track_monthly_swing", dual_summary.get("track_9", {}))

    tracks_map = dual_summary.get("tracks") or {}
    t1_a = dual_summary.get("track_1_legacy", tracks_map.get("track_algo4_legacy", {}))
    t2_a = dual_summary.get("track_2_legacy", tracks_map.get("option_3_legacy", {}))
    t3_a = dual_summary.get("track_3_legacy", tracks_map.get("track_algo5_legacy", {}))
    t4_a = dual_summary.get("track_4_legacy", tracks_map.get("option_2_legacy", {}))
    t5_a = dual_summary.get("track_5_legacy", tracks_map.get("track_c_legacy", {}))
    t6_a = dual_summary.get("track_6_legacy", tracks_map.get("track_apex_compounder_legacy", {}))
    t7_a = dual_summary.get("track_7_legacy", tracks_map.get("track_conviction_2slot_legacy", {}))
    t8_a = dual_summary.get("track_8_legacy", tracks_map.get("track_apex_1slot_legacy", {}))
    t9_a = dual_summary.get("track_9_legacy", tracks_map.get("track_monthly_swing_legacy", {}))

    t10 = dual_summary.get("track_c_dna_1slot", dual_summary.get("track_10", {}))
    t11 = dual_summary.get("track_c_eda_2slot_10d", dual_summary.get("track_11", {}))
    t12 = dual_summary.get("track_c_dna_monthly", dual_summary.get("track_12", {}))
    t13 = dual_summary.get("track_c_dna_2slot_t1", dual_summary.get("track_13", {}))
    t14 = dual_summary.get("phase7_ex1_20ema_3slot", dual_summary.get("track_14", {}))
    t15 = dual_summary.get("phase7_ex8_hyb_tier_50ema", dual_summary.get("track_15", {}))
    t16 = dual_summary.get("quick_7pct_2slot", dual_summary.get("track_16", {}))

    with r_col1:
        st.info(
            f"### {dual_summary.get('winner', 'TIE (Evaluating)')}\n\n"
            f"Last auto-audited: **{dual_summary.get('updated_at')}** | "
            "**25-Track Tournament (₹20k Corpus)**: 9 Quant EDA (Tech B) + 9 Legacy Twins (Tech A, Muted) + 4 DNA/EP Challengers (Tech C, Muted) + 2 Phase 7 Shadows (`EX1`/`EX8`) + `Track 16 (+7.5% Rotate)`."
        )

    # 📖 Order & Table Guide for User Clarity
    with st.expander("📖 Order Guide: How to Read Tables & When to Place Orders", expanded=False):
        g1, g2, g3 = st.columns(3)
        with g1:
            st.markdown("##### 1️⃣ Shortlisted Date (Radar)")
            st.caption("When the AI algorithm discovered the setup. Pending triggers sit on radar awaiting breakout confirmation.")
        with g2:
            st.markdown("##### 2️⃣ When to Place GTT Orders")
            st.caption("Place **GTT Buy-Stop** orders on Zerodha / Kotak Neo in the evening at the specified **Trigger Price** under **CNC / Delivery**.")
        with g3:
            st.markdown("##### 3️⃣ Bought On (Market Hours Fill)")
            st.caption("Orders **ONLY execute during live NSE hours (09:15 AM – 03:30 PM IST)** when price crosses the trigger. If flat, zero risk & zero loss!")

    # ⚔️ 18-Track Live A/B Shortlist Comparison Table
    st.markdown("### ⚔️ Live A/B Shortlist Duel (New EDA Tech B vs Legacy Tech A)")
    st.caption("Compares our **Upgraded Quant EDA Shortlist (Composite RS + CLV + 45% Breadth + RS Auction + Wide Radar)** directly against the **Legacy Shortlist (RVOL + FIFO)** across all 9 tracks. Legacy A tracks are muted on Telegram.")
    ab_pairs = [
        ("Track 6: Apex 3-Slot Compounder", t6, t6_a),
        ("Track 7: 2-Slot Conviction", t7, t7_a),
        ("Track 8: 1-Slot Apex Rocket", t8, t8_a),
        ("Track 9: Active 1–2M Swing", t9, t9_a),
        ("Track 1: Algo 4 (20-EMA Bounce)", t1, t1_a),
        ("Track 2: Algo 1 (Morning Ignition)", t2, t2_a),
        ("Track 3: Algo 5 (52W Breakaway Blast)", t3, t3_a),
        ("Track 4: Algo 2 (Minervini VCP)", t4, t4_a),
        ("Track 5: Algo 3 (Velocity Sniper)", t5, t5_a),
    ]
    ab_rows = []
    for label, b_d, a_d in ab_pairs:
        b_pnl = float(b_d.get("total_pnl_inr", 0.0))
        a_pnl = float(a_d.get("total_pnl_inr", 0.0))
        delta = b_pnl - a_pnl
        edge_winner = "🚀 Tech B (EDA)" if delta > 0.01 else ("📦 Tech A (Legacy)" if delta < -0.01 else "⚖️ Tie")
        ab_rows.append({
            "Strategy Track": label,
            "Tech B (EDA) P&L": f"₹{b_pnl:+,.2f} ({b_d.get('total_pnl_pct', 0.0):+.2f}%)",
            "B Open/Cls/Pend": f"{b_d.get('open_count', 0)}/{b_d.get('closed_count', 0)}/{b_d.get('pending_count', 0)}",
            "Tech A (Legacy) P&L": f"₹{a_pnl:+,.2f} ({a_d.get('total_pnl_pct', 0.0):+.2f}%)",
            "A Open/Cls/Pend": f"{a_d.get('open_count', 0)}/{a_d.get('closed_count', 0)}/{a_d.get('pending_count', 0)}",
            "EDA Alpha Edge (B - A)": f"₹{delta:+,.2f}",
            "A/B Leader": edge_winner,
        })
    st.dataframe(pd.DataFrame(ab_rows), use_container_width=True, hide_index=True)

    # ⚡ Group C Challengers Comparison Table (Tracks 10 - 13)
    st.markdown("### ⚡ Group C Challengers (Part-A DNA, Episodic Pivots & Day-10 Rotation)")
    st.caption("Research-backed challengers running live alongside A/B (`₹2–75 Cr/day` super-mover DNA, Dip/Runaway GTT cleanup, Day-10 dead-money rotation & T1 high-win check). Telegram intraday alerts muted.")
    c_rows = []
    for c_label, c_d, ref_str in [
        ("Track 10: DNA 1-Slot EP + Day-10 Cut", t10, "56.3% CAGR | 45.8% WR | DD -38.4%"),
        ("Track 11: EDA 2-Slot + Day-10 Cut", t11, "62.9% CAGR | -37.0% DD (vs -51.9%)"),
        ("Track 12: DNA Monthly Swing", t12, "21.1% CAGR | 38.8% WR | DD -37.6%"),
        ("Track 13: DNA 2-Slot High-Win (T1+BE)", t13, "59.3% WR | 26.5% CAGR"),
    ]:
        c_pnl = float(c_d.get("total_pnl_inr", 0.0))
        c_rows.append({
            "Challenger Track": c_label,
            "5Y Audited Profile": ref_str,
            "Live P&L (INR)": f"₹{c_pnl:+,.2f} ({c_d.get('total_pnl_pct', 0.0):+.2f}%)",
            "Open / Cls / Pend": f"{c_d.get('open_count', 0)}/{c_d.get('closed_count', 0)}/{c_d.get('pending_count', 0)}",
            "Win Rate": f"{c_d.get('win_rate', 0.0):.1f}%" if c_d.get("closed_count", 0) > 0 else "—",
            "Free Cash": f"₹{c_d.get('cash_free', 20000.0):,.0f}",
        })
    st.dataframe(pd.DataFrame(c_rows), use_container_width=True, hide_index=True)

    def _render_scorecard(col, title: str, caption: str, stats: dict, muted: bool = False):
        with col:
            with st.container(border=True):
                st.markdown(f"#### {title}")
                st.caption(caption)
                st.metric("Total P&L", f"₹{stats.get('total_pnl_inr', 0.0):+,.0f}", f"{stats.get('total_pnl_pct', 0.0):+.2f}%")
                closed_cnt = stats.get("closed_count", 0)
                st.metric("Win Rate", f"{stats.get('win_rate', 0.0):.1f}%" if closed_cnt > 0 else "— (0 Closed)")
                st.metric("Profit Factor", f"{stats.get('profit_factor', 1.0):.2f}" if closed_cnt > 0 else "—")
                slot_cap_str = f"{stats.get('open_count', 0)}/{stats.get('max_slots', '?')} open"
                st.metric("Active Trades", slot_cap_str, f"{stats.get('pending_count', 0)} pending")
                st.caption("🔇 Telegram: **Muted**" if muted else "🔔 Telegram: **Armed**")

    st.markdown("### 💎 High-CAGR Apex Compounders & Swing Engines")
    sc6, sc7, sc8, sc9 = st.columns(4)
    _render_scorecard(sc6, "💎 Track 6: Apex 3-Slot", "Apex 3-Slot Compounder [57.9% CAGR]. 10W EMA trail + base-on-base pyramid. Slots: 40/30/30.", t6)
    _render_scorecard(sc7, "🔥 Track 7: Conviction 2-Slot", "2-Slot Conviction Compounder [53.5% CAGR]. Maximum focus, 50% capital per slot.", t7)
    _render_scorecard(sc8, "👑 Track 8: 1-Slot Rocket", "1-Slot Apex Leader Rocket [66.9% CAGR]. 100% all-in single monster trend rider.", t8)
    _render_scorecard(sc9, "🌊 Track 9: Monthly Swing", "Active 1-to-2 Month Swing Engine [25.6% CAGR]. 4 slots, Day 21 stagnation filter.", t9)

    st.markdown("### ⚡ Rapid Momentum & Benchmark Tracks")
    sc1, sc2, sc3, sc4, sc5 = st.columns(5)
    _render_scorecard(sc1, "🥇 Track 1: Algo 4", "Confirmed 20-EMA Bounce Pivot [Alpha Leader]. Sells 50% at +5%, trails stop, +12% target.", t1)
    _render_scorecard(sc2, "🚀 Track 2: Algo 1", "Morning Ignition Thrust [Alpha Rocket]. GTT Buy-Stop on 09:30 RVOL. +12% target.", t2)
    _render_scorecard(sc3, "⚡ Track 3: Algo 5", "High-RS 52W Breakaway Blast [Momentum Runner]. Morning gap RVOL >= 2.0x, +12% target.", t3)
    _render_scorecard(sc4, "🛡️ Track 4: Algo 2", "Minervini VCP Squeeze [Silent Benchmark]. 9:20 AM Confirmation rule.", t4, muted=True)
    _render_scorecard(sc5, "🎯 Track 5: Algo 3", "Benchmark Velocity Sniper [Silent Benchmark]. GTT Pivot entry, 72h velocity kill.", t5, muted=True)

    st.markdown("### 🧬 Group C: DNA, Episodic Pivots & Day-10 Rotation Scorecards")
    sc10, sc11, sc12, sc13 = st.columns(4)
    _render_scorecard(sc10, "👑 Track 10: DNA 1-Slot", "Part-A DNA + EP [56.3% CAGR]. Dip/Runaway GTT cleanup + Day-10 <+2% exit.", t10, muted=True)
    _render_scorecard(sc11, "🔥 Track 11: EDA 2-Slot 10D", "EDA 2-Slot + Day-10 Rotation [62.9% CAGR | -37% DD]. Dynamic dead-money purge.", t11, muted=True)
    _render_scorecard(sc12, "🌊 Track 12: DNA Monthly", "Part-A DNA 4-Slot Swing [21.1% CAGR]. Day-21 stagnation + Daily 20-EMA trail.", t12, muted=True)
    _render_scorecard(sc13, "🎯 Track 13: DNA High-Win", "DNA 2-Slot T1+BE [59.3% WR | 26.5% CAGR]. Banks 50% at +5% + locks +0.6% BE.", t13, muted=True)

    st.markdown("### 🏛️ Phase 7 Shadow Challengers & Quick +7.5% Harvest (`₹20k` Corpus)")
    p7_reg = dual_summary.get("phase7_regime") or brief.get("phase7_regime") or {}
    if p7_reg:
        st.caption(
            f"Active Regime Gate: **{p7_reg.get('regime_state', 'BULL')}** | "
            f"Breadth200: `{p7_reg.get('breadth_200_pct', 50.0):.1f}%` | "
            f"Mid/Nifty 20D RoC: `{p7_reg.get('mid_nifty_roc20_pct', 0.0):+.2f}%` | "
            f"Allowed Slots (`EX1`/`EX8`): `{p7_reg.get('recommended_slots_ex1', 3)}/{p7_reg.get('recommended_slots_ex8', 3)}`"
        )
    sc14, sc15, sc16 = st.columns(3)
    _render_scorecard(sc14, "🚀 Track 14 (EX1): S2+R1 G4 20-EMA", "Bhavcopy S2+R1 [42.8% 10Y CAGR]. G4 (3/0), Late-9 confirm, 2.5x ATR stop, Daily 20-EMA trail.", t14, muted=True)
    _render_scorecard(sc15, "🛡️ Track 15 (EX8): Hyb Tier 50-EMA", "Bhavcopy S2+R1 [37.4% CAGR | -30.2% DD]. Hyb G4/G7 (3/2/0), 45/33/22 tiers, +25% 50-EMA runway.", t15, muted=True)
    _render_scorecard(sc16, "⚡ Track 16: Quick +7.5% & Rotate", "2 Slots @ ₹10k. Quant EDA shortlist, NO 72h churn, -5% floor, Day-10 (<+2%) cut, +7.5% full exit.", t16, muted=True)

    st.divider()

    # Detailed Strategy Track Drilldowns (25 Tracks)
    def render_track_details(trk_data: dict, is_gtt: bool = True, is_silent: bool = False):
        desc = trk_data.get("description", "")
        if desc:
            st.info(f"**Strategy Blueprint**: {desc}")

        m_c1, m_c2, m_c3, m_c4, m_c5, m_c6 = st.columns(6)
        m_c1.metric("Compounded Equity", f"₹{trk_data.get('effective_capital', 20000.0):,.2f}")
        m_c2.metric("Available Cash", f"₹{trk_data.get('cash_free', 20000.0):,.2f}")
        m_c3.metric("Capital Deployed", f"₹{trk_data.get('capital_deployed', 0.0):,.2f}")
        m_c4.metric("Realized P&L", f"₹{trk_data.get('realized_pnl_inr', 0.0):+,.2f}")
        m_c5.metric("Floating MTM", f"₹{trk_data.get('floating_pnl_inr', 0.0):+,.2f}")
        m_c6.metric(
            "Slots & ROC",
            f"{trk_data.get('open_count', 0)}/{trk_data.get('max_slots', '?')} Active",
            f"ROC {trk_data.get('roc_deployed_pct', 0.0):+.2f}%",
        )

        if is_silent:
            st.caption("🔇 *Silent Benchmark Mode: Live trades tracked on dashboard for empirical edge comparison. Telegram alerts are muted.*")
        else:
            st.caption("🔔 *Actionable Alpha Mode: Active GTT orders & fills dispatch real-time Telegram trade instructions.*")

        # Pending section
        if is_gtt:
            pends = trk_data.get("pending_triggers", [])
            if pends:
                st.markdown("##### ⏳ Pending GTT Buy-Stop Triggers (Awaiting Breakout):")
                df_pend = pd.DataFrame([
                    {
                        "Ticker": t["ticker"].replace(".NS", ""),
                        "Shortlisted": format_display_date(t.get("shortlist_date", t.get("log_date", ""))),
                        "Scan Px": f"₹{float(t.get('scan_price', 0.0)):,.2f}",
                        "Trigger Px": f"₹{float(t['pivot_trigger']):,.2f}",
                        "Target": _format_target_cell(float(t.get("target_price", 0.0)), float(t.get("pivot_trigger", 0.0))),
                        "Stop": _format_stop_cell(float(t.get("stop_loss", 0.0)), float(t.get("pivot_trigger", 0.0))),
                        "Comp RS": f"{float(t.get('composite_rs', 0.0)):+.1f}%",
                        "Status": t.get("status", "PENDING_BREAKOUT_TRIGGER"),
                    }
                    for t in sorted(pends, key=lambda x: float(x.get("composite_rs", 0.0)), reverse=True)
                ])
                st.dataframe(df_pend, use_container_width=True, hide_index=True)
        else:
            pends = trk_data.get("pending_confirmations", [])
            if pends:
                st.markdown("##### ⏳ Pending 9:20 AM Confirmations (Awaiting Open):")
                df_pend = pd.DataFrame([
                    {
                        "Ticker": t["ticker"].replace(".NS", ""),
                        "Shortlisted": format_display_date(t.get("shortlist_date", "")),
                        "Open Date": format_display_date(t.get("scheduled_date", "")),
                        "Scan Px": f"₹{float(t.get('scan_price', 0.0)):,.2f}",
                        "Target": _format_target_cell(float(t.get("target_price", 0.0)), float(t.get("scan_price", 0.0))),
                        "Stop": _format_stop_cell(float(t.get("stop_loss", 0.0)), float(t.get("scan_price", 0.0))),
                        "Status": t.get("status", "AWAITING_920_OPEN"),
                    }
                    for t in pends
                ])
                st.dataframe(df_pend, use_container_width=True, hide_index=True)

        # Open trades section
        opens = trk_data.get("open_trades", [])
        if opens:
            st.markdown("##### ⚡ Triggered Active Positions (Bought during Market Hours):")
            df_open = pd.DataFrame([
                {
                    "Ticker": t["ticker"].replace(".NS", ""),
                    "Shortlisted": format_display_date(t.get("shortlist_date", t.get("log_date", t.get("entry_date", "")))),
                    "Bought On": format_display_date(t.get("fill_date", t.get("entry_date", ""))),
                    "Entry Px": f"₹{float(t['entry_price']):,.2f}",
                    "Cur Px": f"₹{float(t['current_price']):,.2f}",
                    "Target": _format_target_cell(float(t.get("target_price", 0.0)), float(t.get("entry_price", 0.0))),
                    "Trailed Stop": _format_stop_cell(float(t.get("stop_loss", 0.0)), float(t.get("entry_price", 0.0))),
                    "Days": int(t.get("days_held", 0)),
                    "MTM %": f"{float(t.get('pnl_pct', 0.0)):+.2f}%",
                    "P&L INR": f"₹{float(t.get('pnl_rupees', 0.0)):+,.0f}",
                }
                for t in opens
            ])
            st.dataframe(df_open, use_container_width=True, hide_index=True)
        else:
            st.info("No active open positions in this track.")

        # Aborted trades section
        aborts = trk_data.get("aborted_trades", [])
        if aborts:
            st.markdown("##### 🚫 Aborted / Cleaned GTT Orders (Dip-Kill, Runaway Gap or Bad Open Avoided):")
            df_abort = pd.DataFrame([
                {
                    "Ticker": t["ticker"].replace(".NS", ""),
                    "Shortlisted": format_display_date(t.get("shortlist_date", "")),
                    "Abort Date": format_display_date(t.get("abort_date", "")),
                    "Abort Px": f"₹{float(t.get('open_price', t.get('abort_price', 0.0))):,.2f}",
                    "Reason": t.get("abort_reason", t.get("reason", "Capital preserved")),
                }
                for t in aborts
            ])
            st.dataframe(df_abort, use_container_width=True, hide_index=True)

        # Closed trades section
        closed = trk_data.get("closed_trades", [])
        if closed:
            st.markdown("##### 🏁 Closed Trade History:")
            df_closed = pd.DataFrame([
                {
                    "Ticker": t["ticker"].replace(".NS", ""),
                    "Shortlisted": format_display_date(t.get("shortlist_date", "")),
                    "Bought On": format_display_date(t.get("fill_date", "")),
                    "Exit Date": format_display_date(t.get("exit_date", "")),
                    "Entry Px": f"₹{float(t['entry_price']):,.2f}",
                    "Exit Px": f"₹{float(t['exit_price']):,.2f}",
                    "Exit Reason": t.get("exit_reason", ""),
                    "Net P&L (INR)": f"₹{float(t.get('net_pnl_inr', 0.0)):+,.2f}",
                    "Net P&L (%)": f"{float(t.get('net_pnl_pct', 0.0)):+.2f}%",
                    "Friction (INR)": f"₹{float(t.get('friction_inr', 0.0)):,.2f}",
                }
                for t in closed
            ])
            st.dataframe(df_closed, use_container_width=True, hide_index=True)

    def render_ab_pair(b_data: dict, a_data: dict, is_gtt: bool = True, b_silent: bool = False):
        st.markdown("#### 🚀 Technique B: Upgraded Quant EDA Shortlist (`Composite RS + CLV + 45% Breadth`)")
        render_track_details(b_data, is_gtt=is_gtt, is_silent=b_silent)
        st.divider()
        with st.expander("📦 Technique A: Legacy Shortlist Twin (RVOL + FIFO | Telegram Muted)", expanded=False):
            render_track_details(a_data, is_gtt=is_gtt, is_silent=True)

    tab_trk6, tab_trk7, tab_trk8, tab_trk9, tab_trkc, tab_trkp7, tab_trk1, tab_trk2, tab_trk3, tab_trk4, tab_trk5 = st.tabs([
        "💎 Track 6: Apex 3-Slot (57.9%)",
        "🔥 Track 7: 2-Slot Conviction (53.5%)",
        "👑 Track 8: 1-Slot Apex Rocket (66.9%)",
        "🌊 Track 9: Active 1-2M Swing (25.6%)",
        "🧬 Group C: DNA & Day-10 (10–13)",
        "🏛️ Phase 7 & Quick +7.5% (14–16)",
        "🥇 Track 1: Algo 4 (20-EMA Bounce)",
        "🚀 Track 2: Algo 1 (Morning Ignition)",
        "⚡ Track 3: Algo 5 (52W Breakaway Blast)",
        "🛡️ Track 4: Algo 2 (Minervini VCP Benchmark)",
        "🎯 Track 5: Algo 3 (Benchmark Sniper)",
    ])

    with tab_trk6:
        render_ab_pair(t6, t6_a, is_gtt=True, b_silent=False)
    with tab_trk7:
        render_ab_pair(t7, t7_a, is_gtt=True, b_silent=False)
    with tab_trk8:
        render_ab_pair(t8, t8_a, is_gtt=True, b_silent=False)
    with tab_trk9:
        render_ab_pair(t9, t9_a, is_gtt=True, b_silent=False)
    with tab_trkc:
        st.markdown("#### 🧬 Group C: Part-A Super-Mover DNA, Dip/Runaway GTT Hygiene & Day-10 Challengers")
        for c_title, c_d in [
            ("👑 Track 10: DNA 1-Slot EP + Day-10 Cut [56.3% CAGR | 45.8% WR]", t10),
            ("🔥 Track 11: EDA 2-Slot + Day-10 Cut [62.9% CAGR | -37% DD]", t11),
            ("🌊 Track 12: DNA Monthly Swing [21.1% CAGR | 38.8% WR]", t12),
            ("🎯 Track 13: DNA 2-Slot High-Win (T1+BE) [59.3% WR | 26.5% CAGR]", t13),
        ]:
            with st.expander(c_title, expanded=(c_title.startswith("👑") or c_title.startswith("🔥"))):
                render_track_details(c_d, is_gtt=True, is_silent=True)
    with tab_trkp7:
        st.markdown("#### 🏛️ Phase 7 Shadows & Quick +7.5% Harvest (`₹20k` Corpus)")
        for p7_title, p7_d in [
            ("🚀 Track 14 (EX1): S2+R1 G4 20-EMA (3-Slot) [42.8% 10Y CAGR | PF 2.42]", t14),
            ("🛡️ Track 15 (EX8): S2+R1 Hyb Tiered 50-EMA [37.4% CAGR | -30.2% DD]", t15),
            ("⚡ Track 16: Quick +7.5% & Move On (2-Slot @ ₹10k | No 72h Churn)", t16),
        ]:
            with st.expander(p7_title, expanded=True):
                render_track_details(p7_d, is_gtt=True, is_silent=True)
    with tab_trk1:
        render_ab_pair(t1, t1_a, is_gtt=True, b_silent=False)
    with tab_trk2:
        render_ab_pair(t2, t2_a, is_gtt=True, b_silent=False)
    with tab_trk3:
        render_ab_pair(t3, t3_a, is_gtt=True, b_silent=False)
    with tab_trk4:
        render_ab_pair(t4, t4_a, is_gtt=False, b_silent=True)
    with tab_trk5:
        render_ab_pair(t5, t5_a, is_gtt=True, b_silent=True)

    snap_rows = _load_recent_analytics_snapshots()
    if snap_rows:
        with st.expander("📈 Evening EOD Analytics Snapshot History", expanded=False):
            st.caption("Daily end-of-day audit snapshots archived automatically by `evening_collector`.")
            st.dataframe(pd.DataFrame(snap_rows), use_container_width=True, hide_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3: DEMAT HOLDINGS & SIZING CALCULATOR
# ─────────────────────────────────────────────────────────────────────────────
with tab_portfolio:
    st.subheader("💼 Demat Holdings & Capital Sizing")

    k_col1, k_col2 = st.columns([3, 1])
    with k_col1:
        port = portfolio_summary()
        st.caption(f"Data source: `{str(port.get('source', 'local')).upper()}` • Last updated: `{format_display_date(str(port.get('updated_at') or ''))}`")
    with k_col2:
        if st.button("🔄 Sync Kotak Neo Now", use_container_width=True, disabled=not is_configured()):
            sync_res = sync_from_kotak(totp=(totp.strip() or None), prompt=False)
            if sync_res.get("ok"):
                st.success("Kotak Neo holdings refreshed!")
                st.rerun()
            else:
                st.error(sync_res.get("error", "Kotak sync failed"))

    pc1, pc2, pc3 = st.columns(3)
    pc1.metric("Holdings Count", port.get("holdings_count", 0))
    pc2.metric("Portfolio Value", f"₹{float(port.get('total_value', 0)):,.2f}")
    pc3.metric("Floating P&L", f"₹{float(port.get('total_pnl', 0)):+,.2f} ({float(port.get('total_pnl_percent', 0)):+.2f}%)")

    holdings = port.get("holdings") or []
    if holdings:
        df_hold = pd.DataFrame([
            {
                "Ticker": str(h.get("symbol", "")).replace(".NS", ""),
                "Sector": h.get("sector", "Unknown"),
                "Qty": int(h.get("quantity") or 0),
                "Avg Price": f"₹{float(h.get('avg_price') or 0.0):,.2f}",
                "Current Price": f"₹{float(h.get('current_price') or h.get('avg_price') or 0.0):,.2f}",
                "Market Value": f"₹{float(h.get('market_value') or (float(h.get('current_price') or h.get('avg_price') or 0.0) * float(h.get('quantity') or 0))):,.2f}",
                "P&L (INR)": f"₹{float(h.get('pnl') or 0.0):+,.2f}",
                "P&L (%)": f"{float(h.get('pnl_percent') or 0.0):+.2f}%",
                "Timeframe": h.get("timeframe", "short_term"),
                "Bought": format_display_date(str(h.get("purchase_date") or "")),
            }
            for h in holdings
        ])
        st.dataframe(df_hold, use_container_width=True, hide_index=True)

        rem_col1, rem_col2 = st.columns([3, 1])
        with rem_col1:
            rem_sym = st.selectbox(
                "Remove Holding from Local Journal",
                options=[h.get("symbol", "") for h in holdings if h.get("symbol")],
                key="rem_holding_sel",
            )
        with rem_col2:
            st.write("")
            st.write("")
            if st.button("🗑️ Remove Holding", use_container_width=True):
                if rem_sym:
                    remove_holding(rem_sym)
                    st.success(f"Removed {rem_sym}")
                    st.rerun()
    else:
        st.info("No active holdings recorded. Sync with Kotak Neo or add manually via the sidebar.")

    st.divider()
    st.subheader("🎯 Instant Position Sizing Calculator")
    st.caption("Calculate exact share quantities and GTT target/stop rupee exposure for any custom rupee amount per slot:")

    default_sim_cap = max(2000.0, float(round(float(swing_capital) / max(1, active_slots), -2)))
    sim_cap = st.number_input("Rupees to deploy per position", min_value=2000.0, value=default_sim_cap, step=1000.0)
    sizing_pool = picks if picks else radar[:5]
    if sim_cap > 0 and sizing_pool:
        if not picks:
            st.caption("*(Showing top Tier-2 Radar candidates since Tier-1 Picks list is currently empty)*")
        calc_rows = []
        for p in sizing_pool:
            cur_px = float(p.get("current_price") or 0.0)
            entry_px = float(p.get("pivot_buy_stop") or cur_px or 1.0)
            target = float(p.get("target_price") or entry_px * 1.12)
            stop = float(p.get("stop_loss") or entry_px * 0.96)
            shs = int(sim_cap // entry_px) if entry_px > 0 else 0
            inv = shs * entry_px
            t_pct = ((target / entry_px) - 1.0) * 100.0 if entry_px > 0 else 12.0
            s_pct = ((stop / entry_px) - 1.0) * 100.0 if entry_px > 0 else -4.0
            calc_rows.append({
                "Stock": p.get("name", p["ticker"].replace(".NS", "")),
                "LTP": f"₹{cur_px:,.2f}",
                "GTT Trigger": f"₹{entry_px:,.2f}",
                "Shares to Buy": f"{shs} shares",
                "Total Investment": f"₹{inv:,.2f}",
                "GTT Target": f"₹{target:,.2f} ({t_pct:+.1f}% | +₹{(target - entry_px) * shs:,.0f})",
                "GTT Stop": f"₹{stop:,.2f} ({s_pct:+.1f}% | -₹{(entry_px - stop) * shs:,.0f})",
            })
        st.dataframe(pd.DataFrame(calc_rows), use_container_width=True, hide_index=True)
    else:
        st.info("Run a live market scan in Tab 1 to populate Tier-1 / Tier-2 candidates for position sizing.")
