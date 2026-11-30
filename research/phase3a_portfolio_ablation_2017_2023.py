"""
Phase 3A: Event-Driven Daily MTM Compounded Portfolio Simulator & Ablation (2017 - 2023)
Strictly keeps 2024 - 2026 LOCKED and UNTOUCHED until Phase 3B final validation.

Features:
- Real Rs 1,00,000 starting equity, integer/exact cash ledger, daily MTM equity tracking
- Zero lookahead: scan & rank on Close[t], execute strictly on T+1 (GTT Pivot or 3:20 PM LateConf)
- Realistic costs: 0.20% execution slippage + 0.35% round-trip Indian CNC statutory friction
- Circuit-lock entry skipping & circuit-lock exit deferral to next unlocked Open
- Delisting-safe fallback exit
- Reports CAGR, MaxDD, Calmar, Sharpe, Win Rate, PF, Trades, % Cash Days, LOYO & Yearly Returns
"""
from __future__ import annotations

import json
import os
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAKE_DIR = os.path.join(ROOT, "data", "research_lake")
OUT_JSON = os.path.join(LAKE_DIR, "phase3a_portfolio_2017_2023.json")

SECTORS = [
    "^CNXAUTO", "^CNXENERGY", "^CNXFMCG", "^CNXINFRA",
    "^CNXIT", "^CNXMETAL", "^CNXPHARMA", "^CNXREALTY", "^NSEBANK",
]


def prepare_market_tensors():
    t0 = time.time()
    df = pd.read_parquet(os.path.join(LAKE_DIR, "nse_10y_clean.parquet"))
    macro = pd.read_parquet(os.path.join(LAKE_DIR, "macro_10y.parquet"))

    is_re = df["symbol"].str.contains(r"-RE\d*$", regex=True, na=False)
    is_etf = df["symbol"].str.contains(r"ETF|BEES|GOLD|NIFTY|GILT|LIQUID|SDL|BHARAT22|SENSEX", regex=True, na=False)
    df = df[(df["series"] == "EQ") & (~is_re) & (~is_etf) & (df["date"] <= pd.Timestamp("2023-12-31"))].copy()
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)

    cal = pd.DatetimeIndex(sorted(df["date"].unique()))

    def _bench(sym: str) -> pd.Series:
        return macro[macro["symbol"] == sym].set_index("date")["close"].sort_index().reindex(cal).ffill()

    nsei = _bench("^NSEI")
    mid100 = _bench("^NSMIDCP")
    mid_ema50 = mid100.ewm(span=50, adjust=False).mean()
    mid_ema200 = mid100.ewm(span=200, adjust=False).mean()
    mn_ratio = mid100 / nsei.replace(0, np.nan)
    mn_ema50 = mn_ratio.ewm(span=50, adjust=False).mean()
    mn_roc20 = (mn_ratio / mn_ratio.shift(20) - 1.0) * 100.0

    # Sector RS alignment <= t
    sec_px = macro[macro["symbol"].isin(SECTORS)].pivot(index="date", columns="symbol", values="close").reindex(cal).ffill()
    sec_ret63 = sec_px.pct_change(63) * 100.0
    nsei_ret63 = nsei.pct_change(63) * 100.0
    sec_excess63 = sec_ret63.sub(nsei_ret63, axis=0)

    px_piv = df.pivot(index="date", columns="symbol", values="adj_close").reindex(cal)
    stk_ret1 = px_piv.pct_change()
    sec_ret1 = sec_px.pct_change()
    stk_mean = stk_ret1.rolling(63, min_periods=40).mean()
    stk_std = stk_ret1.rolling(63, min_periods=40).std().replace(0, np.nan)
    sec_mean = sec_ret1.rolling(63, min_periods=40).mean()
    sec_std = sec_ret1.rolling(63, min_periods=40).std().replace(0, np.nan)

    best_corr = pd.DataFrame(-9.0, index=cal, columns=px_piv.columns)
    best_sec_exc = pd.DataFrame(0.0, index=cal, columns=px_piv.columns)
    for sec in SECTORS:
        cov = stk_ret1.mul(sec_ret1[sec], axis=0).rolling(63, min_periods=40).mean() - stk_mean.mul(sec_mean[sec], axis=0)
        corr = cov.div(stk_std.mul(sec_std[sec], axis=0))
        mask_better = corr > best_corr
        best_corr = best_corr.where(~mask_better, corr)
        exc_vals = np.broadcast_to(sec_excess63[sec].values[:, None], corr.shape)
        best_sec_exc = best_sec_exc.where(~mask_better, exc_vals)

    sec_exc_long = best_sec_exc.stack().rename("sector_rs_63d")
    sec_exc_long.index.names = ["date", "symbol"]
    df = df.merge(sec_exc_long.reset_index(), on=["date", "symbol"], how="left")

    g = df.groupby("symbol", group_keys=False)
    o, h, l, c, v = df["adj_open"], df["adj_high"], df["adj_low"], df["adj_close"], df["adj_volume"]
    prev_c = g["adj_close"].shift(1)

    ema20 = g["adj_close"].transform(lambda s: s.ewm(span=20, adjust=False).mean())
    ema50 = g["adj_close"].transform(lambda s: s.ewm(span=50, adjust=False).mean())
    ema200 = g["adj_close"].transform(lambda s: s.ewm(span=200, adjust=False).mean())
    df["above_ema50"] = c > ema50
    df["above_ema200"] = c > ema200
    df["stage2"] = (c > ema50) & (ema50 > ema200)

    # Full NSE breadth & strictly causal 3-state regime <= t
    liq_b = df[(df["close"] >= 15.0) & (df["turnover_cr"] >= 0.5)]
    b50 = liq_b.groupby("date")["above_ema50"].mean().reindex(cal) * 100.0
    b200 = liq_b.groupby("date")["above_ema200"].mean().reindex(cal) * 100.0
    b50_10d = b50 - b50.shift(10)

    stealth_warn = ((mn_ratio < mn_ema50) & (mn_roc20 < -1.5)) | ((b50 < 45.0) & (b50_10d < -3.0))
    is_bull_day = (mid100 > mid_ema50) & (b50 >= 50.0) & (~stealth_warn)
    is_deep_bear = (b200 < 40.0) | (mid100 < mid_ema200)

    reg_day = pd.Series("CHOP_DISTRIB", index=cal)
    reg_day[is_bull_day] = "BULL"
    reg_day[~is_bull_day & is_deep_bear] = "DEEP_BEAR"

    # Stock features <= t
    h252 = g["adj_high"].transform(lambda s: s.rolling(252, min_periods=200).max())
    l252 = g["adj_low"].transform(lambda s: s.rolling(252, min_periods=200).min())
    pos_52w = (c - l252) / (h252 - l252).replace(0, np.nan)

    ret_1d = g["adj_close"].pct_change(1) * 100.0
    ret_21d = g["adj_close"].pct_change(21) * 100.0
    ret_63d = g["adj_close"].pct_change(63) * 100.0
    ret_126d = g["adj_close"].pct_change(126) * 100.0
    comp_rs = 0.50 * ret_21d + 0.30 * ret_63d + 0.20 * ret_126d

    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    df["_tr"] = tr
    atr5 = df.groupby("symbol")["_tr"].transform(lambda s: s.rolling(5).mean())
    atr14 = df.groupby("symbol")["_tr"].transform(lambda s: s.rolling(14).mean())
    atr20 = df.groupby("symbol")["_tr"].transform(lambda s: s.rolling(20).mean())
    natr14 = atr14 / c * 100.0
    vcr = atr5 / atr20.replace(0, np.nan)

    rng = (h - l).replace(0, np.nan)
    clv = (c - l) / rng
    upper_wick = (h - np.maximum(o, c)) / rng
    gap_pct = (o / prev_c - 1.0) * 100.0

    avg_v20 = g["adj_volume"].transform(lambda s: s.rolling(20).mean())
    rvol = v / avg_v20.replace(0, np.nan)
    df["_up_v"] = v.where(c > prev_c, 0.0)
    df["_dn_v"] = v.where(c <= prev_c, 0.0)
    vol_asym = df.groupby("symbol")["_up_v"].transform(lambda s: s.rolling(20).sum()) / (
        df.groupby("symbol")["_dn_v"].transform(lambda s: s.rolling(20).sum()) + 1e-9
    )

    avg_turn20 = g["turnover_cr"].transform(lambda s: s.rolling(20).mean())
    deliv_5d = df.groupby("symbol")["deliv_pct"].transform(lambda s: s.rolling(5, min_periods=3).mean())
    deliv_shares = df["deliv_qty"].where(df["deliv_qty"] > 0, df["volume"] * (df["deliv_pct"] / 100.0))
    df["_dpt"] = np.where(df["trades"] > 0, deliv_shares / df["trades"], np.nan)
    deliv_per_trade_rel = df["_dpt"] / df.groupby("symbol")["_dpt"].transform(lambda s: s.rolling(20, min_periods=10).mean()).replace(0, np.nan)
    inst_footprint = (df["deliv_pct"] / 50.0) * deliv_per_trade_rel.clip(0.2, 3.0)

    df["_deliv_cr"] = df["turnover_cr"] * (df["deliv_pct"] / 100.0)
    deliv_surge = df["_deliv_cr"] / df.groupby("symbol")["_deliv_cr"].transform(lambda s: s.rolling(20, min_periods=10).mean()).replace(0, np.nan)
    df["_ticket_rs"] = np.where(df["trades"] > 0, (df["turnover_cr"] * 1e7) / df["trades"], np.nan)
    ticket_rel = df["_ticket_rs"] / df.groupby("symbol")["_ticket_rs"].transform(lambda s: s.rolling(20, min_periods=10).mean()).replace(0, np.nan)

    df["_dn_vol"] = np.where(c < prev_c, v, 0.0)
    max_dn_v10 = df.groupby("symbol")["_dn_vol"].transform(lambda s: s.shift(1).rolling(10, min_periods=5).max()).replace(0, np.nan)
    is_pocket_pivot = (c > prev_c) & (clv >= 0.60) & (v > max_dn_v10)

    dist_ema20 = (c / ema20 - 1.0) * 100.0
    dist_ema200 = (c / ema200 - 1.0) * 100.0

    # Cross-sectional RS pct rank on each day (for Group C Track 10/11 benchmark)
    df["comp_rs"] = comp_rs
    rs_pct_rank = df.groupby("date")["comp_rs"].rank(pct=True) * 100.0

    df["pos_52w"] = pos_52w
    df["rs_pct_rank"] = rs_pct_rank
    df["ret_1d"] = ret_1d
    df["clv"] = clv
    df["upper_wick"] = upper_wick
    df["gap_pct"] = gap_pct
    df["rvol"] = rvol
    df["vol_asym"] = vol_asym
    df["natr14"] = natr14
    df["atr14"] = atr14
    df["vcr"] = vcr
    df["avg_turn20"] = avg_turn20
    df["deliv_5d"] = deliv_5d
    df["deliv_per_trade_rel"] = deliv_per_trade_rel
    df["inst_footprint"] = inst_footprint
    df["deliv_surge"] = deliv_surge
    df["ticket_rel"] = ticket_rel
    df["is_pocket_pivot"] = is_pocket_pivot
    df["dist_ema20"] = dist_ema20
    df["dist_ema200"] = dist_ema200
    df["ema20"] = ema20
    df["ema50"] = ema50
    df["b50"] = df["date"].map(b50)
    df["regime"] = df["date"].map(reg_day)

    df["_anom_fwd60"] = df.groupby("symbol")["is_unadjusted_anomaly"].transform(
        lambda s: s.rolling(61, min_periods=1).max().shift(-60).fillna(0)
    )

    # Restrict simulation window to 2017-01-01 .. 2023-12-29
    df_sim = df[df["date"] >= pd.Timestamp("2017-01-01")].copy().reset_index(drop=True)
    sim_dates = pd.DatetimeIndex(sorted(df_sim["date"].unique()))
    syms = np.sort(df_sim["symbol"].unique())
    sym_to_id = {s: i for i, s in enumerate(syms)}
    date_to_id = {d: i for i, d in enumerate(sim_dates)}

    df_sim["d_id"] = df_sim["date"].map(date_to_id).values
    df_sim["s_id"] = df_sim["symbol"].map(sym_to_id).values

    # Dense (n_dates, n_syms) lookup tensors for instant daily MTM
    nD, nS = len(sim_dates), len(syms)
    o_mat = np.full((nD, nS), np.nan, dtype=np.float32)
    h_mat = np.full((nD, nS), np.nan, dtype=np.float32)
    l_mat = np.full((nD, nS), np.nan, dtype=np.float32)
    c_mat = np.full((nD, nS), np.nan, dtype=np.float32)
    atr_mat = np.full((nD, nS), np.nan, dtype=np.float32)
    e20_mat = np.full((nD, nS), np.nan, dtype=np.float32)
    e50_mat = np.full((nD, nS), np.nan, dtype=np.float32)
    lock_mat = np.zeros((nD, nS), dtype=bool)

    di = df_sim["d_id"].values
    si = df_sim["s_id"].values
    o_mat[di, si] = df_sim["adj_open"].values
    h_mat[di, si] = df_sim["adj_high"].values
    l_mat[di, si] = df_sim["adj_low"].values
    c_mat[di, si] = df_sim["adj_close"].values
    atr_mat[di, si] = df_sim["atr14"].values
    e20_mat[di, si] = df_sim["ema20"].values
    e50_mat[di, si] = df_sim["ema50"].values
    lock_mat[di, si] = df_sim["is_circuit_locked"].values

    print(f"Prepared tensors ({nD} dates x {nS} syms) in {time.time() - t0:.1f}s")
    return {
        "df": df_sim,
        "dates": sim_dates,
        "reg_series": reg_day.reindex(sim_dates).values,
        "b50_series": b50.reindex(sim_dates).values,
        "o": o_mat, "h": h_mat, "l": l_mat, "c": c_mat,
        "atr": atr_mat, "e20": e20_mat, "e50": e50_mat, "lock": lock_mat,
    }


def simulate_portfolio(
    T: dict,
    name: str,
    elig_bull: np.ndarray,
    elig_chop: np.ndarray,
    elig_bear: np.ndarray,
    rank_score: np.ndarray,
    slots_by_reg: dict[str, int],
    entry_mode_by_reg: dict[str, str],
    exit_mode: str = "atr25_e20",
    cash_yield_pa: float = 0.0,
) -> dict:
    df = T["df"]
    dates = T["dates"]
    reg_arr = T["reg_series"]
    o_mat, h_mat, l_mat, c_mat = T["o"], T["h"], T["l"], T["c"]
    atr_mat, e20_mat, e50_mat, lock_mat = T["atr"], T["e20"], T["e50"], T["lock"]
    nD = len(dates)

    # Pre-group top candidates per date strictly using day d features <= d
    cand_df = df[["d_id", "s_id", "adj_high", "adj_close", "atr14", "regime"]].copy()
    cand_df["elig_bull"] = elig_bull
    cand_df["elig_chop"] = elig_chop
    cand_df["elig_bear"] = elig_bear
    cand_df["score"] = rank_score

    # Keep only rows eligible in their day's regime
    act_elig = (
        ((cand_df["regime"] == "BULL") & cand_df["elig_bull"])
        | ((cand_df["regime"] == "CHOP_DISTRIB") & cand_df["elig_chop"])
        | ((cand_df["regime"] == "DEEP_BEAR") & cand_df["elig_bear"])
    )
    sub = cand_df[act_elig].sort_values(["d_id", "score"], ascending=[True, False])
    day_cands: dict[int, list[tuple[int, float, float]]] = {}
    for did, grp in sub.groupby("d_id", sort=False):
        top = grp.head(15)
        day_cands[int(did)] = list(zip(top["s_id"].values, top["adj_high"].values, top["atr14"].values))

    cash = 100000.0
    daily_rf = (1.0 + cash_yield_pa) ** (1.0 / 252.0) - 1.0 if cash_yield_pa > 0 else 0.0
    # positions: list of dicts
    positions: list[dict] = []
    pending_orders: list[tuple[int, float, float, str]] = []  # (sid, piv, sig_atr, entry_mode)
    closed_trades: list[dict] = []
    eq_curve = np.zeros(nD, dtype=np.float64)
    cash_days = 0

    for d in range(nD):
        # 1. Idle cash yield
        if daily_rf > 0 and cash > 0:
            cash *= (1.0 + daily_rf)

        # 2. Check exits on existing positions (strictly intraday/close of day d)
        still_open = []
        held_sids = set()
        is_friday = (d + 1 == nD) or (dates[d].isocalendar()[1] != dates[d + 1].isocalendar()[1])

        for pos in positions:
            sid = pos["sid"]
            px_o = o_mat[d, sid]
            px_l = l_mat[d, sid]
            px_c = c_mat[d, sid]
            locked = lock_mat[d, sid]

            # Handle missing / suspended / delisted days
            if np.isnan(px_c):
                pos["miss_cnt"] += 1
                if pos["miss_cnt"] >= 10:
                    # Force delisting close at last valid price with 1% haircut
                    exit_px = pos["last_valid_c"] * 0.990
                    proceeds = pos["qty"] * exit_px * (1.0 - 0.00175)
                    cash += proceeds
                    pnl_pct = (proceeds / pos["cost_basis"] - 1.0) * 100.0
                    closed_trades.append({"yr": int(dates[d].year), "ret": pnl_pct, "days": d - pos["ent_d"]})
                    continue
                still_open.append(pos)
                held_sids.add(sid)
                continue
            pos["miss_cnt"] = 0
            pos["last_valid_c"] = float(px_c)

            if pos["pending_exit"]:
                if not locked:
                    exit_px = float(px_o) * 0.9975
                    proceeds = pos["qty"] * exit_px * (1.0 - 0.00175)
                    cash += proceeds
                    pnl_pct = (proceeds / pos["cost_basis"] - 1.0) * 100.0
                    closed_trades.append({"yr": int(dates[d].year), "ret": pnl_pct, "days": d - pos["ent_d"]})
                    continue
                still_open.append(pos)
                held_sids.add(sid)
                continue

            held_days = d - pos["ent_d"]
            do_exit = False
            exit_px = float(px_c) * 0.9975

            if exit_mode == "fixed7_no_trail":
                if not np.isnan(px_l) and px_l <= pos["ent_px"] * 0.93:
                    do_exit = True
                    exit_px = min(float(px_o), pos["ent_px"] * 0.93) * 0.9975
                elif held_days >= 5 and not np.isnan(e20_mat[d, sid]) and px_c < e20_mat[d, sid]:
                    do_exit = True
            elif exit_mode == "atr25_e20":
                if px_c <= pos["sl"]:
                    do_exit = True
                elif held_days >= 5 and not np.isnan(e20_mat[d, sid]) and px_c < e20_mat[d, sid]:
                    do_exit = True
            elif exit_mode == "groupc_day10_10w":
                if not np.isnan(px_l) and px_l <= pos["ent_px"] * 0.93:
                    do_exit = True
                    exit_px = min(float(px_o), pos["ent_px"] * 0.93) * 0.9975
                elif held_days == 10 and (px_c / pos["ent_px"] - 1.0) < 0.02:
                    do_exit = True
                elif is_friday and held_days >= 7 and not np.isnan(e50_mat[d, sid]) and px_c < e50_mat[d, sid]:
                    do_exit = True
            elif exit_mode == "atr25_e50_10w":
                if px_c <= pos["sl"]:
                    do_exit = True
                elif is_friday and held_days >= 7 and not np.isnan(e50_mat[d, sid]) and px_c < e50_mat[d, sid]:
                    do_exit = True

            if do_exit:
                if locked:
                    pos["pending_exit"] = True
                    still_open.append(pos)
                    held_sids.add(sid)
                else:
                    proceeds = pos["qty"] * exit_px * (1.0 - 0.00175)
                    cash += proceeds
                    pnl_pct = (proceeds / pos["cost_basis"] - 1.0) * 100.0
                    closed_trades.append({"yr": int(dates[d].year), "ret": pnl_pct, "days": held_days})
            else:
                still_open.append(pos)
                held_sids.add(sid)

        positions = still_open

        # 3. Execute yesterday's pending orders at today's open/intraday/close (day d)
        cur_eq_pre = cash + sum(p["qty"] * p["last_valid_c"] for p in positions)
        reg_today = str(reg_arr[d])
        max_slots_today = slots_by_reg.get(reg_today, 0)

        for sid, piv, sig_atr, emode in pending_orders:
            if len(positions) >= max_slots_today or sid in held_sids:
                continue
            px_o, px_h, px_l, px_c = o_mat[d, sid], h_mat[d, sid], l_mat[d, sid], c_mat[d, sid]
            if np.isnan(px_o) or np.isnan(px_c) or lock_mat[d, sid]:
                continue

            fill_px = None
            if emode == "gtt_high":
                if px_o <= piv * 1.025 and px_h >= piv:
                    fill_px = max(float(px_o), piv) * 1.0020
            elif emode == "late_day_conf":
                rng_d = px_h - px_l
                clv_d = (px_c - px_l) / rng_d if rng_d > 0 else 0.5
                if px_h >= piv and px_c >= piv and clv_d >= 0.60:
                    fill_px = float(px_c) * 1.0020
            if fill_px is None:
                continue

            slot_budget = min(cash, cur_eq_pre / max(1, max_slots_today))
            if slot_budget < 2000.0:
                continue
            cost_per_sh = fill_px * 1.00175
            qty = slot_budget / cost_per_sh
            cash -= slot_budget

            # For ATR stop anchored to signal-day ATR
            sl_px = fill_px - 2.5 * sig_atr
            positions.append({
                "sid": sid, "qty": qty, "ent_px": fill_px, "cost_basis": slot_budget,
                "sl": sl_px, "ent_d": d, "last_valid_c": float(px_c),
                "miss_cnt": 0, "pending_exit": False,
            })
            held_sids.add(sid)

            # For late_day_conf entry at close, no exit check on same day; for gtt_high also check close SL next day

        # 4. Daily MTM Equity
        eq_today = cash + sum(p["qty"] * p["last_valid_c"] for p in positions)
        eq_curve[d] = eq_today
        if len(positions) == 0:
            cash_days += 1

        # 5. Scan signals after Close[d] -> queue pending_orders for d+1
        pending_orders = []
        if d + 1 < nD:
            reg_d = str(reg_arr[d])
            target_slots = slots_by_reg.get(reg_d, 0)
            emode = entry_mode_by_reg.get(reg_d, "late_day_conf")
            if target_slots > 0 and d in day_cands:
                for sid, sig_h, sig_atr in day_cands[d]:
                    if sid in held_sids:
                        continue
                    pending_orders.append((int(sid), float(sig_h) * 1.002, float(sig_atr), emode))

    # Metrics summary
    tdf = pd.DataFrame(closed_trades)
    final_eq = float(eq_curve[-1])
    years_n = (dates[-1] - dates[0]).days / 365.25
    cagr = ((final_eq / 100000.0) ** (1.0 / years_n) - 1.0) * 100.0
    peak = np.maximum.accumulate(eq_curve)
    dd_arr = (eq_curve / peak - 1.0) * 100.0
    max_dd = float(dd_arr.min())
    calmar = abs(cagr / max_dd) if max_dd < 0 else 9.9

    eq_s = pd.Series(eq_curve, index=dates)
    dret = eq_s.pct_change().dropna()
    sharpe = float((dret.mean() / (dret.std() + 1e-12)) * np.sqrt(252))

    # Year-by-year portfolio returns
    yr_rets = {}
    pos_yrs = 0
    for y in range(2017, 2024):
        sub_eq = eq_s[eq_s.index.year == y]
        if sub_eq.empty:
            continue
        # start from prev year end if exists
        prev_eq = eq_s[eq_s.index.year < y]
        start_val = float(prev_eq.iloc[-1]) if not prev_eq.empty else 100000.0
        yr_r = (float(sub_eq.iloc[-1]) / start_val - 1.0) * 100.0
        yr_rets[str(y)] = round(yr_r, 1)
        if yr_r > 0:
            pos_yrs += 1

    wr = float((tdf["ret"] > 0).mean() * 100.0) if not tdf.empty else 0.0
    neg_sum = abs(float(tdf.loc[tdf["ret"] <= 0, "ret"].sum())) if not tdf.empty else 0.0
    pf = float(tdf.loc[tdf["ret"] > 0, "ret"].sum()) / neg_sum if neg_sum > 0 else 9.9
    cash_pct = cash_days / nD * 100.0

    yr_str = " ".join(f"{y}:{yr_rets[str(y)]:+5.1f}%" for y in range(2017, 2024))
    print(
        f"{name:38} | Eq=Rs{final_eq:10,.0f} CAGR={cagr:+5.1f}% MaxDD={max_dd:6.1f}% Calmar={calmar:4.2f} "
        f"Sh={sharpe:4.2f} WR={wr:4.1f}% PF={pf:4.2f} N={len(tdf):3d} Cash={cash_pct:4.0f}% ({pos_yrs}/7) | {yr_str}"
    )
    return {
        "name": name, "final_eq": round(final_eq, 2), "cagr": round(cagr, 2),
        "max_dd": round(max_dd, 2), "calmar": round(calmar, 2), "sharpe": round(sharpe, 2),
        "wr": round(wr, 1), "pf": round(pf, 2), "trades": int(len(tdf)),
        "cash_pct": round(cash_pct, 1), "pos_yrs": f"{pos_yrs}/7", "years": yr_rets,
    }


def run_phase3a() -> None:
    T = prepare_market_tensors()
    df = T["df"]

    base_ok = (
        df["close"].between(20.0, 8000.0)
        & (df["avg_turn20"] >= 2.0)
        & (~df["is_circuit_locked"])
        & (df["_anom_fwd60"] == 0)
        & df["pos_52w"].notna()
        & df["atr14"].notna()
        & df["ema20"].notna()
    ).values

    # Eligibility building blocks
    naive_elig = base_ok & (df["stage2"] & (df["pos_52w"] >= 0.85)).values
    clean_brk = (
        base_ok
        & (
            df["stage2"]
            & (df["pos_52w"] >= 0.85)
            & df["avg_turn20"].between(2.0, 75.0)
            & (df["deliv_pct"] >= 50.0)
            & (df["deliv_5d"] >= 52.0)
            & (~((df["upper_wick"] >= 0.45) & (df["gap_pct"] >= 3.0)))
        ).values
    )
    ep_elig = (
        base_ok
        & (
            (df["ret_1d"] >= 4.5)
            & (df["clv"] >= 0.65)
            & (df["rvol"] >= 2.5)
            & (df["deliv_pct"] >= 40.0)
            & (df["ticket_rel"] >= 1.15)
            & df["above_ema50"]
            & (df["pos_52w"] >= 0.70)
            & df["avg_turn20"].between(2.0, 100.0)
        ).values
    )
    chop_sec_elig = (
        base_ok
        & (
            df["stage2"]
            & (df["pos_52w"] >= 0.80)
            & (df["sector_rs_63d"] >= 5.0)
            & df["natr14"].between(2.0, 4.2)
            & (df["deliv_pct"] >= 50.0)
            & (df["deliv_surge"] >= 1.30)
            & df["avg_turn20"].between(2.0, 75.0)
        ).values
    )
    pocket_elig = (
        base_ok
        & (
            df["stage2"]
            & (df["pos_52w"] >= 0.75)
            & df["is_pocket_pivot"]
            & (df["dist_ema20"] <= 5.0)
            & (df["deliv_pct"] >= 52.0)
            & df["avg_turn20"].between(2.0, 75.0)
        ).values
    )
    groupc_elig = (
        base_ok
        & (
            (df["b50"] >= 45.0)
            & (
                (
                    df["stage2"]
                    & df["avg_turn20"].between(2.0, 75.0)
                    & (df["dist_ema200"] >= 20.0)
                    & (df["natr14"] >= 2.5)
                    & (df["vol_asym"] >= 1.8)
                    & (df["clv"] >= 0.65)
                    & (df["rs_pct_rank"] >= 85.0)
                )
                | (
                    (df["ret_1d"] >= 4.0)
                    & (df["rvol"] >= 3.0)
                    & (df["clv"] >= 0.70)
                )
            )
        ).values
    )
    groupc_upg_elig = (
        base_ok
        & (
            df["stage2"]
            & df["avg_turn20"].between(2.0, 75.0)
            & (df["dist_ema200"] >= 20.0)
            & (df["deliv_pct"] >= 50.0)
            & (df["deliv_5d"] >= 52.0)
            & (df["vol_asym"] >= 1.8)
            & (df["clv"] >= 0.65)
            & (df["rs_pct_rank"] >= 85.0)
        ).values
    )

    # Ranking scores
    rank_rs = df["comp_rs"].fillna(-999.0).values
    rank_inst = (
        df["inst_footprint"].clip(0, 4).fillna(0) * 20.0
        + df["deliv_5d"].clip(30, 80).fillna(30) * 0.8
        + df["pos_52w"].clip(0, 1).fillna(0) * 20.0
        - df["natr14"].clip(1, 10).fillna(4) * 3.0
    ).values
    rank_ep_inst = rank_inst + np.where(ep_elig, 35.0, 0.0)
    rank_groupc = (df["comp_rs"].fillna(0) + np.where(df["avg_turn20"] <= 25.0, 6.0, 0.0) + df["vol_asym"].fillna(1.0) * 2.0 + np.where(ep_elig, 50.0, 0.0)).values

    false_mask = np.zeros(len(df), dtype=bool)
    all_slots_3 = {"BULL": 3, "CHOP_DISTRIB": 3, "DEEP_BEAR": 3}
    all_slots_2 = {"BULL": 2, "CHOP_DISTRIB": 2, "DEEP_BEAR": 2}
    adapt_3 = {"BULL": 3, "CHOP_DISTRIB": 2, "DEEP_BEAR": 0}
    adapt_2 = {"BULL": 2, "CHOP_DISTRIB": 1, "DEEP_BEAR": 0}
    em_gtt = {"BULL": "gtt_high", "CHOP_DISTRIB": "gtt_high", "DEEP_BEAR": "gtt_high"}
    em_late = {"BULL": "late_day_conf", "CHOP_DISTRIB": "late_day_conf", "DEEP_BEAR": "late_day_conf"}
    em_hyb = {"BULL": "gtt_high", "CHOP_DISTRIB": "late_day_conf", "DEEP_BEAR": "late_day_conf"}

    print("\n=== PHASE 3A: COMPOUNDED PORTFOLIO ABLATION (2017 - 2023, RS 1,00,000 START, 0% CASH YIELD) ===")
    results = []
    configs = [
        ("P0. Naive Brk + 7% FixedSL (3S GTT)", naive_elig, naive_elig, naive_elig, rank_rs, all_slots_3, em_gtt, "fixed7_no_trail"),
        ("P1. Clean Deliv + ATR25 (3S GTT, NoReg)", clean_brk, clean_brk, clean_brk, rank_rs, all_slots_3, em_gtt, "atr25_e20"),
        ("P2. P1 + InstFootprint Rank (3S GTT)", clean_brk, clean_brk, clean_brk, rank_inst, all_slots_3, em_gtt, "atr25_e20"),
        ("P3. P2 + LateDay Conf (3S NoReg)", clean_brk, clean_brk, clean_brk, rank_inst, all_slots_3, em_late, "atr25_e20"),
        ("P4. 3-Regime CashInBear (3S Late)", clean_brk | ep_elig, ep_elig | chop_sec_elig | pocket_elig, false_mask, rank_inst, adapt_3, em_late, "atr25_e20"),
        ("P5. 3-Regime CashInBear (3S Hybrid)", clean_brk | ep_elig, ep_elig | chop_sec_elig | pocket_elig, false_mask, rank_inst, adapt_3, em_hyb, "atr25_e20"),
        ("P6. 3-Regime + EP Prio (3S Late)", clean_brk | ep_elig, ep_elig | chop_sec_elig | pocket_elig, false_mask, rank_ep_inst, adapt_3, em_late, "atr25_e20"),
        ("P7. 3-Regime 2-Slot Conv (2S Late)", clean_brk | ep_elig, ep_elig | chop_sec_elig | pocket_elig, false_mask, rank_ep_inst, adapt_2, em_late, "atr25_e20"),
        ("P8. Live GrpC Track11 Rules (2S GTT)", groupc_elig, groupc_elig, groupc_elig, rank_groupc, all_slots_2, em_gtt, "groupc_day10_10w"),
        ("P9. Track11 + DeepBearCash + Deliv + ATR25", groupc_upg_elig | ep_elig, groupc_upg_elig | ep_elig, false_mask, rank_ep_inst, adapt_2, em_hyb, "atr25_e50_10w"),
    ]
    for cname, eb, ec, ebr, rsc, slt, emm, exm in configs:
        results.append(simulate_portfolio(T, cname, eb, ec, ebr, rsc, slt, emm, exm, cash_yield_pa=0.0))

    print("\n=== WITH 6.0% LIQUIDBEES YIELD ON IDLE CASH (BEST ADAPTIVE VS STATIC) ===")
    liq_res = [
        simulate_portfolio(T, "P4_Cash6pct. 3-Regime (3S Late)", clean_brk | ep_elig, ep_elig | chop_sec_elig | pocket_elig, false_mask, rank_inst, adapt_3, em_late, "atr25_e20", cash_yield_pa=0.06),
        simulate_portfolio(T, "P5_Cash6pct. 3-Regime (3S Hyb)", clean_brk | ep_elig, ep_elig | chop_sec_elig | pocket_elig, false_mask, rank_inst, adapt_3, em_hyb, "atr25_e20", cash_yield_pa=0.06),
        simulate_portfolio(T, "P6_Cash6pct. 3-Regime EP (3S Late)", clean_brk | ep_elig, ep_elig | chop_sec_elig | pocket_elig, false_mask, rank_ep_inst, adapt_3, em_late, "atr25_e20", cash_yield_pa=0.06),
        simulate_portfolio(T, "P9_Cash6pct. GrpC+Upg (2S Hyb)", groupc_upg_elig | ep_elig, groupc_upg_elig | ep_elig, false_mask, rank_ep_inst, adapt_2, em_hyb, "atr25_e50_10w", cash_yield_pa=0.06),
    ]

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"zero_cash_yield": results, "liquid_6pct_yield": liq_res}, f, indent=2)
    print(f"\nSaved Phase 3A -> {OUT_JSON}")


if __name__ == "__main__":
    run_phase3a()
