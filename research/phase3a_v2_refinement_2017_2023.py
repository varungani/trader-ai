"""
Phase 3A-v2: Targeted Portfolio Refinement & Stress Tests (2017 - 2023 ONLY)
Fixes the two diagnostics observed in Phase 3A:
1. Balanced Institutional + RS + Capped-EP ranking (prevents EP from crowding out 2023 trends)
2. Regime defense on open positions when market flips to DEEP_BEAR (optional 10EMA tighten)
3. Liquidity/Slippage stress test (standard 0.20%+0.35% vs double-cost 0.40%+0.35%)
Strictly freezes 2024 - 2026 UNTOUCHED until Phase 3B final blind test.
"""
from __future__ import annotations

import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))
from phase3a_portfolio_ablation_2017_2023 import prepare_market_tensors, LAKE_DIR

OUT_JSON = os.path.join(LAKE_DIR, "phase3a_v2_refinement.json")


def sim_portfolio_v2(
    T: dict,
    name: str,
    elig_bull: np.ndarray,
    elig_chop: np.ndarray,
    elig_bear: np.ndarray,
    rank_score: np.ndarray,
    slots_by_reg: dict[str, int],
    entry_mode_by_reg: dict[str, str],
    bear_defense: bool = False,
    slip_pct: float = 0.0020,
    cnc_half_pct: float = 0.00175,
    cash_yield_pa: float = 0.06,
) -> dict:
    df = T["df"]
    dates = T["dates"]
    reg_arr = T["reg_series"]
    o_mat, h_mat, l_mat, c_mat = T["o"], T["h"], T["l"], T["c"]
    atr_mat, e20_mat, lock_mat = T["atr"], T["e20"], T["lock"]
    nD = len(dates)

    # Compute EMA10 matrix cleanly from close matrix along axis 0? Fast EWM via pandas
    e10_mat = pd.DataFrame(c_mat).ewm(span=10, adjust=False).mean().values.astype(np.float32)

    cand_df = df[["d_id", "s_id", "adj_high", "atr14", "regime"]].copy()
    cand_df["elig_bull"] = elig_bull
    cand_df["elig_chop"] = elig_chop
    cand_df["elig_bear"] = elig_bear
    cand_df["score"] = rank_score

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
    positions: list[dict] = []
    pending_orders: list[tuple[int, float, float, str]] = []
    closed_trades: list[dict] = []
    eq_curve = np.zeros(nD, dtype=np.float64)
    cash_days = 0

    for d in range(nD):
        if daily_rf > 0 and cash > 0:
            cash *= (1.0 + daily_rf)

        reg_today = str(reg_arr[d])
        still_open = []
        held_sids = set()

        for pos in positions:
            sid = pos["sid"]
            px_o, px_c, locked = o_mat[d, sid], c_mat[d, sid], lock_mat[d, sid]
            if np.isnan(px_c):
                pos["miss_cnt"] += 1
                if pos["miss_cnt"] >= 10:
                    exit_px = pos["last_valid_c"] * 0.990
                    proceeds = pos["qty"] * exit_px * (1.0 - cnc_half_pct)
                    cash += proceeds
                    closed_trades.append({"yr": int(dates[d].year), "ret": (proceeds / pos["cost_basis"] - 1.0) * 100.0})
                    continue
                still_open.append(pos)
                held_sids.add(sid)
                continue
            pos["miss_cnt"] = 0
            pos["last_valid_c"] = float(px_c)

            if pos["pending_exit"]:
                if not locked:
                    exit_px = float(px_o) * (1.0 - slip_pct)
                    proceeds = pos["qty"] * exit_px * (1.0 - cnc_half_pct)
                    cash += proceeds
                    closed_trades.append({"yr": int(dates[d].year), "ret": (proceeds / pos["cost_basis"] - 1.0) * 100.0})
                    continue
                still_open.append(pos)
                held_sids.add(sid)
                continue

            held_days = d - pos["ent_d"]
            do_exit = False
            if px_c <= pos["sl"]:
                do_exit = True
            elif bear_defense and reg_today == "DEEP_BEAR" and held_days >= 3 and px_c < e10_mat[d, sid]:
                # Tighten open winners/laggards to 10EMA when market crashes into DEEP_BEAR
                do_exit = True
            elif held_days >= 5 and not np.isnan(e20_mat[d, sid]) and px_c < e20_mat[d, sid]:
                do_exit = True

            if do_exit:
                if locked:
                    pos["pending_exit"] = True
                    still_open.append(pos)
                    held_sids.add(sid)
                else:
                    exit_px = float(px_c) * (1.0 - slip_pct)
                    proceeds = pos["qty"] * exit_px * (1.0 - cnc_half_pct)
                    cash += proceeds
                    closed_trades.append({"yr": int(dates[d].year), "ret": (proceeds / pos["cost_basis"] - 1.0) * 100.0})
            else:
                still_open.append(pos)
                held_sids.add(sid)

        positions = still_open
        cur_eq_pre = cash + sum(p["qty"] * p["last_valid_c"] for p in positions)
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
                    fill_px = max(float(px_o), piv) * (1.0 + slip_pct)
            elif emode == "late_day_conf":
                rng_d = px_h - px_l
                clv_d = (px_c - px_l) / rng_d if rng_d > 0 else 0.5
                if px_h >= piv and px_c >= piv and clv_d >= 0.60:
                    fill_px = float(px_c) * (1.0 + slip_pct)
            if fill_px is None:
                continue

            slot_budget = min(cash, cur_eq_pre / max(1, max_slots_today))
            if slot_budget < 2000.0:
                continue
            qty = slot_budget / (fill_px * (1.0 + cnc_half_pct))
            cash -= slot_budget
            positions.append({
                "sid": sid, "qty": qty, "ent_px": fill_px, "cost_basis": slot_budget,
                "sl": fill_px - 2.5 * sig_atr, "ent_d": d, "last_valid_c": float(px_c),
                "miss_cnt": 0, "pending_exit": False,
            })
            held_sids.add(sid)

        eq_today = cash + sum(p["qty"] * p["last_valid_c"] for p in positions)
        eq_curve[d] = eq_today
        if len(positions) == 0:
            cash_days += 1

        pending_orders = []
        if d + 1 < nD and max_slots_today > 0 and d in day_cands:
            emode = entry_mode_by_reg.get(reg_today, "late_day_conf")
            for sid, sig_h, sig_atr in day_cands[d]:
                if sid not in held_sids:
                    pending_orders.append((int(sid), float(sig_h) * 1.002, float(sig_atr), emode))

    tdf = pd.DataFrame(closed_trades)
    final_eq = float(eq_curve[-1])
    years_n = (dates[-1] - dates[0]).days / 365.25
    cagr = ((final_eq / 100000.0) ** (1.0 / years_n) - 1.0) * 100.0
    peak = np.maximum.accumulate(eq_curve)
    max_dd = float(((eq_curve / peak - 1.0) * 100.0).min())
    calmar = abs(cagr / max_dd) if max_dd < 0 else 9.9
    eq_s = pd.Series(eq_curve, index=dates)
    dret = eq_s.pct_change().dropna()
    sharpe = float((dret.mean() / (dret.std() + 1e-12)) * np.sqrt(252))

    yr_rets = {}
    pos_yrs = 0
    for y in range(2017, 2024):
        sub_eq = eq_s[eq_s.index.year == y]
        prev_eq = eq_s[eq_s.index.year < y]
        start_v = float(prev_eq.iloc[-1]) if not prev_eq.empty else 100000.0
        yr_r = (float(sub_eq.iloc[-1]) / start_v - 1.0) * 100.0
        yr_rets[str(y)] = round(yr_r, 1)
        if yr_r > 0:
            pos_yrs += 1

    wr = float((tdf["ret"] > 0).mean() * 100.0) if not tdf.empty else 0.0
    neg_sum = abs(float(tdf.loc[tdf["ret"] <= 0, "ret"].sum())) if not tdf.empty else 0.0
    pf = float(tdf.loc[tdf["ret"] > 0, "ret"].sum()) / neg_sum if neg_sum > 0 else 9.9
    cash_pct = cash_days / nD * 100.0
    yr_str = " ".join(f"{y}:{yr_rets[str(y)]:+5.1f}%" for y in range(2017, 2024))
    print(
        f"{name:40} | Eq=Rs{final_eq:10,.0f} CAGR={cagr:+5.1f}% DD={max_dd:5.1f}% Cal={calmar:4.2f} "
        f"Sh={sharpe:4.2f} WR={wr:4.1f}% PF={pf:4.2f} N={len(tdf):3d} ({pos_yrs}/7) | {yr_str}"
    )
    return {
        "name": name, "final_eq": round(final_eq, 2), "cagr": round(cagr, 2),
        "max_dd": round(max_dd, 2), "calmar": round(calmar, 2), "sharpe": round(sharpe, 2),
        "wr": round(wr, 1), "pf": round(pf, 2), "trades": int(len(tdf)), "pos_yrs": f"{pos_yrs}/7", "years": yr_rets,
    }


def main():
    T = prepare_market_tensors()
    df = T["df"]
    base_ok = (
        df["close"].between(20.0, 8000.0)
        & (df["avg_turn20"] >= 2.0)
        & (~df["is_circuit_locked"])
        & (df["_anom_fwd60"] == 0)
        & df["pos_52w"].notna() & df["atr14"].notna() & df["ema20"].notna()
    ).values

    clean_brk = base_ok & (
        df["stage2"] & (df["pos_52w"] >= 0.85) & df["avg_turn20"].between(2.0, 75.0)
        & (df["deliv_pct"] >= 50.0) & (df["deliv_5d"] >= 52.0)
        & (~((df["upper_wick"] >= 0.45) & (df["gap_pct"] >= 3.0)))
    ).values
    chop_calm_brk = clean_brk & (df["natr14"] <= 4.5).values
    ep_elig = base_ok & (
        (df["ret_1d"] >= 4.5) & (df["clv"] >= 0.65) & (df["rvol"] >= 2.5)
        & (df["deliv_pct"] >= 40.0) & (df["ticket_rel"] >= 1.15)
        & df["above_ema50"] & (df["pos_52w"] >= 0.70) & df["avg_turn20"].between(2.0, 100.0)
    ).values
    chop_sec_elig = base_ok & (
        df["stage2"] & (df["pos_52w"] >= 0.80) & (df["sector_rs_63d"] >= 5.0)
        & df["natr14"].between(2.0, 4.2) & (df["deliv_pct"] >= 50.0)
        & (df["deliv_surge"] >= 1.30) & df["avg_turn20"].between(2.0, 75.0)
    ).values
    pocket_elig = base_ok & (
        df["stage2"] & (df["pos_52w"] >= 0.75) & df["is_pocket_pivot"]
        & (df["dist_ema20"] <= 5.0) & (df["deliv_pct"] >= 52.0) & df["avg_turn20"].between(2.0, 75.0)
    ).values

    # Balanced Rank Score: InstFootprint + Deliv5D + Composite RS (capped) + Pos52W + modest EP (+12)
    rank_bal = (
        df["inst_footprint"].clip(0, 3.5).fillna(0) * 18.0
        + df["deliv_5d"].clip(30, 80).fillna(30) * 0.7
        + df["comp_rs"].clip(-20, 80).fillna(0) * 0.45
        + df["pos_52w"].clip(0, 1).fillna(0) * 20.0
        - df["natr14"].clip(1, 10).fillna(4) * 2.5
        + np.where(ep_elig, 12.0, 0.0)
    ).values

    false_m = np.zeros(len(df), dtype=bool)
    all_3 = {"BULL": 3, "CHOP_DISTRIB": 3, "DEEP_BEAR": 3}
    adapt_3 = {"BULL": 3, "CHOP_DISTRIB": 2, "DEEP_BEAR": 0}
    adapt_2 = {"BULL": 2, "CHOP_DISTRIB": 1, "DEEP_BEAR": 0}
    em_late = {"BULL": "late_day_conf", "CHOP_DISTRIB": "late_day_conf", "DEEP_BEAR": "late_day_conf"}

    bull_pool = clean_brk | ep_elig
    chop_pool = chop_calm_brk | ep_elig | chop_sec_elig | pocket_elig

    print("\n=== PHASE 3A-v2: REFINEMENT & STRESS TESTS (2017 - 2023, 6% CASH YIELD ON IDLE) ===")
    res = [
        sim_portfolio_v2(T, "V1. Static Clean+BalRank (3S NoReg)", clean_brk | ep_elig, clean_brk | ep_elig, clean_brk | ep_elig, rank_bal, all_3, em_late, False),
        sim_portfolio_v2(T, "V2. 3-Regime+BalRank (3S NoBearDef)", bull_pool, chop_pool, false_m, rank_bal, adapt_3, em_late, False),
        sim_portfolio_v2(T, "V3. 3-Regime+BalRank+BearDefense (3S)", bull_pool, chop_pool, false_m, rank_bal, adapt_3, em_late, True),
        sim_portfolio_v2(T, "V4. 3-Regime+BalRank+BearDefense (2S)", bull_pool, chop_pool, false_m, rank_bal, adapt_2, em_late, True),
        sim_portfolio_v2(T, "V5. V3 w/ ZERO Cash Yield (Pure Alpha)", bull_pool, chop_pool, false_m, rank_bal, adapt_3, em_late, True, cash_yield_pa=0.0),
        sim_portfolio_v2(T, "V6. V3 w/ DOUBLE Slippage (1.15% RT!)", bull_pool, chop_pool, false_m, rank_bal, adapt_3, em_late, True, slip_pct=0.0040),
        sim_portfolio_v2(T, "V7. V4 (2S) w/ DOUBLE Slippage", bull_pool, chop_pool, false_m, rank_bal, adapt_2, em_late, True, slip_pct=0.0040),
    ]
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"Saved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
