"""
Phase 4: Forensic Trade-Ledger Audit, Outlier-Trim, Worst-Peak Start, STCG Tax, and Loss Anatomy EDA
Audits V1 (No Gate), G4 (Not_DeepBear + 10EMA Defense), and G7 (~Stealth_Bear_Warn) on 2017 - 2026.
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
from phase3b_blind_holdout_2024_2026 import prepare_full_10y_tensors, LAKE_DIR, build_cands

OUT_JSON = os.path.join(LAKE_DIR, "phase4_forensic_loss_eda.json")


def run_detailed_sim(
    T: dict,
    cands: dict,
    feat_lookup: dict[tuple[int, int], dict],
    sym_names: np.ndarray,
    start_date: str,
    end_date: str,
    bear_defense: bool,
    cash_yield_pa: float = 0.06,
    stcg_tax_rate: float = 0.0,
) -> tuple[dict, pd.DataFrame]:
    dates = T["dates"]
    reg_arr = T["reg_series"]
    o_mat, h_mat, l_mat, c_mat = T["o"], T["h"], T["l"], T["c"]
    e10_mat, e20_mat, lock_mat = T["e10"], T["e20"], T["lock"]

    mask_w = (dates >= pd.Timestamp(start_date)) & (dates <= pd.Timestamp(end_date))
    d_idxs = np.where(mask_w)[0]
    d0, d1 = int(d_idxs[0]), int(d_idxs[-1])

    cash = 100000.0
    daily_rf = (1.0 + cash_yield_pa) ** (1.0 / 252.0) - 1.0 if cash_yield_pa > 0 else 0.0
    positions: list[dict] = []
    pending_orders: list[tuple[int, float, float]] = []
    trades: list[dict] = []
    eq_curve = np.zeros(len(d_idxs), dtype=np.float64)
    yr_realized_pnl: dict[int, float] = {}

    for step_i, d in enumerate(range(d0, d1 + 1)):
        if daily_rf > 0 and cash > 0:
            cash *= (1.0 + daily_rf)

        cur_yr = int(dates[d].year)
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
                    proceeds = pos["qty"] * exit_px * (1.0 - 0.00175)
                    cash += proceeds
                    pnl_rs = proceeds - pos["cost_basis"]
                    yr_realized_pnl[cur_yr] = yr_realized_pnl.get(cur_yr, 0.0) + pnl_rs
                    trades.append({**pos["meta"], "symbol": str(sym_names[sid]), "ent_date": str(dates[pos["ent_d"]].date()), "exit_date": str(dates[d].date()), "ent_px": round(pos["ent_px"], 2), "exit_px": round(exit_px, 2), "days": d - pos["ent_d"], "ret": round(pnl_rs / pos["cost_basis"] * 100.0, 2), "reason": "DELIST_FALLBACK"})
                    continue
                still_open.append(pos)
                held_sids.add(sid)
                continue
            pos["miss_cnt"] = 0
            pos["last_valid_c"] = float(px_c)

            if pos["pending_exit"]:
                if not locked:
                    exit_px = float(px_o) * 0.9980
                    proceeds = pos["qty"] * exit_px * (1.0 - 0.00175)
                    cash += proceeds
                    pnl_rs = proceeds - pos["cost_basis"]
                    yr_realized_pnl[cur_yr] = yr_realized_pnl.get(cur_yr, 0.0) + pnl_rs
                    trades.append({**pos["meta"], "symbol": str(sym_names[sid]), "ent_date": str(dates[pos["ent_d"]].date()), "exit_date": str(dates[d].date()), "ent_px": round(pos["ent_px"], 2), "exit_px": round(exit_px, 2), "days": d - pos["ent_d"], "ret": round(pnl_rs / pos["cost_basis"] * 100.0, 2), "reason": pos["pending_reason"] + "_LOCKED"})
                    continue
                still_open.append(pos)
                held_sids.add(sid)
                continue

            held_days = d - pos["ent_d"]
            reason = None
            if px_c <= pos["sl"]:
                reason = "GAP_BELOW_SL" if float(px_o) < pos["sl"] else "ATR_SL"
            elif bear_defense and reg_today == "DEEP_BEAR" and held_days >= 3 and not np.isnan(e10_mat[d, sid]) and px_c < e10_mat[d, sid]:
                reason = "BEAR_10EMA"
            elif held_days >= 5 and not np.isnan(e20_mat[d, sid]) and px_c < e20_mat[d, sid]:
                reason = "TRAIL_20EMA"

            if reason is not None:
                if locked:
                    pos["pending_exit"] = True
                    pos["pending_reason"] = reason
                    still_open.append(pos)
                    held_sids.add(sid)
                else:
                    exit_px = float(px_c) * 0.9980
                    proceeds = pos["qty"] * exit_px * (1.0 - 0.00175)
                    cash += proceeds
                    pnl_rs = proceeds - pos["cost_basis"]
                    yr_realized_pnl[cur_yr] = yr_realized_pnl.get(cur_yr, 0.0) + pnl_rs
                    trades.append({**pos["meta"], "symbol": str(sym_names[sid]), "ent_date": str(dates[pos["ent_d"]].date()), "exit_date": str(dates[d].date()), "ent_px": round(pos["ent_px"], 2), "exit_px": round(exit_px, 2), "days": held_days, "ret": round(pnl_rs / pos["cost_basis"] * 100.0, 2), "reason": reason})
            else:
                still_open.append(pos)
                held_sids.add(sid)

        positions = still_open
        cur_eq_pre = cash + sum(p["qty"] * p["last_valid_c"] for p in positions)
        max_slots_today = 3 if reg_today == "BULL" else 0

        for sig_d, sid, piv, sig_atr in pending_orders:
            if len(positions) >= max_slots_today or sid in held_sids:
                continue
            px_o, px_h, px_l, px_c = o_mat[d, sid], h_mat[d, sid], l_mat[d, sid], c_mat[d, sid]
            if np.isnan(px_o) or np.isnan(px_c) or lock_mat[d, sid]:
                continue
            rng_d = px_h - px_l
            clv_d = (px_c - px_l) / rng_d if rng_d > 0 else 0.5
            if not (px_h >= piv and px_c >= piv and clv_d >= 0.60):
                continue

            fill_px = float(px_c) * 1.0020
            slot_budget = min(cash, cur_eq_pre / max(1, max_slots_today))
            if slot_budget < 2000.0:
                continue
            qty = slot_budget / (fill_px * 1.00175)
            cash -= slot_budget

            sig_meta = dict(feat_lookup.get((sig_d, sid), {}))
            prev_c_val = c_mat[sig_d, sid]
            sig_meta["t1_gap_pct"] = round(float((px_o / prev_c_val - 1.0) * 100.0), 2) if prev_c_val > 0 else 0.0
            sig_meta["t1_chg_pct"] = round(float((px_c / prev_c_val - 1.0) * 100.0), 2) if prev_c_val > 0 else 0.0
            sig_meta["t1_clv"] = round(float(clv_d), 2)

            positions.append({
                "sid": sid, "qty": qty, "ent_px": fill_px, "cost_basis": slot_budget,
                "sl": fill_px - 2.5 * sig_atr, "ent_d": d, "last_valid_c": float(px_c),
                "miss_cnt": 0, "pending_exit": False, "pending_reason": "", "meta": sig_meta,
            })
            held_sids.add(sid)

        # Deduct conservative annual STCG tax at year-end on positive realized gains
        is_yr_end = (d == d1) or (dates[d].year != dates[d + 1].year)
        if stcg_tax_rate > 0 and is_yr_end:
            yr_net = yr_realized_pnl.get(cur_yr, 0.0)
            if yr_net > 0:
                tax = yr_net * stcg_tax_rate
                cash = max(0.0, cash - tax)

        eq_curve[step_i] = cash + sum(p["qty"] * p["last_valid_c"] for p in positions)
        pending_orders = []
        if d < d1 and max_slots_today > 0 and d in cands:
            for sid, sig_h, sig_atr in cands[d]:
                if sid not in held_sids:
                    pending_orders.append((d, int(sid), float(sig_h) * 1.002, float(sig_atr)))

    w_dates = dates[d0:d1 + 1]
    final_eq = float(eq_curve[-1])
    years_n = max(0.2, (w_dates[-1] - w_dates[0]).days / 365.25)
    cagr = ((final_eq / 100000.0) ** (1.0 / years_n) - 1.0) * 100.0
    peak = np.maximum.accumulate(eq_curve)
    max_dd = float(((eq_curve / peak - 1.0) * 100.0).min())
    tdf = pd.DataFrame(trades)
    summary = {"final_eq": round(final_eq, 2), "cagr": round(cagr, 2), "max_dd": round(max_dd, 2), "trades": int(len(tdf))}
    return summary, tdf


def main():
    T = prepare_full_10y_tensors()
    df = T["df"]
    dates = T["dates"]
    nsei = T["nsei"].reindex(dates)
    mid100 = T["mid100"].reindex(dates)
    b50 = T["b50"].reindex(dates)
    b200 = T["b200"].reindex(dates)
    stealth_warn = T["stealth_warn"].reindex(dates).fillna(False)
    mid_e200 = mid100.ewm(span=200, adjust=False).mean()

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
    ep_elig = base_ok & (
        (df["ret_1d"] >= 4.5) & (df["clv"] >= 0.65) & (df["rvol"] >= 2.5)
        & (df["deliv_pct"] >= 40.0) & (df["ticket_rel"] >= 1.15)
        & df["above_ema50"] & (df["pos_52w"] >= 0.70) & df["avg_turn20"].between(2.0, 100.0)
    ).values
    v1_pool = clean_brk | ep_elig

    rank_bal = (
        df["inst_footprint"].clip(0, 3.5).fillna(0) * 18.0
        + df["deliv_5d"].clip(30, 80).fillna(30) * 0.7
        + df["comp_rs"].clip(-20, 80).fillna(0) * 0.45
        + df["pos_52w"].clip(0, 1).fillna(0) * 20.0
        - df["natr14"].clip(1, 10).fillna(4) * 2.5
        + np.where(ep_elig, 12.0, 0.0)
    ).values
    cands = build_cands(df, v1_pool, v1_pool, v1_pool, rank_bal)

    # Feature lookup dictionary ONLY for candidate rows (fast ~1s)
    cand_rows = df[v1_pool]
    feat_cols = ["deliv_pct", "deliv_5d", "avg_turn20", "natr14", "dist_ema20", "dist_ema200", "rvol", "upper_wick", "comp_rs", "sector_rs_63d", "deliv_surge", "inst_footprint"]
    feat_lookup = {}
    for row in cand_rows[["d_id", "s_id"] + feat_cols].itertuples(index=False):
        feat_lookup[(int(row[0]), int(row[1]))] = {fc: round(float(val), 2) if pd.notna(val) else 0.0 for fc, val in zip(feat_cols, row[2:])}

    sym_names = np.sort(df["symbol"].unique())
    g4_sig = (mid100 >= mid_e200) & (b200 >= 40.0)
    g7_sig = ~stealth_warn
    v1_sig = pd.Series(True, index=dates)

    audit_out = {}
    for model_name, sig_s, bdef in [
        ("V1_NoRegime", v1_sig, False),
        ("G4_NotDeepBear_10EMA", g4_sig, True),
        ("G7_NoStealthWarn", g7_sig, False),
    ]:
        T["reg_series"] = np.where(sig_s.reindex(dates).fillna(False).values, "BULL", "DEEP_BEAR")
        summ, tdf = run_detailed_sim(T, cands, feat_lookup, sym_names, "2017-01-01", "2026-11-27", bdef, cash_yield_pa=0.06, stcg_tax_rate=0.0)

        # 1. Outlier-Trim Audit
        rets_s = sorted(tdf["ret"].tolist())
        t3, t5 = rets_s[:-3], rets_s[:-5]
        def _pf(arr):
            neg = abs(sum(x for x in arr if x <= 0))
            return round(sum(x for x in arr if x > 0) / neg, 2) if neg > 0 else 9.9

        print(f"\n==================== {model_name} (10Y: {summ}) ====================")
        print(f"  Outlier-Trim: Full PF={_pf(rets_s)} Avg={np.mean(rets_s):+.2f}% | NoTop3 Avg={np.mean(t3):+.2f}% PF={_pf(t3)} | NoTop5 Avg={np.mean(t5):+.2f}% PF={_pf(t5)}")
        print(f"  Liquidity Check: Median AvgTurn20={tdf['avg_turn20'].median():.1f} Cr | Min={tdf['avg_turn20'].min():.1f} Cr | Trades <5 Cr={(tdf['avg_turn20']<5).mean()*100:.1f}%")

        # Top 8 Winners & Worst 8 Losers
        print("  --- TOP 8 WINNERS ---")
        print(tdf.sort_values("ret", ascending=False).head(8)[["symbol", "ent_date", "exit_date", "ent_px", "exit_px", "days", "ret", "deliv_pct", "avg_turn20", "reason"]].to_string(index=False))
        print("  --- WORST 8 LOSERS ---")
        print(tdf.sort_values("ret", ascending=True).head(8)[["symbol", "ent_date", "exit_date", "ent_px", "exit_px", "days", "ret", "t1_chg_pct", "deliv_pct", "natr14", "reason"]].to_string(index=False))

        # Worst-Peak Starts & Conservative 20% STCG Tax Simulation!
        print("  --- WORST-PEAK START SURVIVAL & POST-20%-STCG TAX (Rs 1,00,000 start) ---")
        peak_res = {}
        for pname, sdate in [
            ("Full_10Y_w_20pct_STCG", "2017-01-01"),
            ("Jan2018_Peak_Start", "2018-01-15"),
            ("Feb2020_CovidPeak_Start", "2020-02-10"),
            ("Oct2021_Peak_Start", "2021-10-18"),
            ("Sep2024_Peak_Start", "2024-09-18"),
        ]:
            tax = 0.20 if pname == "Full_10Y_w_20pct_STCG" else 0.0
            psumm, _ = run_detailed_sim(T, cands, feat_lookup, sym_names, sdate, "2026-11-27", bdef, cash_yield_pa=0.06, stcg_tax_rate=tax)
            print(f"    {pname:25}: Eq=Rs{psumm['final_eq']:10,.0f} CAGR={psumm['cagr']:+5.1f}% MaxDD={psumm['max_dd']:6.1f}% Trades={psumm['trades']}")
            peak_res[pname] = psumm

        # Loss Anatomy inside ACTUAL trades of this model
        win_t = tdf[tdf["ret"] > 0]
        los_t = tdf[tdf["ret"] <= 0]
        sev_los = tdf[tdf["ret"] <= -6.0]
        print("  --- LOSS ANATOMY (BY EXIT REASON & HOLDING DURATION) ---")
        by_reason = tdf.groupby("reason").agg(n=("ret", "count"), avg=("ret", "mean"), wr=("ret", lambda x: (x > 0).mean() * 100)).round(2)
        print(by_reason.to_string())

        tdf["dur_bucket"] = pd.cut(tdf["days"], bins=[-1, 2, 5, 10, 20, 999], labels=["0-2d", "3-5d", "6-10d", "11-20d", "21+d"])
        print("  By Hold Days:")
        print(tdf.groupby("dur_bucket", observed=False).agg(n=("ret", "count"), avg=("ret", "mean"), wr=("ret", lambda x: (x > 0).mean() * 100)).round(2).to_string())

        print("  Feature Medians: WINNERS vs SEVERE LOSERS (<=-6%) on ACTUAL triggered trades:")
        anat_f = ["t1_gap_pct", "t1_chg_pct", "t1_clv", "natr14", "dist_ema20", "dist_ema200", "rvol", "deliv_pct", "deliv_5d", "deliv_surge", "inst_footprint", "upper_wick", "avg_turn20", "sector_rs_63d"]
        f_diffs = {}
        for fc in anat_f:
            wm = float(win_t[fc].median())
            lm = float(sev_los[fc].median()) if not sev_los.empty else 0.0
            print(f"    {fc:15}: Win={wm:7.2f} | SevLos={lm:7.2f} | Diff={wm - lm:+7.2f}")
            f_diffs[fc] = {"win_med": round(wm, 2), "sev_los_med": round(lm, 2)}

        audit_out[model_name] = {
            "summary_10y": summ,
            "outlier_trim": {"no_top3_avg": round(float(np.mean(t3)), 2), "no_top3_pf": _pf(t3), "no_top5_avg": round(float(np.mean(t5)), 2), "no_top5_pf": _pf(t5)},
            "worst_peaks_and_tax": peak_res,
            "top8_winners": tdf.sort_values("ret", ascending=False).head(8)[["symbol", "ent_date", "exit_date", "days", "ret", "avg_turn20", "reason"]].to_dict("records"),
            "worst8_losers": tdf.sort_values("ret", ascending=True).head(8)[["symbol", "ent_date", "exit_date", "days", "ret", "t1_chg_pct", "reason"]].to_dict("records"),
            "loss_feature_medians": f_diffs,
        }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(audit_out, f, indent=2)
    print(f"\nSaved Phase 4 Forensic Audit -> {OUT_JSON}")


if __name__ == "__main__":
    main()
