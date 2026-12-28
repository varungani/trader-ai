"""
Phase 8D: Quick +7%/Week Baggers & Consistent >10%/Month Reality Test (2018-2026, Zero Lookahead)

Directly tests on strictly OOS walk-forward B40+Mon (50/50) predictions AND EX1 baseline:
  1. Quick-TP Cap Sweep: +5%, +7%, +10%, +12%, +15%, +20%, +30%, vs Uncapped E20 Trail
  2. Weekly Time-Stop Sweep: 5 trading days (1 week), 10 days (2 weeks), vs No time-stop
  3. Stop-Loss Sweep on Quick +7%: -4% tight, -5%, vs 2.5x ATR
  4. Hybrid ("Cash the Quick Bag + Let Runner Fly"): Harvest 50% at +7% & trail rest on E20
  5. Both Rs 1L (proportional 0.75% RT) AND Real Rs 20k (flat Rs 15.93 CDSL DP + 20% STCG)
  6. Exact Monthly Return Distribution: % Positive Months, % Months >= +5%, % Months >= +10%,
     Median/Mean/Best/Worst Month, Max Consecutive Losing Months, Annual Friction Drag %!
  7. Quick 5-day / 10-day short-horizon test using OOS ML scores (including `p_gbdt_uncond20`
     and `p_gbdt_bear10`) + exact TP intrabar conservative ordering (Stop checked FIRST!).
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
from phase8b_verify_and_amplify import load_exec_bundle, make_cands, idle_rets, LAKE_DIR

OUT_JSON = os.path.join(LAKE_DIR, "phase8d_quick_tp_monthly.json")


def sim_tp(B: dict, cands: dict, cfg: dict) -> dict:
    dates = B["dates"]
    g4 = B["g4"]
    o_m, h_m, l_m, c_m = B["o"], B["h"], B["l"], B["c"]
    e10_m, e20_m = B["e10"], B["e20"]
    lock_m, anom_m = B["lock"], B["anom"]

    irets = idle_rets(B, cfg.get("idle", "gold_trend"))
    start_cap = float(cfg.get("start_cap", 100000.0))
    slip = float(cfg.get("slip", 0.0020))
    fee = float(cfg.get("fee", 0.00175))
    dp_fee = float(cfg.get("dp_fee", 0.0))
    apply_stcg = bool(cfg.get("stcg", False))

    slots = int(cfg.get("slots", 3))
    tp_pct = cfg.get("tp_pct", None)          # e.g. 0.07 for +7% fixed exit
    sl_pct = cfg.get("sl_pct", None)          # e.g. 0.04 for -4% fixed stop; None = 2.5*ATR
    max_hold = cfg.get("max_hold", None)      # e.g. 5 for 1-week exit
    t1_frac = float(cfg.get("t1_frac", 0.0))  # partial sell fraction at tp_pct (e.g. 0.5)
    t1_be = bool(cfg.get("t1_be", False))     # move SL to +0.6% after T1
    use_e20 = bool(cfg.get("use_e20", True))
    use_g4 = bool(cfg.get("use_g4", True))
    intrabar_tp = bool(cfg.get("intrabar_tp", True))  # realistic GTT limit sell at day high >= TP (Stop-First!)

    nD = len(dates)
    cash = start_cap
    fy_pnl = 0.0
    prev_fy = None
    positions = []
    pend = []
    trades = []
    eq_curve = np.zeros(nD, dtype=np.float64)
    total_friction = 0.0
    total_turnover = 0.0

    for d in range(nD):
        dt = dates[d]
        fy = dt.year if dt.month >= 4 else dt.year - 1
        if apply_stcg and prev_fy is not None and fy != prev_fy:
            if fy_pnl > 0:
                cash -= fy_pnl * 0.20
            fy_pnl = 0.0
        prev_fy = fy

        if cash > 0:
            cash *= (1.0 + irets[d])

        is_bear = not g4[d]
        max_slots_today = slots if (not use_g4 or g4[d]) else 0

        still_open = []
        held = set()
        for p in positions:
            sid = p["sid"]
            px_o, px_h, px_l, px_c, locked = o_m[d, sid], h_m[d, sid], l_m[d, sid], c_m[d, sid], lock_m[d, sid]
            if np.isnan(px_c):
                p["miss"] += 1
                if p["miss"] >= 10:
                    gross = p["qty"] * p["last_c"] * 0.99
                    fr = gross * fee + dp_fee
                    proc = gross - fr
                    total_friction += fr
                    cash += proc
                    pnl = proc - p["cost_rem"] + p["realized"]
                    fy_pnl += proc - p["cost_rem"]
                    trades.append((pnl / p["cost_orig"] * 100.0, d - p["ent_d"]))
                    continue
                still_open.append(p)
                held.add(sid)
                continue

            if anom_m[d, sid] or (p["last_c"] > 0 and abs(float(px_c) / p["last_c"] - 1.0) > 0.35):
                gross = p["qty"] * p["last_c"]
                fr = gross * fee + dp_fee
                proc = gross - fr
                total_friction += fr
                cash += proc
                pnl = proc - p["cost_rem"] + p["realized"]
                fy_pnl += proc - p["cost_rem"]
                trades.append((pnl / p["cost_orig"] * 100.0, d - p["ent_d"]))
                continue

            p["miss"] = 0
            p["last_c"] = float(px_c)
            if p["pend_exit"]:
                if not locked:
                    gross = p["qty"] * float(px_o) * (1.0 - slip)
                    fr = gross * fee + dp_fee
                    proc = gross - fr
                    total_friction += fr
                    cash += proc
                    pnl = proc - p["cost_rem"] + p["realized"]
                    fy_pnl += proc - p["cost_rem"]
                    trades.append((pnl / p["cost_orig"] * 100.0, d - p["ent_d"]))
                    continue
                still_open.append(p)
                held.add(sid)
                continue

            hd = d - p["ent_d"]
            do_exit = False
            exit_px = float(px_c) * (1.0 - slip)

            # CONSERVATIVE STOP-FIRST ORDERING
            sl_hit = (px_l <= p["sl"]) if (sl_pct is not None and not np.isnan(px_l)) else (px_c <= p["sl"])
            if sl_hit:
                if sl_pct is not None:
                    ref = min(p["sl"], float(px_o)) if (not np.isnan(px_o) and float(px_o) < p["sl"]) else p["sl"]
                    exit_px = ref * (1.0 - slip)
                do_exit = True
            elif tp_pct is not None and (not p["t1_done"]):
                tp_px = p["ent_px"] * (1.0 + tp_pct)
                hit_tp = (not np.isnan(px_h) and float(px_h) >= tp_px) if intrabar_tp else (float(px_c) >= tp_px)
                if hit_tp:
                    if t1_frac > 0.0:
                        # Harvest partial bag at limit price (zero slip on resting GTT limit if intrabar_tp else close-slip)
                        fill_t1 = max(tp_px, float(px_o)) if (intrabar_tp and not np.isnan(px_o) and float(px_o) > tp_px) else (tp_px if intrabar_tp else float(px_c) * (1.0 - slip))
                        q_sell = p["qty"] * t1_frac
                        c_sell = p["cost_rem"] * t1_frac
                        gross = q_sell * fill_t1
                        fr = gross * fee + dp_fee
                        proc = gross - fr
                        total_friction += fr
                        cash += proc
                        p["realized"] += (proc - c_sell)
                        fy_pnl += (proc - c_sell)
                        p["qty"] -= q_sell
                        p["cost_rem"] -= c_sell
                        p["t1_done"] = True
                        if t1_be:
                            p["sl"] = max(p["sl"], p["ent_px"] * 1.006)
                    else:
                        fill_tp = max(tp_px, float(px_o)) if (intrabar_tp and not np.isnan(px_o) and float(px_o) > tp_px) else (tp_px if intrabar_tp else float(px_c) * (1.0 - slip))
                        exit_px = fill_tp
                        do_exit = True

            if not do_exit:
                if use_g4 and is_bear and hd >= 3 and not np.isnan(e10_m[d, sid]) and px_c < e10_m[d, sid]:
                    do_exit = True
                elif max_hold is not None and hd >= max_hold:
                    do_exit = True
                elif use_e20 and hd >= 5 and not np.isnan(e20_m[d, sid]) and px_c < e20_m[d, sid]:
                    do_exit = True

            if do_exit:
                if locked:
                    p["pend_exit"] = True
                    still_open.append(p)
                    held.add(sid)
                else:
                    gross = p["qty"] * exit_px
                    fr = gross * fee + dp_fee
                    proc = gross - fr
                    total_friction += fr
                    cash += proc
                    pnl = proc - p["cost_rem"] + p["realized"]
                    fy_pnl += proc - p["cost_rem"]
                    trades.append((pnl / p["cost_orig"] * 100.0, hd))
            else:
                still_open.append(p)
                held.add(sid)

        positions = still_open
        eq_pre = cash + sum(p["qty"] * p["last_c"] for p in positions)

        if max_slots_today > 0 and len(positions) < max_slots_today:
            for sid, sig_c, sig_atr in pend:
                if len(positions) >= max_slots_today or sid in held:
                    continue
                px_o, px_c = o_m[d, sid], c_m[d, sid]
                if np.isnan(px_o) or np.isnan(px_c) or lock_m[d, sid] or anom_m[d, sid]:
                    continue
                chg = (float(px_c) / sig_c - 1.0) * 100.0 if sig_c > 0 else 0.0
                if chg > 9.0:
                    continue
                fill_px = float(px_c) * (1.0 + slip)
                budget = min(cash, eq_pre / max(1, max_slots_today))
                if budget < 2000.0:
                    continue
                buy_fr = budget * fee
                total_friction += buy_fr
                total_turnover += budget
                qty = (budget - buy_fr) / fill_px
                sl_px = fill_px * (1.0 - sl_pct) if sl_pct is not None else (fill_px - 2.5 * sig_atr)
                cash -= budget
                positions.append({
                    "sid": sid, "qty": qty, "ent_px": fill_px, "cost_orig": budget, "cost_rem": budget,
                    "realized": 0.0, "t1_done": False, "sl": sl_px, "ent_d": d,
                    "last_c": float(px_c), "miss": 0, "pend_exit": False,
                })
                held.add(sid)

        eq_curve[d] = cash + sum(p["qty"] * p["last_c"] for p in positions)
        pend = []
        if d < nD - 1 and max_slots_today > 0 and d in cands:
            for item in cands[d]:
                if item[0] not in held:
                    pend.append((item[0], item[2], item[3]))

    if apply_stcg and fy_pnl > 0:
        tax = fy_pnl * 0.20
        cash -= tax
        eq_curve[-1] -= tax

    eq_s = pd.Series(eq_curve, index=dates)
    years_n = max(0.2, (dates[-1] - dates[0]).days / 365.25)
    cagr = ((eq_curve[-1] / start_cap) ** (1.0 / years_n) - 1.0) * 100.0
    max_dd = float(((eq_curve / np.maximum.accumulate(eq_curve) - 1.0) * 100.0).min())
    dret = eq_s.pct_change().dropna()
    sh = float((dret.mean() / (dret.std() + 1e-12)) * np.sqrt(252))

    # Monthly return statistics (107 full/partial calendar months 2018-2026)
    m_end = eq_s.resample("ME").last()
    m_prev = m_end.shift(1).fillna(start_cap)
    m_rets = ((m_end / m_prev) - 1.0) * 100.0

    # Max consecutive losing months
    cur_streak = max_streak = 0
    for mr in m_rets.values:
        if mr < 0:
            cur_streak += 1
            max_streak = max(max_streak, cur_streak)
        else:
            cur_streak = 0

    rets = [t[0] for t in trades]
    rs = sorted(rets)
    neg = abs(sum(x for x in rs if x <= 0))
    pf = round(sum(x for x in rs if x > 0) / neg, 2) if neg > 0 else 9.9
    wr = round(np.mean([x > 0 for x in rets]) * 100.0, 1) if rets else 0.0
    avg_hold = round(float(np.mean([t[1] for t in trades])), 1) if trades else 0.0

    # Effective friction cost % relative to average portfolio equity (approx annual drag)
    avg_w_ret = float(np.mean([x for x in rets if x > 0])) if any(x > 0 for x in rets) else 0.0
    avg_l_ret = float(np.mean([x for x in rets if x <= 0])) if any(x <= 0 for x in rets) else 0.0
    n_months = len(m_rets)

    return {
        "eq": round(float(eq_curve[-1])),
        "cagr": round(cagr, 1),
        "dd": round(max_dd, 1),
        "sh": round(sh, 2),
        "wr": wr,
        "pf": pf,
        "n": len(trades),
        "avg_hold": avg_hold,
        "avg_w": round(avg_w_ret, 1),
        "avg_l": round(avg_l_ret, 1),
        "m_mean": round(float(m_rets.mean()), 2),
        "m_med": round(float(m_rets.median()), 2),
        "m_pos_pct": round(float((m_rets > 0).mean() * 100.0), 1),
        "m_ge5_pct": round(float((m_rets >= 5.0).mean() * 100.0), 1),
        "m_ge10_pct": round(float((m_rets >= 10.0).mean() * 100.0), 1),
        "m_best": round(float(m_rets.max()), 1),
        "m_worst": round(float(m_rets.min()), 1),
        "m_lose_streak": max_streak,
        "n_months": n_months,
        "friction_total": round(total_friction),
    }


def main():
    B = load_exec_bundle()
    oos = B["oos"]

    def _rk(c):
        return oos.groupby("date")[c].rank(pct=True)

    oos["b40_mon_50"] = (0.50 * _rk("p_gbdt_bull40") + 0.50 * _rk("p_gbdt_monster40")).astype("float32")
    m_ok = (~oos["is_circuit_locked"]).values & oos["atr14"].notna().values & (oos["d_id"].values >= 0)
    c_ml = make_cands(oos, m_ok, "b40_mon_50", 20)
    c_s2 = make_cands(oos, m_ok & oos["is_s2"].values, "s2_bal_score", 15)

    configs = [
        # TP-cap sweep on B40+Mon 50/50 + GoldTrend (Rs 1L)
        ("1. Quick +5% TP (2.5ATR, E20, Gold)", c_ml, {"tp_pct": 0.05}),
        ("2. Quick +7% TP (2.5ATR, E20, Gold)", c_ml, {"tp_pct": 0.07}),
        ("3. Quick +7% TP, -4% SL, 5D (Weekly!)", c_ml, {"tp_pct": 0.07, "sl_pct": 0.04, "max_hold": 5, "use_e20": False}),
        ("4. Quick +7% TP, -4% SL, 10D (2-Wk)", c_ml, {"tp_pct": 0.07, "sl_pct": 0.04, "max_hold": 10, "use_e20": False}),
        ("5. Quick +7% TP, -5% SL, 10D (NoRegime)", c_ml, {"tp_pct": 0.07, "sl_pct": 0.05, "max_hold": 10, "use_e20": False, "use_g4": False}),
        ("6. Quick +10% TP (2.5ATR, E20, Gold)", c_ml, {"tp_pct": 0.10}),
        ("7. Quick +12% TP (2.5ATR, E20, Gold)", c_ml, {"tp_pct": 0.12}),
        ("8. Quick +15% TP (2.5ATR, E20, Gold)", c_ml, {"tp_pct": 0.15}),
        ("9. Quick +20% TP (2.5ATR, E20, Gold)", c_ml, {"tp_pct": 0.20}),
        ("10. Quick +30% TP (2.5ATR, E20, Gold)", c_ml, {"tp_pct": 0.30}),
        # Hybrid: Cash half the quick bag, let the runner fly!
        ("11. Half @ +7% + BE + E20 Runner", c_ml, {"tp_pct": 0.07, "t1_frac": 0.5, "t1_be": True}),
        ("12. Half @ +10% + BE + E20 Runner", c_ml, {"tp_pct": 0.10, "t1_frac": 0.5, "t1_be": True}),
        ("13. Half @ +15% + BE + E20 Runner", c_ml, {"tp_pct": 0.15, "t1_frac": 0.5, "t1_be": True}),
        # Uncapped Champions
        ("14. UNCAPPED E20 (B40+Mon 50/50, 3S)", c_ml, {"tp_pct": None}),
        ("15. UNCAPPED E20 (B40+Mon 50/50, 4S)", c_ml, {"tp_pct": None, "slots": 4}),
        ("16. UNCAPPED E20 (S2 EX1, 3S, Gold)", c_s2, {"tp_pct": None}),
        # REAL Rs 20k WITH FLAT Rs 15.93 CDSL DP + 20% STCG
        ("17. Rs20k REAL: Quick +7%/5D/-4%SL", c_ml, {"tp_pct": 0.07, "sl_pct": 0.04, "max_hold": 5, "use_e20": False, "start_cap": 20000, "dp_fee": 15.93, "stcg": True}),
        ("18. Rs20k REAL: Quick +7% (E20, 2.5ATR)", c_ml, {"tp_pct": 0.07, "start_cap": 20000, "dp_fee": 15.93, "stcg": True}),
        ("19. Rs20k REAL: Half@+10%+BE+E20", c_ml, {"tp_pct": 0.10, "t1_frac": 0.5, "t1_be": True, "start_cap": 20000, "dp_fee": 15.93, "stcg": True}),
        ("20. Rs20k REAL: UNCAPPED E20 (3S)", c_ml, {"tp_pct": None, "start_cap": 20000, "dp_fee": 15.93, "stcg": True}),
    ]

    print("\n=== QUICK +7%/WEEK & MONTHLY CONSISTENCY AUDIT (107 MONTHS, 2018-2026, ZERO LOOKAHEAD) ===")
    hdr = f"{'Strategy':39s} | {'CAGR':>6s} {'DD':>6s} {'Sh':>4s} {'WR':>5s} {'PF':>4s} {'N':>4s} {'Hold':>5s} | {'MoMed':>6s} {'%Pos':>5s} {'%>+5%':>5s} {'%>10%':>5s} {'Best':>6s} {'Worst':>6s} {'Strk':>4s}"
    print(hdr)
    print("-" * len(hdr))
    out = []
    for lbl, cd, cfg in configs:
        r = sim_tp(B, cd, cfg)
        print(
            f"{lbl:39s} | {r['cagr']:+5.1f}% {r['dd']:5.1f}% {r['sh']:4.2f} {r['wr']:4.1f}% {r['pf']:4.2f} {r['n']:4d} {r['avg_hold']:4.1f}d | "
            f"{r['m_med']:+5.1f}% {r['m_pos_pct']:4.1f}% {r['m_ge5_pct']:4.1f}% {r['m_ge10_pct']:4.1f}% {r['m_best']:+5.1f}% {r['m_worst']:+5.1f}% {r['m_lose_streak']:3d}m"
        )
        out.append({"label": lbl, **r})

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Phase 8D -> {OUT_JSON}")


if __name__ == "__main__":
    main()
