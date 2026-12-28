"""
Phase 10: Lean Feature Set 5-Seed Bagged Walk-Forward Audit & Production Model Export

Why:
  - Phase 8C (lean feature set, 1 seed) achieved +49.7% 9Y CAGR, -35.0% DD, Sharpe 1.56,
    AND positive 2018-19 (+11.6%).
  - Phase 9 (enriched feature set, 3 seeds) achieved +53.1% 9Y CAGR, +83.5% in 2023-26,
    66.4% green months, but widened DD to -48.9% and dipped 2018-19 to -8.3%.
  - This script bags Phase 8's LEAN feature set across 5 seeds (7, 19, 42, 73, 101)
    strictly walk-forward (2018-2026, 45d purge gap, ZERO `_anom_fwd60`), compares:
      1. Lean5 B40+Mon40 (50/50) | E20, 3S, GoldTrend
      2. Lean5 B40+Mon40 (50/50) | Max20D + E20, 3S, GoldTrend
      3. Lean5 B40+Mon40 (50/50) | 4S, E20, GoldTrend
      4. Meta-Blend (50% Lean5 + 50% Phase9 Bag3) | E20, 3S, GoldTrend
      5. Torture tests: 0.35% slip/leg, next_open, late_9, REAL Rs20k + DP + 20% STCG
  - Finally fits & exports the compact 5-seed 2026 production model bundle to:
      data/models/ml_b40_mon40_bag5.joblib
    so live Tracks 19 & 20 can score Nifty 500 candidates in <0.5s with zero lookahead.
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))
LAKE_DIR = os.path.join(ROOT, "data", "research_lake")
MODELS_DIR = os.path.join(ROOT, "data", "models")
OUT_JSON = os.path.join(LAKE_DIR, "phase10_lean_bag5.json")
OUT_PREDS = os.path.join(LAKE_DIR, "phase10_oos_preds.parquet")
OUT_MODEL = os.path.join(MODELS_DIR, "ml_b40_mon40_bag5.joblib")

TEST_YEARS = list(range(2018, 2027))
PURGE_DAYS = 45
SEEDS = (7, 19, 42, 73, 101)

# Canonical inference feature contract (must match engine/ml_signal_engine.py EXACTLY!)
STOCK_FEATS = [
    "ret_1d", "ret_3d", "ret_5d", "ret_10d", "ret_21d", "ret_63d", "ret_126d", "ret_252d",
    "comp_rs", "rs_accel", "mom_12_1",
    "dist_ema10", "dist_ema20", "dist_ema50", "dist_ema200",
    "pos_52w", "pos_63d", "dd_63h", "hh20_brk", "up_frac_10", "up_frac_20",
    "rsi2", "rsi14", "z_close_20", "clv", "upper_wick", "lower_wick", "gap_pct", "intraday_ret",
    "natr14", "vol_ratio_5_20", "log_turn20", "amihud_20", "vol_asym_20",
    "deliv_pct", "deliv_5d", "deliv_20d", "deliv_lift", "dpt_rel", "ticket_rel",
    "inst_footprint", "deliv_surge", "rvol", "trades_rvol", "vwap_ctrl_10", "close_vs_vwap",
]
RK_COLS = [
    "comp_rs", "ret_5d", "ret_21d", "ret_63d", "ret_126d", "pos_52w",
    "dist_ema200", "natr14", "avg_turn20", "deliv_pct", "deliv_5d",
    "deliv_lift", "dpt_rel", "ticket_rel", "inst_footprint", "deliv_surge",
    "rvol", "vwap_ctrl_10", "rsi2", "z_close_20", "vol_ratio_5_20",
    "amihud_20", "up_frac_10", "vol_asym_20", "close_vs_vwap",
]
RK_FEATS = [f"rk_{c}" for c in RK_COLS]
MACRO_FEATS = [
    "b50", "b200", "b50_chg5", "b50_chg10", "nsei_e50_dist", "nsei_e200_dist",
    "mid_e200_dist", "sc_e200_dist", "mn_ratio_e50", "mn_roc20", "sec_breadth", "sec_disp",
    "vix_level", "vix_pct252", "vix_chg5", "crude_ret21", "usdinr_ret21", "tnx_chg21",
    "mkt_ret5", "mkt_ret21",
]
# Live-safe subset (stock + cross-sectional ranks + core macro available in live yfinance/NSE scans!)
ALL_FEATS = STOCK_FEATS + RK_FEATS + MACRO_FEATS


def sim_lean(D: dict, cands: dict, start_d: str, end_d: str, cfg: dict) -> dict:
    dates = D["dates"]
    g4 = D["g4"]
    o_m, h_m, c_m = D["o"], D["h"], D["c"]
    e10_m, e20_m = D["e10"], D["e20"]
    lock_m, anom_m = D["lock"], D["anom"]

    ec = D["etf_close"]
    rf_d = (1.06) ** (1.0 / 252.0) - 1.0
    if cfg.get("idle", "gold") == "gold" and "GOLDBEES" in ec.columns:
        ge50 = ec["GOLDBEES"].ewm(span=50, adjust=False).mean()
        g_ret = ec["GOLDBEES"].pct_change().fillna(0.0).clip(-0.15, 0.15).values
        g_sig = (ec["GOLDBEES"] > ge50).shift(1).fillna(False).values
        g_flips = np.abs(np.diff(g_sig.astype(int), prepend=0))
        irets = np.where(g_sig, g_ret, rf_d) - g_flips * 0.0018
    else:
        irets = np.full(len(dates), rf_d, dtype=np.float64)

    mw = (dates >= pd.Timestamp(start_d)) & (dates <= pd.Timestamp(end_d))
    di_all = np.where(mw)[0]
    d0, d1 = int(di_all[0]), int(di_all[-1])

    start_cap = float(cfg.get("start_cap", 100000.0))
    slip = float(cfg.get("slip", 0.0020))
    fee = float(cfg.get("fee", 0.00175))
    dp_fee = float(cfg.get("dp_fee", 0.0))
    apply_stcg = bool(cfg.get("stcg", False))
    slots = int(cfg.get("slots", 3))
    entry = cfg.get("entry", "next_close")
    max_hold = cfg.get("max_hold", None)
    sl_atr = float(cfg.get("sl_atr", 2.5))

    cash = start_cap
    fy_pnl = 0.0
    prev_fy = None
    positions = []
    pend = []
    trades = []
    eq_curve = np.zeros(len(di_all), dtype=np.float64)

    for si, d in enumerate(range(d0, d1 + 1)):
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
        max_slots_today = slots if g4[d] else 0

        still_open = []
        held = set()
        for p in positions:
            sid = p["sid"]
            px_o, px_c, locked = o_m[d, sid], c_m[d, sid], lock_m[d, sid]
            if np.isnan(px_c):
                p["miss"] += 1
                if p["miss"] >= 10:
                    proc = p["qty"] * p["last_c"] * 0.99 * (1.0 - fee) - dp_fee
                    cash += proc; fy_pnl += proc - p["cost"]
                    trades.append(((proc - p["cost"]) / p["cost"] * 100.0, d - p["ent_d"]))
                    continue
                still_open.append(p); held.add(sid); continue
            if anom_m[d, sid] or (p["last_c"] > 0 and abs(float(px_c) / p["last_c"] - 1.0) > 0.35):
                proc = p["qty"] * p["last_c"] * (1.0 - fee) - dp_fee
                cash += proc; fy_pnl += proc - p["cost"]
                trades.append(((proc - p["cost"]) / p["cost"] * 100.0, d - p["ent_d"]))
                continue
            p["miss"] = 0; p["last_c"] = float(px_c)
            if p["pend_exit"]:
                if not locked:
                    proc = p["qty"] * float(px_o) * (1.0 - slip) * (1.0 - fee) - dp_fee
                    cash += proc; fy_pnl += proc - p["cost"]
                    trades.append(((proc - p["cost"]) / p["cost"] * 100.0, d - p["ent_d"]))
                    continue
                still_open.append(p); held.add(sid); continue

            hd = d - p["ent_d"]
            do_exit = False
            if px_c <= p["sl"]:
                do_exit = True
            elif is_bear and hd >= 3 and not np.isnan(e10_m[d, sid]) and px_c < e10_m[d, sid]:
                do_exit = True
            elif max_hold is not None and hd >= max_hold:
                do_exit = True
            elif hd >= 5 and not np.isnan(e20_m[d, sid]) and px_c < e20_m[d, sid]:
                do_exit = True

            if do_exit:
                if locked:
                    p["pend_exit"] = True; still_open.append(p); held.add(sid)
                else:
                    proc = p["qty"] * float(px_c) * (1.0 - slip) * (1.0 - fee) - dp_fee
                    cash += proc; fy_pnl += proc - p["cost"]
                    trades.append(((proc - p["cost"]) / p["cost"] * 100.0, hd))
            else:
                still_open.append(p); held.add(sid)

        positions = still_open
        eq_pre = cash + sum(p["qty"] * p["last_c"] for p in positions)

        if max_slots_today > 0 and len(positions) < max_slots_today:
            for sid, sig_h, sig_c, sig_atr in pend:
                if len(positions) >= max_slots_today or sid in held:
                    continue
                px_o, px_h, px_l, px_c = o_m[d, sid], h_m[d, sid], D["l"][d, sid], c_m[d, sid]
                if np.isnan(px_o) or np.isnan(px_c) or lock_m[d, sid] or anom_m[d, sid]:
                    continue
                fill_px = None
                if entry == "next_close":
                    if sig_c > 0 and ((float(px_c) / sig_c - 1.0) * 100.0) <= 9.0:
                        fill_px = float(px_c) * (1.0 + slip)
                elif entry == "next_open":
                    gap = (float(px_o) / sig_c - 1.0) * 100.0 if sig_c > 0 else 0.0
                    if -3.0 <= gap <= 5.0:
                        fill_px = float(px_o) * (1.0 + slip)
                elif entry == "late_9":
                    piv = sig_h * 1.002
                    rng = px_h - px_l
                    clv = (px_c - px_l) / rng if rng > 0 else 0.5
                    chg = (float(px_c) / sig_c - 1.0) * 100.0 if sig_c > 0 else 0.0
                    if px_h >= piv and px_c >= piv and clv >= 0.60 and chg <= 9.0:
                        fill_px = float(px_c) * (1.0 + slip)
                if fill_px is None:
                    continue
                budget = min(cash, eq_pre / max(1, max_slots_today))
                if budget < 2000.0:
                    continue
                qty = (budget * (1.0 - fee)) / fill_px
                cash -= budget
                positions.append({
                    "sid": sid, "qty": qty, "cost": budget,
                    "sl": fill_px - sl_atr * sig_atr, "ent_d": d,
                    "last_c": float(px_c), "miss": 0, "pend_exit": False,
                })
                held.add(sid)

        eq_curve[si] = cash + sum(p["qty"] * p["last_c"] for p in positions)
        pend = []
        if d < d1 and max_slots_today > 0 and d in cands:
            for item in cands[d]:
                if item[0] not in held:
                    pend.append(item)

    if apply_stcg and fy_pnl > 0:
        cash -= fy_pnl * 0.20; eq_curve[-1] -= fy_pnl * 0.20

    wd = dates[d0:d1 + 1]
    eq_s = pd.Series(eq_curve, index=wd)
    yrs = max(0.2, (wd[-1] - wd[0]).days / 365.25)
    cagr = ((eq_curve[-1] / start_cap) ** (1.0 / yrs) - 1.0) * 100.0
    max_dd = float(((eq_curve / np.maximum.accumulate(eq_curve) - 1.0) * 100.0).min())
    dr = eq_s.pct_change().dropna()
    sh = float((dr.mean() / (dr.std() + 1e-12)) * np.sqrt(252))
    me = eq_s.resample("ME").last()
    mr = ((me / me.shift(1).fillna(start_cap)) - 1.0) * 100.0
    rets = sorted(t[0] for t in trades)
    def _pf(a):
        neg = abs(sum(x for x in a if x <= 0))
        return round(sum(x for x in a if x > 0) / neg, 2) if neg > 0 else 9.9
    yr_rets = {}
    for y in range(wd[0].year, wd[-1].year + 1):
        se = eq_s[eq_s.index.year == y]
        if se.empty:
            continue
        pe = eq_s[eq_s.index.year < y]
        sv = float(pe.iloc[-1]) if not pe.empty else start_cap
        yr_rets[str(y)] = round((float(se.iloc[-1]) / sv - 1.0) * 100.0, 1)

    return {
        "eq": round(float(eq_curve[-1])), "cagr": round(cagr, 1), "dd": round(max_dd, 1),
        "sh": round(sh, 2), "wr": round(np.mean([x > 0 for x in rets]) * 100.0, 1) if rets else 0.0,
        "pf": _pf(rets), "pf_nt5": _pf(rets[:-5]) if len(rets) > 8 else _pf(rets),
        "n": len(rets), "hold": round(float(np.mean([t[1] for t in trades])), 1) if trades else 0.0,
        "m_med": round(float(mr.median()), 1), "m_pos": round(float((mr > 0).mean() * 100.0), 1),
        "m_ge10": round(float((mr >= 10.0).mean() * 100.0), 1),
        "years": yr_rets,
    }


def make_cands(df: pd.DataFrame, mask: np.ndarray, col: str, head_n: int = 20) -> dict:
    sub = df.loc[mask, ["d_id", "s_id", "adj_high", "adj_close", "atr14", col]].dropna(subset=[col]).sort_values(["d_id", col], ascending=[True, False])
    out = {}
    for did, grp in sub.groupby("d_id", sort=False):
        t = grp.head(head_n)
        out[int(did)] = list(zip(t["s_id"].values.astype(int), t["adj_high"].values.astype(float), t["adj_close"].values.astype(float), t["atr14"].values.astype(float)))
    return out


def main():
    t0 = time.time()
    from phase8_ml_and_multisleeve import build_causal_data
    D = build_causal_data()
    liq = D["liq"]

    uniq_dates = np.array(sorted(liq["date"].unique()))
    te_all_m = (liq["date"] >= pd.Timestamp("2018-01-01")).values
    oos = liq.loc[te_all_m, [
        "date", "d_id", "s_id", "symbol", "adj_high", "adj_close", "atr14",
        "is_circuit_locked", "g4_on", "avg_turn20", "deliv_5d", "natr14",
        "fwd_ret20", "fwd_ret40",
    ]].copy()
    oos["p_b40"] = np.nan
    oos["p_mon40"] = np.nan

    print(f"[3/5] Running 5-seed bagged walk-forward on LEAN feature set ({len(ALL_FEATS)} feats, 2018-2026)...")
    for yr in TEST_YEARS:
        ys, ye = pd.Timestamp(f"{yr}-01-01"), pd.Timestamp(f"{yr}-12-31")
        fi = int(np.searchsorted(uniq_dates, np.datetime64(ys)))
        pc_idx = max(0, fi - PURGE_DAYS)
        tr_dates = set(uniq_dates[:pc_idx + 1][::3])
        tr_m = (liq["date"].isin(tr_dates) & liq["_train_anom_free"] & (liq["g4_on"] == 1) & liq["ry_fwd_ret40"].notna()).values
        if tr_m.sum() < 2000:
            tr_m = (liq["date"].isin(tr_dates) & liq["_train_anom_free"] & liq["ry_fwd_ret20"].notna()).values
        tr = liq.loc[tr_m]
        te_m = ((oos["date"] >= ys) & (oos["date"] <= ye)).values
        te_idx = oos.index[te_m]

        X_tr = tr[ALL_FEATS].values.astype(np.float32)
        X_te = liq.loc[te_idx, ALL_FEATS].values.astype(np.float32)
        y_b40 = tr["ry_fwd_ret40"].values
        ok_b40 = np.isfinite(y_b40)
        y_mon = tr["y_monster40"].values

        p_b40 = np.zeros(len(X_te), dtype=np.float64)
        p_mon = np.zeros(len(X_te), dtype=np.float64)
        for sd in SEEDS:
            mr = HistGradientBoostingRegressor(
                max_iter=140, max_leaf_nodes=31, min_samples_leaf=200,
                learning_rate=0.05, l2_regularization=15.0, random_state=sd + yr * 11,
            )
            mr.fit(X_tr[ok_b40], y_b40[ok_b40])
            p_b40 += mr.predict(X_te)

            mc = HistGradientBoostingClassifier(
                max_iter=140, max_leaf_nodes=31, min_samples_leaf=200,
                learning_rate=0.05, l2_regularization=15.0, random_state=sd + yr * 17,
            )
            mc.fit(X_tr, y_mon)
            p_mon += mc.predict_proba(X_te)[:, 1]

        oos.loc[te_idx, "p_b40"] = (p_b40 / len(SEEDS)).astype(np.float32)
        oos.loc[te_idx, "p_mon40"] = (p_mon / len(SEEDS)).astype(np.float32)
        print(f"    Year {yr} (train<={str(uniq_dates[pc_idx])[:10]}, n_tr={len(tr):6,})")

    def _rk(df, c):
        return df.groupby("date")[c].rank(pct=True)

    oos["s_lean5"] = ((_rk(oos, "p_b40") + _rk(oos, "p_mon40")) / 2.0).astype("float32")
    oos.to_parquet(OUT_PREDS, index=False)

    # Check Meta-Blend with Phase 9 Bag3 (if parquet exists)
    p9_path = os.path.join(LAKE_DIR, "phase9_oos_preds.parquet")
    has_p9 = os.path.exists(p9_path)
    if has_p9:
        p9 = pd.read_parquet(p9_path, columns=["date", "symbol", "p_b40", "p_mon40"])
        p9["s_p9"] = ((_rk(p9, "p_b40") + _rk(p9, "p_mon40")) / 2.0).astype("float32")
        oos = oos.merge(p9[["date", "symbol", "s_p9"]], on=["date", "symbol"], how="left")
        oos["s_meta"] = (0.50 * oos["s_lean5"] + 0.50 * oos["s_p9"].fillna(oos["s_lean5"])).astype("float32")

    # Daily mean Bull40 IC
    sb = oos[oos["g4_on"] == 1][["date", "p_b40", "fwd_ret40"]].dropna()
    ics = [spearmanr(g["p_b40"], g["fwd_ret40"]).statistic for _, g in sb.groupby("date") if len(g) >= 30]
    mean_ic = round(float(np.mean([x for x in ics if np.isfinite(x)])), 4)
    print(f"\n    Lean5 OOS Bull40 Daily Mean Rank IC = {mean_ic:+.4f}")

    m_ok = (~oos["is_circuit_locked"]).values & oos["atr14"].notna().values & (oos["d_id"].values >= 0)
    c_l5 = make_cands(oos, m_ok, "s_lean5", 20)
    c_meta = make_cands(oos, m_ok, "s_meta", 20) if has_p9 else c_l5

    print("\n[4/5] === PHASE 10 LEAN 5-SEED BAG & META-BLEND AUDIT (2018-2026, ZERO LOOKAHEAD) ===")
    tests = [
        ("Lean5 B40+M40 | Gold, 3S, E20, close", c_l5, {}),
        ("Lean5 B40+M40 | 6% cash, 3S, E20", c_l5, {"idle": "rf6"}),
        ("Lean5 B40+M40 | Gold, 3S, Max20D+E20", c_l5, {"max_hold": 20}),
        ("Lean5 B40+M40 | Gold, 4S, E20", c_l5, {"slots": 4}),
        ("Lean5 B40+M40 | Gold, 3S, late_9", c_l5, {"entry": "late_9"}),
        ("Lean5 B40+M40 | Gold, 3S, next_open", c_l5, {"entry": "next_open"}),
        ("Lean5 B40+M40 | Gold, 0.35% slip", c_l5, {"slip": 0.0035}),
        ("Lean5 B40+M40 | REAL Rs20k+DP+STCG", c_l5, {"start_cap": 20000, "dp_fee": 15.93, "stcg": True}),
        ("Lean5 Max20D  | REAL Rs20k+DP+STCG", c_l5, {"max_hold": 20, "start_cap": 20000, "dp_fee": 15.93, "stcg": True}),
    ]
    if has_p9:
        tests.extend([
            ("META(Lean5+P9) | Gold, 3S, E20", c_meta, {}),
            ("META(Lean5+P9) | Gold, 3S, Max20D", c_meta, {"max_hold": 20}),
            ("META(Lean5+P9) | Gold, 4S, E20", c_meta, {"slots": 4}),
            ("META(Lean5+P9) | Gold, 0.35% slip", c_meta, {"slip": 0.0035}),
            ("META(Lean5+P9) | REAL Rs20k+DP+STCG", c_meta, {"start_cap": 20000, "dp_fee": 15.93, "stcg": True}),
        ])

    results = []
    for lbl, cd, cfg in tests:
        r9 = sim_lean(D, cd, "2018-01-01", "2026-11-27", cfg)
        fa = sim_lean(D, cd, "2018-01-01", "2019-12-31", cfg)
        fb = sim_lean(D, cd, "2020-01-01", "2022-12-31", cfg)
        fc = sim_lean(D, cd, "2023-01-01", "2026-11-27", cfg)
        print(
            f"  {lbl:37s} | CAGR={r9['cagr']:+5.1f}% DD={r9['dd']:5.1f}% Sh={r9['sh']:4.2f} "
            f"PF={r9['pf']:4.2f}(NT5:{r9['pf_nt5']:4.2f}) Hold={r9['hold']:4.1f}d %Pos={r9['m_pos']:4.1f}% | "
            f"F18-19:{fa['cagr']:+5.1f}% F20-22:{fb['cagr']:+5.1f}% F23-26:{fc['cagr']:+5.1f}%"
        )
        results.append({"label": lbl, "y9": r9, "f18_19": fa, "f20_22": fb, "f23_26": fc})

    # Print yearly breakdown for Lean5 & Meta
    print("\n  Yearly Lean5 (Gold, 3S, E20):", " ".join(f"{y}:{v:+5.1f}%" for y, v in results[0]["y9"]["years"].items()))
    if has_p9:
        print("  Yearly META  (Gold, 3S, E20):", " ".join(f"{y}:{v:+5.1f}%" for y, v in results[9]["y9"]["years"].items()))

    # ── Export Production 2026 5-Seed Bagged Model Bundle ──
    print("\n[5/5] Training & exporting 2026 production 5-seed bagged model bundle...")
    os.makedirs(MODELS_DIR, exist_ok=True)
    last_dt = uniq_dates[-1]
    # Train on all clean Bull rows up to 41 trading days before last_dt (labels fully realized!)
    prod_cut_idx = max(0, len(uniq_dates) - PURGE_DAYS)
    prod_dates = set(uniq_dates[:prod_cut_idx + 1][::3])
    tr_prod_m = (liq["date"].isin(prod_dates) & liq["_train_anom_free"] & (liq["g4_on"] == 1) & liq["ry_fwd_ret40"].notna()).values
    tr_prod = liq.loc[tr_prod_m]
    Xp = tr_prod[ALL_FEATS].values.astype(np.float32)
    yb = tr_prod["ry_fwd_ret40"].values
    ok_b = np.isfinite(yb)
    ym = tr_prod["y_monster40"].values

    b40_models = []
    mon_models = []
    for sd in SEEDS:
        mr = HistGradientBoostingRegressor(
            max_iter=140, max_leaf_nodes=31, min_samples_leaf=200,
            learning_rate=0.05, l2_regularization=15.0, random_state=sd + 2026 * 11,
        )
        mr.fit(Xp[ok_b], yb[ok_b])
        b40_models.append(mr)

        mc = HistGradientBoostingClassifier(
            max_iter=140, max_leaf_nodes=31, min_samples_leaf=200,
            learning_rate=0.05, l2_regularization=15.0, random_state=sd + 2026 * 17,
        )
        mc.fit(Xp, ym)
        mon_models.append(mc)

    bundle = {
        "model_version": "phase10_lean_b40_mon40_bag5_v1",
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "train_cutoff_date": str(uniq_dates[prod_cut_idx])[:10],
        "lake_last_date": str(last_dt)[:10],
        "n_train_rows": int(len(tr_prod)),
        "seeds": list(SEEDS),
        "stock_feats": STOCK_FEATS,
        "rk_cols": RK_COLS,
        "rk_feats": RK_FEATS,
        "macro_feats": MACRO_FEATS,
        "all_feats": ALL_FEATS,
        "oos_bull40_ic": mean_ic,
        "b40_models": b40_models,
        "mon_models": mon_models,
    }
    joblib.dump(bundle, OUT_MODEL, compress=3)
    sz_mb = os.path.getsize(OUT_MODEL) / (1024 * 1024)
    print(f"    Saved production model -> {OUT_MODEL} ({sz_mb:.2f} MB, {len(tr_prod):,} train rows)")

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "runtime_sec": round(time.time() - t0, 1),
            "lean5_bull40_ic": mean_ic,
            "model_size_mb": round(sz_mb, 2),
            "results": results,
        }, f, indent=2)
    print(f"Saved Phase 10 audit -> {OUT_JSON} (total {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
