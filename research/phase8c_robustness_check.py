"""
Phase 8C: Robustness & Anti-Cherry-Picking Audit on Phase 8 ML Winners
Tests:
  1. Weight sensitivity of w * Bull40 + (1 - w) * Monster40 (0.0 -> 1.0) so we confirm
     it's a broad plateau, NOT a single lucky blend!
  2. Real-world torture test on B40+Mon (50/50) and SuperMix (ML+S2 equal 25/25/25/25):
     - next_close vs next_open vs late_9
     - 0.20%, 0.35%, 0.50% slippage per leg
     - REAL Rs 20,000 start + Rs 15.93 CDSL DP fee + 20% Annual STCG (Sec 111A/70)
     - 2 / 3 / 4 / 5 slots
     - Year-by-year returns & peak-start drawdowns (Jan 2018, Feb 2020, Oct 2021, Sep 2024)
  3. Exact top-10 ranked NSE stocks on the latest date in the lake (2026-11-27) to verify
     picks are clean, real, liquid Indian stocks.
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
from phase8b_verify_and_amplify import load_exec_bundle, make_cands, sim, LAKE_DIR

OUT_JSON = os.path.join(LAKE_DIR, "phase8c_robustness.json")


def main():
    B = load_exec_bundle()
    oos = B["oos"]

    def _rk(c):
        return oos.groupby("date")[c].rank(pct=True)

    r_b40 = _rk("p_gbdt_bull40")
    r_mon = _rk("p_gbdt_monster40")
    r_b20 = _rk("p_gbdt_bull20")
    r_s2 = _rk("s2_bal_score")
    r_unc = _rk("p_gbdt_uncond20")
    r_rdg = _rk("p_ridge_bull20")

    m_ok = (~oos["is_circuit_locked"]).values & oos["atr14"].notna().values & (oos["d_id"].values >= 0)

    print("\n=== 1. WEIGHT PLATEAU: w * Bull40 + (1-w) * Monster40 (6% Cash, 3S, next_close, E20) ===")
    plateau = []
    for w in [0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0]:
        col = f"_tmp_w_{w}"
        oos[col] = (w * r_b40 + (1.0 - w) * r_mon).astype("float32")
        cd = make_cands(oos, m_ok, col, 20)
        r9 = sim(B, cd, "2018-01-01", "2026-11-27", {"slots": 3, "entry": "next_close", "trail": "e20", "idle": "rf6"})
        fa = sim(B, cd, "2018-01-01", "2019-12-31", {"slots": 3, "entry": "next_close", "trail": "e20", "idle": "rf6"})
        fb = sim(B, cd, "2020-01-01", "2022-12-31", {"slots": 3, "entry": "next_close", "trail": "e20", "idle": "rf6"})
        fc = sim(B, cd, "2023-01-01", "2026-11-27", {"slots": 3, "entry": "next_close", "trail": "e20", "idle": "rf6"})
        print(f"  w={w:4.2f} B40 / {1-w:4.2f} Mon | CAGR={r9['cagr']:+5.1f}% DD={r9['dd']:5.1f}% Sh={r9['sh']:4.2f} PF={r9['pf']:4.2f}(NT5:{r9['pf_nt5']:4.2f}) | F18-19:{fa['cagr']:+5.1f}% F20-22:{fb['cagr']:+5.1f}% F23-26:{fc['cagr']:+5.1f}%")
        plateau.append({"w": w, "y9": r9, "f18_19": fa, "f20_22": fb, "f23_26": fc})

    # Clean 50/50 B40+Mon (no cherry-picked 0.55/0.45!) and Equal 4-way All-Signal Blend
    oos["b40_mon_50"] = (0.50 * r_b40 + 0.50 * r_mon).astype("float32")
    oos["all4_eq"] = (0.25 * r_b40 + 0.25 * r_mon + 0.25 * r_b20 + 0.25 * r_s2).astype("float32")
    oos["all5_eq"] = (0.20 * r_b40 + 0.20 * r_mon + 0.20 * r_unc + 0.20 * r_rdg + 0.20 * r_s2).astype("float32")
    oos["ml_s2_50"] = (0.50 * oos["b40_mon_50"] + 0.50 * r_s2).astype("float32")
    oos["ml_b40_rdg_mon"] = ((r_b40 + r_mon + r_rdg) / 3.0).astype("float32")

    c_50 = make_cands(oos, m_ok, "b40_mon_50", 20)
    c_all4 = make_cands(oos, m_ok, "all4_eq", 20)
    c_all5 = make_cands(oos, m_ok, "all5_eq", 20)
    c_mls2 = make_cands(oos, m_ok, "ml_s2_50", 20)
    c_3way = make_cands(oos, m_ok, "ml_b40_rdg_mon", 20)
    c_50_t5 = make_cands(oos, m_ok & (oos["avg_turn20"].values >= 5.0), "b40_mon_50", 20)

    print("\n=== 2. TORTURE TEST (ZERO CHERRY-PICKING, CLEAN EQUAL WEIGHTS!) ===")
    tests = [
        ("B40+Mon(50/50) | 6% cash, 3S, close", c_50, {"slots": 3, "entry": "next_close", "trail": "e20", "idle": "rf6"}),
        ("B40+Mon(50/50) | GoldTrend, 3S, close", c_50, {"slots": 3, "entry": "next_close", "trail": "e20", "idle": "gold_trend"}),
        ("B40+Mon(50/50) | Gold, 3S, next_open", c_50, {"slots": 3, "entry": "next_open", "trail": "e20", "idle": "gold_trend"}),
        ("B40+Mon(50/50) | Gold, 3S, late_9", c_50, {"slots": 3, "entry": "late_9", "trail": "e20", "idle": "gold_trend"}),
        ("B40+Mon(50/50) | Gold, 0.35% slip", c_50, {"slots": 3, "entry": "next_close", "trail": "e20", "idle": "gold_trend", "slip": 0.0035}),
        ("B40+Mon(50/50) | Gold, 0.50% slip", c_50, {"slots": 3, "entry": "next_close", "trail": "e20", "idle": "gold_trend", "slip": 0.0050}),
        ("B40+Mon(50/50) | Gold, 2S", c_50, {"slots": 2, "entry": "next_close", "trail": "e20", "idle": "gold_trend"}),
        ("B40+Mon(50/50) | Gold, 4S", c_50, {"slots": 4, "entry": "next_close", "trail": "e20", "idle": "gold_trend"}),
        ("B40+Mon(50/50) | Gold, 5S", c_50, {"slots": 5, "entry": "next_close", "trail": "e20", "idle": "gold_trend"}),
        ("B40+Mon(50/50) | Gold, Turn>=5Cr", c_50_t5, {"slots": 3, "entry": "next_close", "trail": "e20", "idle": "gold_trend"}),
        ("B40+Mon(50/50) | REAL Rs20k+DP+STCG", c_50, {"slots": 3, "entry": "next_close", "trail": "e20", "idle": "gold_trend", "start_cap": 20000, "dp_fee": 15.93, "stcg": True}),
        ("B40+Mon(50/50) | Rs20k+0.35%+DP+STCG", c_50, {"slots": 3, "entry": "next_close", "trail": "e20", "idle": "gold_trend", "start_cap": 20000, "slip": 0.0035, "dp_fee": 15.93, "stcg": True}),
        ("B40+Mon+S2(50/50) | Gold, 3S, close", c_mls2, {"slots": 3, "entry": "next_close", "trail": "e20", "idle": "gold_trend"}),
        ("All4Eq(B40,Mon,B20,S2) | Gold, 3S", c_all4, {"slots": 3, "entry": "next_close", "trail": "e20", "idle": "gold_trend"}),
        ("All5Eq(B40,Mon,Unc,Rdg,S2) | Gold, 3S", c_all5, {"slots": 3, "entry": "next_close", "trail": "e20", "idle": "gold_trend"}),
        ("3Way(B40,Mon,Rdg) | Gold, 3S, close", c_3way, {"slots": 3, "entry": "next_close", "trail": "e20", "idle": "gold_trend"}),
        ("All4Eq | REAL Rs20k+DP+STCG", c_all4, {"slots": 3, "entry": "next_close", "trail": "e20", "idle": "gold_trend", "start_cap": 20000, "dp_fee": 15.93, "stcg": True}),
    ]
    res = []
    for lbl, cd, cfg in tests:
        r9 = sim(B, cd, "2018-01-01", "2026-11-27", cfg)
        fa = sim(B, cd, "2018-01-01", "2019-12-31", cfg)
        fb = sim(B, cd, "2020-01-01", "2022-12-31", cfg)
        fc = sim(B, cd, "2023-01-01", "2026-11-27", cfg)
        print(f"  {lbl:37s} | Eq={r9['eq']:9,} CAGR={r9['cagr']:+5.1f}% DD={r9['dd']:5.1f}% Sh={r9['sh']:4.2f} PF={r9['pf']:4.2f}(NT5:{r9['pf_nt5']:4.2f}) N={r9['n']:3d} | F18-19:{fa['cagr']:+5.1f}% F20-22:{fb['cagr']:+5.1f}% F23-26:{fc['cagr']:+5.1f}%")
        res.append({"label": lbl, "y9": r9, "f18_19": fa, "f20_22": fb, "f23_26": fc})

    print("\n=== 3. YEAR-BY-YEAR & PEAK-START SURVIVAL (B40+Mon 50/50 + GoldTrend, 3S) ===")
    r_main = sim(B, c_50, "2018-01-01", "2026-11-27", {"slots": 3, "entry": "next_close", "trail": "e20", "idle": "gold_trend"})
    print("  Years:", " ".join(f"{y}:{v:+5.1f}%" for y, v in r_main["years"].items()))
    print("  Top5:", r_main["top5"])
    print("  Worst3:", r_main["worst3"])
    for pl, ps in [("Feb2020 CovidPeak", "2020-02-01"), ("Oct2021 Peak", "2021-10-18"), ("Sep2024 Peak", "2024-09-26")]:
        rp = sim(B, c_50, ps, "2026-11-27", {"slots": 3, "entry": "next_close", "trail": "e20", "idle": "gold_trend"})
        print(f"  Start {pl:18s}: CAGR={rp['cagr']:+5.1f}% DD={rp['dd']:5.1f}% Sh={rp['sh']:4.2f} PF={rp['pf']:4.2f} Eq={rp['eq']:9,}")

    print("\n=== 4. LATEST LAKE SNAPSHOT TOP-10 PICKS (2026-11-27, B40+Mon 50/50) ===")
    last_dt = oos["date"].max()
    sub = oos[(oos["date"] == last_dt) & (~oos["is_circuit_locked"])].sort_values("b40_mon_50", ascending=False).head(10)
    print(f"  Date={str(last_dt.date())} | G4={bool(sub['g4_on'].iloc[0])} (Note: if False, cash/GOLDBEES shield applies!)")
    for row in sub.itertuples(index=False):
        print(f"    {row.symbol:12s} px={row.adj_close:8.2f} turn20={row.avg_turn20:6.1f}Cr d5={row.deliv_5d:5.1f}% natr={row.natr14:4.2f}% b40={row.p_gbdt_bull40:.3f} mon={row.p_gbdt_monster40:.3f} score={row.b40_mon_50:.3f}")

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"plateau": plateau, "tests": res, "b40_mon_50_years": r_main["years"]}, f, indent=2)
    print(f"\nSaved Phase 8C -> {OUT_JSON}")


if __name__ == "__main__":
    main()
