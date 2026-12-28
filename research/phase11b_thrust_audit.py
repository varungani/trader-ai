"""Phase 11B: Full Plateau & Deep Stress Audit on Zweig Breadth Thrust + Pyramid + ML Lean5."""
from __future__ import annotations

import json
import os
import sys
import warnings

import pandas as pd

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))
from phase11_radical_alpha_lab import load_lab_data, make_cands, sim_engine, LAKE_DIR

OUT_JSON = os.path.join(LAKE_DIR, "phase11b_thrust_audit.json")


def main():
    D = load_lab_data()
    df = D["df"]
    p10 = pd.read_parquet(f"{LAKE_DIR}/phase10_oos_preds.parquet", columns=["date", "symbol", "s_lean5"])
    df_ml = df[["date", "d_id", "s_id", "symbol", "adj_close", "adj_low", "atr14", "prev_high", "is_circuit_locked"]].merge(
        p10, on=["date", "symbol"], how="inner"
    )
    m_ok = (~df_ml["is_circuit_locked"]).values & df_ml["atr14"].notna().values
    c_all = make_cands(df_ml, m_ok, df_ml["s_lean5"].values, 15)

    cal = D["dates"]
    liq_b = df[(df["series"] == "EQ") & (df["close"] >= 15.0) & (df["turnover_cr"] >= 0.5)]
    b50 = (liq_b["adj_close"] > liq_b["ema50"]).groupby(liq_b["date"]).mean().reindex(cal).ffill() * 100.0
    b50_chg5 = b50 - b50.shift(5)
    g4 = D["g4"]

    print("=== 1. ZWEIG BREADTH THRUST PLATEAU (C1T: Lean5 3S E20 Gold, NO PYRAMID!) ===")
    grid = {}
    for chg in [4.0, 5.0, 6.0, 7.0, 8.0, 10.0]:
        row = []
        for flr in [20.0, 25.0, 30.0, 35.0, 40.0]:
            D["_tmp_th"] = g4 | (((b50_chg5 >= chg) & (b50 >= flr)).fillna(False).values)
            r = sim_engine(D, c_all, "2018-01-01", "2026-11-27", {"slots": 3, "reg_key": "_tmp_th"})
            row.append(f"f{int(flr)}:{r['cagr']:+4.1f}%/{r['dd']:5.1f}%")
            grid[f"c{int(chg)}_f{int(flr)}"] = {"cagr": r["cagr"], "dd": r["dd"], "sh": r["sh"]}
        print(f"  chg5>={chg:4.1f}% | " + " | ".join(row))

    print("\n=== 2. DEEP STRESS ON C1T (NO PYR) & P12T (PYR+40%@12%) AT CHG5>=7, FLOOR>=30 ===")
    D["_th"] = D["thrust"]
    stress_cfgs = [
        ("C1T base (3S, E20, 0.20% slip)", {"slots": 3, "reg_key": "_th"}),
        ("C1T 0.35% slip/leg", {"slots": 3, "reg_key": "_th", "slip": 0.0035}),
        ("C1T 0.50% slip/leg", {"slots": 3, "reg_key": "_th", "slip": 0.0050}),
        ("C1T Max20D cap (1-mo swing!)", {"slots": 3, "reg_key": "_th", "max_hold": 20}),
        ("C1T REAL Rs20k+DP+STCG", {"slots": 3, "reg_key": "_th", "start_cap": 20000, "dp_fee": 15.93, "stcg": True}),
        ("C1T 6% cash (no Gold)", {"slots": 3, "reg_key": "_th", "idle": "rf6"}),
        ("C1T 4S (3S->4S)", {"slots": 4, "reg_key": "_th"}),
        ("P12T base (3S, Pyr+40%@12%)", {"slots": 3, "reg_key": "_th", "pyr_gain": 0.12}),
        ("P12T 0.35% slip/leg", {"slots": 3, "reg_key": "_th", "pyr_gain": 0.12, "slip": 0.0035}),
        ("P12T 0.50% slip/leg", {"slots": 3, "reg_key": "_th", "pyr_gain": 0.12, "slip": 0.0050}),
        ("P12T 6% cash (no Gold)", {"slots": 3, "reg_key": "_th", "pyr_gain": 0.12, "idle": "rf6"}),
        ("P12T Max20D cap", {"slots": 3, "reg_key": "_th", "pyr_gain": 0.12, "max_hold": 20}),
        ("P12T 4S", {"slots": 4, "reg_key": "_th", "pyr_gain": 0.12}),
        ("P12T REAL Rs20k+0.35%+DP+STCG", {"slots": 3, "reg_key": "_th", "pyr_gain": 0.12, "slip": 0.0035, "start_cap": 20000, "dp_fee": 15.93, "stcg": True}),
    ]
    stress_out = []
    for lbl, cfg in stress_cfgs:
        r = sim_engine(D, c_all, "2018-01-01", "2026-11-27", cfg)
        print(
            f"  {lbl:34s} | Eq={r['eq']:10,} CAGR={r['cagr']:+5.1f}% DD={r['dd']:5.1f}% Sh={r['sh']:4.2f} "
            f"PF={r['pf']:4.2f}(NT5:{r['pf_nt5']:4.2f}) Hold={r['hold']:4.1f}d %Pos={r['m_pos']:4.1f}% %>10={r['m_ge10']:4.1f}%"
        )
        stress_out.append({"label": lbl, **r})

    # Inspect exact extra THRUST-only dates!
    only_th = (~g4) & D["thrust"]
    th_dates = [str(d.date()) for d in cal[only_th]]
    print(f"\n  Total days: {len(g4)} | G4-on: {int(g4.sum())} | Extra THRUST-only days: {len(th_dates)} ({only_th.mean()*100:.1f}%)")
    by_yr = pd.Series(cal[only_th].year).value_counts().sort_index().to_dict()
    print(f"  Extra THRUST days by year: {by_yr}")

    peaks = {}
    for lbl, cfg in [
        ("C1T", {"slots": 3, "reg_key": "_th"}),
        ("P12T", {"slots": 3, "reg_key": "_th", "pyr_gain": 0.12}),
        ("P12T_20K", {"slots": 3, "reg_key": "_th", "pyr_gain": 0.12, "start_cap": 20000, "dp_fee": 15.93, "stcg": True}),
    ]:
        r = sim_engine(D, c_all, "2018-01-01", "2026-11-27", cfg)
        print(f"\n  {lbl} YEARS:", " ".join(f"{y}:{v:+5.1f}%" for y, v in r["years"].items()))
        p_d = {}
        print(f"  {lbl} PEAK STARTS:", end=" ")
        for pl, ps in [("Feb20", "2020-02-01"), ("Oct21", "2021-10-18"), ("Sep24", "2024-09-26")]:
            rp = sim_engine(D, c_all, ps, "2026-11-27", cfg)
            p_d[pl] = {"cagr": rp["cagr"], "dd": rp["dd"], "eq": rp["eq"]}
            print(f"{pl}:{rp['cagr']:+.1f}%(DD{rp['dd']:.1f}%)", end="  ")
        print()
        peaks[lbl] = {"years": r["years"], "peaks": p_d}

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"grid": grid, "stress": stress_out, "extra_thrust_by_yr": {str(k): int(v) for k, v in by_yr.items()}, "peaks": peaks}, f, indent=2)
    print(f"\nSaved Phase 11B -> {OUT_JSON}")


if __name__ == "__main__":
    main()
