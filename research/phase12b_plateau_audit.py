"""Phase 12B: Plateau & Overfitting Check on Swap Delta, RankExit, P12T Pyramiding & Gold Hysteresis."""
from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))
from phase11_radical_alpha_lab import LAKE_DIR, load_lab_data, make_cands
from phase12_alpha_breakthrough import sim_p12


def main():
    D = load_lab_data()
    df = D["df"]
    cal = D["dates"]
    gold_df = pd.read_parquet(f"{LAKE_DIR}/nse_10y_clean.parquet", columns=["date", "symbol", "adj_close"])
    gold_df = gold_df[gold_df["symbol"] == "GOLDBEES"].sort_values("date")
    gc = gold_df.set_index("date")["adj_close"].reindex(cal).ffill()
    ge50 = gc.ewm(span=50, adjust=False).mean()
    gpx, ge50v = gc.values.astype(np.float64), ge50.values.astype(np.float64)

    p10 = pd.read_parquet(f"{LAKE_DIR}/phase10_oos_preds.parquet", columns=["date", "symbol", "s_lean5"])
    df_ml = df[["date", "d_id", "s_id", "symbol", "adj_close", "adj_low", "atr14", "prev_high", "is_circuit_locked"]].merge(
        p10, on=["date", "symbol"], how="inner"
    )
    df_ml["rk_lean5"] = df_ml.groupby("date")["s_lean5"].rank(pct=True) * 100.0
    nD, nS = len(cal), len(D["syms"])
    score_m = np.full((nD, nS), np.nan, dtype=np.float32)
    score_m[df_ml["d_id"].values, df_ml["s_id"].values] = df_ml["rk_lean5"].values
    m_ok = (~df_ml["is_circuit_locked"]).values & df_ml["atr14"].notna().values
    c_all = make_cands(df_ml, m_ok, df_ml["s_lean5"].values, 15)

    print("=== 1. SWAP DELTA PLATEAU CHECK (is d=10 real or a spike?) ===")
    for dlt in [6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0]:
        kw = dict(rank_swap_delta=dlt, min_swap_hd=5, gold_band=0.01, gold_min_hold=5)
        r = sim_p12(D, c_all, score_m, gpx, ge50v, "2018-01-01", "2026-11-27", kw)
        rsep = sim_p12(D, c_all, score_m, gpx, ge50v, "2024-09-26", "2026-11-27", kw)
        print(
            f"  d>={dlt:4.1f}pt | CAGR={r['cagr']:+5.1f}% DD={r['dd']:5.1f}% Sh={r['sh']:4.2f} "
            f"PF={r['pf']:4.2f}({r['pf_nt5']:4.2f}) SW={r['swaps']:3d} | F18-19:{r['f18_19']:+5.1f}% F23-26:{r['f23_26']:+5.1f}% | Sep24:{rsep['cagr']:+5.1f}%"
        )

    print("\n=== 2. P12T (NO SWAP) + RANK_EXIT PLATEAU & GOLD HYSTERESIS ===")
    for lbl, kw in [
        ("C1T + Gold1%/5d (base)", dict(gold_band=0.01, gold_min_hold=5)),
        ("P12T +50%@10% + Gold1%/5d", dict(pyr_gain=0.10, pyr_frac=0.50, pyr_lock_pct=0.0, gold_band=0.01, gold_min_hold=5)),
        ("P12T +50%@10% + RankExit<88%", dict(pyr_gain=0.10, pyr_frac=0.50, pyr_lock_pct=0.0, rank_exit_thr=88.0, min_swap_hd=5, gold_band=0.01, gold_min_hold=5)),
        ("P12T +50%@10% + RankExit<90%", dict(pyr_gain=0.10, pyr_frac=0.50, pyr_lock_pct=0.0, rank_exit_thr=90.0, min_swap_hd=5, gold_band=0.01, gold_min_hold=5)),
        ("P12T +50%@10% + RankExit<92%", dict(pyr_gain=0.10, pyr_frac=0.50, pyr_lock_pct=0.0, rank_exit_thr=92.0, min_swap_hd=5, gold_band=0.01, gold_min_hold=5)),
        ("P12T +50%@10% + Swap d>=10pt", dict(pyr_gain=0.10, pyr_frac=0.50, pyr_lock_pct=0.0, rank_swap_delta=10.0, min_swap_hd=5, gold_band=0.01, gold_min_hold=5)),
        ("P12T +50%@10% + NO GOLD (6% cash)", dict(pyr_gain=0.10, pyr_frac=0.50, pyr_lock_pct=0.0, idle="rf6")),
    ]:
        r = sim_p12(D, c_all, score_m, gpx, ge50v, "2018-01-01", "2026-11-27", kw)
        r20 = sim_p12(D, c_all, score_m, gpx, ge50v, "2018-01-01", "2026-11-27", {**kw, "start_cap": 20000.0, "dp_fee": 15.93, "stcg": True})
        rsep = sim_p12(D, c_all, score_m, gpx, ge50v, "2024-09-26", "2026-11-27", kw)
        print(
            f"  {lbl:34s} | 1L:{r['cagr']:+5.1f}%/DD{r['dd']:5.1f}% Sh{r['sh']:4.2f} NT5:{r['pf_nt5']:4.2f} | "
            f"20kSTCG:{r20['cagr']:+5.1f}%/DD{r20['dd']:5.1f}% | Sep24:{rsep['cagr']:+5.1f}% | F18-19:{r['f18_19']:+5.1f}% F23-26:{r['f23_26']:+5.1f}%"
        )
        print(f"      pyrs={r['pyrs']} sw={r['swaps']} | Years: " + " ".join(f"{y}:{v:+5.1f}%" for y, v in r["years"].items()))

    print("\n=== 3. SWAP min_swap_hd PLATEAU AT d=10pt ===")
    for hd in [3, 4, 5, 6, 7, 8, 10]:
        kw = dict(rank_swap_delta=10.0, min_swap_hd=hd, gold_band=0.01, gold_min_hold=5)
        r = sim_p12(D, c_all, score_m, gpx, ge50v, "2018-01-01", "2026-11-27", kw)
        rsep = sim_p12(D, c_all, score_m, gpx, ge50v, "2024-09-26", "2026-11-27", kw)
        print(f"  hd>={hd:2d} | CAGR={r['cagr']:+5.1f}% DD={r['dd']:5.1f}% Sh={r['sh']:4.2f} PF={r['pf']:4.2f}({r['pf_nt5']:4.2f}) | Sep24:{rsep['cagr']:+5.1f}%")

    print("\n=== 4. RANK_EXIT PLATEAU (NO PYR, Gold1%/5d) ===")
    for thr in [82.0, 85.0, 87.0, 88.0, 89.0, 90.0, 91.0, 92.0, 94.0]:
        kw = dict(rank_exit_thr=thr, min_swap_hd=5, gold_band=0.01, gold_min_hold=5)
        r = sim_p12(D, c_all, score_m, gpx, ge50v, "2018-01-01", "2026-11-27", kw)
        rsep = sim_p12(D, c_all, score_m, gpx, ge50v, "2024-09-26", "2026-11-27", kw)
        print(
            f"  rk<{thr:4.1f}% | CAGR={r['cagr']:+5.1f}% DD={r['dd']:5.1f}% Sh={r['sh']:4.2f} "
            f"PF={r['pf']:4.2f}({r['pf_nt5']:4.2f}) N={r['n']:3d} | F18-19:{r['f18_19']:+5.1f}% F23-26:{r['f23_26']:+5.1f}% | Sep24:{rsep['cagr']:+5.1f}%"
        )


if __name__ == "__main__":
    main()
