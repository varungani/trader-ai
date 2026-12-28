"""
Phase 13B: Ridge Blend Weight & Alpha Plateau Audit + Production Export Check
Strictly leak-free (2018-2026 walk-forward, 45d purge, ZERO _anom_fwd60).
Reuses exact Phase 10 `s_lean5` OOS preds and sweeps Ridge (alpha in 1k, 5k, 20k)
and blend weight w_ridge in [0.00 .. 0.50] across IC, Track 20 C1T, Track 19 G4,
REAL Rs 20k + DP + 20% STCG, 0.35% slip, and Sep 2024 peak start.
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
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))

from phase10_lean_bag5_and_export import ALL_FEATS, LAKE_DIR, OUT_MODEL, PURGE_DAYS, TEST_YEARS
from phase11_radical_alpha_lab import load_lab_data, make_cands
from phase12_alpha_breakthrough import sim_p12

OUT_JSON = os.path.join(LAKE_DIR, "phase13b_ridge_plateau.json")


def _ic(df: pd.DataFrame, col: str, fwd: str) -> float:
    sub = df[df["g4_on"] == 1][["date", col, fwd]].dropna()
    ics = []
    for _, g in sub.groupby("date"):
        if len(g) >= 50:
            v = spearmanr(g[col].values, g[fwd].values).statistic
            if np.isfinite(v):
                ics.append(v)
    return float(np.mean(ics)) if ics else 0.0


def main():
    t0 = time.time()
    from phase8_ml_and_multisleeve import build_causal_data
    D8 = build_causal_data()
    liq = D8["liq"]
    uniq_dates = np.array(sorted(liq["date"].unique()))

    p10 = pd.read_parquet(f"{LAKE_DIR}/phase10_oos_preds.parquet", columns=["date", "symbol", "p_b40", "p_mon40", "s_lean5"])
    oos_idx = liq.index[liq["date"] >= pd.Timestamp("2018-01-01")]
    oos = liq.loc[oos_idx, ["date", "d_id", "s_id", "symbol", "g4_on", "fwd_ret20", "fwd_ret40"]].copy()
    oos = oos.reset_index().merge(p10, on=["date", "symbol"], how="left").set_index("index")

    alphas = (1000.0, 5000.0, 20000.0)
    for a in alphas:
        oos[f"p_r{int(a)}"] = np.nan

    print("[1/3] Fitting walk-forward Ridge on 91 Lean features (stride=3, 45d purge, 3 alphas)...", flush=True)
    for yr in TEST_YEARS:
        ys, ye = pd.Timestamp(f"{yr}-01-01"), pd.Timestamp(f"{yr}-12-31")
        fi = int(np.searchsorted(uniq_dates, np.datetime64(ys)))
        pc_idx = max(0, fi - PURGE_DAYS)
        tr_dates = set(uniq_dates[:pc_idx + 1][::3])
        tr_m = (liq["date"].isin(tr_dates) & liq["_train_anom_free"] & (liq["g4_on"] == 1) & liq["ry_fwd_ret40"].notna()).values
        if tr_m.sum() < 2000:
            tr_m = (liq["date"].isin(tr_dates) & liq["_train_anom_free"] & liq["ry_fwd_ret20"].notna()).values
        tr = liq.loc[tr_m]
        te_idx = oos.index[(oos["date"] >= ys) & (oos["date"] <= ye)]
        X_tr = tr[ALL_FEATS].values.astype(np.float32)
        y_tr = tr["ry_fwd_ret40"].values
        ok = np.isfinite(y_tr)
        X_te = liq.loc[te_idx, ALL_FEATS].values.astype(np.float32)

        for a in alphas:
            m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=a))
            m.fit(X_tr[ok], y_tr[ok])
            oos.loc[te_idx, f"p_r{int(a)}"] = m.predict(X_te)
        print(f"  Fold {yr}: tr={ok.sum():,} te={len(te_idx):,}", flush=True)

    # Also fit 2026 production Ridge(alpha=5000) on ALL clean Bull rows <= max purged cutoff matching Phase 10 bundle!
    bundle = joblib.load(OUT_MODEL)
    cutoff_str = bundle.get("train_cutoff", "2026-09-22")
    prod_cut = pd.Timestamp(cutoff_str)
    tr_prod_m = ((liq["date"] <= prod_cut) & liq["_train_anom_free"] & (liq["g4_on"] == 1) & liq["ry_fwd_ret40"].notna()).values
    tr_prod = liq.loc[tr_prod_m]
    Xp = tr_prod[ALL_FEATS].values.astype(np.float32)
    yp = tr_prod["ry_fwd_ret40"].values
    okp = np.isfinite(yp)
    prod_ridge_5k = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=5000.0))
    prod_ridge_5k.fit(Xp[okp], yp[okp])
    prod_ridge_path = os.path.join(ROOT, "data", "models", "_tmp_prod_ridge_5k.joblib")
    joblib.dump({"model": prod_ridge_5k, "alpha": 5000.0, "train_rows": int(okp.sum()), "train_cutoff": cutoff_str}, prod_ridge_path)
    print(f"  Saved candidate prod Ridge(5000) trained on {okp.sum():,} rows (<= {cutoff_str})", flush=True)

    rk_lean = oos.groupby("date")["s_lean5"].rank(pct=True)
    rk_r = {a: oos.groupby("date")[f"p_r{int(a)}"].rank(pct=True) for a in alphas}
    # Also check symmetric linear blend: 0.50*rk(p_b40)+0.50*rk(p_mon40) vs s_lean5
    del D8, liq

    print("\n[2/3] Loading execution tensors & running full Ridge weight/alpha plateau...", flush=True)
    D = load_lab_data()
    df, cal = D["df"], D["dates"]
    gold_df = pd.read_parquet(f"{LAKE_DIR}/nse_10y_clean.parquet", columns=["date", "symbol", "adj_close"])
    gold_df = gold_df[gold_df["symbol"] == "GOLDBEES"].sort_values("date")
    gc = gold_df.set_index("date")["adj_close"].reindex(cal).ffill()
    ge50 = gc.ewm(span=50, adjust=False).mean()
    gpx, ge50v = gc.values.astype(np.float64), ge50.values.astype(np.float64)
    nD, nS = len(cal), len(D["syms"])
    score_m = np.full((nD, nS), np.nan, dtype=np.float32)

    t20_kw = dict(reg_key="thrust", gold_fee_leg=0.0002, gold_band=0.01, gold_min_hold=5, slip=0.0020)
    t19_kw = dict(reg_key="g4", gold_fee_leg=0.0002, gold_band=0.01, gold_min_hold=5, slip=0.0020)

    print("\n=== A. ALPHA=5000 WEIGHT PLATEAU (TRACK 20 C1T, ETF Gold +/-1%/5d) ===", flush=True)
    weights = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]
    results = []
    for w in weights:
        col = f"b_a5k_w{int(w*100)}"
        oos[col] = (1.0 - w) * rk_lean + w * rk_r[5000.0]
        ic20 = _ic(oos, col, "fwd_ret20")
        ic40 = _ic(oos, col, "fwd_ret40")
        df_m = df[["date", "d_id", "s_id", "symbol", "adj_close", "adj_low", "atr14", "prev_high", "is_circuit_locked"]].merge(
            oos[["date", "symbol", col]], on=["date", "symbol"], how="inner"
        )
        m_ok = (~df_m["is_circuit_locked"]).values & df_m["atr14"].notna().values
        cands = make_cands(df_m, m_ok, df_m[col].values, 15)
        r1 = sim_p12(D, cands, score_m, gpx, ge50v, "2018-01-01", "2026-11-27", t20_kw)
        r20 = sim_p12(D, cands, score_m, gpx, ge50v, "2018-01-01", "2026-11-27", {**t20_kw, "start_cap": 20000.0, "dp_fee": 15.93, "stcg": True})
        r35 = sim_p12(D, cands, score_m, gpx, ge50v, "2018-01-01", "2026-11-27", {**t20_kw, "slip": 0.0035})
        rsep = sim_p12(D, cands, score_m, gpx, ge50v, "2024-09-26", "2026-11-27", t20_kw)
        rt19 = sim_p12(D, cands, score_m, gpx, ge50v, "2018-01-01", "2026-11-27", t19_kw)
        print(
            f"  w={w*100:4.0f}% | IC20/40={ic20:+.4f}/{ic40:+.4f} | "
            f"T20 1L:{r1['cagr']:+5.1f}% DD{r1['dd']:5.1f}% Sh{r1['sh']:4.2f} PF{r1['pf']:4.2f}({r1['pf_nt5']:4.2f}) | "
            f"20kTx:{r20['cagr']:+5.1f}% DD{r20['dd']:5.1f}% | 0.35%:{r35['cagr']:+5.1f}% | Sep24:{rsep['cagr']:+5.1f}% | "
            f"F18-19:{r1['f18_19']:+5.1f}% F23-26:{r1['f23_26']:+5.1f}% | T19:{rt19['cagr']:+5.1f}%/DD{rt19['dd']:5.1f}%",
            flush=True,
        )
        results.append({"alpha": 5000, "w_ridge": w, "ic20": round(ic20, 4), "ic40": round(ic40, 4), "t20_1L": r1, "t20_20k": r20, "t20_035": r35["cagr"], "sep24": rsep["cagr"], "t19_1L": rt19})

    print("\n=== B. ALPHA SENSITIVITY AT w=15%, 20%, 25% (TRACK 20 C1T) ===", flush=True)
    for a in (1000.0, 5000.0, 20000.0):
        for w in (0.15, 0.20, 0.25):
            col = f"s_a{int(a)}_w{int(w*100)}"
            oos[col] = (1.0 - w) * rk_lean + w * rk_r[a]
            df_m = df[["date", "d_id", "s_id", "symbol", "adj_close", "adj_low", "atr14", "prev_high", "is_circuit_locked"]].merge(
                oos[["date", "symbol", col]], on=["date", "symbol"], how="inner"
            )
            m_ok = (~df_m["is_circuit_locked"]).values & df_m["atr14"].notna().values
            cands = make_cands(df_m, m_ok, df_m[col].values, 15)
            r1 = sim_p12(D, cands, score_m, gpx, ge50v, "2018-01-01", "2026-11-27", t20_kw)
            rsep = sim_p12(D, cands, score_m, gpx, ge50v, "2024-09-26", "2026-11-27", t20_kw)
            print(
                f"  alpha={int(a):5d} w={w*100:2.0f}% | 1L:{r1['cagr']:+5.1f}% DD{r1['dd']:5.1f}% Sh{r1['sh']:4.2f} "
                f"PF{r1['pf']:4.2f}({r1['pf_nt5']:4.2f}) | Sep24:{rsep['cagr']:+5.1f}% | F18-19:{r1['f18_19']:+5.1f}% F23-26:{r1['f23_26']:+5.1f}%",
                flush=True,
            )

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Phase 13B -> {OUT_JSON} ({time.time()-t0:.1f}s total)", flush=True)


if __name__ == "__main__":
    main()
