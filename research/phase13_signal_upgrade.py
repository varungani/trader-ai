"""
Phase 13: Orthogonal ML Shortlist Signal Lab (Leak-Free Walk-Forward 2018-2026, 45d Purge)

Tests whether genuinely NEW features, targets, training sets, or model families beat
Phase 10's production `s_lean5` shortlist on BOTH:
  - Out-of-sample cross-sectional Rank IC (IC20 & IC40 across Bull/Thrust days)
  - Exact live Track 20 C1T simulation (Full-EQ, 3S, E20, 2.5xATR, ETF Gold +/-1%/5d, 0.20% slip)
  - Real Rs 20k + Rs 15.93 DP + 20% Annual STCG check!

Variants tested (strictly causal, 45d purge gap, ZERO _anom_fwd60):
  0. Baseline: s_lean5 (Phase 10 production)
  1. NewFeats: Lean + 12 orthogonal features (Frog-in-the-Pan, overnight vs intraday,
               delivery/ticket slopes, stealth absorption, skewness, VWAP streak)
  2. SharpeTgt: Lean + NewFeats with vol-adjusted target (fwd_ret40 / natr14)
  3. ThrustTrain: Train on ALL Thrust-on days (G4 OR Breadth Thrust) instead of G4-only
  4. RecencyWt: Exponential recency weighting (half-life ~4 yrs) on Lean+NewFeats
  5. LinearBlend: Blend HistGBDT (s_lean5) with regularized Ridge linear ranker (orthogonal model family!)
  6. MegaBlend: Equal blend of best orthogonal signals vs s_lean5!
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "research"))

from phase10_lean_bag5_and_export import ALL_FEATS, LAKE_DIR, PURGE_DAYS, SEEDS, TEST_YEARS
from phase11_radical_alpha_lab import load_lab_data, make_cands
from phase12_alpha_breakthrough import sim_p12

OUT_JSON = os.path.join(LAKE_DIR, "phase13_signal_upgrade.json")


def add_orthogonal_features(liq: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = liq.sort_values(["symbol", "date"]).copy()
    g = df.groupby("symbol", group_keys=False)

    # Daily log-ish returns for path quality
    c = df["adj_close"].astype("float32")
    o = df["adj_open"].astype("float32") if "adj_open" in df.columns else c
    prev_c = g["adj_close"].shift(1).astype("float32")
    dr = ((c / prev_c) - 1.0).astype("float32")
    df["_dr"] = dr
    df["_up"] = (dr > 0).astype("float32")
    df["_dn"] = (dr < 0).astype("float32")
    df["_ov"] = ((o / prev_c) - 1.0).clip(-0.20, 0.20).astype("float32")
    df["_id"] = ((c / o.replace(0.0, np.nan)) - 1.0).clip(-0.20, 0.20).astype("float32")

    # 1. Frog-in-the-Pan (Da, Gurun, Warachka): sign(ret) * (%neg - %pos) — lower = smoother climb!
    p_up21 = g["_up"].transform(lambda s: s.rolling(21, min_periods=10).mean()).astype("float32")
    p_dn21 = g["_dn"].transform(lambda s: s.rolling(21, min_periods=10).mean()).astype("float32")
    p_up63 = g["_up"].transform(lambda s: s.rolling(63, min_periods=30).mean()).astype("float32")
    p_dn63 = g["_dn"].transform(lambda s: s.rolling(63, min_periods=30).mean()).astype("float32")
    df["fip_21"] = (np.sign(df["ret_21d"].fillna(0.0)) * (p_dn21 - p_up21)).astype("float32")
    df["fip_63"] = (np.sign(df["ret_63d"].fillna(0.0)) * (p_dn63 - p_up63)).astype("float32")

    # 2. Overnight vs Intraday accumulation decomposition (20D cumsum)
    df["ov_ret20"] = (g["_ov"].transform(lambda s: s.rolling(20, min_periods=10).sum()) * 100.0).astype("float32")
    df["id_ret20"] = (g["_id"].transform(lambda s: s.rolling(20, min_periods=10).sum()) * 100.0).astype("float32")
    df["id_minus_ov20"] = (df["id_ret20"] - df["ov_ret20"]).astype("float32")

    # 3. Delivery & ticket-size slope (5D vs 20D acceleration)
    tkt5 = g["ticket_rel"].transform(lambda s: s.rolling(5, min_periods=2).mean()).astype("float32")
    dpt5 = g["dpt_rel"].transform(lambda s: s.rolling(5, min_periods=2).mean()).astype("float32")
    df["deliv_slope_5_20"] = (df["deliv_5d"] - df["deliv_20d"]).astype("float32")
    df["ticket_slope_5_20"] = (tkt5 - df["ticket_rel"]).astype("float32")
    df["dpt_slope_5_20"] = (dpt5 - df["dpt_rel"]).astype("float32")

    # 4. Stealth absorption: high delivery lift while price stays quiet!
    df["stealth_abs_10"] = (df["deliv_slope_5_20"] / (1.0 + df["ret_10d"].abs())).astype("float32")

    # 5. Short-term VWAP control & return skewness & 20D range position
    df["vwap_streak_5"] = g["vwap_ctrl_10"].transform(lambda s: s.rolling(5, min_periods=2).mean()).astype("float32")
    df["ret_skew_20"] = g["_dr"].transform(lambda s: s.rolling(20, min_periods=12).skew()).clip(-5, 5).astype("float32")
    h20 = g["adj_high"].transform(lambda s: s.rolling(20, min_periods=10).max()).astype("float32")
    l20 = g["adj_low"].transform(lambda s: s.rolling(20, min_periods=10).min()).astype("float32") if "adj_low" in df.columns else c
    df["pos_20d"] = ((c - l20) / (h20 - l20).replace(0.0, np.nan)).astype("float32")

    df.drop(columns=["_dr", "_up", "_dn", "_ov", "_id"], inplace=True)

    new_raw = [
        "fip_21", "fip_63", "ov_ret20", "id_ret20", "id_minus_ov20",
        "deliv_slope_5_20", "ticket_slope_5_20", "dpt_slope_5_20",
        "stealth_abs_10", "vwap_streak_5", "ret_skew_20", "pos_20d",
    ]
    rk_new = []
    for col in ["fip_21", "fip_63", "ov_ret20", "id_ret20", "id_minus_ov20", "deliv_slope_5_20", "stealth_abs_10", "ret_skew_20"]:
        rk_c = f"rk_{col}"
        df[rk_c] = df.groupby("date")[col].rank(pct=True).astype("float32")
        rk_new.append(rk_c)

    # Vol-adjusted forward return target (strictly causal: masked by _train_anom_free during train!)
    sh40 = (df["fwd_ret40"] / df["natr14"].clip(lower=1.0)).astype("float32")
    df["ry_sharpe40"] = sh40.groupby(df["date"]).rank(pct=True).astype("float32")

    # Thrust flag inside liq for ThrustTrain variant
    if "b50_chg5" in df.columns and "b50" in df.columns:
        df["_thrust_on"] = ((df["g4_on"] == 1) | ((df["b50_chg5"] >= 7.0) & (df["b50"] >= 30.0))).astype("int8")
    else:
        df["_thrust_on"] = df["g4_on"].astype("int8")

    return df, new_raw + rk_new


def _mean_daily_ic(oos: pd.DataFrame, score_col: str, fwd_col: str, bull_only: bool = True) -> float:
    sub = oos[oos["g4_on"] == 1] if bull_only else oos
    sub = sub[[ "date", score_col, fwd_col]].dropna()
    ics = []
    for _, grp in sub.groupby("date"):
        if len(grp) >= 50:
            c = spearmanr(grp[score_col].values, grp[fwd_col].values).statistic
            if np.isfinite(c):
                ics.append(c)
    return float(np.mean(ics)) if ics else 0.0


def main():
    t0 = time.time()
    from phase8_ml_and_multisleeve import build_causal_data
    D8 = build_causal_data()
    liq, new_feats = add_orthogonal_features(D8["liq"])
    EXT_FEATS = ALL_FEATS + new_feats
    print(f"[1/4] Ready: {len(liq):,} rows | Lean={len(ALL_FEATS)} feats | Ext={len(EXT_FEATS)} feats (+{len(new_feats)} new) in {time.time()-t0:.1f}s")

    # Merge exact Phase 10 s_lean5 baseline preds
    p10 = pd.read_parquet(f"{LAKE_DIR}/phase10_oos_preds.parquet", columns=["date", "symbol", "p_b40", "p_mon40", "s_lean5"])
    uniq_dates = np.array(sorted(liq["date"].unique()))
    oos = liq.loc[liq["date"] >= pd.Timestamp("2018-01-01"), ["date", "d_id", "s_id", "symbol", "g4_on", "_thrust_on", "fwd_ret20", "fwd_ret40"]].merge(
        p10, on=["date", "symbol"], how="left"
    )
    oos = oos.set_index(liq.index[liq["date"] >= pd.Timestamp("2018-01-01")])

    pred_cols = ["p_ext_b40", "p_ext_mon40", "p_ext_sh40", "p_thr_b40", "p_thr_mon40", "p_rec_b40", "p_rec_mon40", "p_ridge_b40"]
    for pc in pred_cols:
        oos[pc] = np.nan

    # Fast unbuffered 1-seed screening (2018-2026, 45d purge!); promote winners to 5-seed bag!
    fast_seeds = (42,)
    print(f"[2/4] Walk-forward screening (2018-2026, purge={PURGE_DAYS}d, stride=4, 1-seed + Ridge)...", flush=True)
    for yr in TEST_YEARS:
        ys, ye = pd.Timestamp(f"{yr}-01-01"), pd.Timestamp(f"{yr}-12-31")
        fi = int(np.searchsorted(uniq_dates, np.datetime64(ys)))
        pc_idx = max(0, fi - PURGE_DAYS)
        tr_dates = set(uniq_dates[:pc_idx + 1][::4])

        te_idx = oos.index[(oos["date"] >= ys) & (oos["date"] <= ye)]
        X_te_ext = liq.loc[te_idx, EXT_FEATS].values.astype(np.float32)
        X_te_lean = liq.loc[te_idx, ALL_FEATS].values.astype(np.float32)

        # Bull-only train set
        tr_m = (liq["date"].isin(tr_dates) & liq["_train_anom_free"] & (liq["g4_on"] == 1) & liq["ry_fwd_ret40"].notna()).values
        if tr_m.sum() < 2000:
            tr_m = (liq["date"].isin(tr_dates) & liq["_train_anom_free"] & liq["ry_fwd_ret20"].notna()).values
        tr = liq.loc[tr_m]
        X_tr_ext = tr[EXT_FEATS].values.astype(np.float32)
        X_tr_lean = tr[ALL_FEATS].values.astype(np.float32)
        y_b40 = tr["ry_fwd_ret40"].values
        y_mon = tr["y_monster40"].values
        y_sh40 = tr["ry_sharpe40"].values
        ok_b = np.isfinite(y_b40)
        ok_s = np.isfinite(y_sh40)

        # Recency weights (half-life 4 years = 1461 days)
        age_days = (ys - tr["date"]).dt.days.values.astype(np.float64)
        sw = np.exp(-np.log(2.0) * age_days / 1461.0)

        # Thrust-on train set (includes V-bottom recovery days!)
        tr_tm = (liq["date"].isin(tr_dates) & liq["_train_anom_free"] & (liq["_thrust_on"] == 1) & liq["ry_fwd_ret40"].notna()).values
        if tr_tm.sum() < 2000:
            tr_tm = tr_m
        trt = liq.loc[tr_tm]
        X_trt = trt[ALL_FEATS].values.astype(np.float32)
        yt_b = trt["ry_fwd_ret40"].values
        yt_m = trt["y_monster40"].values
        ok_tb = np.isfinite(yt_b)

        p_eb = p_em = p_es = p_tb = p_tm = p_rb = p_rm = 0.0
        for sd in fast_seeds:
            kw = dict(max_iter=120, max_leaf_nodes=31, min_samples_leaf=200, learning_rate=0.05, l2_regularization=15.0, random_state=sd + yr * 11)
            m = HistGradientBoostingRegressor(**kw).fit(X_tr_ext[ok_b], y_b40[ok_b])
            p_eb += m.predict(X_te_ext) / len(fast_seeds)
            mc = HistGradientBoostingClassifier(**kw).fit(X_tr_ext, y_mon)
            p_em += mc.predict_proba(X_te_ext)[:, 1] / len(fast_seeds)
            ms = HistGradientBoostingRegressor(**kw).fit(X_tr_ext[ok_s], y_sh40[ok_s])
            p_es += ms.predict(X_te_ext) / len(fast_seeds)

            mtb = HistGradientBoostingRegressor(**kw).fit(X_trt[ok_tb], yt_b[ok_tb])
            p_tb += mtb.predict(X_te_lean) / len(fast_seeds)
            mtm = HistGradientBoostingClassifier(**kw).fit(X_trt, yt_m)
            p_tm += mtm.predict_proba(X_te_lean)[:, 1] / len(fast_seeds)

            mrb = HistGradientBoostingRegressor(**kw).fit(X_tr_ext[ok_b], y_b40[ok_b], sample_weight=sw[ok_b])
            p_rb += mrb.predict(X_te_ext) / len(fast_seeds)
            mrm = HistGradientBoostingClassifier(**kw).fit(X_tr_ext, y_mon, sample_weight=sw)
            p_rm += mrm.predict_proba(X_te_ext)[:, 1] / len(fast_seeds)

        # Orthogonal Linear Model (Ridge) on Lean features
        ridge = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=5000.0))
        ridge.fit(X_tr_lean[ok_b], y_b40[ok_b])
        p_ridge = ridge.predict(X_te_lean)

        oos.loc[te_idx, "p_ext_b40"] = p_eb
        oos.loc[te_idx, "p_ext_mon40"] = p_em
        oos.loc[te_idx, "p_ext_sh40"] = p_es
        oos.loc[te_idx, "p_thr_b40"] = p_tb
        oos.loc[te_idx, "p_thr_mon40"] = p_tm
        oos.loc[te_idx, "p_rec_b40"] = p_rb
        oos.loc[te_idx, "p_rec_mon40"] = p_rm
        oos.loc[te_idx, "p_ridge_b40"] = p_ridge
        print(f"  Fold {yr}: tr_bull={tr_m.sum():,} tr_thr={tr_tm.sum():,} te={len(te_idx):,}", flush=True)

    # Build cross-sectional ranked scores (matching production formula!)
    def _rk(col):
        return oos.groupby("date")[col].rank(pct=True)

    oos["s_ext"] = 0.50 * _rk("p_ext_b40") + 0.50 * _rk("p_ext_mon40")
    oos["s_sh"] = 0.35 * _rk("p_ext_b40") + 0.35 * _rk("p_ext_mon40") + 0.30 * _rk("p_ext_sh40")
    oos["s_thr"] = 0.50 * _rk("p_thr_b40") + 0.50 * _rk("p_thr_mon40")
    oos["s_rec"] = 0.50 * _rk("p_rec_b40") + 0.50 * _rk("p_rec_mon40")
    oos["s_ridge"] = _rk("p_ridge_b40")
    oos["s_lin_blend"] = 0.75 * _rk("s_lean5") + 0.25 * _rk("p_ridge_b40")
    oos["s_mega"] = 0.25 * _rk("s_lean5") + 0.25 * oos["s_ext"] + 0.20 * oos["s_thr"] + 0.15 * oos["s_rec"] + 0.15 * oos["s_ridge"]

    print("\n[3/4] === OOS CROSS-SECTIONAL RANK IC COMPARISON (BULL DAYS, 2018-2026) ===")
    sc_list = [
        ("00 Base s_lean5 (prod)", "s_lean5"),
        ("01 NewFeats (+12 orth +8 rk)", "s_ext"),
        ("02 NewFeats + Sharpe40 target", "s_sh"),
        ("03 ThrustTrain (Bull+Thrust)", "s_thr"),
        ("04 RecencyWt (4y halflife)", "s_rec"),
        ("05 Ridge Linear ONLY", "s_ridge"),
        ("06 Blend (75% Lean5 + 25% Ridge)", "s_lin_blend"),
        ("07 MegaBlend (all orthogonal)", "s_mega"),
    ]
    ic_rows = {}
    for lbl, col in sc_list:
        ic20 = _mean_daily_ic(oos, col, "fwd_ret20", bull_only=True)
        ic40 = _mean_daily_ic(oos, col, "fwd_ret40", bull_only=True)
        ic40_all = _mean_daily_ic(oos, col, "fwd_ret40", bull_only=False)
        print(f"  {lbl:34s} | Bull IC20={ic20:+.4f} | Bull IC40={ic40:+.4f} | All IC40={ic40_all:+.4f}")
        ic_rows[lbl] = {"ic20": round(ic20, 4), "ic40": round(ic40, 4), "ic40_all": round(ic40_all, 4)}

    # Free memory & run exact Track 20 C1T live rules!
    del D8, liq
    print("\n[4/4] === EXACT LIVE TRACK 20 C1T BACKTEST (ETF Gold +/-1%/5d, 0.20% slip) ===")
    D = load_lab_data()
    df, cal = D["df"], D["dates"]
    gold_df = pd.read_parquet(f"{LAKE_DIR}/nse_10y_clean.parquet", columns=["date", "symbol", "adj_close"])
    gold_df = gold_df[gold_df["symbol"] == "GOLDBEES"].sort_values("date")
    gc = gold_df.set_index("date")["adj_close"].reindex(cal).ffill()
    ge50 = gc.ewm(span=50, adjust=False).mean()
    gpx, ge50v = gc.values.astype(np.float64), ge50.values.astype(np.float64)

    base_kw = dict(reg_key="thrust", gold_fee_leg=0.0002, gold_band=0.01, gold_min_hold=5, slip=0.0020)
    nD, nS = len(cal), len(D["syms"])
    out_bt = []
    for lbl, col in sc_list:
        df_m = df[["date", "d_id", "s_id", "symbol", "adj_close", "adj_low", "atr14", "prev_high", "is_circuit_locked"]].merge(
            oos[["date", "symbol", col]], on=["date", "symbol"], how="inner"
        )
        m_ok = (~df_m["is_circuit_locked"]).values & df_m["atr14"].notna().values
        cands = make_cands(df_m, m_ok, df_m[col].values, 15)
        score_m = np.full((nD, nS), np.nan, dtype=np.float32)
        r1 = sim_p12(D, cands, score_m, gpx, ge50v, "2018-01-01", "2026-11-27", base_kw)
        r20 = sim_p12(D, cands, score_m, gpx, ge50v, "2018-01-01", "2026-11-27", {**base_kw, "start_cap": 20000.0, "dp_fee": 15.93, "stcg": True})
        rsep = sim_p12(D, cands, score_m, gpx, ge50v, "2024-09-26", "2026-11-27", base_kw)
        print(
            f"  {lbl:34s} | 1L:{r1['cagr']:+5.1f}% DD{r1['dd']:5.1f}% Sh{r1['sh']:4.2f} PF{r1['pf']:4.2f}({r1['pf_nt5']:4.2f}) | "
            f"20kTx:{r20['cagr']:+5.1f}% DD{r20['dd']:5.1f}% | Sep24:{rsep['cagr']:+5.1f}% | "
            f"F18-19:{r1['f18_19']:+5.1f}% F20-22:{r1['f20_22']:+5.1f}% F23-26:{r1['f23_26']:+5.1f}%"
        )
        out_bt.append({"label": lbl, "ic": ic_rows[lbl], "r1L": r1, "r20k": r20, "sep24": rsep["cagr"]})

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out_bt, f, indent=2)
    print(f"\nSaved Phase 13 -> {OUT_JSON} ({time.time()-t0:.1f}s total)")


if __name__ == "__main__":
    main()
