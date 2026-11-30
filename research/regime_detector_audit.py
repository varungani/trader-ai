"""
Dedicated Bull vs Bear Regime Detector Audit (2017 - 2026)
1. Statistical Forecast Power: Forward 20D/40D market & breakout returns when Signal = ON vs OFF
2. Pure Isolated Regime-Gate Ablation: Holding V1's exact stock engine constant, changing ONLY how Bull vs Bear is detected!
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
from phase3b_blind_holdout_2024_2026 import prepare_full_10y_tensors, LAKE_DIR, run_window_sim, build_cands

OUT_JSON = os.path.join(LAKE_DIR, "regime_detector_audit.json")


def run_audit() -> None:
    T = prepare_full_10y_tensors()
    df = T["df"]
    dates = T["dates"]
    nsei = T["nsei"].reindex(dates)
    mid100 = T["mid100"].reindex(dates)
    b50 = T["b50"].reindex(dates)
    b200 = T["b200"].reindex(dates)
    stealth_warn = T["stealth_warn"].reindex(dates).fillna(False)

    # Compute additional classic & breadth indicators strictly <= t
    macro = pd.read_parquet(os.path.join(LAKE_DIR, "macro_10y.parquet"))
    vix = macro[macro["symbol"] == "^INDIAVIX"].set_index("date")["close"].sort_index().reindex(dates).ffill()

    # Daily equal-weight liquid universe forward return (all liquid EQ stocks!)
    liq = df[(df["close"] >= 15.0) & (df["turnover_cr"] >= 0.5)].copy()
    eq_idx_ret1 = liq.groupby("date")["adj_close"].mean()  # rough; better: mean of daily pct_change per stock
    df["_ret1"] = df.groupby("symbol")["adj_close"].pct_change() * 100.0
    ew_ret1 = df[(df["close"] >= 15.0) & (df["turnover_cr"] >= 0.5)].groupby("date")["_ret1"].mean().reindex(dates).fillna(0.0) / 100.0
    ew_idx = (1.0 + ew_ret1).cumprod() * 100.0

    # Full NSE New Highs - New Lows EMA10 strictly <= t
    g = df.groupby("symbol", group_keys=False)
    h252_p = g["adj_high"].transform(lambda s: s.shift(1).rolling(252, min_periods=200).max())
    l252_p = g["adj_low"].transform(lambda s: s.shift(1).rolling(252, min_periods=200).min())
    df["_nh"] = df["adj_high"] >= h252_p
    df["_nl"] = df["adj_low"] <= l252_p
    liq2 = df[(df["close"] >= 15.0) & (df["turnover_cr"] >= 0.5)]
    nh = liq2.groupby("date")["_nh"].sum().reindex(dates).fillna(0.0)
    nl = liq2.groupby("date")["_nl"].sum().reindex(dates).fillna(0.0)
    nh_nl_ema10 = ((nh - nl) / (nh + nl + 1e-9)).ewm(span=10, adjust=False).mean()

    nsei_e50 = nsei.ewm(span=50, adjust=False).mean()
    nsei_e200 = nsei.ewm(span=200, adjust=False).mean()
    mid_e20 = mid100.ewm(span=20, adjust=False).mean()
    mid_e50 = mid100.ewm(span=50, adjust=False).mean()
    mid_e200 = mid100.ewm(span=200, adjust=False).mean()
    mn_ratio = mid100 / nsei.replace(0, np.nan)
    mn_e50 = mn_ratio.ewm(span=50, adjust=False).mean()

    # Forward 20D & 40D market returns strictly from t to t+20/40
    mid_fwd20 = (mid100.shift(-20) / mid100 - 1.0) * 100.0
    ew_fwd20 = (ew_idx.shift(-20) / ew_idx - 1.0) * 100.0
    ew_fwd40 = (ew_idx.shift(-40) / ew_idx - 1.0) * 100.0

    detectors = {
        "D1_NIFTY_gt_200EMA": nsei > nsei_e200,
        "D2_NIFTY_GoldenCross(50>200)": nsei_e50 > nsei_e200,
        "D3_Midcap100_gt_50EMA": mid100 > mid_e50,
        "D4_Midcap100_gt_200EMA": mid100 > mid_e200,
        "D5_Mid/Nifty_Ratio_gt_50EMA": mn_ratio > mn_e50,
        "D6_NSE_Breadth50_ge_50%": b50 >= 50.0,
        "D7_NSE_Breadth200_ge_45%": b200 >= 45.0,
        "D8_NSE_NH-NL_EMA10_gt_0": nh_nl_ema10 > 0.0,
        "D9_No_Stealth_Bear_Warn": ~stealth_warn,
        "D10_Not_DeepBear(Mid200&B200>=40)": (mid100 >= mid_e200) & (b200 >= 40.0),
        "D11_Strong_Bull(Mid50&B50>=50&~Warn)": (mid100 > mid_e50) & (b50 >= 50.0) & (~stealth_warn),
        "D12_IndiaVIX_le_18": vix <= 18.0,
    }

    print("\n=== PART 1: HOW WELL DOES EACH BULL/BEAR DETECTOR SEPARATE GOOD VS BAD FUTURE 20D/40D MARKETS? ===")
    stat_out = {}
    for wname, (d1, d2) in [("2017-2023 (In-Sample)", ("2017-01-01", "2023-12-31")), ("2024-2026 (Unseen Holdout)", ("2024-01-01", "2026-10-01"))]:
        print(f"\n--- {wname} ---")
        print(f"{'Detector':35} | {'%ON':>5} | {'ON EW20d':>8} {'OFF EW20d':>9} {'Spread':>7} | {'ON EW40d':>8} {'OFF EW40d':>9} | {'ON %Pos20':>9} {'OFF %Pos20':>10}")
        stat_out[wname] = {}
        wmask = (dates >= pd.Timestamp(d1)) & (dates <= pd.Timestamp(d2)) & ew_fwd40.notna()
        for dname, sig in detectors.items():
            s_on = sig.reindex(dates).fillna(False) & wmask
            s_off = (~sig.reindex(dates).fillna(False)) & wmask
            pct_on = float(s_on.sum() / wmask.sum() * 100.0)
            on20 = float(ew_fwd20[s_on].mean()) if s_on.any() else 0.0
            off20 = float(ew_fwd20[s_off].mean()) if s_off.any() else 0.0
            on40 = float(ew_fwd40[s_on].mean()) if s_on.any() else 0.0
            off40 = float(ew_fwd40[s_off].mean()) if s_off.any() else 0.0
            pos_on = float((ew_fwd20[s_on] > 0).mean() * 100.0) if s_on.any() else 0.0
            pos_off = float((ew_fwd20[s_off] > 0).mean() * 100.0) if s_off.any() else 0.0
            print(f"{dname:35} | {pct_on:4.0f}% | {on20:+7.2f}% {off20:+8.2f}% {on20 - off20:+6.2f}% | {on40:+7.2f}% {off40:+8.2f}% | {pos_on:8.1f}% {pos_off:9.1f}%")
            stat_out[wname][dname] = {"pct_on": round(pct_on, 1), "on20": round(on20, 2), "off20": round(off20, 2), "spread20": round(on20 - off20, 2), "on40": round(on40, 2), "off40": round(off40, 2)}

    # =========================================================================
    # PART 2: PURE ISOLATED PORTFOLIO ABLATION — HOLDING V1 IDENTICAL!
    # =========================================================================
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

    # Build candidate list ONCE (identical stock picks & ranking across ALL tests!)
    cands_v1 = build_cands(df, v1_pool, v1_pool, v1_pool, rank_bal)

    # Helper: overwrite T["reg_series"] cleanly per detector so ONLY binary ON (3 slots) / OFF (0 or 1 slot) changes!
    gate_tests = [
        ("G0. No Regime Gate (Always 3 Slots)", pd.Series(True, index=dates), 3, 3, False),
        ("G1. NIFTY > 200EMA (3S / 0S Cash)", detectors["D1_NIFTY_gt_200EMA"], 3, 0, False),
        ("G2. Midcap100 > 200EMA (3S / 0S Cash)", detectors["D4_Midcap100_gt_200EMA"], 3, 0, False),
        ("G3. Not_DeepBear Mid200&B200>=40 (3S/0S)", detectors["D10_Not_DeepBear(Mid200&B200>=40)"], 3, 0, False),
        ("G4. Not_DeepBear + 10EMA Defense (3S/0S)", detectors["D10_Not_DeepBear(Mid200&B200>=40)"], 3, 0, True),
        ("G5. Breadth50 >= 50% (3S / 0S Cash)", detectors["D6_NSE_Breadth50_ge_50%"], 3, 0, False),
        ("G6. NH-NL EMA10 > 0 (3S / 0S Cash)", detectors["D8_NSE_NH-NL_EMA10_gt_0"], 3, 0, False),
        ("G7. No StealthWarn (3S / 0S Cash)", detectors["D9_No_Stealth_Bear_Warn"], 3, 0, False),
        ("G8. Soft Scale: Not_DeepBear (3S / 1S)", detectors["D10_Not_DeepBear(Mid200&B200>=40)"], 3, 1, False),
        ("G9. Soft Scale: StrongBull (3S / 1S)", detectors["D11_Strong_Bull(Mid50&B50>=50&~Warn)"], 3, 1, False),
    ]

    port_out = {"in_sample_17_23": [], "holdout_24_26": [], "full_10y": []}
    for pname, start_d, end_d, yrs, key in [
        ("2017-2023 (IN-SAMPLE)", "2017-01-01", "2023-12-31", tuple(range(2017, 2024)), "in_sample_17_23"),
        ("2024-2026 (BLIND HOLDOUT)", "2024-01-01", "2026-11-27", (2024, 2025, 2026), "holdout_24_26"),
        ("2017-2026 (FULL 10-YEAR)", "2017-01-01", "2026-11-27", tuple(range(2017, 2027)), "full_10y"),
    ]:
        print(f"\n=== PART 2 ({pname}): ISOLATED REGIME GATE ON IDENTICAL V1 ENGINE (LateConf + ATR2.5 + 6% Cash) ===")
        for label, sig_s, s_on, s_off, bdef in gate_tests:
            sig_mapped = np.where(sig_s.reindex(dates).fillna(False).values, "BULL", "DEEP_BEAR")
            T["reg_series"] = sig_mapped
            r = run_window_sim(
                T, cands_v1, start_d, end_d, label,
                slots_by_reg={"BULL": s_on, "DEEP_BEAR": s_off},
                entry_mode="late_day_conf", exit_mode="atr25_e20",
                bear_defense=bdef, cash_yield_pa=0.06, track_years=yrs,
            )
            r.pop("trade_rets", None)
            port_out[key].append(r)

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({"stats": stat_out, "portfolio_ablation": port_out}, f, indent=2)
    print(f"\nSaved Regime Detector Audit -> {OUT_JSON}")


if __name__ == "__main__":
    run_audit()
