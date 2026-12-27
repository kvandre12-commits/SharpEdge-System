#!/usr/bin/env python3
"""QUANT FORGE II — real-data research driver (items 5, 6, 8).

Protocol (frozen BEFORE touching holdout):
  1. TRAIN (frozen split): vol-regime terciles are derived from the
     series under test (train terciles on train, validation terciles
     on validation) -- the regime BREAKDOWN is descriptive; the MT-
     claimed overall BH statistic is tercile-independent. VWAP has
     no fitted params.
  2. VALIDATION: purged walk-forward folds evaluated with parameters
     frozen from step 1 (VWAP: none to freeze).
  3. HOLDOUT: evaluated exactly once via evaluate_holdout() (logged
     in the manifest), with parameters frozen from steps 1-2.
  4. Claim family: every hypothesis gets a p-value; Bonferroni + BH
     correction over the family. Failed hypotheses reported as failed.

Usage: python3 scripts/quant_forge2_research.py [--dataset spy-2026-12-27]
       python3 scripts/quant_forge2_research.py --probe-only   (no holdout touch)
Output: outputs/quant-forge2/research-receipt.json (+ printed summary)

Research only. No broker. No orders. No trading authority changes.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cockpit.quant_datasets import load_frozen  # noqa: E402
from cockpit.quant_forge import multiple_testing  # noqa: E402
from cockpit.quant_kernels import kernel_sha256  # noqa: E402
from cockpit.quant_research import (  # noqa: E402
    COST_BPS, SLIPPAGE_BPS, gamma_exposure_study, purged_walk_forward,
    seasonality_study, vwap_backtest, vol_regime_study,
)

OUT = ROOT / "outputs" / "quant-forge2"


def _two_tail(z):
    return math.erfc(abs(z) / math.sqrt(2.0))


def _session_dates(rows, col=1):
    return sorted({str(r[col])[:10] for r in rows})


def run(dataset_name="spy-2026-12-27", probe_only=False):
    t_all = time.perf_counter()
    fd = load_frozen(dataset_name)
    man = fd.manifest
    rec = {
        "operation": "QUANT FORGE II real-data research",
        "dataset": dataset_name,
        "dataset_sha256": man["dataset_sha256"],
        "kernel_sha256": kernel_sha256(),
        "cost_bps": COST_BPS, "slippage_bps": SLIPPAGE_BPS,
        "governance": "research-only; purged WF; untouched holdout (single logged eval); MT correction; no broker",
        "probe_only": probe_only,
    }

    # ---- daily tables -------------------------------------------------
    d_train = fd.rows("spy_daily", "train")
    d_val = fd.rows("spy_daily", "validation")
    # --- 1. VWAP on 15m: train fit is none; validate on purged folds --
    m_train = fd.rows("spy_15m", "train")
    m_val = fd.rows("spy_15m", "validation")
    val_sessions = _session_dates(m_val)
    folds = purged_walk_forward(val_sessions, n_folds=3, embargo_sessions=5)
    fold_results = []
    for f in folds:
        res = vwap_backtest(m_val, sessions=f["test"])
        fold_results.append({"fold": f["fold"], "test_sessions": len(f["test"]),
                             "mean_net": res["mean_pnl_net_per_session"],
                             "total_net": res["total_pnl_net"],
                             "total_gross": res["total_pnl_gross"],
                             "total_fees": res["total_fees"],
                             "win_rate": res["win_rate_sessions"]})
    vwap_val = vwap_backtest(m_val)
    rec["vwap_15m"] = {
        "train_sessions": len(_session_dates(m_train)),
        "validation": {k: vwap_val[k] for k in
                       ("sessions", "mean_pnl_net_per_session", "std_pnl_net_per_session",
                        "total_pnl_net", "total_pnl_gross", "total_fees", "trades",
                        "win_rate_sessions", "z_mean_net", "quantiles_net", "causality")},
        "purged_folds": fold_results,
        "verdict_note": "costs deducted bar-by-bar; causal session VWAP",
    }
    ps = {}
    ps["vwap_mean_net_positive"] = 0.5 * math.erfc(vwap_val["z_mean_net"] / math.sqrt(2.0))

    # ---- 2. vol-regime (terciles derived per-series; the MT claim
    #         uses the tercile-independent overall BH statistic) ------
    reg_train = vol_regime_study(d_train)
    reg_val = vol_regime_study(d_val)
    rec["vol_regime_daily"] = {"train": reg_train, "validation": reg_val}
    # claim: validation overall BH mean > 0 (one-tail)
    zv = reg_val["overall_bh"]["z"]
    ps["volregime_val_bh_positive"] = 0.5 * math.erfc(zv / math.sqrt(2.0))
    # claim: trend filter beats BH in validation (paired per-regime diffs
    # are summarized; use overall trend-best-regime mean diff z approx via
    # per-regime means weighted -- stated approximation in receipt)
    diffs = []
    for reg in ("low", "mid", "high"):
        tr = reg_val["regimes"].get(reg, {})
        if tr.get("n", 0) >= 10:
            diffs.append(tr["mean_fwd_trend"] - tr["mean_fwd_bh"])
    rec["vol_regime_daily"]["trend_minus_bh_by_regime"] = diffs
    # diff-of-means z via regime-level units is weak; use pooled z of
    # (trend-bh) regime means as the claim statistic (stated)
    if len(diffs) >= 2 and statistics.stdev(diffs) > 0:
        zd = statistics.fmean(diffs) / (statistics.stdev(diffs) / math.sqrt(len(diffs)))
    else:
        zd = 0.0
    ps["volregime_trend_beats_bh"] = 0.5 * math.erfc(zd / math.sqrt(2.0))
    rec["vol_regime_daily"]["trend_claim_z_approx"] = zd

    # ---- 3. seasonality (daily, permutation null) --------------------
    seas_train = seasonality_study(d_train)
    seas_val = seasonality_study(d_val)
    rec["seasonality_daily"] = {"train": seas_train, "validation": seas_val}
    ps["seasonality_val_dow_perm"] = seas_val["dow_max_abs_mean_perm_p"]
    # turn-of-month diff z (two-sample, normal approx)
    tom, ntom = seas_val["tom_mean"], seas_val["not_tom_mean"]
    # stds recomputed from raw rows for an honest z
    rows_by = sorted(d_val, key=lambda r: str(r[0]))
    closes = [float(r[5]) for r in rows_by]
    rets_tom, rets_not = [], []
    for i in range(len(rows_by) - 1):
        dd = int(str(rows_by[i][0])[8:10])
        (rets_tom if (dd >= 24 or dd <= 3) else rets_not).append(closes[i + 1] / closes[i] - 1.0)
    def _sd(xs):
        return statistics.stdev(xs) if len(xs) > 1 else 0.0
    se = math.sqrt(_sd(rets_tom) ** 2 / max(len(rets_tom), 1) +
                   _sd(rets_not) ** 2 / max(len(rets_not), 1))
    z_tom = (tom - ntom) / se if se > 0 else 0.0
    rec["seasonality_daily"]["tom_diff_z"] = z_tom
    ps["seasonality_val_tom_positive"] = 0.5 * math.erfc(z_tom / math.sqrt(2.0))

    # ---- 4. options positioning --------------------------------------
    # Join: options rows (per-table split) x CONTEMPORANEOUS daily closes
    # (all daily splits for the join only; close at t is known at t, the
    # studied quantity is the NEXT session return -- no leakage). The
    # *daily* hypotheses above use split-pure rows; here the close map is
    # a price lookup, and gamma coverage/drop counts are reported.
    opt_train = fd.rows("spy_options_snap", "train")
    opt_val = fd.rows("spy_options_snap", "validation")
    close_all = {}
    for _sp in ("train", "validation"):
        for r in fd.rows("spy_daily", _sp):
            close_all[str(r[0])[:10]] = float(r[5])
    # (holdout closes intentionally excluded from the join map: the
    # options-holdout GEX eval joins via holdout daily rows explicitly)
    g_train = gamma_exposure_study(opt_train, close_all)
    g_val = gamma_exposure_study(opt_val, close_all)
    # Era audit (honest): options eras (2026-02+) fall in the DAILY
    # holdout split (per-table era-relative splits). Train/val options
    # sessions therefore have NO joinable closes without touching daily
    # holdout -- which the protocol forbids outside the single logged
    # eval. The GEX hypothesis is evaluated ONLY inside the holdout
    # eval (options-holdout x daily-holdout closes); train/val report
    # coverage, not a statistic, and options stays OUT of the random
    # MT family (its holdout Fisher-z is a single pre-registered test).
    erase_audit = {
        "train_sessions_dropped_no_close": g_train.get("dropped_no_close"),
        "val_sessions_dropped_no_close": g_val.get("dropped_no_close"),
        "train_sessions_dropped_no_gamma": g_train.get("dropped_no_gamma"),
        "val_sessions_dropped_no_gamma": g_val.get("dropped_no_gamma"),
        "conclusion": "options era sits in daily-holdout by per-table split "
                      "design; GEX evaluated once, inside holdout eval"}
    rec["options_positioning"] = {"train": g_train, "validation": g_val,
                                  "era_audit": erase_audit}
    # claim: |corr(GEX, next-ret)| > 0 via Fisher z (two-tail)
    # Options GEX: era audit above -- no validation statistic exists
    # (sessions unjoinable without holdout closes). Excluded from the
    # random MT family by design; holdout Fisher-z reported descriptively.
    rec["options_positioning"]["fisher_z_corr_validation"] = None

    # ---- multiple-testing family (validation claims) -----------------
    mt = multiple_testing(ps)
    rec["multiple_testing_validation_family"] = mt

    # ---- holdout: ONE logged evaluation, params frozen ---------------
    if probe_only:
        rec["holdout"] = "NOT TOUCHED (--probe-only)"
    else:
        # Exactly one logged evaluation per table; parameters frozen.
        # (No dummy touches: every manifest log line is a real compute.)
        h_daily, e_d = fd.evaluate_holdout(
            "spy_daily", lambda rows: rows, why="QF-II final holdout eval: daily (params frozen)")
        h_m15, e_m = fd.evaluate_holdout(
            "spy_15m", lambda rows: rows, why="QF-II final holdout eval: 15m VWAP (params frozen)")
        h_opt, e_o = fd.evaluate_holdout(
            "spy_options_snap", lambda rows: rows, why="QF-II final holdout eval: options GEX (params frozen)")
        close_h = {str(r[0])[:10]: float(r[5]) for r in h_daily}
        g_h = gamma_exposure_study(h_opt, close_h)
        rec["holdout"] = {
            "access_log_entries": [e_d, e_m, e_o],
            "results": {
                "vwap_15m": {k: vwap_backtest(h_m15)[k] for k in
                             ("sessions", "mean_pnl_net_per_session", "total_pnl_net",
                              "total_pnl_gross", "total_fees", "win_rate_sessions", "z_mean_net")},
                "vol_regime_overall_bh": vol_regime_study(h_daily)["overall_bh"],
                "options_gex_corr_next_ret": g_h.get("gex_corr_next_ret"),
                "options_sessions": g_h.get("sessions"),
                "options_dropped_no_gamma": g_h.get("dropped_no_gamma"),
                "options_dropped_no_close": g_h.get("dropped_no_close"),
                "options_fisher_z": ((0.5 * math.log((1 + g_h["gex_corr_next_ret"]) /
                                                     (1 - g_h["gex_corr_next_ret"])) *
                                       math.sqrt(max(g_h.get("sessions", 0) - 3, 0)))
                                      if (g_h.get("gex_corr_next_ret") is not None
                                          and abs(g_h["gex_corr_next_ret"]) < 1) else None),
                "options_fisher_p_two_tail": _two_tail((0.5 * math.log((1 + g_h["gex_corr_next_ret"]) /
                                                     (1 - g_h["gex_corr_next_ret"])) *
                                       math.sqrt(max(g_h.get("sessions", 0) - 3, 0))))
                if (g_h.get("gex_corr_next_ret") is not None
                    and abs(g_h["gex_corr_next_ret"]) < 1 and g_h.get("sessions", 0) > 3) else None,
            },
        }

    rec["wall_seconds"] = round(time.perf_counter() - t_all, 2)
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / ("research-probe-receipt.json" if probe_only else "research-receipt.json")
    out_path.write_text(json.dumps(rec, indent=2, default=str))
    print(f"wrote {out_path} (wall {rec['wall_seconds']}s, probe_only={probe_only})")
    print("MT significant (Bonferroni):", mt["significant_bonferroni"])
    print("MT significant (BH):", mt["significant_bh"])
    for k, v in ps.items():
        print(f"  {k}: raw p={v:.4g} bonf={mt['bonferroni'][k]:.4g} bh={mt['benjamini_hochberg'][k]:.4g}")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="spy-2026-12-27")
    ap.add_argument("--probe-only", action="store_true",
                    help="never touch holdout (validation protocol check)")
    a = ap.parse_args()
    run(a.dataset, probe_only=a.probe_only)


if __name__ == "__main__":
    main()
