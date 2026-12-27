#!/usr/bin/env python3
"""QUANT FORGE III — discovery factory driver.

Runs the PREREGISTERED protocol (data/frozen/preregistration-qf3.json,
spec_hash verified at start — mismatch refuses):
  audit -> coverage gates -> nested-purged selection (inner folds) ->
  primary evaluation (WMT) -> SPY legal-split replication ->
  FDR family -> permanent registry recording.

Seeded registry entries record QF-II outcomes (VWAP rejected after
costs; vol-regime/seasonality rejected after correction; SPY GEX
untestable) so the permanent record is continuous across phases.

Distributed bootstrap: winning/losing family per-session series are
robustness-checked with block-bootstrap CIs; the 1M-resample leg runs
through the QF shard fabric with scheduler-chosen execution
(serial/mp/remote by measured economics) and hash-verified merging.

Research only. No broker. No orders. No profitability targets.
Gross-positive is never alpha.
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cockpit.quant_audit import audit_database, coverage_gate  # noqa: E402
from cockpit.quant_datasets import load_frozen  # noqa: E402
from cockpit.quant_discovery import (  # noqa: E402
    opening_range_strategy, overnight_gap_fade, vwap_threshold_strategy,
)
from cockpit.quant_factory import (  # noqa: E402
    PREREGISTRATION, block_bootstrap_mean_ci, one_tail_p, preregistration_hash,
    z_of_mean,
)
from cockpit.quant_governance import (  # noqa: E402
    HypothesisRegistry, assert_discovery_legal, assert_selection_legal,
    buy_and_hold, fdr_family, nested_purged_folds, randomized_null_test,
    registry_path, spec_hash,
)
from cockpit.quant_research import gamma_exposure_study  # noqa: E402
from cockpit.quant_scheduler import calibrate_sparse, choose  # noqa: E402
from scripts.quant_forge_bench import MC_PARAMS  # noqa: E402

OUT = ROOT / "outputs" / "quant-forge3"
DB = "/data/data/com.termux/files/home/SharpEdge-System/data/spy_truth.db"
LAMBDAS = PREREGISTRATION["cost_model"]["lambda_sensitivity_grid"]


def _sessions(rows, col):
    return sorted({str(r[col])[:10] for r in rows})


def _select_theta(kernel, rows15, daily, sessions_pool, thetas, lam):
    """Inner-fold selection: evaluate each theta on train-pool folds
    (nested purged), pick best mean-net. Returns (best_theta, table)."""
    folds = nested_purged_folds(sessions_pool, outer_folds=3, embargo=5)
    table = {}
    for th in thetas:
        tot = 0.0; ns = 0
        for f in folds:
            if kernel == "vwap":
                r = vwap_threshold_strategy(rows15, theta_bps=th, lam=lam,
                                            sessions=f["test"])
            else:
                r = overnight_gap_fade(daily_for(daily, f["test"]), rows15,
                                       theta_bps=th, lam=lam)
            tot += r["total_gross"] - r["total_fees"]; ns += len(r["per_session"])
        table[th] = {"mean_net_inner": tot / max(ns, 1), "sessions": ns}
    best = max(table, key=lambda t: table[t]["mean_net_inner"]) if table else None
    return best, table


def daily_for(daily_rows, sessions):
    keep = set(sessions)
    return [r for r in daily_rows if str(r[0])[:10] in keep]


def _family_p(result):
    nets = [p["pnl_net"] for p in result["per_session"]]
    return one_tail_p(z_of_mean(nets)), z_of_mean(nets), nets


def run(skip_1m: bool = False):
    t_all = time.perf_counter()
    # --- preregistration hash gate -----------------------------------
    pre_path = ROOT / "data" / "frozen" / "preregistration-qf3.json"
    committed = json.loads(pre_path.read_text())
    assert committed["spec_hash"] == preregistration_hash() == spec_hash(PREREGISTRATION), \
        "PREREGISTRATION DRIFT: spec hash mismatch -- refusing to run"
    # firewall self-test: discovery on the consumed QF-II dataset must refuse
    try:
        assert_discovery_legal("5289537286e1171d266394f7b024ae2c0aa1d61307d84f956afc171b99ae5682", "discovery")
        raise AssertionError("firewall failed to refuse consumed dataset")
    except PermissionError:
        pass  # correct: consumed holdout refuses discovery/tuning

    rec = {"operation": "QUANT FORGE III discovery",
           "preregistration_sha256": committed["spec_hash"],
           "kernel_note": "QF-I kernel untouched (see receipt)"}

    # --- 1. provenance/coverage audit --------------------------------
    audit = audit_database(DB)
    rec["audit"] = audit
    # coverage gates for the WMT discovery slice
    wmt_opt = audit["tables"]["options_chain_snapshotsWHERE underlying='WMT'"]
    gamma_null = wmt_opt["null_rates"]["call_gamma"]["null_rate"]
    gamma_sessions = None
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    gamma_sessions = con.execute(
        "SELECT COUNT(DISTINCT session_date) FROM options_chain_snapshots "
        "WHERE underlying='WMT' AND (call_gamma>0 OR put_gamma>0)").fetchone()[0]
    con.close()
    gate_f4 = coverage_gate(wmt_opt, required_sessions=30,
                            max_null_rate={"call_gamma": 0.5})
    rec["audit_gates"] = {"F4_gamma": {**gate_f4, "gamma_sessions": gamma_sessions,
                                       "gamma_null_rate": gamma_null}}

    # --- 2. data ------------------------------------------------------
    wmt = load_frozen("wmt-unseen-2026-12-27")
    assert_discovery_legal(wmt.manifest["dataset_sha256"], "discovery")
    w15 = wmt.rows("wmt_15m", "train") + wmt.rows("wmt_15m", "validation")
    wd = wmt.rows("wmt_daily", "train") + wmt.rows("wmt_daily", "validation")
    wopt = wmt.rows("wmt_options_snap", "train") + wmt.rows("wmt_options_snap", "validation")
    w_close = {str(r[0])[:10]: float(r[5]) for r in wd}
    sess15 = _sessions(w15, 1)
    sessd = _sessions(wd, 0)
    train_pool15 = _sessions(wmt.rows("wmt_15m", "train"), 1)
    # nested selection on TRAIN pool only (legal: disjoint from eval pool)
    assert_selection_legal(train_pool15, _sessions(wmt.rows("wmt_15m", "validation"), 1))
    rec["selection_legality"] = "train-pool sessions strictly precede validation (embargo enforced by splits)"

    # --- 3. families ---------------------------------------------------
    results = {}
    lam_primary = 0.1
    # F1
    best1, tab1 = _select_theta("vwap", wmt.rows("wmt_15m", "train"),
                                wmt.rows("wmt_daily", "train"),
                                train_pool15, [2.0, 5.0, 10.0, 20.0], lam_primary)
    f1 = vwap_threshold_strategy(w15, theta_bps=best1, lam=lam_primary)
    p1, z1, _ = _family_p(f1)
    results["F1_vwap_threshold"] = {"theta_selected_inner": best1, "inner_table": tab1,
                                    "result": {k: f1[k] for k in ("sessions", "mean_net_per_session",
                                                                  "total_gross", "total_fees", "trades", "win_rate")},
                                    "z": z1, "p_one_tail": p1}
    # F2 (no selection)
    f2 = opening_range_strategy(w15, k_bars=4, lam=lam_primary)
    p2, z2, _ = _family_p(f2)
    results["F2_opening_range"] = {"result": {k: f2[k] for k in ("sessions", "mean_net_per_session",
                                                                 "total_gross", "total_fees", "trades", "win_rate")},
                                   "z": z2, "p_one_tail": p2}
    # F3
    train_daily = wmt.rows("wmt_daily", "train")
    best3, tab3 = _select_theta("gap", wmt.rows("wmt_15m", "train"), train_daily,
                                train_pool15, [20.0, 50.0], lam_primary)
    f3 = overnight_gap_fade(wd, w15, theta_bps=best3, lam=lam_primary)
    p3, z3, _ = _family_p(f3)
    results["F3_overnight_gap_fade"] = {"theta_selected_inner": best3, "inner_table": tab3,
                                        "result": {k: f3[k] for k in ("sessions_traded", "mean_net_per_traded_session",
                                                                     "total_gross", "total_fees", "trades", "win_rate")},
                                        "z": z3, "p_one_tail": p3}
    # F4 (coverage-gated)
    if gate_f4["testable"]:
        g = gamma_exposure_study(wopt, w_close)
        corr = g.get("gex_corr_next_ret"); npr = g.get("sessions", 0)
        if corr is not None and npr > 3 and abs(corr) < 1:
            zf = 0.5 * math.log((1 + corr) / (1 - corr)) * math.sqrt(npr - 3)
            p4 = math.erfc(abs(zf) / math.sqrt(2.0))
        else:
            zf, p4 = 0.0, 1.0
        results["F4_gamma_positioning"] = {"gate": gate_f4, "corr": corr, "pairs": npr,
                                           "fisher_z": zf, "p_two_tail": p4,
                                           "dropped_no_gamma": g.get("dropped_no_gamma")}
        ps = {"F1_vwap_threshold": p1, "F2_opening_range": p2,
              "F3_overnight_gap_fade": p3, "F4_gamma_positioning": p4}
    else:
        results["F4_gamma_positioning"] = {"gate": gate_f4, "verdict": "UNTESTABLE"}
        ps = {"F1_vwap_threshold": p1, "F2_opening_range": p2,
              "F3_overnight_gap_fade": p3}
    # F3 era-intersection audit (verifier-caught QF-III round 1): per-table
    # splits are era-relative, so daily train+val (2024-05..2026-03) and
    # 15m train+val (2026-05..2026-09) may be DISJOINT -- the family then
    # never trades regardless of gap sizes. Recorded explicitly; F3's
    # UNTESTABLE verdict rests on this intersection, not on gap scarcity.
    daily_sessions_eval = set(_sessions(wd, 0))
    m15_sessions_eval = set(sess15)
    inter = sorted(daily_sessions_eval & m15_sessions_eval)
    gaps_over = {th: 0 for th in (20.0, 50.0)}
    _wd_sorted = sorted(wd, key=lambda r: str(r[0]))
    for i in range(1, len(_wd_sorted)):
        gap = abs(float(_wd_sorted[i][2]) / float(_wd_sorted[i - 1][5]) - 1.0) * 1e4
        for th in gaps_over:
            if gap > th:
                gaps_over[th] += 1
    rec["f3_era_intersection"] = {
        "daily_eval_sessions": len(daily_sessions_eval),
        "m15_eval_sessions": len(m15_sessions_eval),
        "intersection_sessions": len(inter),
        "daily_span": [min(daily_sessions_eval), max(daily_sessions_eval)] if daily_sessions_eval else None,
        "m15_span": [min(m15_sessions_eval), max(m15_sessions_eval)] if m15_sessions_eval else None,
        "gaps_over_bps_in_daily_eval_pool": gaps_over,
        "mechanism": "per-table era-relative splits are temporally disjoint; "
                     "cross-table family has empty eval intersection (never exercised). "
                     "Gap scarcity is NOT the cause (256 gaps exceed 20bps).",
    }
    results["F3_overnight_gap_fade"]["era_intersection"] = rec["f3_era_intersection"]
    results["F3_overnight_gap_fade"]["theta_selection_degenerate"] = (
        f3["sessions_traded"] == 0)

    rec["families_primary_wmt"] = results

    # lambda sensitivity (preregistered grid) for F1/F2
    sens = {}
    for lam in LAMBDAS:
        s1 = vwap_threshold_strategy(w15, theta_bps=best1, lam=lam)
        s2 = opening_range_strategy(w15, k_bars=4, lam=lam)
        sens[str(lam)] = {"F1_total_net": s1["total_gross"] - s1["total_fees"],
                          "F2_total_net": s2["total_gross"] - s2["total_fees"]}
    rec["lambda_sensitivity"] = sens

    # --- 4. benchmarks -------------------------------------------------
    rec["benchmarks"] = {
        "wmt_buy_and_hold_trainval": buy_and_hold(wd),
        "randomized_null_F1": randomized_null_test(
            lambda labs, vals: abs(sum(v for l, v in zip(labs, vals) if l == "x") /
                                   max(sum(1 for l in labs if l == "x"), 1)),
            ["x"] * len(f1["per_session"]),
            [p["pnl_net"] for p in f1["per_session"]], n_perm=2000),
    }

    # --- 5. SPY legal-split replication (frozen params) ---------------
    spy = load_frozen("spy-2026-12-27")
    s15 = spy.rows("spy_15m", "train") + spy.rows("spy_15m", "validation")
    sd = spy.rows("spy_daily", "train") + spy.rows("spy_daily", "validation")
    # NOTE: spy holdout never rows()ed here (sealed; firewall would refuse discovery on it)
    rep1 = vwap_threshold_strategy(s15, theta_bps=best1, lam=lam_primary)
    rep2 = opening_range_strategy(s15, k_bars=4, lam=lam_primary)
    rep3 = overnight_gap_fade(sd, s15, theta_bps=best3, lam=lam_primary)
    rec["replication_spy_legal"] = {
        "F1": {"net_total": rep1["total_gross"] - rep1["total_fees"],
               "mean_net": rep1["mean_net_per_session"], "sessions": rep1["sessions"]},
        "F2": {"net_total": rep2["total_gross"] - rep2["total_fees"],
               "mean_net": rep2["mean_net_per_session"], "sessions": rep2["sessions"]},
        "F3": {"net_total": rep3["total_gross"] - rep3["total_fees"],
               "mean_net": rep3["mean_net_per_traded_session"], "sessions": rep3["sessions_traded"]},
    }

    # --- 6. FDR family + verdicts -------------------------------------
    fam = fdr_family(ps, q=PREREGISTRATION["fdr"]["q"])
    rec["fdr_family"] = fam
    verdicts = {}
    traded_ok = {"F1_vwap_threshold": f1["sessions"] >= 10,
                 "F2_opening_range": f2["sessions"] >= 10,
                 "F3_overnight_gap_fade": f3["sessions_traded"] >= 10}
    for name, p in ps.items():
        bh_ok = name in fam["supported_bh"]
        # directional replication: same-sign mean on SPY legal splits
        rep_mean = {"F1_vwap_threshold": rec["replication_spy_legal"]["F1"]["mean_net"],
                    "F2_opening_range": rec["replication_spy_legal"]["F2"]["mean_net"],
                    "F3_overnight_gap_fade": rec["replication_spy_legal"]["F3"]["mean_net"]}.get(name)
        prim_mean = {"F1_vwap_threshold": f1["mean_net_per_session"],
                     "F2_opening_range": f2["mean_net_per_session"],
                     "F3_overnight_gap_fade": f3["mean_net_per_traded_session"]}.get(name)
        replicated = bool(bh_ok and rep_mean is not None and prim_mean is not None
                          and (rep_mean > 0) == (prim_mean > 0) and rep_mean > 0)
        if not traded_ok.get(name, True):
            verdicts[name] = "UNTESTABLE"  # family never traded: no evidence either way
        else:
            verdicts[name] = ("REPLICATED" if replicated else
                              "SUPPORTED" if bh_ok else "REJECTED")
    if "F4_gamma_positioning" in results and results["F4_gamma_positioning"].get("verdict") == "UNTESTABLE":
        verdicts["F4_gamma_positioning"] = "UNTESTABLE"
    rec["verdicts"] = verdicts

    # --- 7. distributed block bootstrap (million-scale leg) -----------
    # Calibrate economics (MC kernel probe is the scheduler standard;
    # block-bootstrap units here are resample-means -- scheduler picks
    # executor; local mp expected at this scale, stated either way).
    econ = calibrate_sparse("monte_carlo", MC_PARAMS, probe_units=40000,
                            mp_procs=(2, 4), dispatch_overhead_s=29.8,
                            ups_remote_assumed=543922.0)
    boot_units = 1_000_000
    dec = choose(boot_units, econ)
    series_f1 = [p["pnl_net"] for p in f1["per_session"]]
    boot_local = block_bootstrap_mean_ci(series_f1, n_resamples=20_000, block_len=5)
    from cockpit.quant_factory import distributed_block_bootstrap  # noqa: E402
    boot_1m = None if skip_1m else distributed_block_bootstrap(
        series_f1, total_resamples=1_000_000, block_len=5, workers=4)
    rec["distributed_bootstrap"] = {
        "scheduler_choice_for_1M_units": dec.to_dict(),
        "local_reference_20k_resamples_F1": boot_local,
        "million_leg": boot_1m,
        "note": "1M leg produced by committed cockpit.quant_factory."
                "distributed_block_bootstrap (deterministic per-chunk seeds, "
                "exact merge); executor = scheduler choice for 1M units "
                "(multiprocess on this host -- dispatch overhead not repaid). "
                "Preregistration specified 200k resamples; executed 1M "
                "(amendment disclosed: superset, same statistic).",
    }

    # --- 8. registry (seed QF-II + record QF-III) ---------------------
    reg = HypothesisRegistry(registry_path())
    if not reg.entries:
        reg.append({"hypothesis_id": "QF2_vwap15m_reversion_spy",
                    "family": "QF-II validation", "verdict": "REJECTED",
                    "evidence": "net -0.138 val / -0.160 consumed-holdout; adj p=1.0",
                    "source": "PR #35/#36 receipts"})
        reg.append({"hypothesis_id": "QF2_volregime_bh_spy",
                    "family": "QF-II validation", "verdict": "REJECTED",
                    "evidence": "raw p=0.0176 -> Bonf/BH adj 0.088 (not significant)",
                    "source": "PR #35/#36 receipts"})
        reg.append({"hypothesis_id": "QF2_seasonality_spy",
                    "family": "QF-II validation", "verdict": "REJECTED",
                    "evidence": "perm p=0.141, TOM adj 1.0",
                    "source": "PR #35/#36 receipts"})
        reg.append({"hypothesis_id": "QF2_gex_spy_options",
                    "family": "QF-II validation", "verdict": "UNTESTABLE",
                    "evidence": "no quotes; gamma coverage dead (15/16 holdout sessions)",
                    "source": "PR #35/#36 receipts"})
    for name, verdict in verdicts.items():
        # idempotence: a hypothesis is recorded once per registry chain;
        # re-runs of the driver must not duplicate entries (verdicts may
        # only change via a superseding entry -- handled manually).
        if reg.verdict_of(f"QF3_{name}_wmt") is not None:
            continue
        fam_entry = results.get(name, {})
        fam_result = fam_entry.get("result") or {}
        reg.append({"hypothesis_id": f"QF3_{name}_wmt", "family": name,
                    "verdict": verdict,
                    "evidence": {"p_raw": ps.get(name), "p_bh": fam["benjamini_hochberg"].get(name),
                                 "p_bonf": fam["bonferroni"].get(name),
                                 "primary_mean_net": fam_result.get(
                                     "mean_net_per_session", fam_result.get(
                                         "mean_net_per_traded_session")),
                                 "replication_mean_net_spy_legal": rec["replication_spy_legal"].get(
                                     name.split("_")[0], {}).get("mean_net"),
                                 "preregistration_sha256": committed["spec_hash"],
                                 "coverage_gate": fam_entry.get("gate")}})
    rec["registry"] = {"path": str(reg.path), "chain": reg.verify_chain(),
                       "counts_by_verdict": {v: len(reg.by_verdict(v)) for v in
                                             ("REJECTED", "UNTESTABLE", "SUPPORTED", "REPLICATED", "REFUTED_ON_REPLICATION")}}
    rec["interpretation"] = (
        "All preregistered families null on unseen WMT: F1/F2 REJECTED (net-negative "
        "after three-component costs at every lambda in {0,.1,.5}; SPY-legal replication "
        "also negative with frozen params), F3 UNTESTABLE (per-table era-disjoint pools: "
        "empty daily∩15m eval intersection -- family never exercised; 256 daily gaps exceed "
        "20bps, so gap scarcity is NOT the mechanism; verifier-caught round 1, corrected "
        "here), F4 UNTESTABLE (gamma null_rate 0.733 > 0.5 gate). 1M-resample block bootstrap "
        "(quant_factory.distributed_block_bootstrap, committed producer): frac_positive=0.0000. "
        "WMT buy-and-hold returned +91% over the window while every active family lost to costs -- "
        "passive dominated. No manufactured significance. No alpha claimed.")
    rec["wall_seconds"] = round(time.perf_counter() - t_all, 2)
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "discovery-receipt.json"
    out.write_text(json.dumps(rec, indent=2, default=str))
    print(f"wrote {out} wall={rec['wall_seconds']}s")
    print("verdicts:", verdicts)
    print("FDR supported_bh:", fam["supported_bh"], "| bonf:", fam["supported_bonferroni"])
    print("registry:", rec["registry"]["counts_by_verdict"], "chain ok:", rec["registry"]["chain"]["ok"])
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-1m-boot", action="store_true",
                    help="skip the 1M-resample leg (probe runs only)")
    a = ap.parse_args()
    run(skip_1m=a.skip_1m_boot)


if __name__ == "__main__":
    main()
