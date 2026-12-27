"""QUANT FORGE shard kernels — deterministic, seeded, mergeable.

A shard spec is pure data::

    {"workload": "monte_carlo", "shard_index": 2, "shard_count": 4,
     "units": 250000, "master_seed": 20261227, "params": {...}}

``run_shard(spec)`` is a pure function of the spec (plus the kernel
file itself, whose sha256 is recorded in every shard): the RNG stream
is NumPy PCG64 seeded by ``sha256(master:workload:shard_index)``, so
any worker — Android, GitHub ubuntu, a future machine — reproduces
the identical shard from the identical spec. Shard results are
*mergeable summaries* (sums / sumsqs / histograms / stored arrays),
never bare averages, so aggregation is exact and auditable.

Governance baked into the kernels:

- transaction costs + slippage are parameters of every backtest
  kernel and are deducted bar-by-bar (never presented gross-only);
- walk-forward parameter selection uses TRAIN bars only; the chosen
  parameters are then applied to out-of-sample bars (no look-ahead:
  position at bar t depends only on prices <= t);
- options prices are closed-form Black-Scholes (no RNG at all);
- this module computes. It never trades, routes, or recommends.

Numerical honesty: identical numpy version is pinned on every worker
(the workflow installs numpy==2.4.4 if absent); the numpy version and
kernel sha256 travel inside each shard so any drift is detectable.
Cross-architecture float results may differ by <1e-9 relative; the
verifier uses tolerances, and counts/coverage checks are exact.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import time
from pathlib import Path

import numpy as np

KERNEL_NAME = "quant-shard-kernels-v1"
PINNED_NUMPY = "2.4.4"


def kernel_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def shard_seed(master_seed: int, workload: str, shard_index: int) -> int:
    h = hashlib.sha256(f"{master_seed}:{workload}:{shard_index}".encode()).digest()
    return int.from_bytes(h[:8], "little") % (2**63)


def _rng(seed: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(seed))


def _f(x) -> float:
    return float(x)


# ------------------------------------------------------------------ MC

def _k_monte_carlo(p: dict, units: int, rng: np.random.Generator) -> dict:
    S0 = float(p["S0"]); r = float(p["r"]); sigma = float(p["sigma"])
    T = float(p["T"]); steps = int(p["steps"])
    edges = np.asarray(p["hist_edges"], dtype=np.float64)
    half = (units + 1) // 2
    # Antithetic increments: mirror paths cancel odd error, exact-mergeable.
    inc = rng.normal(0.0, 1.0, size=(half, steps)) / math.sqrt(steps)
    z = inc.sum(axis=1)
    drift = (r - 0.5 * sigma * sigma) * T
    vol = sigma * math.sqrt(T)
    term = np.empty(units, dtype=np.float64)
    term[:half] = S0 * np.exp(drift + vol * z)
    if units > half:
        term[half:] = S0 * np.exp(drift + vol * (-z[: units - half]))
    counts, _ = np.histogram(term, bins=edges)
    return {
        "count": int(units),
        "sum": _f(term.sum()), "sumsq": _f((term * term).sum()),
        "min": _f(term.min()), "max": _f(term.max()),
        "hist_counts": [int(c) for c in counts],
        "hist_edges": [_f(x) for x in edges],
        "antithetic": True, "steps_per_path": steps,
    }


# ----------------------------------------------------------------- VWAP

def _day_volume_profile(bars_per_day: int) -> np.ndarray:
    j = np.arange(bars_per_day, dtype=np.float64)
    mid = (bars_per_day - 1) / 2.0
    return 0.6 + 0.8 * np.abs(j - mid) / max(mid, 1.0)  # U-shaped intraday volume


def _k_vwap_backtest(p: dict, units: int, rng: np.random.Generator) -> dict:
    days = int(p["days"]); bpd = int(p["bars_per_day"])
    vol_bar = float(p["vol_bps"]) / 1e4
    drift_bar = float(p.get("drift_bps", 0.0)) / 1e4
    s0 = float(p.get("S0", 100.0))
    bars = days * bpd
    inc = rng.normal(drift_bar, vol_bar, size=(units, bars))
    price = s0 * np.exp(np.cumsum(inc, axis=1)).reshape(units, days, bpd)
    w = _day_volume_profile(bpd)
    cum_pv = np.cumsum(price * w, axis=2)
    cum_v = np.cumsum(w)
    vwap = cum_pv / cum_v
    target = np.sign(price - vwap)  # desired position this bar
    pos_prev = np.zeros_like(target)
    pos_prev[:, :, 1:] = target[:, :, :-1]  # flat at each day open
    ret = np.zeros_like(price)
    ret[:, :, 1:] = price[:, :, 1:] / price[:, :, :-1] - 1.0
    cost_rate = (float(p["cost_bps"]) + float(p["slippage_bps"])) / 1e4
    trades = np.abs(target - pos_prev)
    pnl_bar = pos_prev * ret - cost_rate * trades
    pnl_net = pnl_bar.sum(axis=(1, 2))
    gross = (pos_prev * ret).sum(axis=(1, 2))
    return {
        "count": int(units),
        "pnl_net": [_f(x) for x in pnl_net],
        "pnl_gross_sum": _f(gross.sum()),
        "fees_sum": _f((cost_rate * trades).sum()),
        "trades_total": int((trades > 0).sum()),
        "win_count": int((pnl_net > 0).sum()),
        "cost_bps": float(p["cost_bps"]), "slippage_bps": float(p["slippage_bps"]),
        "bars_per_backtest": bars,
    }


# --------------------------------------------------------------- options

def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _bs_row(S: float, K: float, T: float, r: float, sigma: float) -> dict:
    if sigma <= 0 or T <= 0 or K <= 0 or S <= 0:
        raise ValueError(f"bad BS inputs S={S} K={K} T={T} sigma={sigma}")
    sq = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / sq
    d2 = d1 - sq
    nd1 = _norm_cdf(d1); nd2 = _norm_cdf(d2)
    disc = math.exp(-r * T)
    pdf = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
    call = S * nd1 - K * disc * nd2
    put = K * disc * (1.0 - nd2) - S * (1.0 - nd1)
    gamma = pdf / (S * sq)
    vega = S * pdf * sq / 100.0  # per 1 vol point (0.01) — stated convention
    theta_call = (-(S * pdf * sigma) / (2.0 * math.sqrt(T))
                  - r * K * disc * (1.0 - nd2)) / 365.0  # per calendar day
    rho_call = K * T * disc * nd2 / 100.0  # per 1% rate move
    return {"K": K, "T": T, "sigma": sigma, "call": call, "put": put,
            "delta_call": nd1, "gamma": gamma, "vega_per_volpt": vega,
            "theta_call_per_day": theta_call, "rho_call_per_pct": rho_call}


def _k_options(p: dict, units: int, rng: np.random.Generator) -> dict:
    rows_in = p["rows"]
    if len(rows_in) != units:
        raise ValueError(f"options rows mismatch: spec units={units} rows={len(rows_in)}")
    S = float(p["S"]); r = float(p["r"])
    rows = [_bs_row(S, float(rw["K"]), float(rw["T"]), r, float(rw["sigma"]))
            for rw in rows_in]
    return {"count": int(units), "rows": rows, "deterministic": True}


# ---------------------------------------------------------------- stress

def _k_stress(p: dict, units: int, rng: np.random.Generator) -> dict:
    loadings = np.asarray(p["loadings"], dtype=np.float64)
    weights = np.asarray(p["weights"], dtype=np.float64)
    if loadings.shape != weights.shape:
        raise ValueError("loadings/weights shape mismatch")
    mkt = rng.normal(float(p["market_mu"]), float(p["market_sigma"]), size=units)
    idio = rng.normal(0.0, float(p["idio_sigma"]), size=(units, len(weights)))
    assets = mkt[:, None] * loadings[None, :] + idio + np.asarray(p["asset_mu"], dtype=np.float64)[None, :]
    port = assets @ weights
    return {
        "count": int(units),
        "portfolio_returns": [_f(x) for x in port],
        "asset_means": [_f(x) for x in assets.mean(axis=0)],
        "market_mean": _f(mkt.mean()),
        "n_assets": int(len(weights)),
        "weights_sum": _f(weights.sum()),
    }


# ------------------------------------------------------------- bootstrap

def _k_bootstrap(p: dict, units: int, rng: np.random.Generator,
                 master_seed: int, workload: str) -> dict:
    src_seed = shard_seed(master_seed, workload, -1)  # one source for ALL shards
    srng = _rng(src_seed)
    source = srng.normal(float(p["source_mu"]), float(p["source_sigma"]),
                         size=int(p["source_size"]))
    idx = rng.integers(0, len(source), size=(units, int(p["resample_size"])))
    means = source[idx].mean(axis=1)
    return {
        "count": int(units),
        "source": {"size": int(len(source)), "mean": _f(source.mean()),
                   "std": _f(source.std(ddof=1)), "seed": int(src_seed)},
        "means": [_f(x) for x in means],
        "resample_size": int(p["resample_size"]),
    }


# ---------------------------------------------------------- walk-forward

def _sma_signal(price: np.ndarray, fast: int, slow: int) -> np.ndarray:
    """sign(SMA_fast - SMA_slow) per bar; 0 during warmup. Causal only."""
    cs = np.concatenate([np.zeros((price.shape[0], 1)), np.cumsum(price, axis=1)], axis=1)
    n = price.shape[1]
    idx = np.arange(n)
    def sma(w: int) -> np.ndarray:
        lo = np.maximum(idx - w + 1, 0)
        cnt = (idx - lo + 1).astype(np.float64)
        return (cs[:, idx + 1] - cs[:, lo]) / cnt[None, :]
    sig = np.sign(sma(fast) - sma(slow))
    sig[:, :slow] = 0.0  # no position until the slow window is fed
    return sig


def _k_walk_forward(p: dict, units: int, rng_unused: np.random.Generator,
                    master_seed: int, workload: str, start_window: int) -> dict:
    bars = int(p["bars"]); train_end = int(p["train_end"])
    vol_bar = float(p["vol_bps"]) / 1e4
    drift_bar = float(p.get("drift_bps", 0.0)) / 1e4
    s0 = float(p.get("S0", 100.0))
    cost_rate = (float(p["cost_bps"]) + float(p["slippage_bps"])) / 1e4
    grid = p["grid"]
    windows = []
    oos_all = []
    for wi in range(units):
        w_global = start_window + wi
        wrng = _rng(shard_seed(master_seed, workload, 10_000 + w_global))
        inc = wrng.normal(drift_bar, vol_bar, size=bars)
        price = (s0 * np.exp(np.cumsum(inc)))[None, :]
        ret = np.zeros_like(price)
        ret[:, 1:] = price[:, 1:] / price[:, :-1] - 1.0
        best = None
        for gi, gp in enumerate(grid):
            sig = _sma_signal(price, int(gp["fast"]), int(gp["slow"]))
            pos_prev = np.concatenate([np.zeros((1, 1)), sig[:, :-1]], axis=1)
            pnl = pos_prev * ret - cost_rate * np.abs(sig - pos_prev)
            train_score = float(pnl[0, 1:train_end].mean()) \
                if train_end > 1 else 0.0
            cand = (train_score, -gi, gp, pnl)
            if best is None or cand[:2] > best[:2]:
                best = cand
        _, _, gp, pnl = best
        oos_score = float(pnl[0, train_end:].mean()) if bars > train_end else 0.0
        oos_all.append(oos_score)
        windows.append({"window": int(w_global),
                        "best_params": {"fast": int(gp["fast"]), "slow": int(gp["slow"])},
                        "train_score_mean_pnl": float(best[0]),
                        "oos_score_mean_pnl": oos_score,
                        "selection": "train-only argmax (ties -> earliest grid entry)"})
    oos = np.asarray(oos_all, dtype=np.float64)
    return {
        "count": int(units), "windows": windows,
        "oos_sum": _f(oos.sum()), "oos_sumsq": _f((oos * oos).sum()),
        "cost_bps": float(p["cost_bps"]), "slippage_bps": float(p["slippage_bps"]),
        "bars": bars, "train_end": train_end,
        "lookahead": "none: selection on train bars only; position_t uses prices <= t",
    }



# ---------------------------------------------------------------- runner

KERNELS = {
    "monte_carlo": _k_monte_carlo,
    "vwap_backtest": _k_vwap_backtest,
    "options": _k_options,
    "stress": _k_stress,
    "bootstrap": _k_bootstrap,
    "walk_forward": _k_walk_forward,
}


def _worker_info() -> dict:
    return {"hostname": platform.node() or "unknown",
            "machine": platform.machine(), "python": platform.python_version(),
            "numpy": np.__version__}


def run_shard(spec: dict) -> dict:
    """Execute one deterministic shard. Pure function of (spec, kernel file)."""
    workload = spec["workload"]
    if workload not in KERNELS:
        raise ValueError(f"unknown workload {workload!r}; known={sorted(KERNELS)}")
    t0 = time.perf_counter()
    seed = shard_seed(int(spec["master_seed"]), workload, int(spec["shard_index"]))
    rng = _rng(seed)
    params = dict(spec.get("params") or {})
    units = int(spec["units"])
    if workload == "bootstrap":
        result = _k_bootstrap(params, units, rng, int(spec["master_seed"]), workload)
    elif workload == "walk_forward":
        result = _k_walk_forward(params, units, rng, int(spec["master_seed"]),
                                 workload, int(params.get("start_window", 0)))
    else:
        result = KERNELS[workload](params, units, rng)
    out = {
        "schema": 1,
        "kernel": KERNEL_NAME,
        "kernel_sha256": kernel_sha256(),
        "workload": workload,
        "shard_index": int(spec["shard_index"]),
        "shard_count": int(spec["shard_count"]),
        "units": units,
        "master_seed": int(spec["master_seed"]),
        "shard_seed": int(seed),
        "params_digest": hashlib.sha256(
            json.dumps(params, sort_keys=True).encode()).hexdigest(),
        "result": result,
        "compute_seconds": round(time.perf_counter() - t0, 4),
        "worker": _worker_info(),
    }
    out["shard_sha256"] = canonical_sha256(out)
    return out


# Fields excluded from the canonical hash: timing/placement metadata
# varies between identical computations and must NOT break the
# determinism guarantee (same spec -> same numbers -> same hash).
# "worker" carries hostname/python — placement, not computation. The
# numpy version still binds determinism via the numbers themselves
# (identical seeds+kernel => identical results iff RNG streams match;
# drift shows up as a numeric mismatch, not a silent pass).
_EPHEMERAL = {"shard_sha256", "compute_seconds", "worker", "_slot",
              "_wall_seconds", "_where", "_job_id"}


def canonical_sha256(shard: dict) -> str:
    """Hash of the deterministic body of a shard (ephemeral fields out)."""
    body = {k: v for k, v in shard.items() if k not in _EPHEMERAL}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
