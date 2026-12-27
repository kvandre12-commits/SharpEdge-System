"""QUANT FORGE III — discovery governance: preregistration, FDR, registry.

The factory rules (enforced in code, not prose):

1. **Preregistration before data contact.** A hypothesis family is a
   frozen spec: id, statement, data (dataset sha + split), statistic,
   null, alpha, cost model, benchmark family. `preregister()` hashes
   the spec; the hash is committed BEFORE the family runs. Running a
   family whose spec hash differs from its preregistration refuses.
2. **No tuning on the evaluation set.** Nested purged validation:
   outer folds evaluate; inner folds select. Selection code paths
   structurally cannot see outer-test rows (session lists enforced).
3. **False-discovery control.** Benjamini-Hochberg at the PREREGISTERED
   q over the family; Bonferroni reported alongside. A claim is
   "supported" only if it survives BOTH the family correction on the
   primary split AND replication on genuinely unseen data.
4. **Permanent rejection registry.** Every executed hypothesis lands
   in the registry with verdict REJECTED / UNTESTABLE / SUPPORTED /
   REPLICATED. Registry entries are append-only; amending a verdict
   requires a new entry superseding by hash chain (prev_hash).
5. **Consumed-holdout firewall.** The QF-II holdout (dataset
   52895372…, access_log non-empty) is refused for discovery/tuning
   by `assert_discovery_legal()` — loading it for a discovery purpose
   raises. Replication data must be post-freeze / cross-instrument.
6. **Benchmarks mandatory.** Every claim reports vs buy-and-hold
   (passive) and vs randomized-label null (permutation). Positive
   gross returns are never alpha (cost model always applied).

Research only. No broker. No orders. No profitability targets.
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
import time
from pathlib import Path

CONSUMED_DATASET_SHA_PREFIX = "52895372"  # QF-II holdout consumed 2026-12-27
REGISTRY_SCHEMA = 1
VERDICTS = ("REJECTED", "UNTESTABLE", "SUPPORTED", "REPLICATED", "REFUTED_ON_REPLICATION")


def spec_hash(spec: dict) -> str:
    """Canonical hash of a preregistration spec (sorted keys)."""
    return hashlib.sha256(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()


def assert_discovery_legal(dataset_sha: str, purpose: str) -> None:
    """Firewall: the consumed QF-II holdout may not be used for
    discovery or tuning. Replication on post-freeze data only."""
    if dataset_sha.startswith(CONSUMED_DATASET_SHA_PREFIX) and purpose in (
            "discovery", "tuning", "selection"):
        raise PermissionError(
            f"dataset {dataset_sha[:16]}… is the CONSUMED QF-II freeze "
            f"(holdout evaluated 2026-12-27, access_log non-empty). "
            f"Purpose {purpose!r} refused: use genuinely unseen data "
            f"(post-freeze eras / cross-instrument) for discovery.")


# ---------------------------------------------------------- FDR control

def bh_fdr(pvalues: list[float]) -> list[float]:
    m = len(pvalues)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvalues[i])
    adj = [0.0] * m
    running = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        val = min(running, pvalues[i] * m / rank)
        adj[i] = val
        running = val
    return [min(1.0, x) for x in adj]


def fdr_family(ps: dict[str, float], q: float = 0.10) -> dict:
    """BH-FDR at preregistered q + Bonferroni alongside. Faithful to
    QF-I's multiple_testing (same math) with q as the decision level."""
    names = list(ps)
    raw = [ps[n] for n in names]
    m = max(1, len(raw))
    bonf = {n: min(1.0, p * m) for n, p in zip(names, raw)}
    bh_vals = bh_fdr(raw)
    bh = dict(zip(names, bh_vals))
    return {"family_size": m, "q": q, "alpha_bonferroni": 0.05,
            "raw": ps, "bonferroni": bonf, "benjamini_hochberg": bh,
            "supported_bh": [n for n, p in bh.items() if p <= q],
            "supported_bonferroni": [n for n, p in bonf.items() if p <= 0.05]}


# ------------------------------------------------------------- registry

class HypothesisRegistry:
    """Append-only, hash-chained hypothesis registry (permanent)."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.entries: list[dict] = []
        if self.path.is_file():
            for line in self.path.read_text().splitlines():
                if line.strip():
                    self.entries.append(json.loads(line))

    def _tip_hash(self) -> str:
        return self.entries[-1]["entry_hash"] if self.entries else "GENESIS"

    def append(self, entry: dict) -> dict:
        e = dict(entry)
        e["schema"] = REGISTRY_SCHEMA
        e["recorded_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        e["prev_hash"] = self._tip_hash()
        body = json.dumps({k: v for k, v in e.items() if k != "entry_hash"},
                          sort_keys=True, default=str)
        e["entry_hash"] = hashlib.sha256(body.encode()).hexdigest()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps(e, sort_keys=True, default=str) + "\n")
        self.entries.append(e)
        return e

    def verify_chain(self) -> dict:
        problems = []
        prev = "GENESIS"
        for i, e in enumerate(self.entries):
            if e.get("prev_hash") != prev:
                problems.append(f"entry {i}: prev_hash break")
            body = json.dumps({k: v for k, v in e.items() if k != "entry_hash"},
                              sort_keys=True, default=str)
            if hashlib.sha256(body.encode()).hexdigest() != e.get("entry_hash"):
                problems.append(f"entry {i}: entry_hash mismatch (tampered)")
            prev = e["entry_hash"]
        return {"ok": not problems, "problems": problems, "entries": len(self.entries)}

    def verdict_of(self, hyp_id: str) -> dict | None:
        hits = [e for e in self.entries if e.get("hypothesis_id") == hyp_id]
        return hits[-1] if hits else None

    def by_verdict(self, verdict: str) -> list[dict]:
        return [e for e in self.entries if e.get("verdict") == verdict]


def registry_path() -> Path:
    from .quant_datasets import datasets_dir
    return datasets_dir().parent / "hypothesis_registry.jsonl"


# ------------------------------------------------- nested purged validation

def nested_purged_folds(sessions: list[str], *, outer_folds: int = 3,
                        embargo: int = 5) -> list[dict]:
    """Outer folds: [train_pool | embargo | test]. Inner selection must
    use only train_pool (recursively purged); test is sealed per fold.
    Returns folds with explicit session lists; overlap is asserted."""
    from .quant_research import purged_walk_forward
    folds = purged_walk_forward(sessions, n_folds=outer_folds, embargo_sessions=embargo)
    for f in folds:
        tr, em, te = set(f["train"]), set(f["embargo"]), set(f["test"])
        assert tr.isdisjoint(te) and em.isdisjoint(te) and tr.isdisjoint(em), \
            f"fold {f['fold']}: session overlap (purge violated)"
        assert max(f["train"]) < min(f["embargo"]) <= max(f["embargo"]) < min(f["test"])
    return folds


def assert_selection_legal(selection_sessions: list[str], test_sessions: list[str]) -> None:
    """Selection/tuning may never touch test sessions (QF-III rule 2)."""
    bad = set(selection_sessions) & set(test_sessions)
    if bad:
        raise PermissionError(
            f"selection touched {len(bad)} test sessions (e.g. {sorted(bad)[:3]}): "
            f"nested-purge violation")
    if selection_sessions and test_sessions and max(selection_sessions) >= min(test_sessions):
        raise PermissionError(
            "selection window reaches into/past test start (look-ahead risk): "
            f"max(selection)={max(selection_sessions)} >= min(test)={min(test_sessions)}")


# ------------------------------------------------------- benchmarks

def buy_and_hold(rows_daily: list[list]) -> dict:
    """Passive benchmark: hold over the window. Row: [date, sym, o,h,l,c,v]."""
    rows = sorted(rows_daily, key=lambda r: str(r[0]))
    if len(rows) < 2:
        return {"n": 0}
    c0, c1 = float(rows[0][5]), float(rows[-1][5])
    daily = [float(rows[i][5]) / float(rows[i - 1][5]) - 1.0 for i in range(1, len(rows))]
    return {"n_bars": len(rows), "total_return": c1 / c0 - 1.0,
            "mean_daily": statistics.fmean(daily),
            "std_daily": statistics.stdev(daily) if len(daily) > 1 else 0.0}


def randomized_null_test(statistic_fn, labels: list, values: list[float],
                         *, n_perm: int = 2000, seed: int = 20261227) -> dict:
    """Label-permutation null for a grouping statistic. Deterministic
    RNG (seeded); p = (1 + #{perm stat >= obs}) / (1 + n_perm)."""
    import random as _random
    obs = statistic_fn(labels, values)
    rng = _random.Random(seed)
    vals = list(values)
    exceed = 0
    for _ in range(n_perm):
        rng.shuffle(vals)
        if statistic_fn(labels, vals) >= obs:
            exceed += 1
    return {"observed": obs, "perm_p": (exceed + 1) / (n_perm + 1), "n_perm": n_perm,
            "seed": seed}
