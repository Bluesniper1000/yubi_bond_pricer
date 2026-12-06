"""Command-line entry point: ``python -m bondpricer {generate,price,bench,demo}``."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

from . import __version__, reference
from .calendars import CalendarRegistry
from .curve import ZeroCurve
from .datagen import generate
from .engine import RESULT_FIELDS, PricingEngine, results_to_rows
from .marketdata import load_bonds, load_demand, load_quotes
from .schedule import _build_schedule_cached, build_schedule, cashflows


def _load_engine(data: Path) -> tuple[PricingEngine, list, list]:
    bonds, bond_rej = load_bonds(data / "bonds.csv")
    quotes, quote_rej = load_quotes(data / "quotes.csv")
    curve = ZeroCurve.from_csv(data / "curve.csv") if (data / "curve.csv").exists() else None
    engine = PricingEngine(bonds, CalendarRegistry.from_csv(data / "holidays.csv"), curve,
                           load_demand(data / "trades.csv"))
    return engine, quotes, bond_rej + quote_rej


def _onboarded(data: Path) -> tuple[PricingEngine, list, list]:
    engine, quotes, rejects = _load_engine(data)
    return engine, quotes, rejects + engine.onboard()


def cmd_price(data: Path, out: Path, audit: int) -> dict:
    t0 = time.perf_counter()
    engine, quotes, rejects = _onboarded(data)
    t1 = time.perf_counter()
    results, rej2, stats = engine.price(quotes, audit_sample=audit)
    t2 = time.perf_counter()
    rejects += rej2
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(RESULT_FIELDS)
        w.writerows(results_to_rows(results))
    with open(out / "rejects.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["kind", "key", "reason"])
        w.writerows([[r.kind, r.key, r.reason] for r in rejects])
    digest = hashlib.sha256((out / "results.csv").read_bytes()).hexdigest()
    summary = {
        "quotes_in": len(quotes), "priced": stats.priced, "rejected": len(rejects),
        "load_and_schedule_seconds": round(t1 - t0, 3), "price_seconds": round(t2 - t1, 3),
        "quotes_per_second": round(stats.priced / max(t2 - t1, 1e-9)),
        "max_solver_iterations": stats.max_iterations,
        "parity_audit_rows": stats.parity_rows,
        "parity_max_abs_price_diff_per_100": stats.parity_max_price_diff,
        "parity_max_abs_yield_diff": stats.parity_max_yield_diff,
        "results_sha256": digest,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _pct(a: list[float], q: float) -> float:
    return float(np.percentile(np.array(a), q))


def cmd_bench(data: Path, out: Path, batch: int, ref_n: int) -> dict:
    engine, quotes, _ = _load_engine(data)
    _build_schedule_cached.cache_clear()
    t0 = time.perf_counter()
    for q in quotes:  # cold schedule build
        spec = engine.bonds.get(q.bond_id)
        if spec is not None:
            try:
                build_schedule(spec, engine.calendars.get(spec.calendar))
            except Exception:
                pass
    sched_s = time.perf_counter() - t0

    lat = []
    t0 = time.perf_counter()
    for i in range(0, len(quotes), batch):
        s = time.perf_counter()
        engine.price(quotes[i:i + batch])
        lat.append((time.perf_counter() - s) * 1e3)
    total = time.perf_counter() - t0

    single = []
    for q in quotes[:500]:
        s = time.perf_counter()
        engine.price([q])
        single.append((time.perf_counter() - s) * 1e6)

    # Reference (34-digit Decimal) kernel throughput for speed-up comparison.
    ref_rows = 0
    s = time.perf_counter()
    for q in quotes:
        if ref_rows >= ref_n:
            break
        spec = engine.bonds.get(q.bond_id)
        if spec is None or q.qtype.value != "YIELD":
            continue
        try:
            cfs = cashflows(build_schedule(spec, engine.calendars.get(spec.calendar)), q.settle)
        except Exception:
            continue
        reference.dirty_price(cfs, q.value)
        ref_rows += 1
    ref_s = time.perf_counter() - s
    fast_qps = len(quotes) / total
    ref_qps = ref_rows / ref_s if ref_s else float("nan")
    res = {
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "machine": platform.machine(), "processor": platform.processor() or "n/a",
                        "system": platform.system()},
        "quotes": len(quotes), "batch_size": batch,
        "schedule_build_cold_seconds": round(sched_s, 3),
        "batch_latency_ms": {"p50": round(_pct(lat, 50), 3), "p95": round(_pct(lat, 95), 3),
                             "p99": round(_pct(lat, 99), 3)},
        "single_quote_latency_us": {"p50": round(_pct(single, 50), 1), "p99": round(_pct(single, 99), 1)},
        "fast_kernel_quotes_per_second": round(fast_qps),
        "reference_kernel_quotes_per_second": round(ref_qps, 1),
        "vectorised_speedup_vs_reference": round(fast_qps / ref_qps, 1) if ref_qps else None,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "benchmark.json").write_text(json.dumps(res, indent=2) + "\n")
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bondpricer", description=f"Bond pricing engine v{__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="write a seeded synthetic market")
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--bonds", type=int, default=20000)
    g.add_argument("--seed", type=int, default=7)
    p = sub.add_parser("price", help="price quotes in a data directory")
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--audit", type=int, default=256, help="rows re-priced by the Decimal kernel")
    b = sub.add_parser("bench", help="latency / throughput benchmark")
    b.add_argument("--data", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--batch", type=int, default=1000)
    b.add_argument("--ref", type=int, default=300)
    d = sub.add_parser("demo", help="generate -> price -> bench end to end")
    d.add_argument("--out", type=Path, default=Path("output"))
    d.add_argument("--bonds", type=int, default=20000)
    d.add_argument("--seed", type=int, default=7)
    d.add_argument("--data", type=Path, default=None, help="also price this hand-written sample dir")
    a = ap.parse_args(argv)

    if a.cmd == "generate":
        print(json.dumps({k: str(v) for k, v in generate(a.out, a.bonds, a.seed).items()}, indent=2))
    elif a.cmd == "price":
        print(json.dumps(cmd_price(a.data, a.out, a.audit), indent=2))
    elif a.cmd == "bench":
        print(json.dumps(cmd_bench(a.data, a.out, a.batch, a.ref), indent=2))
    elif a.cmd == "demo":
        if a.data is not None:
            print("== sample term sheets:", a.data)
            print(json.dumps(cmd_price(a.data, a.out / "sample", 64), indent=2))
        gen = a.out / "generated"
        print(f"== generating {a.bonds} synthetic bonds (seed={a.seed})")
        generate(gen, a.bonds, a.seed)
        print("== pricing")
        print(json.dumps(cmd_price(gen, a.out / "priced", 256), indent=2))
        print("== benchmark")
        print(json.dumps(cmd_bench(gen, a.out / "bench", 1000, 300), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
