"""C++17 core vs Python reference: replay time per request (same decisions, checked).

    python benchmarks/ccache_speed.py
"""

import statistics as st
import time

from prefixlab import _ccache
from prefixlab.policies import POLICIES
from prefixlab.radix_cache import RadixCache
from prefixlab.rag_trace import RagTraceConfig, generate_rag_trace
from prefixlab.simulator import flatten, simulate
from prefixlab.trace import TraceConfig, generate_trace

TRACES = {"agent": generate_trace(TraceConfig(seed=0)),
          "rag": generate_rag_trace(RagTraceConfig(seed=0))}


def best_of(f, reps=5):
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        out = f()
        ts.append(time.perf_counter() - t)
    return min(ts), out


print(f"{'trace':6} {'blocks':>6} {'policy':>10} {'python':>8} {'c++ list':>9} {'c++ flat':>9} "
      f"{'speedup':>8}   (us per request; speedup = python / c++ flat)")
for name, trace in TRACES.items():
    for blocks in (64, 512):
        for pol in POLICIES:
            tp, py = best_of(lambda: simulate(trace, RadixCache(blocks, 16, POLICIES[pol]())), 3)
            tc, hits = best_of(lambda: _ccache.RadixCache(blocks, 16, pol).run(trace))
            tok, off = flatten(trace)  # packed once, like a serving engine's token buffer
            tf, flat = best_of(lambda: _ccache.RadixCache(blocks, 16, pol).run_flat(tok, off))
            assert hits == flat == py.per_request_hit
            n = len(trace)
            print(f"{name:6} {blocks:>6} {pol:>10} {tp / n * 1e6:>8.1f} {tc / n * 1e6:>9.1f} "
                  f"{tf / n * 1e6:>9.2f} {tp / tf:>7.0f}x")
