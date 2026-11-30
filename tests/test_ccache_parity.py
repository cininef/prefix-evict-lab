"""The C++17 core must make exactly the same eviction decisions as the Python reference."""

from dataclasses import replace

import pytest

from prefixlab.branch_trace import BranchTraceConfig, generate_branch_trace
from prefixlab.policies import POLICIES
from prefixlab.radix_cache import RadixCache
from prefixlab.rag_trace import RagTraceConfig, generate_rag_trace
from prefixlab.rollout_trace import RolloutTraceConfig, generate_rollout_trace
from prefixlab.simulator import simulate
from prefixlab.trace import TraceConfig, generate_trace

_ccache = pytest.importorskip("prefixlab._ccache")

TRACES = {
    "agent": generate_trace(TraceConfig(num_sessions=20, seed=3)),
    "branch_pause": generate_branch_trace(BranchTraceConfig(num_roots=12, pause_prob=0.6,
                                                            pause_mean=300, seed=4)),
    "rag": generate_rag_trace(RagTraceConfig(num_requests=150, seed=5)),
    "rollout": generate_rollout_trace(RolloutTraceConfig(num_prompts=6, steps=1, seed=6))[0],
}


@pytest.mark.parametrize("policy", list(POLICIES))
@pytest.mark.parametrize("trace_name", list(TRACES))
@pytest.mark.parametrize("blocks", [16, 64, 256])
def test_same_hits_and_evictions(policy, trace_name, blocks):
    trace = TRACES[trace_name]
    py = simulate(trace, RadixCache(blocks, 16, POLICIES[policy]()))
    c = _ccache.RadixCache(blocks, 16, policy)
    hits = c.run(trace)
    assert hits == py.per_request_hit
    assert c.num_evictions == py.evictions
    assert list(c.eviction_ages) == py.eviction_ages


def test_step_matches_run_and_rejects_bad_args():
    trace = TRACES["agent"][:30]
    a, b = _ccache.RadixCache(32, 16, "lru"), _ccache.RadixCache(32, 16, "lru")
    assert [a.step(t) for t in trace] == b.run(trace)
    with pytest.raises(ValueError):
        _ccache.RadixCache(32, 16, "nope")
    with pytest.raises(ValueError):
        _ccache.RadixCache(0, 16, "lru")
