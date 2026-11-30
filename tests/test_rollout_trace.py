from dataclasses import replace

from prefixlab.policies import LRU
from prefixlab.radix_cache import RadixCache
from prefixlab.rollout_trace import RolloutTraceConfig, generate_rollout_trace, simulate_steps

SMALL = RolloutTraceConfig(num_prompts=3, group_size=4, turns=3, system_len=32,
                           prompt_len_min=16, prompt_len_max=32, response_len_min=8,
                           response_len_max=16, tool_len_min=8, tool_len_max=16,
                           max_live=5, steps=2, seed=1)


def test_deterministic_and_counts():
    a, b = generate_rollout_trace(SMALL), generate_rollout_trace(SMALL)
    assert a == b
    assert len(a) == 2
    assert all(len(s) == 3 * 4 * 3 for s in a)


def test_group_shares_prompt_and_every_call_extends_an_earlier_one():
    for sched in ("grouped", "shuffled"):
        step = generate_rollout_trace(replace(SMALL, schedule=sched))[0]
        firsts = [p for p in step if not any(p[: len(q)] == q and p != q for q in step)]
        # 3 distinct prompts, each the first call of 4 trajectories
        assert len({tuple(p) for p in firsts}) == 3
        assert len(firsts) == 12
        for i, p in enumerate(step):
            assert p in firsts or any(p[: len(q)] == q and len(p) > len(q) for q in step[:i])


def test_system_prompt_fixed_across_steps():
    s0, s1 = generate_rollout_trace(SMALL)
    assert s0[0][:32] == s1[0][:32]


def test_grouped_admits_a_group_together():
    step = generate_rollout_trace(replace(SMALL, schedule="grouped", max_live=4))[0]
    # with max_live == group_size, only prompt 0's samples are live until one of them
    # has made all 3 of its calls (prefix = system 32 + at least 16 prompt tokens)
    assert len({tuple(p[:48]) for p in step[:3]}) == 1
    shuffled = generate_rollout_trace(replace(SMALL, schedule="shuffled", max_live=4))[0]
    assert len({tuple(p[:48]) for p in shuffled[:12]}) > 1


def test_fresh_cache_per_step():
    steps = generate_rollout_trace(SMALL)
    r = simulate_steps(steps, lambda reqs: RadixCache(10**6, 16, LRU()))
    # the first call of each step only shares the system prompt with nothing cached
    assert r.per_request_hit[0] == 0
    assert r.per_request_hit[len(steps[0])] == 0
    assert r.requests == sum(len(s) for s in steps)
