"""Synthetic RL rollout traces (GRPO-style, multi-turn tool use).

One training step samples `num_prompts` task prompts and runs `group_size`
trajectories for each (the GRPO group). Every trajectory is a multi-turn
episode: the policy model answers, a tool returns an observation, the model
answers again, for `turns` model calls. All trajectories in a group share the
system prompt and the task prompt; they diverge at their first response.

The rollout engine runs at most `max_live` trajectories at once (its batch).
Which trajectories it admits first is the `schedule`:

- "grouped":  admit trajectories in prompt order, so the G samples of a prompt
              are live together (what most RL frameworks do: they submit
              n samples per prompt in one call)
- "shuffled": admit trajectories in random order across prompts, so a group's
              samples are spread over the whole step

Among live trajectories the next model call is picked at random (tool calls
finish at different times).

KV cache is a function of the weights, so it is only valid within one step:
the trace is returned as a list of steps, and each step is replayed on an empty
cache (see `simulate_steps`).

Simplification shared with the other traces: a response enters the cache when
the next turn's prompt (which contains it) is prefilled, not when it is decoded.
"""

import random
from dataclasses import dataclass

from .radix_cache import RadixCache
from .simulator import SimResult, simulate

SCHEDULES = ("grouped", "shuffled")


@dataclass
class RolloutTraceConfig:
    num_prompts: int = 16
    group_size: int = 8
    turns: int = 4
    system_len: int = 256
    prompt_len_min: int = 96
    prompt_len_max: int = 256
    response_len_min: int = 64
    response_len_max: int = 256
    tool_len_min: int = 32
    tool_len_max: int = 192
    max_live: int = 32
    steps: int = 3
    schedule: str = "grouped"
    vocab: int = 32000
    seed: int = 0


def generate_rollout_trace(cfg: RolloutTraceConfig) -> list[list[list[int]]]:
    """Return steps; each step is a list of requests (full prompts, token ids)."""
    if cfg.schedule not in SCHEDULES:
        raise ValueError(f"unknown schedule {cfg.schedule!r}")
    rng = random.Random(cfg.seed)

    def rand_tokens(lo, hi):
        return [rng.randrange(cfg.vocab) for _ in range(rng.randint(lo, hi))]

    system = rand_tokens(cfg.system_len, cfg.system_len)  # fixed across steps
    steps = []
    for _ in range(cfg.steps):
        prompts = [system + rand_tokens(cfg.prompt_len_min, cfg.prompt_len_max)
                   for _ in range(cfg.num_prompts)]
        pending = [(p, g) for p in range(cfg.num_prompts) for g in range(cfg.group_size)]
        if cfg.schedule == "shuffled":
            rng.shuffle(pending)
        pending.reverse()  # pop() from the end keeps admission order

        live: list[list] = []  # [history, calls_left]
        reqs = []
        while pending or live:
            while pending and len(live) < cfg.max_live:
                p, _ = pending.pop()
                live.append([list(prompts[p]), cfg.turns])
            i = rng.randrange(len(live))
            hist, left = live[i]
            if left < cfg.turns:  # not the first call: add last response + tool output
                hist += rand_tokens(cfg.response_len_min, cfg.response_len_max)
                hist += rand_tokens(cfg.tool_len_min, cfg.tool_len_max)
            reqs.append(list(hist))
            live[i][1] -= 1
            if live[i][1] == 0:
                live.pop(i)
        steps.append(reqs)
    return steps


def simulate_steps(steps, make_cache) -> SimResult:
    """Replay each step on a fresh cache (weights changed) and pool the results.

    `make_cache(step_requests)` returns a new RadixCache; it gets the step's
    requests so an oracle policy can be built per step.
    """
    total = hit = ev = 0
    ages, per_req, name = [], [], ""
    for reqs in steps:
        cache: RadixCache = make_cache(reqs)
        r = simulate(reqs, cache)
        name = r.policy
        total += r.total_tokens
        hit += r.hit_tokens
        ev += r.evictions
        ages += r.eviction_ages
        per_req += r.per_request_hit
    return SimResult(name, len(per_req), total, hit, ev, ages, per_req)
