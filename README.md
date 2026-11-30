# prefix-evict-lab

[![tests](https://github.com/cininef/prefix-evict-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/cininef/prefix-evict-lab/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)
![status](https://img.shields.io/badge/status-research%20prototype-orange)

**How much of prefix caching's prefill saving survives memory pressure, and which
eviction policy keeps the most of it, for multi-turn agent and RAG workloads?**

Prefix caching lets requests that share a prompt prefix (system prompt, tool
schemas, retrieved documents, earlier turns) reuse the KV cache of that prefix
instead of recomputing it in prefill. This lowers time-to-first-token (TTFT) and
GPU compute. It does not reduce the number of tokens in a request.

The KV block pool is finite. When it is full, something must be evicted, and that
choice decides how much of the saving is kept. This repo isolates that choice: a
block-level prefix tree over a paged KV pool, pluggable eviction policies, an
offline Belady oracle as an upper bound, and multi-seed evaluation on synthetic
agent traces.

## Key findings

Token hit rate vs. cache size on a synthetic multi-turn agent trace (10 seeds,
error bars are one standard deviation; block size 16 tokens; working set is about
1000 blocks).

![hit rate vs cache size](docs/hit_rate_vs_cache.png)

| Blocks | LRU | LFU | CostAware (v1) | Belady oracle |
|---:|---:|---:|---:|---:|
| 64  | 0.407 | 0.508 | 0.506 | 0.538 |
| 128 | 0.575 | 0.578 | 0.576 | 0.705 |
| 256 | 0.698 | 0.642 | 0.634 | 0.807 |
| 512 | 0.814 | 0.755 | 0.741 | 0.859 |

1. **LRU is not always the best policy.** LFU is ahead when the cache is small
   (64 blocks); LRU is ahead once it holds a quarter of the working set or more.
   The crossover is around 128 blocks. Shared heads (system prompts) reward
   frequency; private tails (the latest turn of a live session) reward recency.
   No single signal serves both.
2. **There is headroom.** The oracle beats the best online policy by up to about
   13 points (128 blocks: 0.705 vs 0.578).
3. **A guessed cost term does not help.** The first cost-aware score
   (`1 + 0.1 * depth`) is indistinguishable from LFU. A useful cost model has to
   come from measured recompute time.

### From hit rate to TTFT (real model)

The same cache now drives a real model (Qwen2.5-0.5B-Instruct, fp32, batch 1):
the KV tensors of every cached block live in a pool indexed by the tree's block
ids, and a request prefills only its uncached suffix.

4. **Prefix reuse is exact.** Greedy output with reused KV matches plain HF
   `generate` token for token (6/6 multi-turn replies, also with a 14-block pool
   that forces eviction; tiny-model parity tests run in CI).
5. **A fitted latency model predicts real TTFT within a few percent.**
   `prefill(C, N) = max(floor, a + b*N + c*N*(C + N/2))` for C cached and N new
   tokens, plus a gather cost for copying the hit out of the pool. On Apple MPS:
   held-out error 7% mean; on a 120-request stream through the real engine, mean
   TTFT is predicted within +3.5% and the engine's cached tokens equal the
   simulator's on every request.

![prefill latency](docs/prefill_latency_mps.png)

6. **The TTFT benefit is capped well before hit rate saturates.** A short
   forward on MPS costs ~38 ms no matter how few tokens it computes (host-side
   kernel dispatch), so even if every request hit all but its last block, mean
   TTFT on this trace would only fall to ~29% of no-cache. Hit rate 0.81 -> 0.86
   moves TTFT only 0.36 -> 0.32.
7. **Mid-size policy gaps survive as latency.** At 128 blocks the oracle's +13
   point hit rate over LRU is 19% lower TTFT (0.449 vs 0.555 of no-cache); at 256
   blocks LRU beats LFU by 10%. The M1 ranking is unchanged.
8. **Recompute cost is nearly flat in depth at this scale.** Per 16-token block,
   cost(d) ~ 1 + 0.004*d (MPS), so the guessed `1 + 0.1*depth` overweights depth
   about 25x. Eviction value here is mostly reuse probability, not recompute cost.

![TTFT vs cache size](docs/ttft_vs_cache_mps.png)

### Workloads beyond the agent trace (M4)

9. **No fixed policy wins everywhere.** On agent workloads (plain, sub-agent
   forks, tool pauses) LRU is best at 128 blocks and up; on RAG, where document
   popularity is skewed, LFU is best at every size. Measured on 4 agent traces,
   3 synthetic RAG orders and a real retrieval stream (BEIR NFCorpus, BM25 top-5
   for all 3237 queries).
10. **For RAG, document order matters more than the policy.** A document's KV is
    only reusable if everything before it is identical. Ceiling hit rate with an
    unbounded cache:

    | Order of retrieved docs | Synthetic (Zipf s=1) | Real (NFCorpus) |
    |---|---:|---:|
    | as ranked by the retriever | 0.432 | 0.305 |
    | by document id | 0.474 | 0.384 |
    | most popular first | 0.571 | 0.427 |

    On the real stream, sorting by id gains 8 points (2 on synthetic):
    near-duplicate queries retrieve the same documents in slightly different
    rank order. Real retrievals are also far less skewed than the synthetic
    assumption (Zipf s ~0.54 on the head, 90% of the corpus retrieved at least
    once), so synthetic RAG overstates document reuse.
11. **Tool-call pauses do not hurt the cache in a closed system.** The mean
    reuse distance is pinned by the number of live sessions; pauses make traffic
    burstier, which raises hit rate at matched load and shrinks the gap to the
    oracle.

![policies across agent workloads](docs/workloads.png)

### An adaptive policy (M5)

12. **ARC adapted to the prefix tree is never far from the best fixed policy.**
    T1 holds blocks not yet reused, T2 reused ones; ghost lists of evicted
    prefix ids steer the T1/T2 balance. Its worst cell was the agent trace at 64
    blocks (-4.3 points vs LFU). Diagnosis: not the leaf-only constraint (forced
    fallbacks are 21% at 64 blocks and 20% at 256, where ARC matches LRU) but
    recency-only order inside T2, which evicts system-prompt blocks with ~100
    hits whenever they are briefly leaves.
13. **ARCAged** orders T2 by an exponentially decayed hit score (half-life 20
    requests), then recency. Paired per seed against the best fixed policy of
    each cell, chosen in hindsight, over 50 cells:

    | Policy | Mean shortfall (points) | Worst shortfall |
    |---|---:|---:|
    | LRU | 2.51 | 10.07 |
    | LFU | 0.72 | 5.87 |
    | CostAware | 1.82 | 7.26 |
    | **ARCAged** | **-0.40** | **2.29** |

    The half-life was picked on three traces; on the held-out ones it still wins
    (real NFCorpus: ahead of LFU on 5/5 seeds in all 15 cells, +0.2 to +1.4
    points). It is never worse than plain ARC by more than 0.03 points. Gains
    are about one point while Belady stays 5-13 points ahead: this policy is
    robust, not a big step. Weak cells left: agent at 64 blocks (-2.3) and
    branch workloads at 1024 blocks (-0.4 to -0.7).

### Measured end to end (M6)

14. **The policy differences hold on the real engine.** Agent trace, 120
    requests, Qwen2.5-0.5B on MPS, 3 seeds, runs in shuffled order. Mean TTFT
    change vs LRU, measured (predicted by simulator + latency model):

    | Blocks | LFU | ARCAged |
    |---:|---:|---:|
    | 64  | -8.7% (-7.3%) | -3.1% (-3.8%) |
    | 128 | +1.1% (+3.5%) | -2.2% (-2.0%) |
    | 256 | +8.0% (+9.8%) | -1.4% (-0.9%) |

    LFU flips from best to worst as the cache grows; ARCAged is faster than LRU
    at every size. Every run's mean TTFT is within 4.4% of its prediction, the
    per-size ranking is the same, and the engine's cached tokens equal the
    simulator's in every run.

### On a CUDA GPU (M8)

Same model, fp32, batch 1, on a rented RTX 3090 (shared host, 1-min load average
22-40 during runs). Raw data: `docs/*_cuda.*`.

15. **Exactness and the latency model carry over.** Greedy output with reused KV
    matches HF `generate` on 6/6 replies; the 110 tests (incl. the C++ core) pass
    on Linux. Fit: floor 19.6 ms, held-out error 6.4% mean; on the 120-request
    stream mean TTFT is predicted within -0.1%; cached tokens match the simulator.
16. **Short prefills are launch-bound, not compute-bound.** From the Nsight
    Systems timeline (`benchmarks/profile_prefill.py`, busy time per NVTX range
    from `benchmarks/nsys_busy.py`):

    | Request (cached C, new N) | Kernels | GPU busy share of the range |
    |---|---:|---:|
    | C=0, N=32     | 1049 | 17% |
    | C=1024, N=32  | 1320 | 26% |
    | C=0, N=512    |  977 | 93% |
    | C=0, N=2048   |  929 | 98% |

    A 32-token prefill launches ~1000 small kernels and leaves the GPU idle most
    of the time; the floor halves from MPS (37.7 ms) to 19.6 ms but is still
    there. Gathering the cached prefix adds ~270 kernels (24 layers of index,
    permute, concat) and costs a flat 2.55 ms regardless of length (R^2 = 0.18 for
    a length term): it is launch overhead too. Both point at the next steps: CUDA
    Graphs for the floor, and a single fused gather kernel or paged attention
    that reads the block table directly.
17. **When the floor dominates, eviction policy barely moves TTFT.** Per-policy
    TTFT on the 3090, 3 seeds (measured, predicted):

    | Blocks | LFU vs LRU | ARCAged vs LRU |
    |---:|---:|---:|
    | 64  | -3.9% (-3.4%) | -2.5% (-1.8%) |
    | 128 | -1.7% (+0.2%) | -1.4% (-1.7%) |
    | 256 | -0.6% (+1.5%) | +0.6% (-1.3%) |

    On MPS LFU was +8% at 256 blocks; here every gap is under 4%, and at 256
    blocks the measured and predicted signs disagree, so differences that small
    are within noise on this host (max run error 5.2%). Hit rates are the same
    as on MPS; what changed is that a 0.5B model on a fast GPU spends ~22 of
    ~24 ms in floor + gather. The value of a better policy scales with compute
    per uncached token: larger models, longer prompts, or a forward without
    launch overhead.

### A C++17 core

18. **Same decisions, 4.6-15.5x faster.** `csrc/radix_cache.hpp` ports the tree
    and all five policies to C++17 (pybind11). On every policy x workload (agent,
    branch with pauses, RAG, RL rollout) x cache size (16/64/256 blocks), per-request
    hits, eviction counts and eviction ages equal the Python reference (61 cases;
    ties are broken by insertion order on both sides). Replay costs 3-49 us per
    request vs 36-245 us in Python (`benchmarks/ccache_speed.py`, one run on an
    Apple laptop; repeat runs vary by ~10%). The first version was only ~4x faster:
    converting Python lists to `std::vector` took about half the time, so
    `run_flat` reads a packed int64 buffer without copying. What remains is a
    heap-allocated key per block, hash lookups and a linear scan over leaves on
    each eviction. Next to a 20-40 ms prefill this overhead is negligible; it
    matters for scheduler cost at high request rates, not for TTFT here.

**Measurement lessons**, each found because a check failed:

- Repeating one point back to back gave 1-3 ms IQRs, while the same forward
  differed by 13% a minute later. Points are now measured in shuffled rounds.
- The first MPS fit over-predicted stream TTFT by 13%. Not thermal (3 min of full
  load changed nothing), not interference from a preceding large forward: short
  forwards are dispatch-bound and slowed by host CPU load (+20% at N=32 with all
  cores busy, +3% at N=1024). The run had a busy host; load average is now logged.
- The floor is a property of accelerators. On CPU there is no flat region and a
  plain linear fit is better (8.9% vs 11.3% error on short suffixes).
- HF `generate` merges Qwen's `repetition_penalty=1.1` even with
  `do_sample=False`, which made even uncached requests "fail" parity.

**A bug the benchmark exposed.** An earlier version did not pin a request's newly
inserted blocks, so frequency-based policies evicted them mid-insert. LFU and
cost-aware looked far worse than LRU (0.28 / 0.09 vs 0.57 at 128 blocks) until
this was fixed. The regression test is
`test_insert_does_not_evict_its_own_new_blocks`.

## Architecture

```
                 ┌────────────────────────────────────────────┐
  workloads      │ trace / branch_trace / rag_trace /          │
  (B)            │ rollout_trace (agent, fork+pause, RAG, RL)  │
                 └───────────────────┬────────────────────────┘
                                     │ list of token-id prompts
                                     ▼
 ┌────────────────────────────────────────────────────────────────┐
 │ simulator.py (C): for each request                              │
 │   match_prefix -> lock -> insert uncached blocks -> unlock       │
 │   records hit tokens, prefill tokens, evictions, eviction age    │
 └───────────────┬──────────────────────────────┬─────────────────┘
                 ▼                              ▼
   ┌───────────────────────────┐    ┌──────────────────────────────┐
   │ radix_cache.py (A)        │    │ policies.py / oracle.py      │
   │ block-level prefix tree   │◄───│ LRU, LFU, CostAware, ARC,    │
   │ ref-count pinning         │    │ ARCAged, Belady oracle;      │
   │ leaf-only eviction        │    │ lowest priority goes first   │
   └─────────────┬─────────────┘    └──────────────────────────────┘
                 ▼
   ┌───────────────────────────┐
   │ block_allocator.py (A)    │   fixed pool of KV blocks
   └───────────────────────────┘

 evaluate.py: sweep policies x cache sizes x seeds -> mean and std
 engine.py (D): KVPool [layers, blocks, kv_heads, block, head_dim] indexed by
   the tree's block ids; PrefixEngine gathers the hit, prefills the suffix,
   scatters new blocks, decodes greedily
 latency.py: prefill/gather model fitted from engine measurements; prices a
   simulated run as TTFT
 csrc/ (C++17, pybind11 -> prefixlab._ccache): the same tree and all five
   policies; makes the same decisions as the Python reference (61 parity
   cases) and replays traces 4.6-15.5x faster
```

Design notes:

- The tree is **block-granular**: each node owns one block of `block_size` tokens
  keyed by those token ids, and a root-to-node path is a cached prefix. Only full
  blocks are cached. This is simpler than SGLang's compressed radix tree and
  closer to vLLM's block hashing. It is not the same data structure.
- Only **unpinned leaves** are evictable, so a cached prefix is never left with a
  hole in the middle. A request pins its matched path and its own new blocks
  while it is being inserted.
- A policy is one method, `priority(node, now)`. The lowest priority is evicted
  first, so a new policy is a small class.

## Quickstart

```bash
git clone https://github.com/cininef/prefix-evict-lab
cd prefix-evict-lab
pip install -e ".[dev]"
pytest                                   # 110 tests (engine parity needs .[model])
python benchmarks/compare_policies.py    # one trace, several cache sizes
python benchmarks/multi_seed.py          # 10 seeds + oracle, writes the figure

pip install -e ".[dev,model]"            # torch + transformers
python benchmarks/real_model_parity.py                    # reuse == HF greedy
python benchmarks/prefill_latency.py --device mps         # measure + fit (~6 min)
python benchmarks/validate_latency_e2e.py docs/latency_mps.json --device mps
python benchmarks/ttft_from_sim.py docs/latency_mps.json  # hit rate -> TTFT
python benchmarks/workload_sweep.py docs/latency_mps.json # agent workloads
python benchmarks/rag_order.py docs/latency_mps.json      # synthetic RAG orders
python benchmarks/paired.py docs/workloads_*.json docs/rag_order_*.json --candidate arc_aged
python benchmarks/ccache_speed.py                         # C++ core vs Python, same decisions

bash scripts/gpu_run.sh                  # on a CUDA box: parity, latency fit, per-policy
                                         # TTFT, Nsight Systems timeline (writes docs/*_cuda.*)
```

The C++ core is built by `pip install -e .` (needs a C++17 compiler; pybind11 is
a build dependency).

Add a policy:

```python
class MyPolicy:
    name = "mine"
    def priority(self, node, now):        # node has last_access, hit_count, depth, created
        return (node.hit_count, node.last_access)
```

## Roadmap and future investigations

Done: simulator, real-model engine with exact parity, validated latency model,
agent/RAG workloads including real retrievals, an adaptive policy, per-policy
TTFT measured on the real engine (MPS and a CUDA RTX 3090), Nsight Systems
profiling, a C++17 core, and an RL rollout trace generator. Next (details in
`docs/NEXT_PHASE.md`):

- **RL rollout workload (M7).** GRPO-style groups with multi-turn tool use and a
  fresh cache per training step: does admission order (whole group together vs
  shuffled) matter more than the policy? The trace exists; the sweep is not run.
- **Remove the launch overhead (M9).** A fused gather kernel or paged attention
  that reads the block table, and CUDA Graphs for the floor; profile with Nsight
  Compute (needs a host that exposes GPU performance counters).
- **A real serving engine.** Port ARCAged into SGLang or vLLM and measure it
  with their serving benchmarks.
- **Closing the oracle gap.** ARCAged is robust but Belady is still 5-13 points
  ahead. Candidates: structure signals (sharing degree, whether a session is
  still live), learned reuse prediction.
- **Open-system traffic.** Session arrivals over time instead of a fixed
  population, which is where tool pauses could start to hurt.
- **A real agent trace**, if a public one with prompt structure becomes
  available.

Tiered KV offload, non-prefix KV reuse for RAG chunks, prefix-aware routing and
prefill/decode disaggregation are related directions that change what "evict"
means; they are out of scope here.

## Limitations

- Agent traces are synthetic; only the RAG retrievals are real (NFCorpus with
  BM25, queries in random order since arrival times are not available).
- Most policy results come from a **simulator**, priced as TTFT by a latency
  model. End-to-end per-policy TTFT is measured only on the agent trace (3 seeds,
  MPS and an RTX 3090), not on the RAG or branch workloads.
- The engine is batch 1 on a plain HF forward in fp32 (no paged-attention kernel,
  no CUDA graphs), 0.5B parameters. Measured on Apple MPS, CPU, and one rented
  RTX 3090 on a shared host. The launch-bound floor is specific to this setup; a
  serving stack (CUDA graphs, batching, larger models) will have different
  constants, and the policy gaps should grow there (item 17).
- The RL rollout trace is synthetic and has no results yet.
- The tree is block-granular, not SGLang's compressed radix tree.
- The oracle is an upper-bound reference. Because eviction is leaf-only, it is a
  strong heuristic bound and not a proven optimum.
- No comparison against vLLM or SGLang yet.

## Related work

- PagedAttention / vLLM (Kwon et al., 2023): paged KV blocks, automatic prefix caching.
- RadixAttention / SGLang (Zheng et al., 2023): radix-tree prefix reuse with LRU eviction.
- Belady's algorithm (1966): the offline optimal replacement policy, used here as the oracle.

Later work on KV reuse for RAG, KV tiering and prefix-aware scheduling exists. I
list only the references I am sure of and do not cite the rest from memory.

## Repository layout

```
src/prefixlab/   block_allocator, radix_cache, policies (LRU, LFU, CostAware, ARC,
                 ARCAged), oracle, simulator, evaluate, engine (real-model KV pool),
                 latency (fitted TTFT model), trace / branch_trace / rag_trace /
                 rollout_trace
csrc/            C++17 core (radix_cache.hpp) and pybind11 bindings
tests/           110 tests (incl. HF greedy parity on a tiny Qwen2, C++ vs Python parity)
benchmarks/      compare_policies, multi_seed, real_model_parity, prefill_latency,
                 validate_latency_e2e, ttft_from_sim, workload_sweep, rag_order,
                 build_real_rag, paired, e2e_policies, ccache_speed,
                 profile_prefill, nsys_busy
scripts/         gpu_run.sh: the CUDA run, stage by stage
docs/            figures; latency_{mps,cpu,cuda}.json (fits + raw points);
                 e2e_policies_*.json; Nsight Systems report; NEXT_PHASE.md (plan)
```

## License

MIT
