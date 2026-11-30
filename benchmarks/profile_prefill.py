"""Short prefill loop with NVTX ranges, meant to run under Nsight Systems.

    nsys profile -t cuda,nvtx,osrt -o docs/nsys_prefill python benchmarks/profile_prefill.py

Each range is one request shape (C cached, N new tokens): gather + suffix prefill.
The timeline answers M8's question: on CUDA, is a short prefill launch-bound
(many tiny kernels with gaps between them, as MPS was) or compute-bound?
"""

import argparse

import torch
from transformers import AutoModelForCausalLM, DynamicCache

from prefixlab.engine import KVPool

BS = 16


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--iters", type=int, default=20)
    args = ap.parse_args()
    dtype = getattr(torch, args.dtype)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).cuda().eval()
    pool = KVPool(model.config, 2048 // BS, BS, dtype, torch.device("cuda"))
    prompt = torch.randint(0, model.config.vocab_size, (1, 2048), device="cuda")
    shapes = [(0, 32), (1024, 32), (0, 512), (1024, 512), (0, 2048)]  # (cached, new)
    for _ in range(3):  # warm up kernels / allocator for every shape
        for c, n in shapes:
            past = pool.gather(list(range(c // BS))) if c else DynamicCache()
            model(input_ids=prompt[:, c : c + n], past_key_values=past, use_cache=True)
    torch.cuda.synchronize()
    for c, n in shapes:
        for _ in range(args.iters):
            torch.cuda.nvtx.range_push(f"C={c} N={n}")
            torch.cuda.nvtx.range_push("gather")
            past = pool.gather(list(range(c // BS))) if c else DynamicCache()
            torch.cuda.nvtx.range_pop()
            torch.cuda.nvtx.range_push("prefill")
            model(input_ids=prompt[:, c : c + n], past_key_values=past, use_cache=True)
            torch.cuda.nvtx.range_pop()
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_pop()


if __name__ == "__main__":
    main()
