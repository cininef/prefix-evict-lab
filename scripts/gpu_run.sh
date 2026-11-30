#!/usr/bin/env bash
# M8 on a rented CUDA box (Vast.ai / RunPod PyTorch image). Run from the repo root:
#   bash scripts/gpu_run.sh            # all stages
#   bash scripts/gpu_run.sh parity     # one stage
# Results land in docs/*_cuda.* ; copy them back with scp/rsync before destroying the box.
set -euo pipefail
stage="${1:-all}"
log() { printf '\n=== %s ===\n' "$*"; }
run() { [[ "$stage" == all || "$stage" == "$1" ]]; }

if run check; then
  log "GPU and toolchain"
  nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm --format=csv
  python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name())"
  which nsys ncu || echo "nsys/ncu not on PATH (install: apt-get install -y cuda-nsight-systems-12-* cuda-nsight-compute-12-*)"
  # Nsight Compute needs GPU performance counters; many container hosts block them.
  if command -v ncu >/dev/null; then
    ncu --metrics sm__cycles_elapsed.avg python -c "import torch; torch.ones(1,device='cuda')+1" \
      >/tmp/ncu_check.txt 2>&1 && echo "ncu: counters OK" \
      || { grep -m1 -E "ERR_NVGPUCTRPERM|ERROR" /tmp/ncu_check.txt; echo "ncu: counters BLOCKED on this host (nsys still works)"; }
  fi
fi

if run install; then
  log "install"
  pip install -q -e ".[dev,model]"
fi

if run test; then
  log "unit + C++ parity + engine parity tests"
  pytest -q -rs
fi

if run parity; then
  log "real model: prefix reuse == HF greedy, on CUDA"
  python benchmarks/real_model_parity.py --device cuda
fi

if run latency; then
  log "prefill latency fit on CUDA (fp32, same as the MPS/CPU fits)"
  python benchmarks/prefill_latency.py --device cuda --dtype float32
  python benchmarks/validate_latency_e2e.py docs/latency_cuda.json --device cuda
fi

if run e2e; then
  log "per-policy TTFT on the real engine (M6 repeated on CUDA)"
  python benchmarks/e2e_policies.py docs/latency_cuda.json --device cuda
fi

if run nsys; then
  log "Nsight Systems timeline of short vs long prefills"
  nsys profile -t cuda,nvtx,osrt --force-overwrite true -o docs/nsys_prefill_cuda \
    python benchmarks/profile_prefill.py
  nsys stats --report cuda_gpu_kern_sum,nvtx_sum docs/nsys_prefill_cuda.nsys-rep \
    > docs/nsys_prefill_cuda_summary.txt
  head -60 docs/nsys_prefill_cuda_summary.txt
fi
