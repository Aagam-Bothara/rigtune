"""Extract measured memory components from backend logs.

The planner predicts weights + kv + workspace. To calibrate it we need the same components as the
backend actually allocated. vLLM, SGLang and llama.cpp all print them at startup; NVML peak
(measured by the trial telemetry) is the ground truth for the total.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from pydantic import BaseModel, Field

MiB = 1024 * 1024
GiB = 1024 * MiB


class MeasuredMemory(BaseModel):
    weights_mb: Optional[float] = None
    kv_mb: Optional[float] = None  # KV cache (and hybrid models' recurrent state) the backend actually allocated
    workspace_mb: Optional[float] = None  # everything else on the device (context, graphs, activations)
    non_kv_mb: Optional[float] = None  # weights + workspace as the backend reports it
    # Tokens the allocated KV cache can hold, as the engine reports it. Recorded, not read back by the planner.
    # Hybrid models: vLLM reports max-length-request capacity, SGLang the full-attention pool (see the parsers).
    kv_tokens: Optional[int] = None
    device_peak_mb: Optional[float] = None  # NVML peak during the trial, minus what was used before launch
    baseline_mb: Optional[float] = None  # device memory used before launch
    source: str = "none"  # "vllm-log" | "llamacpp-log" | "sglang-log" | "nvml" | "psutil"
    details: Dict[str, float] = Field(default_factory=dict)

    @property
    def total_mb(self) -> Optional[float]:
        """Best available total: device peak, else the log's components."""
        if self.device_peak_mb is not None:
            return self.device_peak_mb
        parts = [p for p in (self.weights_mb, self.kv_mb, self.workspace_mb) if p is not None]
        return sum(parts) if parts else None


_SIZE = r"([\d,.]+)\s*(GiB|MiB|GB|MB|KiB|KB)"


def _to_mb(num: str, unit: str) -> Optional[float]:
    """A logged size in MiB; None, as if it was not logged, when it is no number ("1.2.3", from lines written over one
    another)."""
    try:
        v = float(num.replace(",", ""))
    except ValueError:
        return None
    unit = unit.lower()
    if unit in ("gib", "gb"):
        return v * 1024
    if unit in ("kib", "kb"):
        return v / 1024
    return v


def _plus(total: Optional[float], part: Optional[float]) -> Optional[float]:
    """A sum with an unknown part is unknown: without it, it would read as a smaller allocation."""
    return None if total is None or part is None else total + part


def parse_vllm(text: str) -> MeasuredMemory:
    """vLLM 0.10/0.11 startup lines.

    Examples:
      Model loading took 6.4265 GiB memory and 8.16 seconds
      Total non KV cache memory: 7.85GiB; torch peak memory increase: 1.0GiB; non-torch forward increase
        memory: 0.1GiB; weights memory: 6.4GiB.
      Available KV cache memory: 12.34 GiB
      GPU KV cache size: 353,296 tokens
    """
    m = MeasuredMemory(source="none")
    d: Dict[str, Optional[float]] = {}
    if r := re.search(r"weights memory:\s*" + _SIZE, text):
        m.weights_mb = _to_mb(*r.groups())
    elif r := re.search(r"Model loading took\s*" + _SIZE, text):
        # vLLM 0.11: "Model loading took 5.7916 GiB and 1.16 seconds" (no "memory" word).
        m.weights_mb = _to_mb(*r.groups())
    if r := re.search(r"Total non KV cache memory:\s*" + _SIZE, text):
        m.non_kv_mb = _to_mb(*r.groups())
    elif r := re.search(r"Desired GPU memory utilization is \([\d.]+,\s*" + _SIZE + r"\)"
                        r".*?Current kv cache memory in use is\s*" + _SIZE, text):
        # vLLM 0.33 logs the line above at debug level only (utils/mem_utils.py:219). Its start-up summary
        # (v1/worker/gpu_worker.py:1066) gives what it requested and the KV cache it kept; the difference is what it
        # reserved outside the KV cache: consumed memory, activation headroom and its CUDA-graph estimate. Not the
        # summary's three terms added up: its "peak activation" already includes that estimate.
        asked, cache = _to_mb(*r.groups()[:2]), _to_mb(*r.groups()[2:])
        m.non_kv_mb = asked - cache if asked is not None and cache is not None else None
        if c := re.search(r"Actual usage is\s*" + _SIZE + r" for consumed memory.*?,\s*" + _SIZE
                          + r" for peak activation, and\s*" + _SIZE + r" for CUDAGraph memory", text):
            g = c.groups()
            d["consumed_mb"], d["peak_activation_mb"], d["cudagraph_mb"] = (
                _to_mb(*g[0:2]), _to_mb(*g[2:4]), _to_mb(*g[4:6]))
    if r := re.search(r"torch peak memory increase:\s*" + _SIZE, text):
        d["torch_peak_increase_mb"] = _to_mb(*r.groups())
    if r := re.search(r"non-torch forward increase memory:\s*" + _SIZE, text):
        d["non_torch_increase_mb"] = _to_mb(*r.groups())
    if r := re.search(r"Available KV cache memory:\s*" + _SIZE, text):
        m.kv_mb = _to_mb(*r.groups())
    if r := re.search(r"GPU KV cache size:\s*(\d[\d,]*)\s*tokens", text):
        # vLLM 0.29 (v1/core/kv_cache_utils.update_kv_cache_capacity) prints max_concurrency x max_model_len,
        # where max_concurrency counts the blocks one max-length request takes from every KV cache group. For a
        # hybrid model that is max-length-request capacity, not tokens per group; "Available KV cache memory"
        # already covers the whole shared pool, recurrent state included.
        m.kv_tokens = int(r.group(1).replace(",", ""))
    if m.non_kv_mb is not None and m.weights_mb is not None:
        m.workspace_mb = max(0.0, m.non_kv_mb - m.weights_mb)
    if any(v is not None for v in (m.weights_mb, m.kv_mb, m.non_kv_mb)):
        m.source = "vllm-log"
    m.details = {k: v for k, v in d.items() if v is not None}
    return m


def parse_llamacpp(text: str) -> MeasuredMemory:
    """llama-server startup lines (device buffers only; CPU_Mapped / host buffers are recorded separately).

    Examples:
      load_tensors: CUDA0 model buffer size =  2003.50 MiB
      load_tensors:   CPU_Mapped model buffer size =   308.23 MiB
      llama_kv_cache_unified: CUDA0 KV buffer size =   576.00 MiB
      llama_context:      CUDA0 compute buffer size =   300.25 MiB
      llama_context:  CUDA_Host compute buffer size =    16.01 MiB
    """
    m = MeasuredMemory(source="none")
    d: Dict[str, Optional[float]] = {}
    dev_w = host_w = dev_kv = host_kv = dev_c = host_c = 0.0
    found = False
    for r in re.finditer(r"(\S+)\s+model buffer size\s*=\s*" + _SIZE, text):
        found = True
        dev, num, unit = r.groups()
        if dev.upper().startswith(("CUDA", "ROCM", "METAL", "VULKAN", "SYCL")) and "HOST" not in dev.upper():
            dev_w = _plus(dev_w, _to_mb(num, unit))
        else:
            host_w = _plus(host_w, _to_mb(num, unit))
    for r in re.finditer(r"(\S+)\s+KV buffer size\s*=\s*" + _SIZE, text):
        found = True
        dev, num, unit = r.groups()
        if dev.upper().startswith(("CUDA", "ROCM", "METAL", "VULKAN", "SYCL")) and "HOST" not in dev.upper():
            dev_kv = _plus(dev_kv, _to_mb(num, unit))
        else:
            host_kv = _plus(host_kv, _to_mb(num, unit))
    for r in re.finditer(r"(\S+)\s+compute buffer size\s*=\s*" + _SIZE, text):
        found = True
        dev, num, unit = r.groups()
        if dev.upper().startswith(("CUDA", "ROCM", "METAL", "VULKAN", "SYCL")) and "HOST" not in dev.upper():
            dev_c = _plus(dev_c, _to_mb(num, unit))
        else:
            host_c = _plus(host_c, _to_mb(num, unit))
    if r := re.search(r"n_ctx\s*=\s*(\d+)", text):
        m.kv_tokens = int(r.group(1))
    if not found:
        return m
    gpu = "CUDA" in text.upper() and any(v is None or v > 0 for v in (dev_w, dev_kv, dev_c))
    if gpu:
        m.weights_mb, m.kv_mb, m.workspace_mb = dev_w, dev_kv, dev_c
        d.update(host_weights_mb=host_w, host_kv_mb=host_kv, host_compute_mb=host_c)
    else:
        m.weights_mb, m.kv_mb, m.workspace_mb = host_w, host_kv, host_c
    m.non_kv_mb = _plus(m.weights_mb, m.workspace_mb)
    m.source = "llamacpp-log"
    m.details = {k: v for k, v in d.items() if v is not None}
    return m


def parse_sglang(text: str) -> MeasuredMemory:
    """SGLang startup lines.

    Examples:
      Load weight end. type=Qwen2ForCausalLM, dtype=torch.bfloat16, avail mem=15.20 GB, mem usage=6.21 GB.
      KV Cache is allocated. #tokens: 123456, K size: 2.12 GB, V size: 2.12 GB
      Memory pool end. avail mem=8.10 GB
    """
    m = MeasuredMemory(source="none")
    if r := re.search(r"Load weight end\..*?mem usage=" + _SIZE, text):
        m.weights_mb = _to_mb(*r.groups())
    if _parse_sglang_pools(text, m):
        if m.weights_mb is not None or m.kv_mb is not None:
            m.source = "sglang-log"
        return m
    sizes: List[Optional[float]] = []
    for r in (re.search(key + r" size:\s*" + _SIZE, text) for key in "KV"):
        if r is not None:
            sizes.append(_to_mb(*r.groups()))
    if sizes and None not in sizes:
        m.kv_mb = sum(sizes)
    if r := re.search(r"#tokens:\s*(\d[\d,]*)", text):
        m.kv_tokens = int(r.group(1).replace(",", ""))
    if m.weights_mb is not None or m.kv_mb is not None:
        m.source = "sglang-log"
    return m


def _sglang_rank(line: str) -> Optional[int]:
    """The tensor-parallel rank in an SGLang log line's prefix ("[2026-11-12 10:00:00 TP1] ..."), if any."""
    r = re.search(r"\bTP(\d+)\b", line)
    return int(r.group(1)) if r else None


_STATE_KEYS = ("conv_state size", "ssm_state size", "intermediate_ssm_state_cache size",
               "intermediate_conv_window_cache size")


def _parse_sglang_pools(text: str, m: MeasuredMemory) -> bool:
    """Every cache pool SGLang 0.5.19 logs for one rank, summed into kv_mb. False when no pool line is present.

    Hybrid models log more than one pool, and the first "K size" alone undercounts them; the remainder would
    then be derived as workspace (merge) and inflate `memory-report`'s fitted workspace for the machine.
      mem_cache/memory_pool._finalize_allocation_log, one line per pool, labelled "Full" / "SWA" for hybrid SWA
        (mem_cache/swa_memory_pool.py), and "VA upper bound" instead of "is allocated" while post-capture KV
        sizing is on:
        SWA KV Cache is allocated. dtype: torch.bfloat16, #tokens: 81920, K size: 12.50 GB, V size: 12.50 GB
      model_runner_components/kv_pool_runtime.py, the backed size once post-capture sizing has resized the pool:
        Post-capture KV sizing: KV cache allocated. dtype: torch.bfloat16, #tokens: 90000, KV size: 9.10 GB, ...
      MambaPool.__init__, the per-request recurrent state of linear-attention layers (and its speculative
        intermediate caches):
        Mamba Cache is allocated. max_mamba_cache_size: 93, conv_state size: 0.11GB, ssm_state size: 4.38GB
    With tensor parallelism every rank logs its own pools, and weights are read from one rank, so only the
    lowest rank's lines are summed. kv_mb is everything that rank allocated for cache and state; kv_tokens is the
    full-attention pool's token count, with the SWA pool's in details.
    """
    tagged = [ln for ln in text.splitlines()
              if re.search(r"KV Cache (?:is allocated|VA upper bound)\.|Mamba Cache is allocated\.|"
                           r"Post-capture KV sizing: KV cache allocated\.", ln)]
    if not tagged:
        return False
    ranks = [r for r in (_sglang_rank(ln) for ln in tagged) if r is not None]
    rank = min(ranks) if ranks else None
    lines = [ln for ln in tagged if _sglang_rank(ln) == rank]
    attention: Optional[float] = 0.0
    state: Optional[float] = 0.0
    resized = False
    for ln in lines:
        if "Post-capture KV sizing" in ln:
            if r := re.search(r"KV size:\s*" + _SIZE, ln):
                backed, resized = _to_mb(*r.groups()), True
            if r := re.search(r"#tokens:\s*(\d[\d,]*)", ln):
                m.kv_tokens = int(r.group(1).replace(",", ""))
            continue
        for key in ("K size", "V size", "KV size"):
            if r := re.search(r"(?<![\w_])" + key + r":\s*" + _SIZE, ln):
                attention = _plus(attention, _to_mb(*r.groups()))
        for key in _STATE_KEYS:
            if r := re.search(r"(?<![\w_])" + key + r":\s*" + _SIZE, ln):
                state = _plus(state, _to_mb(*r.groups()))
        if r := re.search(r"max_mamba_cache_size:\s*(\d+)", ln):
            m.details["mamba_slots"] = float(r.group(1))
        if r := re.search(r"#tokens:\s*(\d[\d,]*)", ln):
            tokens = int(r.group(1).replace(",", ""))
            if "SWA KV Cache" in ln:
                m.details["swa_kv_tokens"] = float(tokens)
            elif m.kv_tokens is None:
                m.kv_tokens = tokens
    if resized:
        attention = backed  # what the resized pool holds, not the virtual upper bound
    if state is not None and "Mamba Cache is allocated" in "\n".join(lines):
        m.details["mamba_mb"] = state
    m.kv_mb = _plus(attention, state)
    if rank is not None:  # weights from the same rank as the pools
        for ln in text.splitlines():
            if _sglang_rank(ln) == rank and (r := re.search(r"Load weight end\..*?mem usage=" + _SIZE, ln)):
                m.weights_mb = _to_mb(*r.groups())
                break
    return True


PARSERS = {
    "vllm": parse_vllm,
    "vllm-cpu": parse_vllm,
    "sglang": parse_sglang,
    "llamacpp-cuda": parse_llamacpp,
    "llamacpp-cpu": parse_llamacpp,
}


# vLLM's start-up lines, each matched on its whole phrase with its unit, case-sensitively. Sources, v0.29.0 / v0.33.0:
#   "Graph capturing finished in %.0f secs, took %.2f GiB"   v1/worker/gpu_model_runner.py:7002 / 6517 and
#                                                            v1/worker/gpu/model_runner.py:961 / 1164
#                                                            Each worker captures twice: once to size the graphs'
#                                                            memory before the KV cache is allocated (the default
#                                                            since 0.21), then for real (H200, 20 Nov 2026: 9 s then
#                                                            8 s, one EngineCore pid)
#   "Encoder graph capturing finished in ... (%d graphs)"    v1/worker/mm_encoder_model_runner.py:95 (0.33 only):
#                                                            a different capture, never read as the decoder's
#   "[prefix]Compiling a graph for compile range %s takes %.2f s"       compilation/backends.py:394 / 418
#   "[prefix]Directly load the compiled graph(s) for compile range %s from the cache, took %.3f s"   :293 / 311
#   "...; setting cudagraph_mode=<NAME>"                     config/compilation.py, the resolver's warnings
#   "[prefix]Directly load AOT compilation from path %s"     compilation/decorators.py:326 (0.33): the whole model
#                                                            from the AOT cache, where no compile-range line follows.
#                                                            Read from a real log: Gemma 4 12B's relaunch on an A40,
#                                                            16 Nov 2026, "torch.compile took 0.54 s in total"
#   "[prefix] torch.compile took %.2f s in total"            compilation/monitor.py:62 (0.33): the whole compile of
#                                                            one compiled part, Dynamo's bytecode transform and the
#                                                            cache save included, which the compile-range lines leave
#                                                            out (H200, 20 Nov 2026: ranges 18.88 s, total 40.95 s)
_CAPTURE = re.compile(r"(?<!Encoder )Graph capturing finished in (\d+) secs, took (-?\d+\.\d+) GiB")
_PROCESS = re.compile(r"^\(([^()]*pid=\d+)\)")  # vLLM's tag on each process's lines: "(EngineCore pid=972)"
_COMPILED = re.compile(r"Compiling a graph for compile range (.+?) takes (\d+\.\d+) s")
_CACHED = re.compile(r"Directly load the compiled graph\(s\) for compile range .+? from the cache, took \d+\.\d+ s"
                     r"|Directly load AOT compilation from path \S")
_COMPILE_TOTAL = re.compile(r"(\[[\w.-]+\] )?torch\.compile took (\d+\.\d+) s in total")
#   "[prefix] Initial profiling/warmup run took %.2f s"      compilation/monitor.py:91 (0.33): the first forward of
#                                                            each compiled part, where Triton compiles and autotunes
#                                                            on a cold cache (Qwen3.5's GDN kernels: 74-82 s cold,
#                                                            0.3 s warm, benchmarks/sessions/2026-11/modal-triton-cache)
_WARMUP = re.compile(r"(\[[\w.-]+\] )?Initial profiling/warmup run took (\d+\.\d+) s")
_REWRITE = re.compile(r"; setting (cudagraph_mode=[A-Z_]+)")
# The other wording, for piecewise compilation with nothing to split (config/compilation.py:1204 / 1226); the
# source breaks the phrase across two string literals, the log does not.
_REWRITE_TO = re.compile(r"Setting cudagraph_mode to ([A-Z_]+)")
# Each worker's weight load, a drafter's included, and its engine core's whole init, once per launch (v0.29-0.33,
# model_runner.py / gpu_model_runner.py and v1/engine/core.py; A40 session, 17 Nov 2026):
#   "Model loading took %.2f GiB memory and %.6f seconds"
#   "init engine (profile, create kv cache, warmup model) took %.2f s (compilation: %.2f s)"
_WEIGHTS = re.compile(r"Model loading took -?\d+(?:\.\d+)? GiB memory and (\d+(?:\.\d+)?) seconds")
_ENGINE_INIT = re.compile(r"init engine \(profile, create kv cache, warmup model\) took (\d+(?:\.\d+)?) s")
# vLLM's lookup of a tuned fused-MoE kernel table (model_executor/layers/fused_moe/fused_moe.py get_moe_configs,
# v0.33.0 :1155-1168), logged once per table at the first MoE forward. A miss lists every path it looked in, joined
# by ", " (VLLM_TUNED_CONFIG_FOLDER's first when set, then the shipped configs/ folder); a hit names the one it read.
#   "Using default MoE config. Performance might be sub-optimal! Config file not found at %s"
#   "Using configuration from %s for MoE layer."
# Table file names hold commas but no spaces (E=128,N=704,device_name=NVIDIA_RTX_PRO_6000_...,dtype=fp8_w8a8.json).
# Paths may hold spaces (a home or a virtual environment under "C:/Users/Some One"), so each is anchored on the
# fixed text around it and ends at ".json", never at a space.
_MOE_MISS = re.compile(r"Using default MoE config\. Performance might be sub-optimal! Config file not found at "
                       r"(.+?\.json(?:, .+?\.json)*)[ \t\r]*$", re.M)
_MOE_HIT = re.compile(r"Using configuration from (.+?\.json) for MoE layer\.")


# SGLang's capture lines, v0.5.23 (model_runner_components/cuda_graph_setup.py and speculative/*_worker_v2.py), one
# per graph set ("target prefill", "target verify", "draft decode", ...), each with its own time and memory, the same
# figures as its "Engine startup timings" summary (A100 and A40 sessions, 16-18 Nov 2026):
#   "Capture <set> CUDA graph end. [bs=[...], ]elapsed=%.2f s, mem usage=%.2f GB, avail mem=%.2f GB."
# GB is GiB there (get_available_gpu_memory divides by 1 << 30). Each rank logs its own, prefixed " TP<rank>".
_SGLANG_CAPTURE = re.compile(r"Capture [A-Za-z_ ]+ CUDA graph end\. (?:bs=\[[\d, ]*\], )?(?:step=\d+, )?"
                             r"elapsed=(\d+\.\d+) s, mem usage=(-?\d+\.\d+) GB")
STARTUP_LOGS = ("vllm", "sglang")  # the engines whose start-up lines parse_startup knows


# What SGLang takes outside --mem-fraction-static, from two figures it logs (0.5.23 and main, Nov 2026): the free
# memory after its last KV pool (the draft's, after the target's; mem_cache/memory_pool line "Memory pool end. avail
# mem=%.2f GB") and after its last CUDA-graph set (_SGLANG_CAPTURE's "avail mem"). The difference is every graph set,
# the logits buffer and the workspaces between: 2.1-6.9 GiB for Qwen3-8B on one A100 by speculation, batch and prefill
# chunk, and the same for one shape at any fraction (3.35 GiB at 0.88 and 0.841 on an A40). DFlash then rehearses its
# sampling (speculative/dflash_worker_v2.py prewarm_sampling) and logs what it measured:
#   "DFLASH sampling pre-warm: borrowing=%s bs=%d peak=%d B headroom=%d B"
# On 0.5.23 that matches what it took (2,547,921,408 B logged, 2.38 GiB fewer free after it, round C, A100); on main
# it is one matrix short (1.79 GiB logged, 2.32 taken, A40; with SGLang PR #52548 1.21 and 1.74), as main allocates
# one for the process's life outside its measured peak. So the rehearsal is also read as the drop in free memory from
# the last capture to the scheduler's line once the worker is up ("] max_total_num_tokens=%d, chunked_prefill_size=
# ..., available_gpu_mem=%.2f GB", rank 0's), which keeps the cache PyTorch has not released and errs high, and the
# larger of the two is recorded. Under post-capture KV sizing ("Post-capture KV sizing: ...") the pool is allocated in
# between, so that drop is not the rehearsal's and is not read.
# The capture is known to have finished only when a later line says so: that rehearsal line, the scheduler's line, or
# a failure inside prewarm_sampling, which runs after every graph set. A start that failed inside a capture has a
# partial figure, too small to plan by, so it is not reported. Nor is one that skipped its draft graph ("Disable
# DFLASH draft cuda graph because only 0.93 GB ..." with under 1 GB free after the target's capture, 0.5.23
# dflash_worker_v2.py line 734, dspark_worker_v2.py line 592): at a lower fraction the draft graph would be captured
# (1.67 GiB for DSpark at 256 requests on the A100). A pool line starts a new launch: the supervisor appends restarts
# to one log.
_SGLANG_POOL = re.compile(r"Memory pool end\. avail mem=(\d+\.\d+) GB")
# Each model's weight load, the target's then a drafter's (model_runner.py, 0.5.23 and main):
#   "Load weight end. elapsed=%.2f s, type=%s, avail mem=%.2f GB, mem usage=%.2f GB."
_SGLANG_WEIGHTS = re.compile(r"Load weight end\. elapsed=(\d+(?:\.\d+)?) s")
_SGLANG_READY = re.compile(r"\] max_total_num_tokens=\d+, chunked_prefill_size=.*?available_gpu_mem=(\d+\.\d+) GB")
_SGLANG_IN_REHEARSAL = re.compile(r", in prewarm_sampling\b")
_SGLANG_DRAFT_SKIPPED = re.compile(r"Disable \w+ draft cuda graph because only")
_SGLANG_POST_CAPTURE = re.compile(r"Post-capture KV sizing")
_SGLANG_CAPTURE_FREE = re.compile(r"Capture [A-Za-z_ ]+ CUDA graph end\..*?avail mem=(\d+\.\d+) GB")
_SGLANG_REHEARSAL = re.compile(r"DFLASH sampling pre-warm: .*?headroom=(\d+) B")


def _parse_sglang_startup(text: str) -> Dict[str, object]:
    """SGLang's graph sets, summed per rank; the slowest rank bounds the start-up. Where its lines say, the memory
    it took after its pools up to its last capture (the largest rank's) and DFlash's rehearsal after that."""
    ranks: Dict[Optional[int], List[float]] = {}
    pool_free: Dict[Optional[int], float] = {}
    capture_free: Dict[Optional[int], float] = {}
    rehearsal: Optional[float] = None
    captured = skipped = post_capture = False
    lines = 0
    loads: Dict[Optional[int], float] = {}
    pooled: set = set()  # ranks whose pool came after their last weight load
    for line in text.splitlines():
        rank = _sglang_rank(line)
        if m := _SGLANG_WEIGHTS.search(line):
            if rank in pooled:  # a load after this rank's pool: a restart the supervisor appended, read on its own
                loads.clear()
                pooled.clear()
            loads[rank] = loads.get(rank, 0.0) + float(m.group(1))
        elif m := _SGLANG_CAPTURE.search(line):
            seconds, gib = ranks.get(rank, [0.0, 0.0])
            ranks[rank] = [seconds + float(m.group(1)), gib + float(m.group(2))]
            lines += 1
            if f := _SGLANG_CAPTURE_FREE.search(line):
                capture_free[rank] = float(f.group(1))
        elif m := _SGLANG_POOL.search(line):
            pool_free[rank] = float(m.group(1))
            pooled.add(rank)
            capture_free.pop(rank, None)  # a capture before this pool (none in 0.5.23) is not after it
            captured = skipped = post_capture = False
            rehearsal = None
        elif m := _SGLANG_REHEARSAL.search(line):
            rehearsal = max(rehearsal or 0.0, int(m.group(1)) / (1 << 30))
            captured = True
        elif m := _SGLANG_READY.search(line):
            captured = True
            last = capture_free.get(rank, capture_free.get(None))
            if last is not None and not post_capture:
                rehearsal = max(rehearsal or 0.0, last - float(m.group(1)))
        elif _SGLANG_IN_REHEARSAL.search(line):
            captured = True
        elif _SGLANG_DRAFT_SKIPPED.search(line):
            skipped = True
        elif _SGLANG_POST_CAPTURE.search(line):
            post_capture = True
    weights: Dict[str, object] = {"weights_s": round(max(loads.values()), 2)} if loads else {}
    if not ranks:
        return {**weights, "parsed": ["weights"] if loads else []}
    seconds, gib = max(ranks.values())
    out: Dict[str, object] = {"capture_s": round(seconds, 2), "cudagraph_gib": round(gib, 2), "capture_lines": lines,
                              "parsed": ["capture"]}
    if loads:
        out.update(weights)
        out["parsed"].append("weights")
    after = [pool_free[r] - capture_free[r] for r in pool_free if r in capture_free]
    if after and captured and not skipped:
        out["after_pools_gib"] = round(max(after), 2)
        out["parsed"].append("pools")
    if rehearsal is not None:
        out["after_capture_gib"] = round(rehearsal, 2)
        out["parsed"].append("after_capture")
    return out


def _per_part(rx: re.Pattern, text: str) -> Dict[str, float]:
    """Seconds per compiled part (the backbone, an MTP head) from a line `rx` matches as (prefix, seconds): the
    slowest worker's, as every tensor-parallel worker prints its own."""
    parts: Dict[str, float] = {}
    for prefix, seconds in rx.findall(text):
        parts[prefix] = max(parts.get(prefix, 0.0), float(seconds))
    return parts


def parse_startup(backend: str, text: str) -> Dict[str, object]:
    """What an engine's log says its start-up cost: the fields of models.StartupCost other than `seconds`.

    vLLM's lines and SGLang's capture lines are known (STARTUP_LOGS); another engine's log, an empty log and a log
    cut before these lines all give nothing, with `parsed` empty to say so. A value is never guessed: no capture
    line leaves the capture unknown, and without a compile line or a cache line `compile_cached` stays None rather
    than False."""
    out: Dict[str, object] = {"parsed": []}
    if backend not in STARTUP_LOGS or not text:
        return out
    if backend == "sglang":
        return _parse_sglang_startup(text)
    parsed: List[str] = []
    # Per worker process: its passes summed, and the memory of its last pass, the graphs it keeps. The slowest worker
    # bounds the start-up. A line without a process tag cannot be placed, so it counts as a worker of its own.
    workers: Dict[str, List[float]] = {}
    lines = 0
    for i, line in enumerate(text.splitlines()):
        if m := _CAPTURE.search(line):
            tag = p.group(1) if (p := _PROCESS.match(line)) else f"line {i}"
            seconds = workers.get(tag, [0.0])[0]
            workers[tag] = [seconds + float(m.group(1)), float(m.group(2))]
            lines += 1
    if workers:
        out["capture_s"], out["cudagraph_gib"] = max(workers.values())
        out["capture_lines"] = lines
        parsed.append("capture")
    loads: Dict[str, float] = {}
    for i, line in enumerate(text.splitlines()):
        if m := _WEIGHTS.search(line):
            tag = p.group(1) if (p := _PROCESS.match(line)) else f"line {i}"
            loads[tag] = loads.get(tag, 0.0) + float(m.group(1))
    if loads:
        out["weights_s"] = round(max(loads.values()), 2)
        parsed.append("weights")
    inits = [float(x) for x in _ENGINE_INIT.findall(text)]
    if inits:
        out["engine_init_s"] = round(max(inits), 2)
        parsed.append("engine_init")
    # One figure per compile range, the slowest: 0.33 prints the line once per tensor-parallel worker, all
    # compiling at once, and 0.29 once in all, so summing lines would double the time on one release only.
    ranges: Dict[str, float] = {}
    for compile_range, seconds in _COMPILED.findall(text):
        ranges[compile_range] = max(ranges.get(compile_range, 0.0), float(seconds))
    compiled, cached = list(ranges.values()), _CACHED.findall(text)
    totals = _per_part(_COMPILE_TOTAL, text)  # vLLM's own total where it prints one: the ranges miss Dynamo
    if totals or compiled:
        out["compile_s"] = round(sum(totals.values()) if totals else sum(compiled), 2)
        parsed.append("compile")
    if cached:
        parsed.append("compile_cache")
    if compiled or cached:
        out["compile_cached"] = not compiled
    warmups = _per_part(_WARMUP, text)  # summed over the compiled parts
    if warmups:
        out["warmup_s"] = round(sum(warmups.values()), 2)
        parsed.append("warmup")
    found = [(m.start(), m.group(1)) for m in _REWRITE.finditer(text)]
    found += [(m.start(), f"cudagraph_mode={m.group(1)}") for m in _REWRITE_TO.finditer(text)]
    rewrites = list(dict.fromkeys(name for _, name in sorted(found)))  # each once, in the order the engine said them
    if rewrites:
        out["rewrites"] = rewrites
        parsed.append("rewrites")
    missed = [path for m in _MOE_MISS.finditer(text) for path in m.group(1).split(", ")]
    loaded = [m.group(1) for m in _MOE_HIT.finditer(text)]
    if missed:
        out["moe_default"] = list(dict.fromkeys(missed))
    if loaded:
        out["moe_loaded"] = list(dict.fromkeys(loaded))
    if missed or loaded:
        parsed.append("moe_lookup")
    out["parsed"] = parsed
    return out


def parse_startup_diagnostics(
    backend: str,
    text: str,
    *,
    cache_roots=None,
    startup_s: Optional[float] = None,
    first_answer_s: Optional[float] = None,
):
    """Passive cache-hit, loader, and first-answer diagnostics from an engine log (Part J0)."""
    from rigtune.backends.startup_diag import parse_startup_diagnostics as _parse_diag

    return _parse_diag(
        backend,
        text,
        cache_roots=cache_roots,
        startup_s=startup_s,
        first_answer_s=first_answer_s,
    )


# Speculative decoding's acceptance as each engine logs it:
#   vLLM, v1/spec_decode/metrics.py SpecDecodingLogging.log (v0.33.0), every logging interval:
#     "SpecDecoding metrics: Mean acceptance length: %.2f, ... Accepted: %d tokens, Drafted: %d tokens, ..."
#   SGLang, each decode-batch line under speculation (0.5.23, read from the A100 session's MTP trial):
#     "Decode batch, #running-req: 8, ..., accept len: 2.71, accept rate: 0.57, cuda graph: True, ..."
_VLLM_SPEC = re.compile(r"SpecDecoding metrics: Mean acceptance length: (\d+(?:\.\d+)?), .*?"
                        r"Accepted: (\d+) tokens, Drafted: (\d+) tokens"
                        r"(?:, Per-position acceptance rate: ((?:\d+(?:\.\d+)?)(?:, \d+(?:\.\d+)?)*))?")
_SGLANG_SPEC = re.compile(r"accept len: (\d+(?:\.\d+)?), accept rate: (\d+(?:\.\d+)?)")
# vLLM's Prometheus counters (v1/spec_decode/metrics.py, v0.33.0), without their _total suffix. The per-position one
# carries a "position" label, 0 to k - 1, and counts the drafts accepted at least that far (metrics.py lines 41-49,
# 247-262): over the number of drafts, the same figure its log prints.
SPEC_DRAFTS, SPEC_DRAFT_TOKENS, SPEC_ACCEPTED = (
    "vllm:spec_decode_num_drafts", "vllm:spec_decode_num_draft_tokens", "vllm:spec_decode_num_accepted_tokens")
SPEC_ACCEPTED_PER_POS = "vllm:spec_decode_num_accepted_tokens_per_pos"
_POSITION = re.compile(r'(?:^|,)\s*position="(\d+)"')


def position_of(labels: str) -> Optional[int]:
    """The position label of a per-position counter's label string, or None."""
    m = _POSITION.search(labels or "")
    return int(m.group(1)) if m else None


def plausible_curve(rates: List[float], tolerance: float = 1e-3) -> bool:
    """Rates a per-position curve can have: within [0, 1] and never rising with the position (a draft accepted at
    position i was accepted at every one before it)."""
    return bool(rates) and all(-tolerance <= r <= 1 + tolerance for r in rates) and all(
        b <= a + tolerance for a, b in zip(rates, rates[1:]))


def acceptance_from_counters(drafts: float, drafted: float, accepted: float,
                             per_position: Optional[List[float]] = None) -> Optional[Dict[str, object]]:
    """Acceptance from the change in vLLM's counters over the workload; None when nothing was drafted.
    `per_position` is the change in the per-position counter, position 0 first: kept only when its counts add up to
    the accepted tokens, an exact identity in vLLM (metrics.py lines 46-47, each accepted token counted at its
    position), which a restart between the readings or a misread position breaks, and when the rates are a curve."""
    if drafts <= 0 or drafted <= 0 or accepted < 0:
        return None
    out: Dict[str, object] = {"rate": round(accepted / drafted, 4), "mean_length": round(1 + accepted / drafts, 3),
                              "accepted_tokens": int(accepted), "drafted_tokens": int(drafted),
                              "source": "vllm_metrics"}
    if per_position and abs(sum(per_position) - accepted) <= 0.5:
        rates = [v / drafts for v in per_position]
        if plausible_curve(rates):
            out["per_position"] = [round(r, 4) for r in rates]
            out["full_drafts"] = drafted >= drafts * len(rates) - 0.5
    return out


def _log_curve(found: List[tuple]) -> Optional[tuple]:
    """(per-position rates, full drafts) pooled over vLLM's SpecDecoding lines, or None. Each line's drafts are its
    accepted tokens over the sum of its rates (sum(rates) = accepted / drafts), so lines are pooled by drafts, exact
    whatever length each draft had; a line is used only when 1 + the sum of its rates is its mean acceptance length
    (to the 3-decimal rounding), and only lines with the same number of positions, as a trial's are."""
    lines = []
    for mean, accepted, drafted, positions in found:
        if not positions:
            continue
        rates = [float(x) for x in positions.split(", ")]
        total = sum(rates)
        if total <= 0 or abs(1 + total - float(mean)) > 0.005 + 0.0005 * len(rates) or not plausible_curve(rates):
            continue
        # Drafts, and a lower bound on them: the printed rates are rounded to 3 decimals, so their sum may be up to
        # 0.0005 a position over the true one, most of the draft count at low acceptance.
        lines.append((rates, int(accepted) / total, int(drafted), int(accepted) / (total + 0.0005 * len(rates))))
    if not lines or len({len(r) for r, _, _, _ in lines}) != 1:
        return None
    drafts = sum(d for _, d, _, _ in lines)
    if drafts <= 0:
        return None
    k = len(lines[0][0])
    pooled = [round(sum(r[i] * d for r, d, _, _ in lines) / drafts, 4) for i in range(k)]
    full = sum(t for _, _, t, _ in lines) >= k * sum(low for _, _, _, low in lines) - 0.5
    return pooled, full


def parse_acceptance(backend: str, text: str) -> Optional[Dict[str, object]]:
    """Acceptance from the engine's log lines in `text`, or None when none were logged (or nothing was drafted)."""
    if backend == "vllm":
        found = _VLLM_SPEC.findall(text or "")
        rows = [(float(m), int(a), int(d)) for m, a, d, _ in found]
        accepted, drafted = sum(r[1] for r in rows), sum(r[2] for r in rows)
        if not rows or drafted <= 0:
            return None
        out: Dict[str, object] = {
            "rate": round(accepted / drafted, 4), "mean_length": round(sum(r[0] for r in rows) / len(rows), 3),
            "accepted_tokens": accepted, "drafted_tokens": drafted, "lines": len(rows), "source": "vllm_log"}
        curve = _log_curve(found)
        if curve is not None:
            out["per_position"], out["full_drafts"] = curve
        return out
    if backend == "sglang":
        rows = [(float(length), float(rate)) for length, rate in _SGLANG_SPEC.findall(text or "")]
        if not rows:
            return None
        return {"rate": round(sum(r[1] for r in rows) / len(rows), 4),
                "mean_length": round(sum(r[0] for r in rows) / len(rows), 3), "lines": len(rows),
                "source": "sglang_log"}
    return None


def parse_log(backend: str, text: str) -> MeasuredMemory:
    fn = PARSERS.get(backend)
    return fn(text) if fn else MeasuredMemory()


def merge(log: MeasuredMemory, device_peak_mb: Optional[float], baseline_mb: Optional[float],
          telemetry_source: str) -> MeasuredMemory:
    """Combine log components with the NVML/psutil peak observed during the trial.

    vLLM 0.11 reports weights and the KV pool but not the rest, so workspace is derived as
    peak - weights - kv when all three are known. That residual is exactly the non-weight,
    non-KV device memory (CUDA context, graphs, activations) the planner budgets for.
    """
    out = log.model_copy()
    if device_peak_mb is not None:
        peak = device_peak_mb - (baseline_mb or 0.0)
        out.device_peak_mb = max(0.0, peak)
        out.baseline_mb = baseline_mb
        if out.source == "none":
            out.source = "nvml" if telemetry_source in ("llmtrace", "pynvml") else telemetry_source
    if out.workspace_mb is None and out.device_peak_mb and out.weights_mb is not None and out.kv_mb is not None:
        out.workspace_mb = max(0.0, out.device_peak_mb - out.weights_mb - out.kv_mb)
        out.details["workspace_derived"] = 1.0
    if out.non_kv_mb is None and out.weights_mb is not None and out.workspace_mb is not None:
        out.non_kv_mb = out.weights_mb + out.workspace_mb
    return out


def device_used_mb(gpu_ids: List[int]) -> Optional[float]:
    """Device memory in use right now (before launching a backend), via NVML."""
    if not gpu_ids:
        return None
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        try:
            return sum(pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(i)).used for i in gpu_ids) / MiB
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        return None
