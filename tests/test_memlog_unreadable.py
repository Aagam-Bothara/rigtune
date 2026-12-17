"""A size in an engine's log that is no number is unknown: never an error, and never a part of a total."""

from __future__ import annotations

import pytest

from rigtune.memlog import parse_log

VLLM = """Total non KV cache memory: 7.85GiB; torch peak memory increase: 1.0GiB; non-torch forward increase memory: 0.1GiB; weights memory: 6.4GiB.
Available KV cache memory: 12.5 GiB
GPU KV cache size: 353,296 tokens
"""
VLLM_033 = ("Desired GPU memory utilization is (0.9, 21.6 GiB). Actual usage is 8.0 GiB for consumed memory, 1.0 GiB for "
            "peak activation, and 0.5 GiB for CUDAGraph memory. Current kv cache memory in use is 12.0 GiB")
SGLANG = """Load weight end. type=X, dtype=torch.bfloat16, avail mem=15.20 GB, mem usage=6.25 GB.
Full KV Cache is allocated. dtype: torch.bfloat16, #tokens: 1000, K size: 2.50 GB, V size: 3.50 GB
Mamba Cache is allocated. max_mamba_cache_size: 93, conv_state size: 0.25GB, ssm_state size: 4.75GB
"""
OLD_SGLANG = "KV Cache pool. #tokens: 123456, K size: 2.50 GB, V size: 3.50 GB"
LLAMA = """load_tensors: CUDA0 model buffer size =  2003.50 MiB
llama_kv_cache_unified: CUDA0 KV buffer size =   576.00 MiB
llama_kv_cache_unified: CUDA1 KV buffer size =   100.00 MiB
llama_context:      CUDA0 compute buffer size =   300.25 MiB
llama_context:  CUDA_Host compute buffer size =    16.01 MiB
"""


def _read(backend, text, was=None, now="1.2.3"):
    if was is not None:
        assert text.count(was) == 1
        text = text.replace(was, now)
    m = parse_log(backend, text)
    return m.weights_mb, m.kv_mb, m.workspace_mb


@pytest.mark.parametrize("now", ["1.2.3", ".", ","])
def test_an_unreadable_size_is_unknown_and_the_others_are_read(now):
    weights, workspace = 6.4 * 1024, pytest.approx(1.45 * 1024)
    assert _read("vllm", VLLM) == (weights, 12800.0, workspace)
    assert _read("vllm", VLLM, "12.5", now) == (weights, None, workspace)
    assert _read("vllm", VLLM, "6.4", now) == (None, 12800.0, None)
    assert _read("vllm", VLLM, "7.85", now) == (weights, 12800.0, None)
    details = parse_log("vllm", VLLM.replace("1.0GiB", now + "GiB")).details
    assert details == {"non_torch_increase_mb": pytest.approx(102.4)}


def test_a_difference_or_a_sum_with_an_unreadable_part_is_unknown():
    assert parse_log("vllm", VLLM_033).non_kv_mb == pytest.approx(9.6 * 1024)
    for part in ("21.6", "12.0"):
        assert parse_log("vllm", VLLM_033.replace(part, "1.2.3")).non_kv_mb is None
    assert "consumed_mb" not in parse_log("vllm", VLLM_033.replace("8.0", "1.2.3")).details
    assert _read("sglang", SGLANG) == (6400.0, 11264.0, None)
    for part in ("2.50", "3.50", "0.25", "4.75"):  # a pool without one of its parts would read as a smaller pool
        assert _read("sglang", SGLANG, part) == (6400.0, None, None)
    assert "mamba_mb" not in parse_log("sglang", SGLANG.replace("4.75", "1.2.3")).details
    assert _read("sglang", SGLANG, "6.25") == (None, 11264.0, None)
    resized = SGLANG + "Post-capture KV sizing: KV cache allocated. #tokens: 900, KV size: {} GB, x\n"
    assert _read("sglang", resized.format("5.00")) == (6400.0, 10240.0, None)
    assert _read("sglang", resized.format("1.2.3")) == (6400.0, None, None)  # not the size before it was resized
    assert _read("sglang", OLD_SGLANG)[1] == 6144.0 and _read("sglang", OLD_SGLANG, "3.50")[1] is None
    assert _read("llamacpp-cuda", LLAMA) == (2003.5, 676.0, 300.25)
    assert _read("llamacpp-cuda", LLAMA, "100.00") == (2003.5, None, 300.25)
    assert _read("llamacpp-cuda", LLAMA, "2003.50") == (None, 676.0, 300.25)
    assert parse_log("llamacpp-cuda", LLAMA.replace("2003.50", "1.2.3")).non_kv_mb is None
    assert "host_compute_mb" not in parse_log("llamacpp-cuda", LLAMA.replace("16.01", "1.2.3")).details
    only = "load_tensors: CUDA0 model buffer size = 1.2.3 MiB"
    assert _read("llamacpp-cuda", only) == (None, 0.0, 0.0)  # still the GPU's buffers, not the host's


def test_a_token_count_without_a_digit_is_not_read():
    assert parse_log("vllm", "GPU KV cache size: , tokens").kv_tokens is None
    assert parse_log("sglang", SGLANG.replace("#tokens: 1000", "#tokens: ,")).kv_tokens is None
    assert parse_log("sglang", OLD_SGLANG.replace("123456", ",")).kv_tokens is None
