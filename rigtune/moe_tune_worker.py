"""The GPU side of --tune-kernels: times vLLM's own fused-MoE Triton kernel for one MoE shape, row by row.

Run as a script in the Python that runs vLLM (it imports nothing from rigtune, which that Python may not have):

    <vllm python> moe_tune_worker.py

It reads JSON lines on stdin and answers each with one JSON line on stdout:

    {"spec": {E, N, K, topk, dtype, block_shape, activation, per_channel, per_token, reps}}
        -> {"software": {...}} or {"refused": "why"}
    {"defaults": [M, ...]}                      -> {"defaults": {"M": row}}   vLLM's get_default_config per M
    {"row": M, "control": row, "candidates": [row, ...]}
        -> {"row": M, "control_s": seconds|null, "times": [seconds|null, ...]}

Every candidate runs on the same inputs as the row's control, through vLLM's fused_experts with the row forced by
vLLM's own override_config (model_executor/layers/fused_moe/__init__.py:50-63, v0.33.0), and is compared with the
control's output before it is timed: one that differs beyond fp8 rounding, or fails to compile or run, is null. The
weights are random, so the times are the kernel's, not the model's; the shapes, weight type, scales, top-k and
activation are the model's. Timings are CUDA-event medians over repeated launches after warm-up.

Read in vLLM 0.33.0 only: fused_moe.py fused_experts :1602, get_default_config :1298; config.py
fp8_w8a8_moe_quant_config :593; activation.py MoEActivation :21. Not yet run on a GPU.
"""

from __future__ import annotations

import json
import sys


def _reply(obj) -> None:
    sys.stdout.write(json.dumps(obj, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def _load():
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        return None, f"torch is not importable here ({type(exc).__name__})"
    if not torch.cuda.is_available():
        return None, "no CUDA GPU is visible to this Python"
    try:
        import triton  # noqa: F401
        from vllm.model_executor.layers.fused_moe import override_config
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        from vllm.model_executor.layers.fused_moe.config import fp8_w8a8_moe_quant_config
        from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts, get_default_config
        from vllm.platforms import current_platform
    except Exception as exc:  # noqa: BLE001
        return None, f"vLLM's fused-MoE kernel is not importable here ({type(exc).__name__}: {exc})"
    return dict(torch=torch, override_config=override_config, MoEActivation=MoEActivation,
                fp8_w8a8_moe_quant_config=fp8_w8a8_moe_quant_config, fused_experts=fused_experts,
                get_default_config=get_default_config, current_platform=current_platform), None


class Shape:
    def __init__(self, spec, mods):
        self.E, self.N, self.K, self.topk = (int(spec[k]) for k in ("E", "N", "K", "topk"))
        self.dtype = spec.get("dtype")
        self.block = list(spec["block_shape"]) if spec.get("block_shape") else None
        self.per_channel, self.per_token = bool(spec.get("per_channel")), bool(spec.get("per_token"))
        self.reps = max(5, min(200, int(spec.get("reps", 30))))
        self.m = mods
        acts = {a.value: a for a in mods["MoEActivation"]}
        if spec.get("activation") not in acts:
            raise ValueError(f"activation {spec.get('activation')!r} is not one of vLLM's MoE activations")
        self.activation = acts[spec["activation"]]
        if self.dtype not in (None, "fp8_w8a8"):
            raise ValueError(f"weight type {self.dtype!r} is not tuned here (fp8_w8a8 and unquantized only)")

    def inputs(self, M):
        torch = self.m["torch"]
        g = torch.Generator(device="cuda").manual_seed(1234 + M)
        x = torch.randn(M, self.K, device="cuda", dtype=torch.bfloat16, generator=g) / 4
        w1 = torch.randn(self.E, 2 * self.N, self.K, device="cuda", dtype=torch.bfloat16, generator=g) / 16
        w2 = torch.randn(self.E, self.K, self.N, device="cuda", dtype=torch.bfloat16, generator=g) / 16
        logits = torch.randn(M, self.E, device="cuda", dtype=torch.float32, generator=g)
        weights, ids = torch.topk(torch.softmax(logits, dim=-1), self.topk, dim=-1)
        ids = ids.to(torch.int32)  # the router's id type (fused_topk returns int32)
        quant = None
        if self.dtype == "fp8_w8a8":
            fp8 = self.m["current_platform"].fp8_dtype()
            if self.block:
                bn, bk = self.block
                s1 = torch.full((self.E, -(-2 * self.N // bn), -(-self.K // bk)), 1 / 16, device="cuda")
                s2 = torch.full((self.E, -(-self.K // bn), -(-self.N // bk)), 1 / 16, device="cuda")
            elif self.per_channel:
                s1 = torch.full((self.E, 2 * self.N, 1), 1 / 16, device="cuda")
                s2 = torch.full((self.E, self.K, 1), 1 / 16, device="cuda")
            else:
                s1 = torch.full((self.E,), 1 / 16, device="cuda")
                s2 = torch.full((self.E,), 1 / 16, device="cuda")
            w1, w2 = (w1 * 16).to(fp8), (w2 * 16).to(fp8)
            quant = self.m["fp8_w8a8_moe_quant_config"](
                w1_scale=s1, w2_scale=s2, per_act_token_quant=self.per_token, per_out_ch_quant=self.per_channel,
                block_shape=self.block)
        return x, w1, w2, weights, ids, quant

    def run(self, row, args):
        x, w1, w2, weights, ids, quant = args
        with self.m["override_config"](dict(row)):
            return self.m["fused_experts"](x, w1, w2, weights, ids, activation=self.activation,
                                           quant_config=quant)

    def time(self, row, args):
        torch = self.m["torch"]
        for _ in range(3):
            self.run(row, args)
        torch.cuda.synchronize()
        samples = []
        for _ in range(5):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(self.reps):
                self.run(row, args)
            end.record()
            torch.cuda.synchronize()
            samples.append(start.elapsed_time(end) / 1000 / self.reps)
        samples.sort()
        return samples[len(samples) // 2]


def _close(torch, a, b) -> bool:
    """Outputs that agree to fp8 rounding: different tiles add the same products in another order."""
    if a.shape != b.shape or not bool(torch.isfinite(b).all()):
        return False
    scale = float(a.abs().max()) or 1.0
    return float((a.float() - b.float()).abs().max()) <= 0.02 * scale + 1e-3


def main() -> int:
    mods, why = _load()
    shape = None
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        if "spec" in req:
            if mods is None:
                _reply({"refused": why})
                return 2
            try:
                shape = Shape(req["spec"], mods)
            except (KeyError, TypeError, ValueError) as exc:
                _reply({"refused": f"spec not usable: {exc}"})
                return 2
            torch = mods["torch"]
            import triton

            _reply({"software": {"torch": torch.__version__, "triton": triton.__version__,
                                 "cuda": str(torch.version.cuda), "device": torch.cuda.get_device_name(0)}})
        elif shape is None:
            _reply({"refused": "no spec was sent first"})
            return 2
        elif "defaults" in req:
            out = {}
            for M in req["defaults"]:
                row = mods["get_default_config"](int(M), shape.E, shape.N, shape.K, shape.topk, shape.dtype,
                                                 shape.block)
                out[str(int(M))] = {k: int(v) for k, v in row.items() if isinstance(v, int) and not isinstance(v, bool)}
            _reply({"defaults": out})
        elif "row" in req:
            M, torch = int(req["row"]), mods["torch"]
            args = shape.inputs(M)
            try:
                ref = shape.run(req["control"], args)
                control_s = shape.time(req["control"], args)
            except Exception:  # noqa: BLE001  the control itself failed: the row cannot be tuned
                _reply({"row": M, "control_s": None, "times": [None] * len(req["candidates"])})
                continue
            times = []
            for cand in req["candidates"]:
                try:
                    out = shape.run(cand, args)
                    times.append(shape.time(cand, args) if _close(torch, ref, out) else None)
                except Exception:  # noqa: BLE001  a tile the kernel cannot build on this card
                    times.append(None)
            _reply({"row": M, "control_s": control_s, "times": times})
        else:
            _reply({"refused": "unknown request"})
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
