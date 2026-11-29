"""Ask the vLLM in this Python which batch it runs on a given GPU when `vllm serve` is not told. Run by rigtune as
`<vllm's python> vllm_defaults.py TOTAL_BYTES NAME MAJOR MINOR`; standard library only.

vLLM picks max_num_seqs and max_num_batched_tokens per GPU (engine/arg_utils.EngineArgs.get_batch_defaults: by the
device's memory, with exceptions by its name and compute capability) and changes that rule between releases.
rigtune copied it (rigtune.backends.vllm.vllm_default_max_num_seqs) and fell behind when a release added an
exception. This asks the installed vLLM's own rule instead: the probe runs with no GPU visible (rigtune.backends.facts
.run_script), so the function's platform is replaced by one that answers with the GPU rigtune probed. The rule asks
its platform inside a try that falls back to the smallest tier on any exception, so a question the stand-in cannot
answer would come back as a wrong answer, not an error: every such question is recorded, and any one of them voids
the answer, which leaves it to rigtune's copy of the rule.

Prints `RIGTUNE-PROBE {"key": "batch_defaults", "value": {"max_num_seqs": N, "max_num_batched_tokens": M,
"version": V}}` or `{"key": "batch_defaults", "error": ...}`.
"""

import importlib.metadata
import json
import sys

MARK = "RIGTUNE-PROBE "


def capability(cap):
    """(major, minor) from what vLLM passes: a tuple, a DeviceCapability, or an int such as 121."""
    if isinstance(cap, int):
        return divmod(cap, 10)
    if hasattr(cap, "major"):
        return (cap.major, cap.minor)
    return tuple(cap)


# The platform-kind questions a CUDA GPU answers no to. Any other is_* (is_device_capability_family, ...) is a
# question about the GPU the stand-in does not model: not answered.
NOT_THIS_KIND = ("is_tpu", "is_cpu", "is_rocm", "is_xpu", "is_hpu", "is_neuron", "is_out_of_tree", "is_unspecified",
                 "is_sleep_mode_available")


class Platform:
    """The GPU rigtune probed, as vLLM's platform would report it: its memory, name and compute capability, and no to
    every other kind of platform. Anything else the rule asks is recorded in `unanswered`."""

    def __init__(self, total, name, cc):
        self.total, self.name, self.cc = total, name, cc
        self.unanswered = []

    def get_device_total_memory(self, device_id=0):
        return self.total

    def get_device_name(self, device_id=0):
        return self.name

    def is_device_capability(self, cap, device_id=0):
        return self.cc == capability(cap)

    def has_device_capability(self, cap, device_id=0):
        return self.cc >= capability(cap)

    def is_cuda(self):
        return True

    def is_cuda_alike(self):
        return True

    def __getattr__(self, attr):
        if attr in NOT_THIS_KIND:
            return lambda *a, **k: False
        self.unanswered.append(attr)
        raise AttributeError(f"the probe's platform does not answer {attr}")


def batch_defaults(total, name, cc):
    from vllm.engine import arg_utils
    from vllm.usage.usage_lib import UsageContext

    platform = Platform(total, name, cc)
    arg_utils.current_platform = platform
    tokens, seqs = arg_utils.EngineArgs.get_batch_defaults(1)
    if platform.unanswered:  # the rule's own try may have swallowed it and taken the smallest tier
        raise RuntimeError("the rule asked what the probe's platform does not answer: "
                           + ", ".join(sorted(set(platform.unanswered))))
    server = UsageContext.OPENAI_API_SERVER
    return {"max_num_seqs": int(seqs[server]), "max_num_batched_tokens": int(tokens[server]),
            "version": importlib.metadata.version("vllm")}


def main():
    try:
        total, name, major, minor = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
        line = {"key": "batch_defaults", "value": batch_defaults(total, name, (major, minor))}
    except BaseException as exc:
        line = {"key": "batch_defaults", "error": (type(exc).__name__ + ": " + str(exc))[:300]}
    sys.stdout.write("\n" + MARK + json.dumps(line) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
