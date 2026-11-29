# Stand-in for vllm.platforms with no GPU visible: the real one may resolve to an unspecified platform there, which
# answers nothing; the probe replaces it in arg_utils.
class _NoGpu:
    def __getattr__(self, attr):
        raise RuntimeError("no GPU visible")


current_platform = _NoGpu()
