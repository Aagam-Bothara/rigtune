"""Read-only pressure evidence for a manual, single-engine vLLM admission experiment."""

from __future__ import annotations

import math
import re

from rigtune.backends.base import LlmtraceHooks
from rigtune.calibrate.pressure import CacheWatch, Figures

# vLLM 0.33.0 v1/metrics/loggers.py:499,526-566. Match the complete
# Prometheus samples, rejecting duplicates instead of overwriting a rank.
_COUNTER = re.compile(r"vllm:num_requests_(running|waiting|waiting_by_reason)\b")
_ROW = re.compile(r"\{([^{}]+)\}\s+([0-9]+)(?:\.0+)?")
_LABEL = re.compile(r'(engine|model_name|reason)="([^"\\]+)"')


def _counts(text: str, expected_model: str | None) -> Figures:
    counts = {}
    model = expected_model
    for line in text.splitlines():
        metric = _COUNTER.match(line)
        if metric is None:
            continue
        row = _ROW.fullmatch(line, metric.end())
        if row is None:
            return {}
        labels = {}
        for field in row[1].split(","):
            label = _LABEL.fullmatch(field)
            if label is None or label[1] in labels:
                return {}
            labels[label[1]] = label[2]
        if labels.get("engine") != "0" or not labels.get("model_name"):
            return {}
        model = model or labels["model_name"]
        if labels["model_name"] != model:
            return {}
        key = metric[1]
        if key == "waiting_by_reason":
            key = labels.get("reason")
            if key not in ("capacity", "deferred"):
                return {}
        elif "reason" in labels:
            return {}
        if key in counts:
            return {}
        counts[key] = int(row[2])

    # Total waiting includes deferred work (e.g. KV transfers and LoRA
    # constraints). It can't establish admission pressure in that case.
    if (len(counts) != 4 or counts["deferred"] or counts["capacity"] != counts["waiting"]
            or model is None):
        return {}
    return {"running": {model: counts["running"]}, "waiting": {model: counts["waiting"]}}


class AdmissionWatch(CacheWatch):
    """Reuse CacheWatch's before/during/after polling and monotonic request timestamps."""

    def __init__(self, base_url: str, hooks: LlmtraceHooks):
        super().__init__(base_url, hooks.metrics_path, hooks.headers)
        self._model = hooks.model_name

    def start(self) -> None:
        if self.metrics_path == "/metrics":
            super().start()

    def _read_vllm(self) -> Figures:
        response = self._client.get(self.base + self.metrics_path)
        return _counts(response.text, self._model) if response.status_code == 200 else {}

    def samples(self, start: float, end: float) -> list[tuple[float, int, int]]:
        """(seconds to poll response from start, running, waiting) for complete in-window polls.
        A gap in either gauge invalidates the window. Running includes prefill and decode.
        """
        if not math.isfinite(start) or not math.isfinite(end) or end <= start:
            return []
        result = []
        model = self._model
        last = None
        for row in self._readings:
            if not math.isfinite(row.sent) or not math.isfinite(row.answered) or row.sent > row.answered:
                return []
            if row.sent < start or row.answered > end:
                continue
            if not row.figures or (last is not None and (row.sent < last or row.answered <= last)):
                return []
            last = row.answered
            model = model or next(iter(row.figures["running"]))
            if model not in row.figures["running"]:
                return []
            result.append((last - start, int(row.figures["running"][model]), int(row.figures["waiting"][model])))
        return result


def active_override(log: str) -> bool:
    """vLLM config/vllm.py:2385-2396 caps DFlash/DSpark. Graph rewrites confound the comparison too."""
    return any(marker in log for marker in (
        "Overriding max_num_active_seqs", "Overriding cudagraph_mode", "; setting cudagraph_mode=",
        "Setting cudagraph_mode to ", "Truncating max_cudagraph_capture_size",
        "cudagraph_capture_sizes specified in compilation_config", "Enforce eager set, disabling torch.compile",
        "Cudagraph is disabled under eager mode",
    ))
