"""Cost estimates within one calibration. Elapsed admission time includes unsuccessful attempts."""

import math
from dataclasses import dataclass, field

from rigtune.models import Config


@dataclass
class Costs:
    # First successful start and later starts are proxies for cold and warm, not proof of a cache hit.
    samples: dict[tuple, list[float]] = field(default_factory=dict)
    started: set[tuple] = field(default_factory=set)
    grading: float = 0.
    optional: int = 0

    def observe(self, cfg: Config, seconds: float, success: bool, grading: float = 0.) -> None:
        key = cfg.backend, cfg.quant
        if seconds > 0 and math.isfinite(seconds):
            self.samples.setdefault((key, key in self.started), []).append(seconds)
        if success:
            self.started.add(key)
        self.grading = max(self.grading, grading)

    def estimate(self, cfg: Config, *, warm_only: bool = False) -> float | None:
        key = cfg.backend, cfg.quant
        samples = self.samples.get((key, True))
        if not samples and not warm_only:
            samples = self.samples.get((key, False))
        if not samples:
            return None
        if len(samples) < 20:
            return max(samples) * 1.2
        return sorted(samples)[math.ceil(.95 * len(samples)) - 1]
