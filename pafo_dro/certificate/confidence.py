from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ConfidencePlan:
    total_delta: float = 0.05
    mode: str = "marginal"
    num_claims: int = 1

    def effective_delta(self) -> float:
        delta = float(self.total_delta)
        if not (0.0 < delta < 1.0):
            raise ValueError("total_delta must lie in (0, 1).")
        mode = str(self.mode).lower()
        if mode == "marginal":
            return delta
        if mode == "bonferroni":
            m = int(self.num_claims)
            if m <= 0:
                raise ValueError("num_claims must be positive in Bonferroni mode.")
            return delta / float(m)
        raise ValueError(f"Unknown confidence mode: {self.mode}")

    def confidence(self) -> float:
        return 1.0 - self.effective_delta()
