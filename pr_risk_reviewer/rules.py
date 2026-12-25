"""Parameterised, serialisable risk rules shared by the scorer and the hill-climber.

The scoring model is deliberately *linear and explainable*:

``hunk_score = 100 * Σ_s w_s · signal_s / Σ_s w_s`` then multiplied by a
mechanical-change dampening factor. Each term is reported as "points" so a
reviewer can see exactly why a hunk landed in ``MUST_REVIEW``.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .models import DOMAINS, SIGNALS

DEFAULT_SIGNAL_WEIGHTS: dict[str, float] = {
    "criticality": 0.24,
    "centrality": 0.12,
    "hotspot": 0.14,
    "complexity": 0.14,
    "error_handling": 0.08,
    "coupling": 0.08,
    "test_gap": 0.12,
    "size": 0.08,
}

DEFAULT_DOMAIN_WEIGHTS: dict[str, float] = {
    "auth_security": 1.00,
    "schema_migrations": 0.90,
    "sql_data": 0.80,
    "state_concurrency": 0.80,
    "api_contracts": 0.70,
    "infra_ci": 0.60,
    "ui_frontend": 0.35,
    "tests_docs": 0.12,
    "mechanical_refactor": 0.05,
}


@dataclass
class RuleSet:
    name: str = "baseline"
    signal_weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_SIGNAL_WEIGHTS))
    domain_weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_DOMAIN_WEIGHTS))
    must_review: float = 55.0          # hunk score >= this -> MUST_REVIEW
    spot_check: float = 30.0           # hunk score >= this -> SPOT_CHECK, else AUTO_SAFE
    pr_gate: float = 50.0              # PR score >= this -> PR gated to mandatory senior review
    mechanical_damping: float = 0.70   # score *= 1 - damping * mechanical_score
    pr_peak_weight: float = 0.55       # PR score = peak * w + top-k line-weighted mean * (1 - w)
    pr_breadth: float = 8.0            # + up to this many points as MUST_REVIEW hunks accumulate
    top_k: int = 5

    # ---- parameter vector interface (used by the hill-climber) -------------------
    def param_names(self) -> list[str]:
        return (
            [f"signal.{s}" for s in SIGNALS]
            + [f"domain.{d}" for d in DOMAINS]
            + ["must_review", "pr_gate", "mechanical_damping", "pr_peak_weight", "pr_breadth"]
        )

    def get(self, name: str) -> float:
        if name.startswith("signal."):
            return self.signal_weights[name[7:]]
        if name.startswith("domain."):
            return self.domain_weights[name[7:]]
        return float(getattr(self, name))

    def set(self, name: str, value: float) -> None:
        lo, hi = PARAM_BOUNDS[_bound_key(name)]
        value = min(hi, max(lo, value))
        if name.startswith("signal."):
            self.signal_weights[name[7:]] = round(value, 4)
        elif name.startswith("domain."):
            self.domain_weights[name[7:]] = round(value, 4)
        else:
            setattr(self, name, round(value, 4))
        if name == "must_review":
            # The SPOT_CHECK band is not observable in the eval labels, so it is not tuned
            # directly; it tracks MUST_REVIEW at a fixed ratio to keep the bands meaningful.
            self.spot_check = round(self.must_review * SPOT_RATIO, 4)

    def copy(self, name: str | None = None) -> "RuleSet":
        r = RuleSet.from_dict(self.to_dict())
        if name:
            r.name = name
        return r

    # ---- serialisation ---------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RuleSet":
        base = cls()
        sw = dict(DEFAULT_SIGNAL_WEIGHTS)
        sw.update({k: float(v) for k, v in (data.get("signal_weights") or {}).items() if k in sw})
        dw = dict(DEFAULT_DOMAIN_WEIGHTS)
        dw.update({k: float(v) for k, v in (data.get("domain_weights") or {}).items() if k in dw})
        return cls(
            name=str(data.get("name", base.name)),
            signal_weights=sw,
            domain_weights=dw,
            must_review=float(data.get("must_review", base.must_review)),
            spot_check=float(data.get("spot_check", base.spot_check)),
            pr_gate=float(data.get("pr_gate", base.pr_gate)),
            mechanical_damping=float(data.get("mechanical_damping", base.mechanical_damping)),
            pr_peak_weight=float(data.get("pr_peak_weight", base.pr_peak_weight)),
            pr_breadth=float(data.get("pr_breadth", base.pr_breadth)),
            top_k=int(data.get("top_k", base.top_k)),
        )

    @classmethod
    def load(cls, path: str | Path) -> "RuleSet":
        data = json.loads(Path(path).read_text())
        if "rules" in data and isinstance(data["rules"], dict):
            data = data["rules"]
        return cls.from_dict(data)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    # ---- scoring ---------------------------------------------------------------
    def score(self, signals: dict[str, float], domain: str, mechanical: float) -> tuple[float, dict[str, float]]:
        """Return ``(score_0_100, contributions_in_points)`` for one hunk."""
        sig = dict(signals)
        sig["criticality"] = self.domain_weights.get(domain, 0.5)
        total_w = sum(max(0.0, self.signal_weights[s]) for s in SIGNALS) or 1.0
        contrib = {s: 100.0 * max(0.0, self.signal_weights[s]) * float(sig.get(s, 0.0)) / total_w for s in SIGNALS}
        raw = sum(contrib.values())
        damp = 1.0 - self.mechanical_damping * mechanical if mechanical >= 0.5 else 1.0
        score = max(0.0, min(100.0, raw * damp))
        return round(score, 2), {k: round(v * damp, 2) for k, v in contrib.items()}

    def tier(self, score: float) -> str:
        if score >= self.must_review:
            return "MUST_REVIEW"
        if score >= self.spot_check:
            return "SPOT_CHECK"
        return "AUTO_SAFE"

    def aggregate(self, scored: list[tuple[float, int]]) -> float:
        """Aggregate ``(score, changed_lines)`` pairs into a PR / file score."""
        if not scored:
            return 0.0
        ordered = sorted(scored, key=lambda t: -t[0])
        peak = ordered[0][0]
        top = ordered[: max(1, self.top_k)]
        wsum = sum(max(1, n) for _, n in top)
        mean = sum(s * max(1, n) for s, n in top) / wsum
        n_must = sum(1 for s, _ in ordered if s >= self.must_review)
        breadth = self.pr_breadth * (1.0 - math.exp(-n_must / 5.0))
        return round(min(100.0, self.pr_peak_weight * peak + (1 - self.pr_peak_weight) * mean + breadth), 2)


def _bound_key(name: str) -> str:
    if name.startswith("signal."):
        return "signal"
    if name.startswith("domain."):
        return "domain"
    return name


SPOT_RATIO = 30.0 / 55.0

PARAM_BOUNDS: dict[str, tuple[float, float]] = {
    "signal": (0.0, 0.6),
    "domain": (0.0, 1.0),
    "must_review": (25.0, 85.0),
    "spot_check": (8.0, 70.0),
    "pr_gate": (20.0, 85.0),
    "mechanical_damping": (0.0, 0.95),
    "pr_peak_weight": (0.1, 0.95),
    "pr_breadth": (0.0, 30.0),
}

PARAM_STEPS: dict[str, float] = {
    "signal": 0.04,
    "domain": 0.10,
    "must_review": 4.0,
    "spot_check": 4.0,
    "pr_gate": 4.0,
    "mechanical_damping": 0.1,
    "pr_peak_weight": 0.08,
    "pr_breadth": 3.0,
}


def param_bounds(name: str) -> tuple[float, float]:
    return PARAM_BOUNDS[_bound_key(name)]


def param_step(name: str) -> float:
    return PARAM_STEPS[_bound_key(name)]
