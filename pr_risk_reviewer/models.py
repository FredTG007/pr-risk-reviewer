"""Core data structures shared across the miner, scorer, hill-climber and dashboard.

Everything here is plain stdlib ``dataclasses`` so results serialise cleanly to JSON
and the package keeps zero third-party runtime dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

#: Ordered list of semantic clusters (most to least critical by default).
DOMAINS: tuple[str, ...] = (
    "auth_security",
    "schema_migrations",
    "sql_data",
    "state_concurrency",
    "api_contracts",
    "infra_ci",
    "ui_frontend",
    "tests_docs",
    "mechanical_refactor",
)

#: Explainable per-hunk risk signals, each normalised into ``[0, 1]``.
SIGNALS: tuple[str, ...] = (
    "criticality",     # domain criticality (looked up from the RuleSet's domain weights)
    "centrality",      # fan-in / transitive import dependents of the touched file
    "hotspot",         # historical bug-fix churn of the touched file (point-in-time)
    "complexity",      # branching / nesting delta of the hunk
    "error_handling",  # added / removed / swallowed error handling
    "coupling",        # cross-module spread, import-linked co-changes, missing co-change partners
    "test_gap",        # production change without a matching test change (or deleted assertions)
    "size",            # saturating size of the hunk
)

TIERS: tuple[str, ...] = ("MUST_REVIEW", "SPOT_CHECK", "AUTO_SAFE")


@dataclass(slots=True)
class DiffLine:
    """A single line inside a hunk. ``kind`` is one of ``+``, ``-`` or a space."""

    kind: str
    text: str
    old_no: int | None = None
    new_no: int | None = None


@dataclass(slots=True)
class Hunk:
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    section: str = ""
    lines: list[DiffLine] = field(default_factory=list)

    @property
    def added(self) -> list[str]:
        return [ln.text for ln in self.lines if ln.kind == "+"]

    @property
    def removed(self) -> list[str]:
        return [ln.text for ln in self.lines if ln.kind == "-"]

    @property
    def changed(self) -> int:
        return sum(1 for ln in self.lines if ln.kind in "+-")

    @property
    def header(self) -> str:
        head = f"@@ -{self.old_start},{self.old_count} +{self.new_start},{self.new_count} @@"
        return f"{head} {self.section}".rstrip()

    def removed_line_numbers(self) -> list[int]:
        return [ln.old_no for ln in self.lines if ln.kind == "-" and ln.old_no is not None]

    def covers_new_line(self, line_no: int) -> bool:
        """True if ``line_no`` (new-file coordinates) is an added line of this hunk."""
        return any(ln.kind == "+" and ln.new_no == line_no for ln in self.lines)


@dataclass(slots=True)
class FileDiff:
    old_path: str | None
    new_path: str | None
    status: str = "modified"  # added | deleted | modified | renamed | copied
    is_binary: bool = False
    similarity: int | None = None
    hunks: list[Hunk] = field(default_factory=list)

    @property
    def path(self) -> str:
        return self.new_path or self.old_path or ""

    @property
    def added_count(self) -> int:
        return sum(len(h.added) for h in self.hunks)

    @property
    def removed_count(self) -> int:
        return sum(len(h.removed) for h in self.hunks)

    def iter_hunks(self) -> Iterator[Hunk]:
        return iter(self.hunks)


@dataclass(slots=True)
class CommitInfo:
    sha: str
    parents: list[str]
    timestamp: int
    subject: str
    body: str = ""
    #: ``path -> (added, removed)``; ``None`` values denote binary files.
    numstat: dict[str, tuple[int | None, int | None]] = field(default_factory=dict)

    @property
    def short(self) -> str:
        return self.sha[:8]

    @property
    def message(self) -> str:
        return f"{self.subject}\n\n{self.body}".strip()

    @property
    def is_merge(self) -> bool:
        return len(self.parents) > 1
