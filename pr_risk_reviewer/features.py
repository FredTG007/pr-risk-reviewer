"""Extraction of explainable per-hunk risk signals.

This module is shared by the miner (which stores signals in ``eval_suite.json`` so
the hill-climber never needs the repository again) and the scorer (which scores a
live diff). All signals are normalised into ``[0, 1]``; the domain *criticality*
signal is applied later by the :class:`~pr_risk_reviewer.rules.RuleSet` because it
is itself a tunable weight.
"""

from __future__ import annotations

import math
import posixpath
from dataclasses import dataclass, field
from typing import Any

from .clustering import (
    DomainVerdict,
    branch_count,
    classify_hunk,
    error_count,
    is_doc_path,
    is_test_path,
    nesting_delta,
    swallowed_errors,
)
from .git_utils import HistoryIndex, ImportGraph, _python_module_index, extract_imports
from .models import FileDiff, Hunk


CODE_EXTS = (
    ".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".mts", ".sql", ".go", ".rb", ".java", ".kt", ".rs", ".c", ".cc",
    ".cpp", ".h", ".hpp", ".cs", ".php", ".swift", ".scala", ".sh", ".bash", ".vue", ".svelte", ".lua", ".dart",
)


def is_code_path(path: str) -> bool:
    """True for files whose control flow matters (prose, data and styles are excluded)."""
    return path.lower().endswith(CODE_EXTS) or posixpath.basename(path) in ("Dockerfile", "Makefile")


def module_of(path: str) -> str:
    """Logical module of a path: its first two directory levels (or ``(root)``)."""
    parts = path.split("/")
    if len(parts) == 1:
        return "(root)"
    if len(parts) == 2:
        return parts[0]
    return "/".join(parts[:2])


def _stem(path: str) -> str:
    base = posixpath.basename(path)
    for suf in (".test", ".spec", "_test", ".d"):
        base = base.replace(suf + ".", ".")
    if base.startswith("test_"):
        base = base[5:]
    return base.split(".")[0].lower()


def _sat(x: float, k: float) -> float:
    return 1.0 - math.exp(-max(0.0, x) / k)


@dataclass
class DiffContext:
    """Diff-wide context needed to compute cross-file signals."""

    files: list[FileDiff]
    graph: ImportGraph
    history: HistoryIndex
    changed: set[str] = field(default_factory=set)
    modules: set[str] = field(default_factory=set)
    tests: list[str] = field(default_factory=list)

    @classmethod
    def build(cls, files: list[FileDiff], graph: ImportGraph, history: HistoryIndex) -> "DiffContext":
        changed = {f.path for f in files if f.path}
        prod = [f.path for f in files if not f.is_binary and not is_test_path(f.path) and not is_doc_path(f.path)]
        ctx = cls(
            files=files,
            graph=graph,
            history=history,
            changed=changed,
            modules={module_of(p) for p in prod} or {module_of(p) for p in changed},
            tests=[f.path for f in files if is_test_path(f.path)],
        )
        ctx._overlay_imports()
        return ctx

    def _overlay_imports(self) -> None:
        """Add import edges introduced by the diff itself (new files, new imports)."""
        universe = set(self.graph.files) | {f.path for f in self.files if f.status != "deleted"}
        py_index = _python_module_index(universe)
        dbt = {posixpath.splitext(posixpath.basename(f))[0]: f for f in universe if f.endswith(".sql")}
        for f in self.files:
            if f.is_binary or f.status == "deleted":
                continue
            added = "\n".join(a for h in f.hunks for a in h.added)
            if not added:
                continue
            if f.path.endswith((".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".sql")):
                self.graph.files.add(f.path)
            for dep in extract_imports(f.path, added, universe, py_index, dbt):
                self.graph.add_edge(f.path, dep)

    def related_tests(self, path: str) -> list[str]:
        stem = _stem(path)
        out = []
        for t in self.tests:
            if t == path:
                continue
            if stem and (stem in _stem(t) or _stem(t) in stem and len(_stem(t)) > 3):
                out.append(t)
            elif path in self.graph.edges.get(t, ()):
                out.append(t)
        return out


@dataclass
class HunkFeatures:
    file: str
    domain: str
    domain_confidence: float
    path_domain: str
    evidence: list[str]
    mechanical: float
    mechanical_reason: str
    signals: dict[str, float]
    details: dict[str, Any]
    added: int
    removed: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "file": self.file,
            "domain": self.domain,
            "domain_confidence": self.domain_confidence,
            "path_domain": self.path_domain,
            "evidence": self.evidence,
            "mechanical": self.mechanical,
            "mechanical_reason": self.mechanical_reason,
            "signals": self.signals,
            "details": self.details,
            "added": self.added,
            "removed": self.removed,
        }


def _file_level(fd: FileDiff, ctx: DiffContext, cache: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if fd.path in cache:
        return cache[fd.path]
    path = fd.path
    graph = ctx.graph
    hist_path = path if path in ctx.history.files else (fd.old_path or path)
    hist = ctx.history.history(hist_path)
    dependents = graph.dependents(path) if path in graph.files or path in graph.reverse else set()
    others = ctx.changed - {path}
    linked = sorted(o for o in others if graph.linked(path, o))
    partners = ctx.history.partners(hist_path)
    missing = [p for p in partners if p not in ctx.changed]
    spread = _sat(len(ctx.modules) - 1, 4.0)
    coupling = 0.4 * spread + 0.35 * min(1.0, len(linked) / 4.0) + 0.25 * (len(missing) / len(partners) if partners else 0.0)
    test_file = is_test_path(path) or is_doc_path(path)
    rel = [] if test_file else ctx.related_tests(path)
    if test_file:
        test_gap = 0.0
    elif rel:
        test_gap = 0.0
    elif ctx.tests:
        test_gap = 0.45
    else:
        test_gap = 1.0
    info = {
        "centrality": round(graph.centrality(path), 4) if (dependents or graph.fan_in(path)) else 0.0,
        "hotspot": ctx.history.hotspot(hist_path),
        "coupling": round(min(1.0, coupling), 4),
        "test_gap": test_gap,
        "details": {
            "fan_in": graph.fan_in(path),
            "dependents": len(dependents),
            "prior_commits": hist.commits,
            "prior_fixes": hist.fix_commits,
            "prior_churn": hist.churn,
            "modules_in_diff": len(ctx.modules),
            "linked_files": linked[:6],
            "missing_partners": missing[:5],
            "related_tests": rel[:4],
            "status": fd.status,
        },
    }
    cache[fd.path] = info
    return info


def hunk_features(fd: FileDiff, hunk: Hunk, ctx: DiffContext, cache: dict[str, dict[str, Any]] | None = None) -> HunkFeatures:
    cache = cache if cache is not None else {}
    verdict: DomainVerdict = classify_hunk(fd, hunk)
    fl = _file_level(fd, ctx, cache)
    added, removed = hunk.added, hunk.removed
    if is_code_path(fd.path):
        b_add, b_rem = branch_count(added), branch_count(removed)
        e_add, e_rem = error_count(added), error_count(removed)
        swallowed = swallowed_errors(added)
        nest = nesting_delta(hunk)
    else:  # prose / data / styles: "if" in a sentence is not a branch
        b_add = b_rem = e_add = e_rem = swallowed = nest = 0
    complexity = _sat(b_add + 0.5 * b_rem + 0.8 * nest, 6.0)
    error_handling = _sat(1.5 * e_rem + 0.5 * e_add + 2.5 * swallowed, 3.0)
    size = _sat(len(added) + len(removed), 80.0)
    test_gap = fl["test_gap"]
    if is_test_path(fd.path):
        asserts_removed = sum(1 for r in removed if "assert" in r or "expect(" in r)
        asserts_added = sum(1 for a in added if "assert" in a or "expect(" in a)
        if asserts_removed > asserts_added:
            test_gap = 0.6  # deleting assertions weakens the safety net
    if verdict.mechanical >= 0.85:
        complexity *= 0.25
        error_handling *= 0.25
        test_gap = 0.0
    signals = {
        "centrality": fl["centrality"],
        "hotspot": fl["hotspot"],
        "complexity": round(complexity, 4),
        "error_handling": round(error_handling, 4),
        "coupling": fl["coupling"],
        "test_gap": round(test_gap, 4),
        "size": round(size, 4),
    }
    details = dict(fl["details"])
    details.update(
        branches_added=b_add,
        branches_removed=b_rem,
        errors_added=e_add,
        errors_removed=e_rem,
        swallowed_errors=swallowed,
        nesting_delta=nest,
    )
    return HunkFeatures(
        file=fd.path,
        domain=verdict.domain,
        domain_confidence=verdict.confidence,
        path_domain=verdict.path_domain,
        evidence=verdict.evidence,
        mechanical=round(verdict.mechanical, 3),
        mechanical_reason=verdict.mechanical_reason,
        signals=signals,
        details=details,
        added=len(added),
        removed=len(removed),
    )
