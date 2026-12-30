"""Mine a repository's history (read-only) into a regression eval benchmark.

Positive cases
    * ``fix`` / ``revert`` commits, detected from commit messages;
    * ``bug_inducing`` commits, found with an SZZ-style blame of the lines each fix
      removed (or, for pure additions, the lines it inserted next to);
    * ``reverted`` commits named by ``This reverts commit <sha>``.

Negative controls
    * ``clean`` commits that are none of the above and whose changes were never
      blamed by a later fix (optionally only commits old enough to have had the
      chance, see ``min_window``). With ``min_window="auto"`` (default) a clean
      commit only counts as a negative if at least one fix commit landed *after*
      it — otherwise "never fixed" is unobservable (right-censored) and the commit
      is left out instead of silently polluting the negatives.

Every hunk of every case is stored with its *point-in-time* signals (history and
import graph as of the commit's parent), so the hill-climber can re-score cases
under any RuleSet without touching the repo and without label leakage.
"""

from __future__ import annotations

import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from . import __version__
from .clustering import is_doc_path, is_test_path
from .features import DiffContext, hunk_features, module_of
from .git_utils import (
    FIX_PATTERN,
    REVERT_PATTERN,
    HistoryIndex,
    ImportGraph,
    blame_lines,
    build_import_graph,
    commit_diff_text,
    list_commits,
    parse_unified_diff,
    repo_name,
    resolve_rev,
    segment_files,
)
from .models import CommitInfo, FileDiff

_TRIVIAL_LINE = re.compile(r"^\s*([{}()\[\];,]|\)\s*;|}\s*\)?;?|\*/|/\*\*?|//.*|#.*|--.*|<!--.*|)\s*$")


def classify_message(commit: CommitInfo) -> tuple[str | None, list[str]]:
    """Return ``("revert"|"fix"|None, matched_keywords)`` from the commit message."""
    msg = commit.message
    if commit.subject.lower().startswith("revert") or REVERT_PATTERN.search(msg):
        return "revert", ["revert"]
    kws = sorted({m.group(0).lower() for m in FIX_PATTERN.finditer(msg)})
    if kws:
        return "fix", kws
    return None, []


def szz_blame(repo: str | Path, fix: CommitInfo, files: list[FileDiff], known: set[str]) -> dict[str, dict[str, set[int]]]:
    """SZZ: map ``inducing_sha -> {path_in_inducing_commit -> {line numbers}}`` for one fix commit."""
    if not fix.parents:
        return {}
    parent = fix.parents[0]
    out: dict[str, dict[str, set[int]]] = defaultdict(lambda: defaultdict(set))
    for fd in files:
        if fd.is_binary or fd.status == "added" or not fd.old_path:
            continue
        if is_doc_path(fd.old_path):
            continue
        targets: set[int] = set()
        for h in fd.hunks:
            removed = [ln for ln in h.lines if ln.kind == "-" and ln.old_no]
            meaningful = [ln.old_no for ln in removed if not _TRIVIAL_LINE.match(ln.text)]
            if meaningful:
                targets.update(n for n in meaningful if n is not None)
            elif h.added:
                # Pure insertion: blame the surrounding context (the code the fix had to patch around).
                ctx_before = [ln.old_no for ln in h.lines if ln.kind == " " and ln.old_no is not None]
                first_add = next((i for i, ln in enumerate(h.lines) if ln.kind == "+"), 0)
                near = [ln.old_no for ln in h.lines[max(0, first_add - 2) : first_add + 3] if ln.kind == " " and ln.old_no]
                targets.update(n for n in (near or ctx_before[:2]) if n is not None)
        if not targets:
            continue
        for bl in blame_lines(repo, parent, fd.old_path, targets):
            if bl.sha in known and bl.sha != fix.sha:
                out[bl.sha][bl.orig_path].add(bl.orig_line)
    return out


def _is_code_hunk_file(fd: FileDiff) -> bool:
    return not (fd.is_binary or is_doc_path(fd.path) or is_test_path(fd.path))


def mine_repo(
    repo: str | Path,
    *,
    rev: str = "HEAD",
    max_commits: int = 400,
    min_window: int | str = "auto",
    max_hunks_per_case: int = 600,
    progress: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Mine one repo. Returns ``(cases, repo_stats)``."""
    repo = str(Path(repo).resolve())
    head = resolve_rev(repo, rev)
    commits = list(reversed(list_commits(repo, head, max_count=max_commits, include_merges=False, with_numstat=True)))
    by_sha = {c.sha: c for c in commits}
    known = set(by_sha)
    order = {c.sha: i for i, c in enumerate(commits)}

    msg_kind: dict[str, tuple[str, list[str]]] = {}
    reverted: dict[str, str] = {}
    for c in commits:
        kind, kws = classify_message(c)
        if kind:
            msg_kind[c.sha] = (kind, kws)
        for m in REVERT_PATTERN.finditer(c.message):
            target = next((s for s in known if s.startswith(m.group(1))), None)
            if target:
                reverted[target] = c.sha

    fix_indices = [order[sha] for sha in msg_kind]
    if min_window == "auto":
        # No fix/revert at all => "never fixed" is unobservable for every commit: censor them all.
        last_fix_index = max(fix_indices, default=-1)
    else:
        last_fix_index = len(commits)
    window = 0 if min_window == "auto" else int(min_window)

    diffs: dict[str, list[FileDiff]] = {}

    def get_diff(sha: str) -> list[FileDiff]:
        if sha not in diffs:
            diffs[sha] = segment_files(parse_unified_diff(commit_diff_text(repo, sha)))
        return diffs[sha]

    # --- SZZ pass ---------------------------------------------------------------
    inducing: dict[str, dict[str, set[int]]] = defaultdict(lambda: defaultdict(set))
    fixed_by: dict[str, set[str]] = defaultdict(set)
    for sha, (kind, _kws) in msg_kind.items():
        blamed = szz_blame(repo, by_sha[sha], get_diff(sha), known)
        for ind, paths in blamed.items():
            fixed_by[ind].add(sha)
            for p, lines in paths.items():
                inducing[ind][p] |= lines

    # --- Feature pass (chronological, point-in-time history) ----------------------
    history = HistoryIndex()
    cases: list[dict[str, Any]] = []
    skipped = defaultdict(int)
    graph_cache: dict[str, ImportGraph] = {}
    n = len(commits)
    for i, c in enumerate(commits):
        if progress:
            progress(f"  [{repo_name(repo)}] {i + 1}/{n} {c.short} {c.subject[:60]}")
        files = get_diff(c.sha)
        text_hunks = sum(len(f.hunks) for f in files if not f.is_binary)
        reasons: list[str] = []
        if c.sha in msg_kind:
            kind = msg_kind[c.sha][0]
            reasons.append(f"message: {', '.join(msg_kind[c.sha][1])}")
        elif c.sha in reverted:
            kind = "reverted"
            reasons.append(f"reverted by {reverted[c.sha][:8]}")
        elif c.sha in inducing:
            kind = "bug_inducing"
        else:
            kind = "clean"
        if c.sha in inducing:
            reasons.append("SZZ: lines later changed by fix " + ", ".join(sorted(s[:8] for s in fixed_by[c.sha])))
        later = n - 1 - i
        if text_hunks == 0:
            skipped["binary_or_empty"] += 1
            history.add(c)
            continue
        if kind == "clean" and (later < window or i > last_fix_index):
            skipped["censored_recent_negative"] += 1
            history.add(c)
            continue
        if c.parents:
            parent = c.parents[0]
            if parent not in graph_cache:
                graph_cache.clear()
                graph_cache[parent] = build_import_graph(repo, parent)
            # Copy so that the diff overlay does not leak into the next case.
            g0 = graph_cache[parent]
            graph = ImportGraph(set(g0.files))
            for a, deps in g0.edges.items():
                for b in deps:
                    graph.add_edge(a, b)
        else:
            graph = ImportGraph()
        ctx = DiffContext.build(files, graph, history)
        cache: dict[str, dict[str, Any]] = {}
        hunks: list[dict[str, Any]] = []
        blamed_paths = inducing.get(c.sha, {})
        hid = 0
        for fd in files:
            if fd.is_binary:
                continue
            for h in fd.hunks:
                if not h.changed:
                    continue
                hid += 1
                feats = hunk_features(fd, h, ctx, cache)
                if kind in ("fix", "revert"):
                    bug = True if (_is_code_hunk_file(fd) and feats.mechanical < 0.85) else None
                elif kind == "clean":
                    bug = False
                else:  # bug_inducing / reverted
                    lines = blamed_paths.get(fd.path, set())
                    if kind == "reverted":
                        bug = True if _is_code_hunk_file(fd) else None
                    else:
                        # SZZ evidence cuts both ways: blamed lines are bugs, the rest of the
                        # same commit survived every later fix (within-PR negatives).
                        bug = any(h.covers_new_line(ln) for ln in lines)
                hunks.append(
                    {
                        "id": f"{c.short}:{hid}",
                        "file": fd.path,
                        "new_start": h.new_start,
                        "added": feats.added,
                        "removed": feats.removed,
                        "domain": feats.domain,
                        "mechanical": feats.mechanical,
                        "signals": feats.signals,
                        "bug_hunk": bug,
                    }
                )
        history.add(c)
        if not hunks:
            skipped["no_scorable_hunks"] += 1
            continue
        if kind in ("fix", "revert") and not any(h["bug_hunk"] for h in hunks):
            # A "fix" that only touches docs / binaries / generated files is not a code regression.
            skipped["non_code_fix"] += 1
            continue
        if len(hunks) > max_hunks_per_case:
            hunks.sort(key=lambda h: -(h["added"] + h["removed"]))
            hunks = hunks[:max_hunks_per_case]
        domains: dict[str, int] = defaultdict(int)
        for h in hunks:
            domains[h["domain"]] += 1
        cases.append(
            {
                "id": f"{repo_name(repo)}@{c.short}",
                "repo": repo_name(repo),
                "sha": c.sha,
                "short": c.short,
                "timestamp": c.timestamp,
                "subject": c.subject[:200],
                "kind": kind,
                "label": 0 if kind == "clean" else 1,
                "reasons": reasons,
                "fixed_by": sorted(s[:10] for s in fixed_by.get(c.sha, ())),
                "later_commits": later,
                "files_changed": len(files),
                "lines_added": sum(f.added_count for f in files),
                "lines_removed": sum(f.removed_count for f in files),
                "modules": sorted({module_of(f.path) for f in files})[:30],
                "domains": dict(domains),
                "hunks": hunks,
            }
        )
    stats = {
        "name": repo_name(repo),
        "head": head,
        "commits_scanned": n,
        "cases": len(cases),
        "message_fixes": sum(1 for k, _ in msg_kind.values() if k == "fix"),
        "reverts": sum(1 for k, _ in msg_kind.values() if k == "revert"),
        "szz_inducing": len(inducing),
        "skipped": dict(skipped),
    }
    return cases, stats


def balance_negatives(cases: list[dict[str, Any]], neg_ratio: float | None, seed: int) -> list[dict[str, Any]]:
    if not neg_ratio:
        return cases
    pos = [c for c in cases if c["label"]]
    neg = [c for c in cases if not c["label"]]
    keep = int(max(1, round(len(pos) * neg_ratio)))
    if len(neg) <= keep:
        return cases
    rng = random.Random(seed)
    chosen = set(id(c) for c in rng.sample(neg, keep))
    return [c for c in cases if c["label"] or id(c) in chosen]


def mine(
    repos: Iterable[str | Path],
    *,
    rev: str = "HEAD",
    max_commits: int = 400,
    min_window: int | str = "auto",
    neg_ratio: float | None = None,
    seed: int = 7,
    progress: Any = None,
) -> dict[str, Any]:
    """Mine one or more repositories into a single eval suite dict."""
    all_cases: list[dict[str, Any]] = []
    repo_stats: list[dict[str, Any]] = []
    for r in repos:
        cases, stats = mine_repo(r, rev=rev, max_commits=max_commits, min_window=min_window, progress=progress)
        all_cases.extend(cases)
        repo_stats.append(stats)
    all_cases = balance_negatives(all_cases, neg_ratio, seed)
    by_kind: dict[str, int] = defaultdict(int)
    for c in all_cases:
        by_kind[c["kind"]] += 1
    hunks = [h for c in all_cases for h in c["hunks"]]
    return {
        "schema_version": 1,
        "tool": {"name": "pr-risk-reviewer", "version": __version__},
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": {"rev": rev, "max_commits": max_commits, "min_window": min_window, "neg_ratio": neg_ratio, "seed": seed},
        "repos": repo_stats,
        "stats": {
            "cases": len(all_cases),
            "positives": sum(1 for c in all_cases if c["label"]),
            "negatives": sum(1 for c in all_cases if not c["label"]),
            "by_kind": dict(by_kind),
            "hunks": len(hunks),
            "bug_hunks": sum(1 for h in hunks if h["bug_hunk"] is True),
            "clean_hunks": sum(1 for h in hunks if h["bug_hunk"] is False),
            "lines": sum(c["lines_added"] + c["lines_removed"] for c in all_cases),
        },
        "cases": all_cases,
    }
