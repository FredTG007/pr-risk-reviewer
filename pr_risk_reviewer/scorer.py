"""Blast-radius risk scoring and human-review triage for (massive) diffs.

``review`` takes any unified diff — a single commit, a commit range, or a raw
1,000+ line agent PR patch — clusters every hunk into a semantic domain, scores it
0-100 with explainable signals, and classifies it into ``MUST_REVIEW``,
``SPOT_CHECK`` or ``AUTO_SAFE`` with a concrete rationale.
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import __version__
from .features import DiffContext, HunkFeatures, hunk_features, module_of
from .git_utils import (
    GitError,
    HistoryIndex,
    ImportGraph,
    build_history,
    build_import_graph,
    commit_diff_text,
    diff_stats,
    list_commits,
    parse_unified_diff,
    range_diff_text,
    repo_name,
    resolve_rev,
    run_git,
    segment_files,
)
from .models import DOMAINS, TIERS, FileDiff, Hunk
from .rules import RuleSet

# Re-export clustering for "scorer clusters hunks" discoverability.
from .clustering import classify_hunk  # noqa: F401  (public API)

MAX_LINES_PER_HUNK = 260
EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"

SIGNAL_LABELS = {
    "criticality": "Domain criticality",
    "centrality": "Import centrality",
    "hotspot": "Bug-churn hotspot",
    "complexity": "Branching complexity",
    "error_handling": "Error-handling delta",
    "coupling": "Cross-module coupling",
    "test_gap": "Test coverage gap",
    "size": "Hunk size",
}


def _signal_reason(sig: str, feats: HunkFeatures, value: float) -> str:
    d = feats.details
    if sig == "criticality":
        ev = ", ".join(e.split(":", 1)[1] for e in feats.evidence if e.startswith("kw:"))[:80]
        return f"{feats.domain} domain" + (f" ({ev})" if ev else "")
    if sig == "centrality":
        return f"imported by {d.get('fan_in', 0)} files, {d.get('dependents', 0)} transitive dependents"
    if sig == "hotspot":
        return f"{d.get('prior_fixes', 0)} prior bug-fix commits / {d.get('prior_commits', 0)} commits touched this file"
    if sig == "complexity":
        return f"+{d.get('branches_added', 0)} / -{d.get('branches_removed', 0)} branch points, nesting +{d.get('nesting_delta', 0)}"
    if sig == "error_handling":
        s = f"+{d.get('errors_added', 0)} / -{d.get('errors_removed', 0)} error-handling constructs"
        if d.get("swallowed_errors"):
            s += f", {d['swallowed_errors']} swallowed exception(s)"
        return s
    if sig == "coupling":
        parts = [f"diff spans {d.get('modules_in_diff', 0)} modules"]
        if d.get("linked_files"):
            parts.append(f"import-linked to {len(d['linked_files'])} changed file(s)")
        if d.get("missing_partners"):
            parts.append(f"usual co-change partner {d['missing_partners'][0]} untouched")
        return ", ".join(parts)
    if sig == "test_gap":
        if value >= 0.99:
            return "no test changes anywhere in this diff"
        if value >= 0.55:
            return "assertions removed from tests"
        return "tests changed, but none target this file"
    if sig == "size":
        return f"{feats.added + feats.removed} changed lines"
    return ""


def build_rationale(feats: HunkFeatures, contributions: dict[str, float], score: float, tier: str, rules: RuleSet, floored: bool) -> list[str]:
    out: list[str] = []
    if tier == "MUST_REVIEW":
        out.append(f"Score {score:.0f} ≥ MUST_REVIEW threshold {rules.must_review:.0f}")
    elif tier == "SPOT_CHECK":
        out.append(
            "Security floor: auth/security code is never auto-approved" if floored
            else f"Score {score:.0f} in SPOT_CHECK band [{rules.spot_check:.0f}, {rules.must_review:.0f})"
        )
    else:
        out.append(f"Score {score:.0f} < {rules.spot_check:.0f}: safe to skim")
    if feats.mechanical >= 0.5 and feats.mechanical_reason:
        out.append(f"Mechanical change ({feats.mechanical_reason}), dampened ×{1 - rules.mechanical_damping * feats.mechanical:.2f}")
    top = sorted(contributions.items(), key=lambda kv: -kv[1])
    for sig, pts in top[:3]:
        if pts < 1.0:
            continue
        val = feats.signals.get(sig, rules.domain_weights.get(feats.domain, 0.0))
        out.append(f"{SIGNAL_LABELS[sig]} +{pts:.1f} pts — {_signal_reason(sig, feats, val)}")
    return out


@dataclass
class ScoredHunk:
    id: str
    file: str
    hunk: Hunk
    feats: HunkFeatures
    score: float
    tier: str
    contributions: dict[str, float]
    rationale: list[str]


def score_files(files: list[FileDiff], graph: ImportGraph, history: HistoryIndex, rules: RuleSet) -> tuple[DiffContext, list[ScoredHunk]]:
    ctx = DiffContext.build(files, graph, history)
    cache: dict[str, dict[str, Any]] = {}
    scored: list[ScoredHunk] = []
    n = 0
    for fd in files:
        if fd.is_binary:
            continue
        for h in fd.hunks:
            if not h.changed:
                continue
            n += 1
            feats = hunk_features(fd, h, ctx, cache)
            score, contrib = rules.score(feats.signals, feats.domain, feats.mechanical)
            tier = rules.tier(score)
            floored = False
            if tier == "AUTO_SAFE" and feats.domain == "auth_security" and feats.mechanical < 0.85 and h.changed >= 3:
                tier, floored = "SPOT_CHECK", True
            rationale = build_rationale(feats, contrib, score, tier, rules, floored)
            scored.append(ScoredHunk(f"H{n:04d}", fd.path, h, feats, score, tier, contrib, rationale))
    return ctx, scored


def _risk_level(score: float, rules: RuleSet) -> str:
    if score >= max(75.0, rules.pr_gate + 15):
        return "CRITICAL"
    if score >= rules.pr_gate:
        return "HIGH"
    if score >= rules.spot_check:
        return "MODERATE"
    return "LOW"


def build_result(
    files: list[FileDiff],
    scored: list[ScoredHunk],
    ctx: DiffContext,
    rules: RuleSet,
    source: dict[str, Any],
) -> dict[str, Any]:
    stats = diff_stats(files)
    pr_score = rules.aggregate([(s.score, s.hunk.changed) for s in scored])
    triage = {t: {"hunks": 0, "lines": 0} for t in TIERS}
    for s in scored:
        triage[s.tier]["hunks"] += 1
        triage[s.tier]["lines"] += s.hunk.changed
    total_lines = sum(s.hunk.changed for s in scored) or 1
    clusters: dict[str, dict[str, Any]] = {}
    for d in DOMAINS:
        hs = [s for s in scored if s.feats.domain == d]
        if not hs:
            continue
        clusters[d] = {
            "hunks": len(hs),
            "lines": sum(s.hunk.changed for s in hs),
            "files": len({s.file for s in hs}),
            "max_score": max(s.score for s in hs),
            "mean_score": round(sum(s.score for s in hs) / len(hs), 2),
            "must_review": sum(1 for s in hs if s.tier == "MUST_REVIEW"),
        }
    # Key by hunk identity, not path: a ``git format-patch`` series can contain several
    # sections for the same path, and each file row must list only its own hunks.
    by_hunk: dict[int, ScoredHunk] = {id(s.hunk): s for s in scored}
    file_rows: list[dict[str, Any]] = []
    for fd in files:
        hs = [by_hunk[id(h)] for h in fd.hunks if id(h) in by_hunk]
        if hs:
            dom_lines: dict[str, int] = defaultdict(int)
            for s in hs:
                dom_lines[s.feats.domain] += s.hunk.changed
            domain = max(dom_lines, key=lambda d: dom_lines[d])
            d0 = hs[0].feats.details
            sig0 = hs[0].feats.signals
        else:
            domain, d0, sig0 = ("mechanical_refactor" if fd.is_binary else "tests_docs"), {}, {}
        file_rows.append(
            {
                "path": fd.path,
                "old_path": fd.old_path,
                "status": fd.status,
                "binary": fd.is_binary,
                "module": module_of(fd.path),
                "added": fd.added_count,
                "removed": fd.removed_count,
                "hunks": [s.id for s in hs],
                "score": rules.aggregate([(s.score, s.hunk.changed) for s in hs]) if hs else 0.0,
                "max_tier": min((s.tier for s in hs), key=TIERS.index) if hs else "AUTO_SAFE",
                "domain": domain,
                "hotspot": sig0.get("hotspot", 0.0),
                "centrality": sig0.get("centrality", 0.0),
                "fan_in": d0.get("fan_in", 0),
                "dependents": d0.get("dependents", 0),
                "prior_fixes": d0.get("prior_fixes", 0),
                "prior_commits": d0.get("prior_commits", 0),
            }
        )
    file_rows.sort(key=lambda r: -r["score"])
    modules: dict[str, dict[str, Any]] = {}
    for r in file_rows:
        if r["binary"] and not r["hunks"]:
            continue
        m = modules.setdefault(r["module"], {"module": r["module"], "files": [], "lines": 0, "score": 0.0, "hotspot": 0.0})
        m["files"].append(r["path"])
        m["lines"] += r["added"] + r["removed"]
        m["score"] = max(m["score"], r["score"])
        m["hotspot"] = max(m["hotspot"], r["hotspot"])
    hunk_rows: list[dict[str, Any]] = []
    for s in scored:
        lines = s.hunk.lines
        hunk_rows.append(
            {
                "id": s.id,
                "file": s.file,
                "module": module_of(s.file),
                "header": s.hunk.header,
                "old_start": s.hunk.old_start,
                "new_start": s.hunk.new_start,
                "added": s.feats.added,
                "removed": s.feats.removed,
                "domain": s.feats.domain,
                "path_domain": s.feats.path_domain,
                "domain_confidence": s.feats.domain_confidence,
                "evidence": s.feats.evidence,
                "mechanical": s.feats.mechanical,
                "mechanical_reason": s.feats.mechanical_reason,
                "signals": s.feats.signals,
                "details": s.feats.details,
                "contributions": s.contributions,
                "score": s.score,
                "tier": s.tier,
                "rationale": s.rationale,
                "lines": [[ln.kind, ln.text[:400], ln.old_no, ln.new_no] for ln in lines[:MAX_LINES_PER_HUNK]],
                "truncated": max(0, len(lines) - MAX_LINES_PER_HUNK),
            }
        )
    queue = [s.id for s in sorted(scored, key=lambda s: (TIERS.index(s.tier), -s.score)) if s.tier != "AUTO_SAFE"]
    return {
        "schema_version": 1,
        "tool": {"name": "pr-risk-reviewer", "version": __version__},
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": source,
        "rules": {"name": rules.name, "must_review": rules.must_review, "spot_check": rules.spot_check, "pr_gate": rules.pr_gate},
        "summary": {
            "overall_score": pr_score,
            "risk_level": _risk_level(pr_score, rules),
            "gated": pr_score >= rules.pr_gate,
            "files": stats["files"],
            "text_files": stats["text_files"],
            "binary_files": stats["binary_files"],
            "hunks": len(scored),
            "lines_added": stats["added"],
            "lines_removed": stats["removed"],
            "lines_changed": stats["changed"],
            "triage": triage,
            "lines_saved": triage["AUTO_SAFE"]["lines"],
            "review_reduction_pct": round(100.0 * triage["AUTO_SAFE"]["lines"] / total_lines, 1),
            "must_review_line_pct": round(100.0 * triage["MUST_REVIEW"]["lines"] / total_lines, 1),
            "clusters": clusters,
            "cluster_count": len(clusters),
            "modules": len(modules),
            "graph": ctx.graph.to_dict(),
        },
        "files": file_rows,
        "modules": sorted(modules.values(), key=lambda m: -m["score"]),
        "hunks": hunk_rows,
        "queue": queue,
    }


# --------------------------------------------------------------------------------------
# Entry points
# --------------------------------------------------------------------------------------

def parse_range(spec: str) -> tuple[str | None, str]:
    if "..." in spec:
        a, b = spec.split("...", 1)
        return (a or "HEAD") + "...", b or "HEAD"
    if ".." in spec:
        a, b = spec.split("..", 1)
        return a or "HEAD", b or "HEAD"
    return None, spec


def review_repo(repo: str | Path, spec: str, rules: RuleSet | None = None) -> dict[str, Any]:
    """Review a commit (``abc123``) or range (``A..B`` / ``A...B``) in a local repo, read-only."""
    rules = rules or RuleSet()
    base, head = parse_range(spec)
    head_sha = resolve_rev(repo, head)
    if base is None:
        commit = list_commits(repo, head_sha, max_count=1, with_numstat=False, include_merges=True)[0]
        base_sha = commit.parents[0] if commit.parents else None
        text = commit_diff_text(repo, head_sha)
    else:
        if base.endswith("..."):
            base_sha = run_git(repo, "merge-base", base[:-3], head_sha).strip()
        else:
            base_sha = resolve_rev(repo, base)
        text = range_diff_text(repo, base_sha, head_sha)
    files = segment_files(parse_unified_diff(text))
    graph = build_import_graph(repo, base_sha) if base_sha else ImportGraph()
    history = build_history(repo, base_sha) if base_sha else HistoryIndex()
    commits = []
    if base_sha:
        try:
            commits = list_commits(repo, f"{base_sha}..{head_sha}", with_numstat=False)
        except GitError:
            commits = []
    else:
        commits = list_commits(repo, head_sha, max_count=1, with_numstat=False)
    ctx, scored = score_files(files, graph, history, rules)
    source = {
        "kind": "range" if base is not None else "commit",
        "repo": repo_name(repo),
        "spec": spec,
        "base": base_sha or EMPTY_TREE,
        "head": head_sha,
        "commits": [{"sha": c.sha[:10], "subject": c.subject[:160], "timestamp": c.timestamp} for c in commits[:200]],
        "commit_count": len(commits),
        "history_commits": history.commits_seen,
    }
    return build_result(files, scored, ctx, rules, source)


def review_patch(text: str, rules: RuleSet | None = None, repo: str | Path | None = None, name: str = "patch") -> dict[str, Any]:
    """Review a raw unified diff (e.g. an agent PR exported with ``git format-patch``)."""
    rules = rules or RuleSet()
    files = segment_files(parse_unified_diff(text))
    graph = build_import_graph(repo, "HEAD") if repo else ImportGraph()
    history = build_history(repo, "HEAD") if repo else HistoryIndex()
    ctx, scored = score_files(files, graph, history, rules)
    source = {"kind": "patch", "repo": repo_name(repo) if repo else None, "spec": name, "commits": [], "commit_count": 0,
              "history_commits": history.commits_seen}
    return build_result(files, scored, ctx, rules, source)


def format_summary(result: dict[str, Any], top: int = 10) -> str:
    s = result["summary"]
    t = s["triage"]
    lines = [
        f"PR risk score: {s['overall_score']:.1f}/100  [{s['risk_level']}]{'  (gated: senior review required)' if s['gated'] else ''}",
        f"Diff: {s['files']} files ({s['binary_files']} binary), {s['hunks']} hunks, +{s['lines_added']} / -{s['lines_removed']} lines",
        f"Triage: MUST_REVIEW {t['MUST_REVIEW']['hunks']} hunks ({t['MUST_REVIEW']['lines']} lines) | "
        f"SPOT_CHECK {t['SPOT_CHECK']['hunks']} ({t['SPOT_CHECK']['lines']}) | AUTO_SAFE {t['AUTO_SAFE']['hunks']} ({t['AUTO_SAFE']['lines']})",
        f"Human review load reduced by {s['review_reduction_pct']}% of changed lines",
        "Clusters: " + ", ".join(f"{d}={c['hunks']}" for d, c in s["clusters"].items()),
        "",
        "Top hunks:",
    ]
    hunks = sorted(result["hunks"], key=lambda h: -h["score"])[:top]
    for h in hunks:
        lines.append(f"  {h['score']:5.1f} {h['tier']:<11} {h['domain']:<19} {h['file']}:{h['new_start']}")
        if h["rationale"]:
            lines.append(f"        ↳ {h['rationale'][1] if len(h['rationale']) > 1 else h['rationale'][0]}")
    return "\n".join(lines)
