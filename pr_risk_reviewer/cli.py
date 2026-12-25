"""Command-line interface: ``pr-risk-reviewer {mine,hillclimb,review,report,pipeline}``."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from . import __version__
from .git_utils import GitError, is_git_repo


def _log(args: argparse.Namespace, msg: str) -> None:
    if not getattr(args, "quiet", False):
        print(msg, file=sys.stderr, flush=True)


def _write_json(path: str | Path, data: Any) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return p


def _read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _check_repo(repo: str) -> None:
    if not is_git_repo(repo):
        raise SystemExit(f"error: {repo!r} is not a git repository")


def _min_window(v: str) -> int | str:
    return "auto" if v == "auto" else int(v)


# --------------------------------------------------------------------------------------
# Sub-commands
# --------------------------------------------------------------------------------------

def cmd_mine(args: argparse.Namespace) -> int:
    from .miner import mine

    for r in args.repo:
        _check_repo(r)
    t0 = time.time()
    suite = mine(args.repo, rev=args.rev, max_commits=args.max_commits, min_window=args.min_window, neg_ratio=args.neg_ratio,
                 seed=args.seed, progress=(lambda m: _log(args, m)) if args.verbose else None)
    out = _write_json(args.out, suite)
    st = suite["stats"]
    _log(args, f"mined {st['cases']} cases ({st['positives']} positive: {st['by_kind']}, {st['negatives']} clean controls), "
               f"{st['hunks']} hunks, {st['bug_hunks']} labelled bug hunks in {time.time() - t0:.1f}s -> {out}")
    return 0


def cmd_hillclimb(args: argparse.Namespace) -> int:
    from .hillclimber import hillclimb
    from .rules import RuleSet

    suite = _read_json(args.suite)
    base = RuleSet.load(args.base_rules) if args.base_rules else RuleSet()
    tuned, report = hillclimb(suite, base, iterations=args.iterations, restarts=args.restarts, seed=args.seed, val_frac=args.val_frac,
                              folds=args.folds, reg=args.reg, load_penalty=args.load_penalty, progress=lambda m: _log(args, m))
    _write_json(args.out, report)
    rules_out = Path(args.rules_out) if args.rules_out else Path(args.out).with_name("tuned_rules.json")
    rules_out.parent.mkdir(parents=True, exist_ok=True)
    tuned.save(rules_out)
    b, t = report["baseline"], report["tuned"]
    _log(args, "            precision  recall    F1     FPR   hunk-F1")
    for name, m in (("baseline/val", b["val"]), ("tuned/val", t["val"]), ("baseline/all", b["all"]), ("tuned/all", t["all"])):
        _log(args, f"{name:<12} {m['precision']:8.3f} {m['recall']:7.3f} {m['f1']:6.3f} {m['fpr']:6.3f} {m['hunk_f1']:8.3f}")
    if report.get("cv"):
        _log(args, f"{report['cv']['folds']}-fold CV F1: {report['cv']['baseline']['f1']:.3f} -> {report['cv']['tuned']['f1']:.3f}")
    _log(args, f"report -> {args.out}\ntuned rules -> {rules_out}")
    return 0


def _load_rules(path: str | None):
    from .rules import RuleSet

    if not path:
        return RuleSet()
    return RuleSet.load(path)


def cmd_review(args: argparse.Namespace) -> int:
    from .scorer import format_summary, review_patch, review_repo

    rules = _load_rules(args.rules)
    if args.diff:
        text = sys.stdin.read() if args.diff == "-" else Path(args.diff).read_text(encoding="utf-8", errors="replace")
        if args.repo:
            _check_repo(args.repo)
        result = review_patch(text, rules, repo=args.repo, name=args.diff)
    else:
        if not args.repo:
            raise SystemExit("error: --repo is required with --range/--commit")
        _check_repo(args.repo)
        spec = args.range or args.commit or "HEAD"
        result = review_repo(args.repo, spec, rules)
    if args.out:
        _write_json(args.out, result)
    if not args.quiet:
        print(format_summary(result, top=args.top))
        if args.out:
            print(f"\nreview -> {args.out}")
    if args.fail_on_gate and result["summary"]["gated"]:
        return 2
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from .dashboard import write_dashboard

    review = _read_json(args.review)
    hc = _read_json(args.hillclimb) if args.hillclimb else None
    suite = _read_json(args.suite) if args.suite else None
    out = write_dashboard(args.out, review, hc, suite, title=args.title)
    _log(args, f"dashboard -> {out} ({out.stat().st_size / 1024:.0f} KiB)")
    return 0


def cmd_pipeline(args: argparse.Namespace) -> int:
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    eval_repos = [args.repo] + list(args.eval_repo or [])
    common = ["--quiet"] if args.quiet else []
    steps: list[list[str]] = [
        ["mine", *sum((["--repo", r] for r in eval_repos), []), "--out", str(out / "eval_suite.json"), "--max-commits", str(args.max_commits)],
        ["hillclimb", "--suite", str(out / "eval_suite.json"), "--out", str(out / "hillclimb_report.json"),
         "--rules-out", str(out / "tuned_rules.json"), "--iterations", str(args.iterations), "--restarts", str(args.restarts),
         "--seed", str(args.seed)],
        ["review", "--repo", args.repo, "--range", args.range, "--rules", str(out / "tuned_rules.json"),
         "--out", str(out / "review_result.json")],
        ["report", "--review", str(out / "review_result.json"), "--hillclimb", str(out / "hillclimb_report.json"),
         "--suite", str(out / "eval_suite.json"), "--out", str(out / "review_dashboard.html")],
    ]
    for step in steps:
        _log(args, f"\n▶ pr-risk-reviewer {' '.join(step)}")
        rc = main(common + step)
        if rc not in (0, None):
            return rc
    _log(args, f"\npipeline complete -> {out}")
    return 0


# --------------------------------------------------------------------------------------
# Parser
# --------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pr-risk-reviewer",
        description="Mine bug history into evals, score massive agent PRs by blast radius, hill-climb review rules, render a workbench.",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("-q", "--quiet", action="store_true", help="suppress progress output")
    sub = p.add_subparsers(dest="command", required=True)

    m = sub.add_parser("mine", help="mine bug-fix / revert / bug-inducing and clean control commits into eval_suite.json")
    m.add_argument("--repo", action="append", required=True, help="local git repo (read-only); repeat to merge several repos")
    m.add_argument("--out", default="eval_suite.json")
    m.add_argument("--rev", default="HEAD")
    m.add_argument("--max-commits", type=int, default=400)
    m.add_argument("--min-window", type=_min_window, default="auto",
                   help="'auto' (default): clean commits count as negatives only if a fix landed after them; or an int commit window")
    m.add_argument("--neg-ratio", type=float, default=None, help="subsample clean controls to N per positive")
    m.add_argument("--seed", type=int, default=7)
    m.add_argument("-v", "--verbose", action="store_true")
    m.set_defaults(func=cmd_mine)

    h = sub.add_parser("hillclimb", help="tune RuleSet weights against eval_suite.json")
    h.add_argument("--suite", required=True)
    h.add_argument("--out", default="hillclimb_report.json")
    h.add_argument("--rules-out", default=None, help="tuned rules path (default: tuned_rules.json next to --out)")
    h.add_argument("--base-rules", default=None)
    h.add_argument("--iterations", type=int, default=60)
    h.add_argument("--restarts", type=int, default=6)
    h.add_argument("--folds", type=int, default=4)
    h.add_argument("--val-frac", type=float, default=0.3)
    h.add_argument("--reg", type=float, default=0.1, help="L2 pull towards the baseline rules")
    h.add_argument("--load-penalty", type=float, default=0.2, help="penalty per unit of MUST_REVIEW line share")
    h.add_argument("--seed", type=int, default=7)
    h.set_defaults(func=cmd_hillclimb)

    r = sub.add_parser("review", help="score a commit, range or raw diff and triage every hunk")
    r.add_argument("--repo", default=None)
    g = r.add_mutually_exclusive_group()
    g.add_argument("--range", default=None, help="A..B or A...B")
    g.add_argument("--commit", default=None)
    g.add_argument("--diff", default=None, help="unified diff file, or '-' for stdin")
    r.add_argument("--rules", default=None, help="RuleSet JSON (e.g. tuned_rules.json)")
    r.add_argument("--out", default=None)
    r.add_argument("--top", type=int, default=10)
    r.add_argument("--fail-on-gate", action="store_true", help="exit 2 if the PR score reaches the gate (for CI)")
    r.set_defaults(func=cmd_review)

    rp = sub.add_parser("report", help="render the single-file HTML review workbench")
    rp.add_argument("--review", required=True)
    rp.add_argument("--hillclimb", default=None)
    rp.add_argument("--suite", default=None)
    rp.add_argument("--out", default="review_dashboard.html")
    rp.add_argument("--title", default=None)
    rp.set_defaults(func=cmd_report)

    pl = sub.add_parser("pipeline", help="mine -> hillclimb -> review -> report in one go")
    pl.add_argument("--repo", required=True, help="repo to mine and review")
    pl.add_argument("--eval-repo", action="append", help="additional repos to mine into the eval suite")
    pl.add_argument("--range", required=True)
    pl.add_argument("--out-dir", default="pr-risk-out")
    pl.add_argument("--max-commits", type=int, default=400)
    pl.add_argument("--iterations", type=int, default=60)
    pl.add_argument("--restarts", type=int, default=6)
    pl.add_argument("--seed", type=int, default=7)
    pl.set_defaults(func=cmd_pipeline)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except GitError as e:
        print(f"git error: {e}", file=sys.stderr)
        return 1
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
