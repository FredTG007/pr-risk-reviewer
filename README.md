# Agent PR Risk & Eval Hill-Climber

**Review the 5% of a 5,000-line agent PR that can actually hurt you, and prove your review rules work on your repo's own bug history.**

`pr-risk-reviewer` is a pure-Python (stdlib-only, Python 3.10+) tool that:

1. **`mine`**: scans a repo's history (strictly read-only) for bug-fix / revert commits, traces them back to the commits that *introduced* the bug (SZZ-style blame), adds right-censoring-aware clean control commits, and writes a regression benchmark `eval_suite.json`.
2. **`review`**: scores any diff, commit range, or raw 1,000+ line agent PR patch. Every hunk is clustered into one of 9 semantic domains and given an explainable 0–100 blast-radius score, then triaged as `MUST_REVIEW`, `SPOT_CHECK` or `AUTO_SAFE` with a concrete rationale.
3. **`hillclimb`**: tunes the rule weights and thresholds against the mined bugs (multi-restart coordinate ascent + simulated annealing, train/val split + k-fold CV, L2 pull to baseline) and writes `hillclimb_report.json` + `tuned_rules.json`.
4. **`report`**: renders a single-file, offline, Dark/Light **Review Workbench** (`review_dashboard.html`).

## Install & quick start

```bash
git clone https://github.com/FredTG007/pr-risk-reviewer.git
cd pr-risk-reviewer
pip install .                  # or: pip install -e ".[dev]"   (zero runtime dependencies)
pr-risk-reviewer pipeline --repo ../my-repo --range main~3..main --out-dir pr-risk-out
open pr-risk-out/review_dashboard.html          # ?theme=light / ?theme=dark also work
```

### Commands

```bash
# 1) Mine a benchmark (merge several repos with repeated --repo)
pr-risk-reviewer mine --repo ../app --repo ../warehouse --out eval_suite.json [--min-window auto|N] [--neg-ratio 2]

# 2) Hill-climb rule weights against it
pr-risk-reviewer hillclimb --suite eval_suite.json --out hillclimb_report.json --rules-out tuned_rules.json \
    [--iterations 60 --restarts 6 --folds 4 --val-frac 0.3 --reg 0.1 --load-penalty 0.2 --seed 7]

# 3) Review a range, a single commit, or a raw patch (stdin with --diff -)
pr-risk-reviewer review --repo ../app --range origin/main...feature --rules tuned_rules.json --out review_result.json
git format-patch -1 --stdout | pr-risk-reviewer review --diff - --fail-on-gate   # exit 2 if PR gate reached (CI)

# 4) Render the workbench
pr-risk-reviewer report --review review_result.json --hillclimb hillclimb_report.json --suite eval_suite.json --out review_dashboard.html
```

`python -m pr_risk_reviewer …` works identically.

## Architecture

```
pr_risk_reviewer/
  git_utils.py    read-only git allow-list wrapper (log/show/diff/blame/cat-file…; GIT_OPTIONAL_LOCKS=0),
                  unified-diff parser → FileDiff/Hunk (line numbers, renames, binaries, quoted paths),
                  import graph (Python, JS/TS incl. .js→.ts ESM, dbt ref()), point-in-time HistoryIndex
                  (churn, bug-fix hotspots, co-change partners), review-unit segmentation of huge new files
  clustering.py   9-domain rule engine (path + content evidence) and mechanical-change detector
                  (whitespace, import-only, comment-only, rename/type-annotation rewrites, lockfiles, data dumps)
  features.py     per-hunk signals in [0,1]: centrality, hotspot, complexity, error_handling, coupling, test_gap, size
  rules.py        RuleSet: linear explainable score, tiers, PR aggregation, parameter vector + bounds
  scorer.py       review(): score + triage + rationale; review_repo / review_patch
  miner.py        mine(): fix/revert detection, SZZ blame, censoring-aware negatives, point-in-time features
  hillclimber.py  evaluate() (case + hunk metrics, soft-F1 surrogate), optimize(), hillclimb() with split + CV
  dashboard.py    single-file HTML workbench (inline CSS/JS/SVG, embedded JSON, no network)
  cli.py          mine | review | hillclimb | report | pipeline
```

**Scoring model.** `hunk_score = 100 · Σ wₛ·signalₛ / Σ wₛ`, damped for mechanical changes. `criticality` is the domain's weight (`auth_security` 1.0 … `mechanical_refactor` 0.05). Every term is reported in points, so a rationale reads like *"Branching complexity +17 pts: +46 / −0 branch points, nesting +4"*. PR score = peak·w + top-k line-weighted mean·(1−w) + breadth bonus. Auth/security code is never `AUTO_SAFE` unless mechanical.

**Benchmark semantics.**
- *Positives*: `fix` / `revert` commits that touch code, plus `bug_inducing` commits whose lines a later fix changed (SZZ blame of removed lines, or of the surrounding context for pure insertions).
- *Negatives*: `clean` commits. With `--min-window auto`, a clean commit only counts if at least one fix landed after it; otherwise "never fixed" is unobservable and it is excluded (right-censoring).
- *Hunk labels*: blamed hunks are bugs; the surviving hunks of the same commit, and all hunks of clean commits, are clean.
- *No leakage*: hotspot and co-change features are computed from history strictly before each commit, and the import graph from the commit's parent.

**Hill-climb objective.** `0.7·(0.6·F1 + 0.4·softF1)_case + 0.3·(0.5·F1 + 0.5·softF1)_hunk − reg·‖θ−θ₀‖² − load_penalty·review_load`. The soft-F1 (sigmoid margin) surrogate lets the search cross the flat plateaus that hard F1 has on small suites. The validation split is only observed, never optimised. k-fold CV re-runs the entire search per fold.

## Benchmark results

Mined read-only from two local repositories (a TypeScript web app and a dbt project).

| | |
|---|---|
| Commits scanned | 63 (29 + 34, merges excluded) |
| Eval cases | **53**: 16 positives (6 fix, 10 SZZ bug-inducing) / 37 clean controls |
| Hunks | 1,010 (163 labelled bug hunks, 724 labelled clean) |
| Excluded | 9 right-censored recent "clean" commits, 1 docs-only "fix" |

| Rules · split | Precision | Recall | F1 | FPR | Hunk F1 |
|---|---|---|---|---|---|
| Baseline · train (37) | 0.73 | 0.73 | 0.73 | 0.12 | 0.26 |
| **Tuned · train** | **0.89** | 0.73 | **0.80** | **0.04** | **0.41** |
| Baseline · validation (16) | 0.67 | 0.40 | 0.50 | 0.09 | 0.07 |
| **Tuned · validation** | 0.67 | 0.40 | 0.50 | 0.09 | **0.24** |
| Baseline · all 53 | 0.71 | 0.63 | 0.67 | 0.11 | 0.18 |
| **Tuned · all 53** | **0.83** | 0.63 | **0.71** | **0.05** | **0.34** |
| 4-fold CV (whole search re-run per fold) | 0.71 → 0.73 | 0.63 → 0.50 | 0.67 → 0.59 | 0.11 → 0.08 | – |

**What this does and doesn't show.** Tuning cuts false positives (FPR 0.11 → 0.05) and roughly doubles hunk-level F1, so bug hunks rank above their neighbours within the same PR, and recall is unchanged. On held-out data, though, *case-level* F1 does **not** improve: validation is flat, and 4-fold CV drops 0.07 because one fold went from 0.75 to 0.40. With 16 positives the benchmark is too small to claim that the tuned weights generalise across commits. The tool reports this rather than hiding it, and the right move is to mine a longer history before trusting a tuned rule set over the baseline.

**Massive-PR review**: a 3-commit range in the TypeScript app (service adapters with PKCE auth, local-file library, playback routing): 57 files (9 binary), **+5,183 / −133 lines**, 112 review hunks across 8 clusters and 8 modules. Tuned rules: PR score 74 (HIGH, gated); 42 MUST_REVIEW / 45 SPOT_CHECK / 25 AUTO_SAFE hunks (506 lines safe to skip). Baseline rules: 13 / 59 / 40 hunks (1,571 lines safe to skip). The tuned rules are noticeably stricter on this range. These three commits are SZZ positives in the benchmark (they appear in its training data), so treat this review as a demo of triage, not as held-out evidence.

## Workbench

- **KPI header**: blast-radius gauge, triage line split, cluster count, held-out F1 lift (plus CV, hunk F1, precision).
- **Semantic diff clusters**: cluster chips, tier segmented control, full-text search (files, code, rationale); expandable hunks with syntax-coloured +/− diff, "why this tier" rationale, and signal-contribution bars.
- **Blast-radius heatmap**: squarified module→file treemap (area = changed lines, colour = risk, ▲ = churn hotspot) with hover tooltips; click a file to filter the cluster panel.
- **Triage queue**: prioritised MUST/SPOT checklist with persistent "Mark reviewed" (localStorage) and keyboard flow: `j`/`k` move, `x` mark, `Enter` open, `/` search, `t` theme.
- **Convergence**: F1 / precision / recall / hunk-F1 per iteration (train solid, validation dashed, restart markers, crosshair tooltip), top weight deltas, benchmark table, per-commit baseline vs tuned verdicts.

## Development

```bash
pip install -e ".[dev]"
python -m pytest -v                                                     # 61 tests
python3 scripts/verify_dashboard.py pr-risk-out/review_dashboard.html pr-risk-out  # Playwright: 0 errors + interactions + screenshots
```

Tests build throwaway git repos in `tmp_path`. They cover diff parsing edge cases, the read-only guard, the import graph, history and hotspots, SZZ labelling, censoring, the absence of leakage, clustering for every domain, mechanical detection, scoring math, the massive-PR review, hill-climb convergence and determinism, regularisation, HTML escaping and self-containment, and CLI end-to-end runs.

## License

MIT — see [LICENSE](LICENSE).
