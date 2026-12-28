# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-28

Initial public release.

### Added

- `mine`: read-only scan of a repository's history for bug-fix and revert commits, SZZ-style blame back to the bug-inducing commits, right-censoring-aware clean control commits, written out as an `eval_suite.json` regression benchmark. Several repositories can be merged with repeated `--repo`.
- `review`: scores a commit range, a single commit, or a raw patch (including stdin via `--diff -`). Each hunk is clustered into one of 9 semantic domains, given an explainable 0–100 blast-radius score, and triaged as `MUST_REVIEW`, `SPOT_CHECK` or `AUTO_SAFE` with a rationale. `--fail-on-gate` exits with code 2 for CI gating.
- `hillclimb`: tunes rule weights and thresholds against the mined benchmark (multi-restart coordinate ascent plus simulated annealing, train/validation split, k-fold CV, L2 pull to baseline) and writes `hillclimb_report.json` and `tuned_rules.json`.
- `report`: single-file, offline Review Workbench (`review_dashboard.html`) in dark and light themes, with semantic diff clusters, a blast-radius heatmap, a triage queue with keyboard navigation, and convergence charts.
- `pipeline`: runs the full flow in one command.
- Mechanical-change detection (whitespace, import-only, comment-only, renames, lockfiles, data dumps) to damp the scores of low-risk churn.
- No leakage in features: hotspot and co-change features use only history before each commit.
- Pure standard library, with no runtime dependencies. Supports Python 3.10+. `python -m pr_risk_reviewer` works the same as the CLI.

[0.1.0]: https://github.com/FredTG007/pr-risk-reviewer/releases/tag/v0.1.0
