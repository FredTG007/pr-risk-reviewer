from __future__ import annotations

import subprocess

from pr_risk_reviewer.miner import balance_negatives, classify_message, mine, mine_repo
from pr_risk_reviewer.models import CommitInfo, SIGNALS


def _snapshot(path):
    run = lambda *a: subprocess.run(["git", "-C", str(path), *a], capture_output=True, text=True, check=True).stdout
    files = sorted(p.relative_to(path).as_posix() for p in path.rglob("*") if ".git" not in p.parts)
    git_files = sorted(p.relative_to(path).as_posix() for p in (path / ".git").rglob("*") if p.is_file() and "index" != p.name)
    return run("rev-parse", "HEAD"), run("status", "--porcelain"), files, git_files


def test_classify_message():
    assert classify_message(CommitInfo("a" * 40, [], 0, "Revert \"Add cache\"", "This reverts commit abc1234."))[0] == "revert"
    kind, kws = classify_message(CommitInfo("b" * 40, [], 0, "Fix crash when queue is empty"))
    assert kind == "fix" and "fix" in kws
    assert classify_message(CommitInfo("c" * 40, [], 0, "Add test fixtures"))[0] is None


def test_mine_labels_fix_szz_revert_and_clean(sample_repo):
    shas = sample_repo["shas"]
    cases, stats = mine_repo(sample_repo["path"])
    by = {c["sha"]: c for c in cases}
    assert by[shas["fix"]]["kind"] == "fix" and by[shas["fix"]]["label"] == 1
    # SZZ: the commit that introduced the lines the fix changed is a positive.
    feat = by[shas["feature"]]
    assert feat["kind"] == "bug_inducing" and feat["label"] == 1
    assert shas["fix"][:10] in feat["fixed_by"]
    assert any(h["bug_hunk"] is True for h in feat["hunks"])
    assert by[shas["revert"]]["kind"] == "revert"
    assert by[shas["oops"]]["kind"] == "reverted"
    # Clean controls before the last fix are negatives; their hunks are labelled clean.
    for k in ("docs", "ui"):
        assert by[shas[k]]["kind"] == "clean" and by[shas[k]]["label"] == 0
        assert all(h["bug_hunk"] is False for h in by[shas[k]]["hunks"])
    # A clean commit after the last fix/revert is right-censored and excluded.
    assert shas["late"] not in by
    assert stats["skipped"].get("censored_recent_negative", 0) >= 1
    assert stats["message_fixes"] == 1 and stats["reverts"] == 1 and stats["szz_inducing"] >= 1
    for c in cases:
        for h in c["hunks"]:
            assert set(h["signals"]) == set(SIGNALS) - {"criticality"}


def test_mine_point_in_time_no_leakage(sample_repo):
    shas = sample_repo["shas"]
    cases, _ = mine_repo(sample_repo["path"])
    by = {c["sha"]: c for c in cases}
    # The fix commit itself must not see its own fix in the hotspot history:
    # before it, app/auth.py had 2 commits and 0 fixes.
    feat_hot = by[shas["feature"]]["hunks"][0]["signals"]["hotspot"]
    fix_hot = by[shas["fix"]]["hunks"][0]["signals"]["hotspot"]
    assert 0 < feat_hot < fix_hot
    assert fix_hot < 0.5  # only churn so far, no prior fix commits


def test_mine_is_strictly_read_only(sample_repo):
    before = _snapshot(sample_repo["path"])
    suite = mine([sample_repo["path"]])
    assert _snapshot(sample_repo["path"]) == before
    st = suite["stats"]
    assert st["positives"] >= 3 and st["negatives"] >= 2
    assert st["cases"] == st["positives"] + st["negatives"]
    assert st["bug_hunks"] >= 1
    assert suite["repos"][0]["name"] == "sample"


def test_min_window_integer_and_neg_ratio(sample_repo):
    suite = mine([sample_repo["path"]], min_window=0)
    assert any(c["sha"] == sample_repo["shas"]["late"] for c in suite["cases"])
    pos = [c for c in suite["cases"] if c["label"]]
    balanced = balance_negatives(suite["cases"], 0.5, seed=1)
    negs = [c for c in balanced if not c["label"]]
    assert len(negs) == max(1, round(len(pos) * 0.5))
    assert balance_negatives(suite["cases"], None, 1) == suite["cases"]


def test_mine_multiple_repos(sample_repo, big_repo):
    suite = mine([sample_repo["path"], big_repo["path"]])
    assert [r["name"] for r in suite["repos"]] == ["sample", "big"]
    assert {c["repo"] for c in suite["cases"]} >= {"sample"}


def test_auto_window_censors_all_negatives_when_repo_has_no_fixes(big_repo):
    # big_repo has no fix / revert commits, so no clean commit can be observed to
    # have "never been fixed": with min_window="auto" none may become a negative.
    cases, stats = mine_repo(big_repo["path"])
    assert [c for c in cases if c["kind"] == "clean"] == []
    assert stats["skipped"].get("censored_recent_negative", 0) == 2
    # An explicit integer window still opts back in.
    cases0, _ = mine_repo(big_repo["path"], min_window=0)
    assert {c["sha"] for c in cases0} == {big_repo["base"], big_repo["head"]}
