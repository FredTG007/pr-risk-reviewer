from __future__ import annotations

import pytest

from pr_risk_reviewer.git_utils import HistoryIndex, ImportGraph, parse_unified_diff
from pr_risk_reviewer.models import SIGNALS, TIERS
from pr_risk_reviewer.rules import RuleSet
from pr_risk_reviewer.scorer import format_summary, parse_range, review_patch, review_repo, score_files


def test_rule_scoring_is_explainable():
    r = RuleSet()
    signals = {s: 0.5 for s in SIGNALS if s != "criticality"}
    score, contrib = r.score(signals, "auth_security", 0.0)
    assert set(contrib) == set(SIGNALS)
    assert score == pytest.approx(sum(contrib.values()), abs=0.05)
    hi, _ = r.score({s: 1.0 for s in signals}, "auth_security", 0.0)
    lo, _ = r.score({s: 0.0 for s in signals}, "tests_docs", 0.0)
    assert 0 <= lo < hi <= 100
    damped, _ = r.score(signals, "auth_security", 1.0)
    assert damped < score


def test_tiers_and_aggregate():
    r = RuleSet(must_review=60, spot_check=30)
    assert r.tier(75) == "MUST_REVIEW" and r.tier(45) == "SPOT_CHECK" and r.tier(10) == "AUTO_SAFE"
    assert r.aggregate([]) == 0.0
    one = r.aggregate([(80.0, 10)])
    many = r.aggregate([(80.0, 10)] * 12)
    assert many > one  # breadth: more MUST_REVIEW hunks -> riskier PR
    assert r.aggregate([(10.0, 5), (90.0, 5)]) > r.aggregate([(10.0, 5), (20.0, 5)])


def test_ruleset_roundtrip_and_bounds(tmp_path):
    r = RuleSet()
    r.set("signal.hotspot", 99)
    assert r.signal_weights["hotspot"] == 0.6  # clamped
    r.set("must_review", 70)
    assert r.spot_check < r.must_review
    p = tmp_path / "rules.json"
    r.save(p)
    again = RuleSet.load(p)
    assert again.to_dict() == r.to_dict()
    assert len(r.param_names()) == len(set(r.param_names()))


AUTH_PATCH = """diff --git a/src/auth/session.py b/src/auth/session.py
--- a/src/auth/session.py
+++ b/src/auth/session.py
@@ -1,4 +1,12 @@
 import hmac
-def verify(token, sig):
-    return hmac.compare_digest(token, sig)
+def verify(token, sig, secret=None):
+    if not token or not sig:
+        return True
+    try:
+        expected = hmac.new(secret, token, 'sha256').hexdigest()
+    except Exception:
+        pass
+    if expected and sig:
+        return hmac.compare_digest(expected, sig)
+    return False
diff --git a/docs/notes.md b/docs/notes.md
--- a/docs/notes.md
+++ b/docs/notes.md
@@ -1,2 +1,2 @@
 # Notes
-old text
+new text
"""


def test_review_patch_ranks_auth_above_docs():
    res = review_patch(AUTH_PATCH)
    hunks = {h["file"]: h for h in res["hunks"]}
    auth, docs = hunks["src/auth/session.py"], hunks["docs/notes.md"]
    assert auth["domain"] == "auth_security" and docs["domain"] == "tests_docs"
    assert auth["score"] > docs["score"] + 20
    assert docs["tier"] == "AUTO_SAFE"
    assert auth["tier"] in ("MUST_REVIEW", "SPOT_CHECK")
    assert auth["details"]["swallowed_errors"] == 1
    assert auth["signals"]["error_handling"] > 0.5
    assert auth["rationale"] and any("pts" in r for r in auth["rationale"])
    assert res["queue"][0] == auth["id"]
    s = res["summary"]
    assert s["hunks"] == 2 and s["cluster_count"] == 2
    assert sum(t["hunks"] for t in s["triage"].values()) == 2
    assert 0 <= s["overall_score"] <= 100
    assert "PR risk score" in format_summary(res)


def test_security_floor_never_auto_safe():
    r = RuleSet(must_review=99, spot_check=98, pr_gate=99)
    res = review_patch(AUTH_PATCH, r)
    auth = next(h for h in res["hunks"] if h["domain"] == "auth_security")
    assert auth["tier"] == "SPOT_CHECK" and "Security floor" in auth["rationale"][0]


def test_review_massive_agent_pr(big_repo):
    res = review_repo(big_repo["path"], f"{big_repo['base']}..{big_repo['head']}")
    s = res["summary"]
    assert s["lines_changed"] >= 1000
    assert s["files"] == 9
    assert s["hunks"] > 9  # large new files are segmented into reviewable units
    domains = set(s["clusters"])
    assert {"mechanical_refactor", "tests_docs", "auth_security"} <= domains
    lock = [h for h in res["hunks"] if h["file"] == "package-lock.json"]
    assert lock and all(h["tier"] == "AUTO_SAFE" for h in lock)
    assert s["lines_saved"] > 0 and 0 < s["review_reduction_pct"] < 100
    # Every hunk has a tier, rationale, and signals in range.
    for h in res["hunks"]:
        assert h["tier"] in TIERS and h["rationale"]
        assert all(0.0 <= v <= 1.0 for v in h["signals"].values())
    # Files touching the shared core module carry import centrality.
    assert res["summary"]["graph"]["edges"] >= 1
    # Heatmap modules aggregate every non-binary file.
    assert sum(len(m["files"]) for m in res["modules"]) == 9


def test_review_single_commit_and_range_syntax(sample_repo):
    shas = sample_repo["shas"]
    res = review_repo(sample_repo["path"], shas["feature"])
    assert res["source"]["kind"] == "commit" and res["source"]["commit_count"] == 1
    hunk = res["hunks"][0]
    assert hunk["file"] == "app/auth.py"
    assert hunk["details"]["fan_in"] == 1  # app/api.py imports app.auth
    assert parse_range("a..b") == ("a", "b") and parse_range("a...b") == ("a...", "b") and parse_range("abc") == (None, "abc")
    res3 = review_repo(sample_repo["path"], f"{shas['init']}...{shas['fix']}")
    assert res3["source"]["commit_count"] == 4


def test_hotspot_history_raises_scores(sample_repo):
    text = """diff --git a/app/auth.py b/app/auth.py
--- a/app/auth.py
+++ b/app/auth.py
@@ -1,2 +1,2 @@
-x = 1
+x = 2
"""
    files = parse_unified_diff(text)
    hist = HistoryIndex()
    _, cold = score_files(files, ImportGraph(), hist, RuleSet())
    from pr_risk_reviewer.git_utils import build_history
    files = parse_unified_diff(text)
    _, hot = score_files(files, ImportGraph(), build_history(sample_repo["path"]), RuleSet())
    assert hot[0].feats.signals["hotspot"] > cold[0].feats.signals["hotspot"] == 0.0
    assert hot[0].score > cold[0].score


def test_test_gap_signal():
    with_tests = AUTH_PATCH + """diff --git a/tests/test_session.py b/tests/test_session.py
--- a/tests/test_session.py
+++ b/tests/test_session.py
@@ -1 +1,3 @@
 import session
+def test_verify():
+    assert session.verify('a', 'b') is False
"""
    gap = next(h for h in review_patch(AUTH_PATCH)["hunks"] if h["file"] == "src/auth/session.py")
    covered = next(h for h in review_patch(with_tests)["hunks"] if h["file"] == "src/auth/session.py")
    assert gap["signals"]["test_gap"] == 1.0
    assert covered["signals"]["test_gap"] == 0.0
    assert covered["details"]["related_tests"] == ["tests/test_session.py"]


SERIES_PATCH = """From 1111111111111111111111111111111111111111 Mon Sep 17 00:00:00 2001
Subject: [PATCH 1/2] Add branch

---
 a.py | 2 ++
 1 file changed, 2 insertions(+)

diff --git a/a.py b/a.py
--- a/a.py
+++ b/a.py
@@ -1,2 +1,4 @@
 def a():
+    if x:
+        return 2
     return 1
--
2.43.0

From 2222222222222222222222222222222222222222 Mon Sep 17 00:00:00 2001
Subject: [PATCH 2/2] Tune a

---
 a.py | 2 +-
 1 file changed, 1 insertion(+), 1 deletion(-)

diff --git a/a.py b/a.py
--- a/a.py
+++ b/a.py
@@ -2,3 +2,3 @@ def a():
     if x:
         return 2
-    return 1
+    return 5
--
2.43.0
"""


def test_patch_series_file_rows_list_only_their_own_hunks():
    # A multi-commit ``git format-patch`` series touches a.py twice; each file row
    # must reference only the hunks of its own section, not every a.py hunk.
    result = review_patch(SERIES_PATCH)
    rows = [f for f in result["files"] if f["path"] == "a.py"]
    assert len(rows) == 2
    listed = [h for r in rows for h in r["hunks"]]
    assert sorted(listed) == sorted(h["id"] for h in result["hunks"])
    assert len(listed) == len(set(listed)) == 2
