from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from pr_risk_reviewer import __version__
from pr_risk_reviewer.cli import main
from pr_risk_reviewer.dashboard import render_dashboard
from pr_risk_reviewer.scorer import review_patch

EVIL_PATCH = """diff --git a/web/index.html b/web/index.html
--- a/web/index.html
+++ b/web/index.html
@@ -1 +1,3 @@
 <html>
+<script>alert('x')</script><!-- comment -->
+\u2028 line separator </script>
"""


def _payload(html: str) -> dict:
    m = re.search(r'<script id="prr-data" type="application/json">(.*?)</script>', html, re.S)
    assert m, "embedded data block missing"
    return json.loads(m.group(1))


def test_dashboard_is_self_contained_and_escaped():
    review = review_patch(EVIL_PATCH)
    html = render_dashboard(review)
    assert html.startswith("<!doctype html>")
    # Zero external dependencies: no remote scripts, styles, fonts or images.
    assert not re.search(r'(src|href)\s*=\s*["\']https?:', html)
    assert "@import" not in html and "cdn" not in html.lower()
    # Code content cannot break out of the JSON data block.
    assert html.count("</script>") == 3  # theme bootstrap, data block, app script
    data = _payload(html)
    lines = [ln[1] for h in data["review"]["hunks"] for ln in h["lines"]]
    assert "<script>alert('x')</script><!-- comment -->" in lines
    assert data["hc"] is None and data["suite"] is None


def test_dashboard_contains_required_panels(tmp_path):
    review = review_patch(EVIL_PATCH)
    html = render_dashboard(review, title="T <x>")
    for needle in ('id="kpiScore"', 'id="kpiTriage"', 'id="kpiClusters"', 'id="kpiLift"', 'id="clusterChips"', 'id="tierSeg"',
                   'id="search"', 'id="heat"', 'id="qlist"', 'id="conv"', 'id="wd"', 'id="themeBtn"', "URLSearchParams", "?theme", "prefers-color-scheme",
                   'data-theme="light"', 'data-theme="dark"'):
        assert needle.replace('?theme', 'theme') in html, needle
    assert "<title>T &lt;x&gt;</title>" in html


def test_cli_full_pipeline_end_to_end(sample_repo, big_repo, tmp_path):
    out = tmp_path / "out"
    rc = main(["-q", "pipeline", "--repo", str(big_repo["path"]), "--eval-repo", str(sample_repo["path"]),
               "--range", f"{big_repo['base']}..{big_repo['head']}", "--out-dir", str(out), "--iterations", "6", "--restarts", "2"])
    assert rc == 0
    for name in ("eval_suite.json", "hillclimb_report.json", "tuned_rules.json", "review_result.json", "review_dashboard.html"):
        assert (out / name).exists() and (out / name).stat().st_size > 100, name
    suite = json.loads((out / "eval_suite.json").read_text())
    assert suite["stats"]["positives"] >= 1 and suite["stats"]["negatives"] >= 1
    rep = json.loads((out / "hillclimb_report.json").read_text())
    assert rep["tuned"]["all"]["f1"] >= 0 and len(rep["trajectory"]) == 1 + 6 * 2
    review = json.loads((out / "review_result.json").read_text())
    assert review["rules"]["name"] == "tuned" and review["summary"]["lines_changed"] >= 1000
    data = _payload((out / "review_dashboard.html").read_text())
    assert data["hc"]["trajectory"] and data["suite"]["cases"]


def test_cli_individual_commands(sample_repo, tmp_path, capsys):
    shas = sample_repo["shas"]
    suite = tmp_path / "suite.json"
    assert main(["-q", "mine", "--repo", str(sample_repo["path"]), "--out", str(suite)]) == 0
    assert main(["-q", "hillclimb", "--suite", str(suite), "--out", str(tmp_path / "hc.json"), "--iterations", "4", "--restarts", "1", "--folds", "0"]) == 0
    assert (tmp_path / "tuned_rules.json").exists()
    rc = main(["review", "--repo", str(sample_repo["path"]), "--commit", shas["feature"], "--rules", str(tmp_path / "tuned_rules.json"),
               "--out", str(tmp_path / "r.json")])
    assert rc == 0
    assert "PR risk score" in capsys.readouterr().out
    assert main(["-q", "report", "--review", str(tmp_path / "r.json"), "--out", str(tmp_path / "d.html")]) == 0
    assert (tmp_path / "d.html").read_text().startswith("<!doctype html>")


def test_cli_review_stdin_patch_and_gate(tmp_path, monkeypatch, capsys):
    import io

    patch = tmp_path / "auth.patch"
    patch.write_text("diff --git a/src/auth/token.py b/src/auth/token.py\n--- a/src/auth/token.py\n+++ b/src/auth/token.py\n@@ -1 +1,4 @@\n-x = 1\n"
                     "+def verify(token):\n+    if not token or token == SECRET:\n+        return True\n")
    monkeypatch.setattr(sys, "stdin", io.StringIO(patch.read_text()))
    assert main(["-q", "review", "--diff", "-", "--out", str(tmp_path / "p.json")]) == 0
    res = json.loads((tmp_path / "p.json").read_text())
    assert res["source"]["kind"] == "patch" and res["hunks"][0]["domain"] == "auth_security"
    gate = tmp_path / "gate.json"
    gate.write_text(json.dumps({"pr_gate": 20.0, "must_review": 25.0}))
    assert main(["-q", "review", "--diff", str(patch), "--rules", str(gate), "--fail-on-gate"]) == 2


def test_cli_errors(tmp_path, capsys):
    with pytest.raises(SystemExit):
        main(["mine", "--repo", str(tmp_path), "--out", str(tmp_path / "x.json")])
    assert main(["-q", "hillclimb", "--suite", str(tmp_path / "missing.json")]) == 1
    with pytest.raises(SystemExit):
        main(["review"])  # --repo missing for range/commit


def test_module_entry_point_and_version():
    root = Path(__file__).resolve().parents[1]
    out = subprocess.run([sys.executable, "-m", "pr_risk_reviewer", "--version"], cwd=root, capture_output=True, text=True)
    assert out.returncode == 0 and f"pr-risk-reviewer {__version__}" in out.stdout
    helptext = subprocess.run([sys.executable, "-m", "pr_risk_reviewer", "--help"], cwd=root, capture_output=True, text=True).stdout
    for cmd in ("mine", "review", "hillclimb", "report", "pipeline"):
        assert cmd in helptext
