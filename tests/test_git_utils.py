from __future__ import annotations

import pytest

from pr_risk_reviewer.git_utils import (
    GitError,
    HistoryIndex,
    blame_lines,
    build_history,
    build_import_graph,
    commit_diff_text,
    diff_stats,
    is_fix_message,
    list_commits,
    normalize_numstat_path,
    parse_unified_diff,
    run_git,
    segment_hunk,
)
from pr_risk_reviewer.models import CommitInfo, DiffLine, Hunk

GIT_DIFF = """diff --git a/src/app.py b/src/app.py
index 1111111..2222222 100644
--- a/src/app.py
+++ b/src/app.py
@@ -1,4 +1,5 @@ def main():
 import os
-x = 1
+x = 2
+y = 3
 print(x)
 print(os)
@@ -10,2 +11,2 @@ class Foo:
-    a = 1
+    a = 10
     b = 2
diff --git a/new.txt b/new.txt
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/new.txt
@@ -0,0 +1,2 @@
+hello
+world
\\ No newline at end of file
diff --git a/gone.py b/gone.py
deleted file mode 100644
index 4444444..0000000
--- a/gone.py
+++ /dev/null
@@ -1 +0,0 @@
-print('bye')
diff --git a/old/name.py b/new/name.py
similarity index 90%
rename from old/name.py
rename to new/name.py
index 5555555..6666666 100644
--- a/old/name.py
+++ b/new/name.py
@@ -1 +1 @@
-a = 1
+a = 2
diff --git a/img.png b/img.png
new file mode 100644
index 0000000..7777777
Binary files /dev/null and b/img.png differ
diff --git "a/sp\\303\\251c ial.txt" "b/sp\\303\\251c ial.txt"
index 8888888..9999999 100644
--- "a/sp\\303\\251c ial.txt"
+++ "b/sp\\303\\251c ial.txt"
@@ -1 +1 @@
--- not a header
+++ also not a header
"""


def test_parse_unified_diff_structure():
    files = parse_unified_diff(GIT_DIFF)
    assert [f.path for f in files] == ["src/app.py", "new.txt", "gone.py", "new/name.py", "img.png", "spéc ial.txt"]
    app, new, gone, ren, img, special = files
    assert app.status == "modified" and len(app.hunks) == 2
    h0 = app.hunks[0]
    assert (h0.old_start, h0.old_count, h0.new_start, h0.new_count) == (1, 4, 1, 5)
    assert h0.section == "def main():"
    assert h0.removed == ["x = 1"] and h0.added == ["x = 2", "y = 3"]
    # Line numbers are tracked for every line kind.
    plus = [ln for ln in h0.lines if ln.kind == "+"]
    assert [ln.new_no for ln in plus] == [2, 3]
    assert h0.removed_line_numbers() == [2]
    assert app.hunks[1].lines[0].old_no == 10
    assert new.status == "added" and new.old_path is None and new.added_count == 2
    assert gone.status == "deleted" and gone.new_path is None and gone.removed_count == 1
    assert ren.status == "renamed" and ren.old_path == "old/name.py" and ren.similarity == 90
    assert img.is_binary and img.status == "added" and not img.hunks
    # Body lines that look like headers are still parsed as body lines.
    assert special.hunks[0].removed == ["-- not a header"] and special.hunks[0].added == ["++ also not a header"]


def test_parse_plain_diff_u_and_stats():
    text = "--- a.txt\t2024-01-01\n+++ b.txt\t2024-01-02\n@@ -1,2 +1,2 @@\n-one\n+uno\n two\n--- c.txt\n+++ c.txt\n@@ -1 +1,2 @@\n x\n+y\n"
    files = parse_unified_diff(text)
    assert [f.path for f in files] == ["b.txt", "c.txt"]
    assert diff_stats(files) == {"files": 2, "text_files": 2, "binary_files": 0, "hunks": 2, "added": 2, "removed": 1, "changed": 3}


def test_parse_empty_and_garbage():
    assert parse_unified_diff("") == []
    assert parse_unified_diff("random text\nnot a diff\n") == []


def test_run_git_refuses_writes(sample_repo):
    path = sample_repo["path"]
    for bad in (("commit", "-m", "x"), ("checkout", "main"), ("reset", "--hard"), ("add", "."), ("push",), ("config", "x.y", "z")):
        with pytest.raises(GitError):
            run_git(path, *bad)
    with pytest.raises(GitError):
        run_git(path, "diff", "--output=/tmp/should-not-exist")
    assert run_git(path, "rev-parse", "--is-inside-work-tree").strip() == "true"


def test_list_commits_and_numstat(sample_repo):
    commits = list_commits(sample_repo["path"])
    shas = sample_repo["shas"]
    assert commits[0].sha == shas["late"]
    assert commits[-1].sha == shas["init"]
    feat = next(c for c in commits if c.sha == shas["feature"])
    assert "app/auth.py" in feat.numstat and feat.numstat["app/auth.py"][0] > 0
    rev = next(c for c in commits if c.sha == shas["revert"])
    assert "This reverts commit" in rev.body


def test_normalize_numstat_paths():
    assert normalize_numstat_path("src/{old => new}/a.py") == "src/new/a.py"
    assert normalize_numstat_path("src/{ => sub}/a.py") == "src/sub/a.py"
    assert normalize_numstat_path("a.py => b.py") == "b.py"
    assert normalize_numstat_path("plain.py") == "plain.py"


def test_import_graph_python(sample_repo):
    g = build_import_graph(sample_repo["path"], sample_repo["shas"]["init"])
    assert "app/db.py" in g.edges["app/auth.py"]
    assert {"app/auth.py", "app/db.py"} <= g.edges["app/api.py"]
    assert g.fan_in("app/db.py") == 2
    assert g.dependents("app/db.py") == {"app/auth.py", "app/api.py"}
    assert g.centrality("app/db.py") > g.centrality("app/api.py")


def test_import_graph_typescript_and_dbt(tmp_path):
    from tests.conftest import RepoBuilder

    rb = RepoBuilder(tmp_path / "ts")
    sha = rb.commit("ts", {
        "src/lib/a.ts": "export const a = 1\n",
        "src/lib/b.ts": "import { a } from './a.js'\nexport const b = a\n",
        "src/App.tsx": "import { b } from './lib/b'\nimport type { X } from '@/lib/a'\nconst m = await import('./lib/a')\n",
        "models/stg.sql": "select 1",
        "models/fct.sql": "select * from {{ ref('stg') }}",
    })
    g = build_import_graph(rb.path, sha)
    assert g.edges["src/lib/b.ts"] == {"src/lib/a.ts"}
    assert g.edges["src/App.tsx"] == {"src/lib/b.ts", "src/lib/a.ts"}
    assert g.edges["models/fct.sql"] == {"models/stg.sql"}
    assert g.dependents("src/lib/a.ts") == {"src/lib/b.ts", "src/App.tsx"}


def test_history_hotspot_is_point_in_time():
    idx = HistoryIndex()
    idx.add(CommitInfo("a" * 40, [], 1, "Add x", numstat={"x.py": (10, 0), "y.py": (5, 0)}))
    assert idx.history("x.py").fix_commits == 0
    h_before = idx.hotspot("x.py")
    idx.add(CommitInfo("b" * 40, [], 2, "Fix crash in x", numstat={"x.py": (1, 1), "y.py": (1, 0)}))
    idx.add(CommitInfo("c" * 40, [], 3, "fix again", numstat={"x.py": (1, 1), "y.py": (2, 2)}))
    assert idx.history("x.py").fix_commits == 2
    assert idx.hotspot("x.py") > h_before
    assert idx.hotspot("never-seen.py") == 0.0
    assert idx.partners("x.py") == ["y.py"]


def test_build_history_from_repo(sample_repo):
    idx = build_history(sample_repo["path"])
    assert idx.history("app/auth.py").fix_commits == 1
    assert idx.hotspot("app/auth.py") > idx.hotspot("docs/login.md")


def test_fix_message_detection():
    for m in ("Fix login", "fixes #12", "Hotfix: crash", "Revert \"x\"", "bugfix for parser", "regression in cache"):
        assert is_fix_message(m), m
    for m in ("Add fixtures", "prefix handling", "Feature work", "Update docs"):
        assert not is_fix_message(m), m


def test_blame_lines_points_to_introducing_commit(sample_repo):
    shas = sample_repo["shas"]
    files = parse_unified_diff(commit_diff_text(sample_repo["path"], shas["fix"]))
    removed = files[0].hunks[0].removed_line_numbers()
    blamed = blame_lines(sample_repo["path"], shas["fix"] + "^", "app/auth.py", removed)
    assert blamed and {b.sha for b in blamed} == {shas["feature"]}


def test_segment_large_pure_addition_hunk():
    lines = []
    n = 0
    for block in range(8):
        lines.append(DiffLine("+", f"def f{block}():", None, n + 1)); n += 1
        for k in range(28):
            lines.append(DiffLine("+", f"    x = {k}", None, n + 1)); n += 1
        lines.append(DiffLine("+", "", None, n + 1)); n += 1
    big = Hunk(0, 0, 1, n, "", lines)
    parts = segment_hunk(big, max_lines=60)
    assert len(parts) > 2
    assert sum(len(p.lines) for p in parts) == n
    assert all(p.lines[0].text.startswith("def ") for p in parts)
    assert parts[1].new_start == parts[0].new_start + len(parts[0].lines)
    # Hunks with removals are never split.
    mixed = Hunk(1, 1, 1, n, "", [DiffLine("-", "old", 1, None)] + lines)
    assert segment_hunk(mixed, max_lines=60) == [mixed]
