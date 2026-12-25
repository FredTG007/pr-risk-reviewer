"""Safe, strictly read-only wrappers around the ``git`` CLI.

Design rules:

* Only an allow-list of plumbing / porcelain *read* sub-commands may be executed
  (``log``, ``show``, ``diff``, ``blame`` ...). Anything else raises ``GitError``
  before a process is spawned, so the tool can never mutate a repository.
* ``GIT_OPTIONAL_LOCKS=0`` stops git from opportunistically refreshing the index
  (which is a write) while we read.
* Unified diffs are parsed into structured :class:`FileDiff` / :class:`Hunk`
  objects with old/new line numbers for every line.
"""

from __future__ import annotations

import math
import os
import posixpath
import re
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from .models import CommitInfo, DiffLine, FileDiff, Hunk

READ_ONLY_COMMANDS = frozenset(
    {"log", "show", "diff", "rev-parse", "rev-list", "ls-files", "ls-tree", "cat-file", "blame", "merge-base"}
)

#: Arguments that could turn an otherwise read-only command into a writer.
_FORBIDDEN_ARGS = ("--output", "-o", "--ext-diff", "--textconv")


class GitError(RuntimeError):
    """Raised when git fails or a non read-only command is requested."""


def _env() -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        GIT_OPTIONAL_LOCKS="0",
        GIT_TERMINAL_PROMPT="0",
        GIT_PAGER="cat",
        LC_ALL="C",
    )
    env.pop("GIT_DIR", None)
    env.pop("GIT_WORK_TREE", None)
    return env


def run_git(repo: str | os.PathLike[str], *args: str, input_text: str | None = None, check: bool = True) -> str:
    """Run a read-only git sub-command inside ``repo`` and return stdout (decoded, lossy)."""
    if not args:
        raise GitError("no git command given")
    cmd = args[0]
    if cmd not in READ_ONLY_COMMANDS:
        raise GitError(f"refusing to run non read-only git command: {cmd!r}")
    for a in args[1:]:
        if a in _FORBIDDEN_ARGS or any(a.startswith(f + "=") for f in _FORBIDDEN_ARGS if f.startswith("--")):
            raise GitError(f"refusing potentially writing git argument: {a!r}")
    full = ["git", "-C", str(repo), "-c", "core.quotepath=off", "--no-pager", *args]
    proc = subprocess.run(
        full,
        input=input_text.encode() if input_text is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=_env(),
        check=False,
    )
    if check and proc.returncode != 0:
        raise GitError(f"git {' '.join(args[:3])} failed ({proc.returncode}): {proc.stderr.decode(errors='replace').strip()}")
    return proc.stdout.decode("utf-8", errors="replace")


def is_git_repo(path: str | os.PathLike[str]) -> bool:
    try:
        return run_git(path, "rev-parse", "--is-inside-work-tree", check=True).strip() == "true"
    except (GitError, FileNotFoundError, NotADirectoryError):
        return False


def resolve_rev(repo: str | os.PathLike[str], rev: str) -> str:
    return run_git(repo, "rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}").strip()


# --------------------------------------------------------------------------------------
# Commit listing
# --------------------------------------------------------------------------------------

_REC = "\x1e"
_FLD = "\x1f"


def list_commits(
    repo: str | os.PathLike[str],
    rev: str = "HEAD",
    *,
    max_count: int | None = None,
    include_merges: bool = False,
    with_numstat: bool = True,
    reverse: bool = False,
) -> list[CommitInfo]:
    """List commits reachable from ``rev`` (newest first unless ``reverse``)."""
    args = ["log", f"--format={_REC}%H{_FLD}%P{_FLD}%at{_FLD}%s{_FLD}%b{_FLD}", "-M"]
    if with_numstat:
        args.append("--numstat")
    if not include_merges:
        args.append("--no-merges")
    if max_count:
        args.append(f"--max-count={int(max_count)}")
    if reverse:
        args.append("--reverse")
    args.append(rev)
    out = run_git(repo, *args)
    commits: list[CommitInfo] = []
    for rec in out.split(_REC):
        if not rec.strip():
            continue
        parts = rec.split(_FLD)
        if len(parts) < 6:
            continue
        sha, parents, ts, subject, body, rest = parts[0], parents_raw(parts[1]), parts[2], parts[3], parts[4], parts[5]
        numstat: dict[str, tuple[int | None, int | None]] = {}
        for line in rest.splitlines():
            line = line.strip()
            if not line:
                continue
            cols = line.split("\t")
            if len(cols) != 3:
                continue
            a, d, p = cols
            numstat[normalize_numstat_path(p)] = (None if a == "-" else int(a), None if d == "-" else int(d))
        commits.append(
            CommitInfo(sha=sha.strip(), parents=parents, timestamp=int(ts or 0), subject=subject.strip(), body=body.strip(), numstat=numstat)
        )
    return commits


def parents_raw(s: str) -> list[str]:
    return [p for p in s.split() if p]


_BRACE_RENAME = re.compile(r"^(.*)\{(.*) => (.*)\}(.*)$")


def normalize_numstat_path(p: str) -> str:
    """Turn numstat rename notation (``a/{x => y}/z`` or ``x => y``) into the new path."""
    m = _BRACE_RENAME.match(p)
    if m:
        pre, _old, new, post = m.groups()
        return re.sub(r"/+", "/", f"{pre}{new}{post}").lstrip("/")
    if " => " in p:
        return p.split(" => ", 1)[1]
    return p


# --------------------------------------------------------------------------------------
# Diffs
# --------------------------------------------------------------------------------------

def commit_diff_text(repo: str | os.PathLike[str], sha: str, *, context: int = 3) -> str:
    """Unified diff of a single commit against its first parent (root commits supported)."""
    return run_git(repo, "show", "--format=", "-M", "--no-color", "--no-ext-diff", f"--unified={context}", "--first-parent", sha)


def range_diff_text(repo: str | os.PathLike[str], base: str, head: str, *, context: int = 3) -> str:
    return run_git(repo, "diff", "-M", "--no-color", "--no-ext-diff", f"--unified={context}", base, head)


_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@ ?(.*)$")
_DIFF_GIT_RE = re.compile(r"^diff --git (\"?a/.*?\"?) (\"?b/.*\"?)$")


def _unquote(path: str) -> str:
    """Decode git's C-style quoted paths (``"a/sp\\303\\251c.txt"``)."""
    path = path.strip()
    if len(path) >= 2 and path[0] == path[-1] == '"':
        body = path[1:-1]
        raw = bytearray()
        i = 0
        simple = {"n": "\n", "t": "\t", '"': '"', "\\": "\\", "a": "\a", "b": "\b", "f": "\f", "r": "\r", "v": "\v"}
        while i < len(body):
            c = body[i]
            if c == "\\" and i + 1 < len(body):
                nxt = body[i + 1]
                if nxt in simple:
                    raw.extend(simple[nxt].encode())
                    i += 2
                    continue
                if re.match(r"[0-7]{3}", body[i + 1 : i + 4]):
                    raw.append(int(body[i + 1 : i + 4], 8))
                    i += 4
                    continue
            raw.extend(c.encode())
            i += 1
        path = raw.decode("utf-8", errors="replace")
    return path


def _strip_prefix(path: str) -> str | None:
    path = _unquote(path.split("\t", 1)[0])
    if path == "/dev/null":
        return None
    if path[:2] in ("a/", "b/"):
        return path[2:]
    return path


def parse_unified_diff(text: str) -> list[FileDiff]:
    """Parse ``git diff`` / ``git show`` / plain ``diff -u`` output into FileDiff objects."""
    files: list[FileDiff] = []
    cur: FileDiff | None = None
    hunk: Hunk | None = None
    old_no = new_no = 0
    old_left = new_left = 0

    def finish_hunk() -> None:
        nonlocal hunk
        if hunk is not None and cur is not None:
            cur.hunks.append(hunk)
        hunk = None

    for raw in text.splitlines():
        # Inside a hunk: consume body lines while counts remain.
        if hunk is not None and (old_left > 0 or new_left > 0):
            tag = raw[:1]
            if tag == "\\":  # "\ No newline at end of file"
                continue
            if tag == "+":
                hunk.lines.append(DiffLine("+", raw[1:], None, new_no))
                new_no += 1
                new_left -= 1
                continue
            if tag == "-":
                hunk.lines.append(DiffLine("-", raw[1:], old_no, None))
                old_no += 1
                old_left -= 1
                continue
            if tag == " " or raw == "":
                hunk.lines.append(DiffLine(" ", raw[1:], old_no, new_no))
                old_no += 1
                new_no += 1
                old_left -= 1
                new_left -= 1
                continue
            # Malformed body: fall through and treat as header.
        if raw.startswith("\\"):
            continue

        m = _DIFF_GIT_RE.match(raw)
        if raw.startswith("diff --git "):
            finish_hunk()
            if m:
                a, b = _strip_prefix(m.group(1)), _strip_prefix(m.group(2))
            else:  # pragma: no cover - exotic quoting
                a = b = None
            cur = FileDiff(old_path=a, new_path=b, status="modified")
            files.append(cur)
            continue
        if raw.startswith("--- ") and (hunk is None or (old_left <= 0 and new_left <= 0)):
            finish_hunk()
            path = _strip_prefix(raw[4:])
            if cur is None or cur.hunks or cur.is_binary:
                # Plain ``diff -u`` output (no ``diff --git`` header) or a new file section.
                cur = FileDiff(old_path=path, new_path=path, status="added" if path is None else "modified")
                files.append(cur)
            else:
                cur.old_path = path
                if path is None:
                    cur.status = "added"
            continue
        if raw.startswith("+++ ") and cur is not None and hunk is None:
            path = _strip_prefix(raw[4:])
            cur.new_path = path
            if path is None:
                cur.status = "deleted"
            continue
        hm = _HUNK_RE.match(raw)
        if hm and cur is not None:
            finish_hunk()
            os_, oc, ns, nc, section = hm.groups()
            hunk = Hunk(int(os_), int(oc) if oc is not None else 1, int(ns), int(nc) if nc is not None else 1, section.strip())
            old_no, new_no = hunk.old_start, hunk.new_start
            old_left, new_left = hunk.old_count, hunk.new_count
            continue
        if cur is None:
            continue
        if raw.startswith("new file mode"):
            cur.status = "added"
            cur.old_path = None
        elif raw.startswith("deleted file mode"):
            cur.status = "deleted"
            cur.new_path = None
        elif raw.startswith("rename from "):
            cur.status = "renamed"
            cur.old_path = _unquote(raw[len("rename from "):])
        elif raw.startswith("rename to "):
            cur.status = "renamed"
            cur.new_path = _unquote(raw[len("rename to "):])
        elif raw.startswith("copy from "):
            cur.status = "copied"
            cur.old_path = _unquote(raw[len("copy from "):])
        elif raw.startswith("copy to "):
            cur.status = "copied"
            cur.new_path = _unquote(raw[len("copy to "):])
        elif raw.startswith("similarity index "):
            try:
                cur.similarity = int(raw.split()[-1].rstrip("%"))
            except ValueError:
                pass
        elif raw.startswith("Binary files ") or raw.startswith("GIT binary patch"):
            cur.is_binary = True
            if " /dev/null and " in raw:
                cur.status = "added"
                cur.old_path = None
            elif raw.endswith(" and /dev/null differ"):
                cur.status = "deleted"
                cur.new_path = None
    finish_hunk()
    return files


def diff_stats(files: Iterable[FileDiff]) -> dict[str, int]:
    files = list(files)
    added = sum(f.added_count for f in files)
    removed = sum(f.removed_count for f in files)
    return {
        "files": len(files),
        "text_files": sum(1 for f in files if not f.is_binary),
        "binary_files": sum(1 for f in files if f.is_binary),
        "hunks": sum(len(f.hunks) for f in files),
        "added": added,
        "removed": removed,
        "changed": added + removed,
    }


# --------------------------------------------------------------------------------------
# Blame (for SZZ-style bug-introducing commit detection)
# --------------------------------------------------------------------------------------

@dataclass(slots=True)
class BlameLine:
    sha: str
    orig_line: int
    final_line: int
    orig_path: str


def blame_lines(repo: str | os.PathLike[str], rev: str, path: str, line_numbers: Iterable[int]) -> list[BlameLine]:
    """Blame specific lines of ``path`` at ``rev`` (porcelain, whitespace-insensitive)."""
    nums = sorted(set(n for n in line_numbers if n > 0))
    if not nums:
        return []
    ranges: list[tuple[int, int]] = []
    start = prev = nums[0]
    for n in nums[1:]:
        if n == prev + 1:
            prev = n
            continue
        ranges.append((start, prev))
        start = prev = n
    ranges.append((start, prev))
    args = ["blame", "--porcelain", "-w", "-M"]
    for a, b in ranges[:200]:
        args += ["-L", f"{a},{b}"]
    args += [rev, "--", path]
    try:
        out = run_git(repo, *args)
    except GitError:
        return []
    result: list[BlameLine] = []
    filenames: dict[str, str] = {}
    pending: tuple[str, int, int] | None = None
    for line in out.splitlines():
        if line.startswith("\t"):
            if pending:
                sha, o, f = pending
                result.append(BlameLine(sha, o, f, filenames.get(sha, path)))
                pending = None
            continue
        parts = line.split(" ")
        if len(parts) >= 3 and len(parts[0]) == 40 and all(c in "0123456789abcdef" for c in parts[0]):
            pending = (parts[0], int(parts[1]), int(parts[2]))
        elif line.startswith("filename ") and pending:
            filenames[pending[0]] = line[len("filename "):]
    return result


# --------------------------------------------------------------------------------------
# Module / import graph
# --------------------------------------------------------------------------------------

SOURCE_EXTS = (".py", ".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".sql")
_JS_EXTS = (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs")
_JS_IMPORT = re.compile(
    r"""(?:import\s+(?:type\s+)?(?:[\w*{}\s,$]+?\s+from\s+)?|export\s+(?:type\s+)?[\w*{}\s,$]*?\s+from\s+|require\(\s*|import\(\s*)['"]([^'"\n]+)['"]"""
)
_PY_IMPORT = re.compile(r"^\s*import\s+([\w.]+(?:\s*,\s*[\w.]+)*)", re.M)
_PY_FROM = re.compile(r"^\s*from\s+(\.*)([\w.]*)\s+import\s+([\w*, ()]+)", re.M)
_DBT_REF = re.compile(r"""\{\{\s*ref\(\s*['"]([\w.-]+)['"]\s*\)\s*\}\}""")


@dataclass
class ImportGraph:
    """Directed file-level import graph: ``edges[a]`` = files that ``a`` imports."""

    files: set[str] = field(default_factory=set)
    edges: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    reverse: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))

    def add_edge(self, src: str, dst: str) -> None:
        if src == dst:
            return
        self.edges[src].add(dst)
        self.reverse[dst].add(src)

    def fan_in(self, path: str) -> int:
        return len(self.reverse.get(path, ()))

    def fan_out(self, path: str) -> int:
        return len(self.edges.get(path, ()))

    def dependents(self, path: str, limit: int = 10_000) -> set[str]:
        """Transitive set of files that (directly or indirectly) import ``path``."""
        seen: set[str] = set()
        stack = list(self.reverse.get(path, ()))
        while stack and len(seen) < limit:
            cur = stack.pop()
            if cur in seen or cur == path:
                continue
            seen.add(cur)
            stack.extend(self.reverse.get(cur, ()))
        return seen

    def linked(self, a: str, b: str) -> bool:
        return b in self.edges.get(a, ()) or a in self.edges.get(b, ())

    def centrality(self, path: str) -> float:
        """Blast radius in ``[0, 1]``: log-scaled share of the codebase depending on ``path``."""
        n = max(len(self.files), 2)
        dep = len(self.dependents(path))
        fi = self.fan_in(path)
        return min(1.0, 0.7 * math.log1p(dep) / math.log1p(n - 1) + 0.3 * math.log1p(fi) / math.log1p(max(n // 4, 2)))

    def to_dict(self) -> dict[str, object]:
        return {"files": len(self.files), "edges": sum(len(v) for v in self.edges.values())}


def list_tree_files(repo: str | os.PathLike[str], rev: str) -> list[str]:
    out = run_git(repo, "ls-tree", "-r", "--name-only", "--full-tree", rev)
    return [p for p in out.splitlines() if p]


def read_blobs(repo: str | os.PathLike[str], rev: str, paths: list[str], max_bytes: int = 400_000) -> dict[str, str]:
    """Read many files at ``rev`` with a single ``git cat-file --batch`` process."""
    if not paths:
        return {}
    req = "".join(f"{rev}:{p}\n" for p in paths)
    proc = subprocess.run(
        ["git", "-C", str(repo), "cat-file", "--batch"],
        input=req.encode(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=_env(),
        check=False,
    )
    data = proc.stdout
    out: dict[str, str] = {}
    pos = 0
    for p in paths:
        nl = data.find(b"\n", pos)
        if nl < 0:
            break
        header = data[pos:nl].decode(errors="replace")
        pos = nl + 1
        if header.endswith(" missing"):
            continue
        try:
            size = int(header.rsplit(" ", 1)[1])
        except (ValueError, IndexError):
            break
        blob = data[pos : pos + size]
        pos += size + 1
        if size <= max_bytes:
            out[p] = blob.decode("utf-8", errors="replace")
    return out


def _resolve_js(src: str, spec: str, files: set[str]) -> str | None:
    if spec.startswith("@/"):
        base = posixpath.normpath(posixpath.join("src", spec[2:]))
    elif spec.startswith("."):
        base = posixpath.normpath(posixpath.join(posixpath.dirname(src), spec))
    else:
        return None
    candidates = [base]
    stem, ext = posixpath.splitext(base)
    if ext in (".js", ".mjs", ".cjs", ".jsx"):
        candidates += [stem + e for e in (".ts", ".tsx", ".mts")]
    candidates += [base + e for e in _JS_EXTS] + [posixpath.join(base, "index" + e) for e in _JS_EXTS]
    for c in candidates:
        if c in files:
            return c
    return None


def _python_module_index(files: Iterable[str]) -> dict[str, list[str]]:
    index: dict[str, list[str]] = defaultdict(list)
    for f in files:
        if not f.endswith(".py"):
            continue
        parts = f[:-3].split("/")
        if parts[-1] == "__init__":
            parts = parts[:-1]
        for i in range(len(parts)):
            index[".".join(parts[i:])].append(f)
    return index


def _resolve_py(src: str, dots: str, mod: str, names: list[str], index: dict[str, list[str]], files: set[str]) -> list[str]:
    targets: list[str] = []
    if dots:
        pkg = posixpath.dirname(src)
        for _ in range(len(dots) - 1):
            pkg = posixpath.dirname(pkg)
        base = posixpath.join(pkg, *mod.split(".")) if mod else pkg
        cands = [base + ".py", posixpath.join(base, "__init__.py")]
        cands += [posixpath.join(base, n + ".py") for n in names]
        targets += [c for c in cands if c in files]
        return targets
    for cand in [mod] + [f"{mod}.{n}" for n in names]:
        hits = index.get(cand, [])
        if len(hits) == 1:
            targets.append(hits[0])
        elif len(hits) > 1:
            # Prefer the shortest path (closest to a package root).
            targets.append(sorted(hits, key=len)[0])
    return targets


def extract_imports(path: str, text: str, files: set[str], py_index: dict[str, list[str]], dbt_models: dict[str, str]) -> set[str]:
    deps: set[str] = set()
    if path.endswith(_JS_EXTS):
        for m in _JS_IMPORT.finditer(text):
            r = _resolve_js(path, m.group(1), files)
            if r:
                deps.add(r)
    elif path.endswith(".py"):
        for m in _PY_IMPORT.finditer(text):
            for mod in m.group(1).split(","):
                deps.update(_resolve_py(path, "", mod.strip(), [], py_index, files))
        for m in _PY_FROM.finditer(text):
            names = [n.strip().split(" as ")[0] for n in m.group(3).replace("(", "").replace(")", "").split(",") if n.strip() and n.strip() != "*"]
            deps.update(_resolve_py(path, m.group(1), m.group(2), names, py_index, files))
    elif path.endswith(".sql"):
        for m in _DBT_REF.finditer(text):
            r = dbt_models.get(m.group(1))
            if r:
                deps.add(r)
    deps.discard(path)
    return deps


def build_import_graph(repo: str | os.PathLike[str], rev: str = "HEAD", *, max_files: int = 4000) -> ImportGraph:
    """Build a file-level import graph (Python, JS/TS, dbt ``ref()``) at ``rev``."""
    graph = ImportGraph()
    try:
        all_files = list_tree_files(repo, rev)
    except GitError:
        return graph
    src = [f for f in all_files if f.endswith(SOURCE_EXTS) and "node_modules/" not in f and not f.endswith(".min.js")][:max_files]
    graph.files = set(src)
    blobs = read_blobs(repo, rev, src)
    py_index = _python_module_index(src)
    dbt_models = {posixpath.splitext(posixpath.basename(f))[0]: f for f in src if f.endswith(".sql")}
    for path, text in blobs.items():
        for dep in extract_imports(path, text, graph.files, py_index, dbt_models):
            graph.add_edge(path, dep)
    return graph


# --------------------------------------------------------------------------------------
# History: churn, bug-fix hotspots, co-change
# --------------------------------------------------------------------------------------

FIX_PATTERN = re.compile(
    r"\b(fix(?:e[sd])?|bug(?:fix)?s?|hot-?fix(?:es)?|regressions?|revert(?:s|ed)?|broken|crash(?:es|ed)?|repair(?:s|ed)?|"
    r"workaround|correct(?:s|ed|ion)?|resolve[sd]?|typo)\b",
    re.I,
)
REVERT_PATTERN = re.compile(r"This reverts commit ([0-9a-f]{7,40})", re.I)


def is_fix_message(message: str) -> bool:
    return bool(FIX_PATTERN.search(message or ""))


@dataclass
class FileHistory:
    commits: int = 0
    fix_commits: int = 0
    churn: int = 0
    last_ts: int = 0


class HistoryIndex:
    """Incrementally maintained, point-in-time file churn / hotspot / co-change index.

    Feed commits in chronological order via :meth:`add`; queries always reflect
    only commits added so far, which prevents label leakage when mining.
    """

    def __init__(self, max_cochange_files: int = 40) -> None:
        self.files: dict[str, FileHistory] = defaultdict(FileHistory)
        self.cochange: dict[str, Counter[str]] = defaultdict(Counter)
        self.max_cochange_files = max_cochange_files
        self.commits_seen = 0
        self.max_fix = 0

    def add(self, commit: CommitInfo) -> None:
        self.commits_seen += 1
        fix = is_fix_message(commit.message)
        paths = list(commit.numstat)
        for p, (a, d) in commit.numstat.items():
            h = self.files[p]
            h.commits += 1
            h.churn += (a or 0) + (d or 0)
            h.last_ts = max(h.last_ts, commit.timestamp)
            if fix:
                h.fix_commits += 1
                self.max_fix = max(self.max_fix, h.fix_commits)
        if 1 < len(paths) <= self.max_cochange_files:
            for p in paths:
                c = self.cochange[p]
                for q in paths:
                    if q != p:
                        c[q] += 1

    def hotspot(self, path: str) -> float:
        """Bug-churn hotspot score in ``[0, 1]`` (prior fixes dominate, churn contributes)."""
        h = self.files.get(path)
        if not h:
            return 0.0
        x = 1.6 * h.fix_commits + 0.35 * h.commits + h.churn / 900.0
        return round(1.0 - math.exp(-x / 3.0), 4)

    def history(self, path: str) -> FileHistory:
        return self.files.get(path) or FileHistory()

    def partners(self, path: str, min_count: int = 2, min_conf: float = 0.5) -> list[str]:
        """Files that historically change together with ``path`` (association-rule confidence)."""
        h = self.files.get(path)
        if not h or h.commits == 0:
            return []
        return [q for q, n in self.cochange.get(path, Counter()).most_common(10) if n >= min_count and n / h.commits >= min_conf]


def build_history(repo: str | os.PathLike[str], rev: str = "HEAD", max_count: int | None = 5000) -> HistoryIndex:
    idx = HistoryIndex()
    try:
        commits = list_commits(repo, rev, max_count=max_count, with_numstat=True)
    except GitError:
        return idx
    for c in reversed(commits):
        idx.add(c)
    return idx


def repo_name(repo: str | os.PathLike[str]) -> str:
    return Path(repo).resolve().name


# --------------------------------------------------------------------------------------
# Review-unit segmentation
# --------------------------------------------------------------------------------------

_TOP_LEVEL = re.compile(r"^(export\s|async\s|function\s|class\s|def\s|const\s|let\s|var\s|interface\s|type\s|enum\s|@|#{1,3}\s|[A-Za-z_.#][\w.\-#: ]*\{\s*$)")


def segment_hunk(hunk: Hunk, max_lines: int = 90, min_lines: int = 15) -> list[Hunk]:
    """Split a large *pure-addition* hunk into reviewable units at top-level boundaries.

    New 700-line files otherwise arrive as one monolithic hunk, which defeats
    hunk-level triage. Splits happen where a blank line is followed by a top-level
    declaration; segments never exceed ``2 * max_lines`` lines.
    """
    if hunk.removed or len(hunk.lines) <= max_lines + min_lines:
        return [hunk]
    cuts: list[int] = []
    start = 0
    for i in range(1, len(hunk.lines)):
        size = i - start
        boundary = not hunk.lines[i - 1].text.strip() and _TOP_LEVEL.match(hunk.lines[i].text or "") is not None
        if (boundary and size >= max_lines * 0.5 and len(hunk.lines) - i >= min_lines) or size >= 2 * max_lines:
            cuts.append(i)
            start = i
    if not cuts:
        return [hunk]
    out: list[Hunk] = []
    bounds = [0, *cuts, len(hunk.lines)]
    for a, b in zip(bounds, bounds[1:]):
        lines = hunk.lines[a:b]
        first_new = next((ln.new_no for ln in lines if ln.new_no is not None), hunk.new_start)
        out.append(Hunk(hunk.old_start, 0, first_new, len(lines), hunk.section if a == 0 else (lines[0].text.strip()[:60]), list(lines)))
    return out


def segment_files(files: list[FileDiff], max_lines: int = 90) -> list[FileDiff]:
    """Apply :func:`segment_hunk` to every hunk in place and return ``files``."""
    for fd in files:
        if fd.is_binary:
            continue
        new_hunks: list[Hunk] = []
        for h in fd.hunks:
            new_hunks.extend(segment_hunk(h, max_lines=max_lines))
        fd.hunks = new_hunks
    return files
