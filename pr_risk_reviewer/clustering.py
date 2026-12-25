"""Semantic clustering of diff hunks into review domains.

A hunk is assigned to exactly one of :data:`~pr_risk_reviewer.models.DOMAINS` by an
explainable, weighted rule engine that combines *path* evidence (where the change
lives) with *content* evidence (what the changed lines say). Mechanical changes
(whitespace, import shuffles, comment-only edits, renames / type-annotation-only
rewrites, lockfiles and generated data) are detected separately and routed to the
``mechanical_refactor`` cluster so reviewers can skip them safely.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

from .models import DOMAINS, FileDiff, Hunk

# (domain, regex, weight) applied to the file path.
_PATH_RULES: list[tuple[str, re.Pattern[str], float]] = [
    ("tests_docs", re.compile(r"(^|/)(tests?|__tests__|spec|specs|docs?|e2e)/", re.I), 6.0),
    ("tests_docs", re.compile(r"(\.(test|spec)\.[\w]+$|(^|/)test_[\w]+\.py$|_test\.(py|go|rb)$|\.d\.ts$)", re.I), 6.0),
    ("tests_docs", re.compile(r"\.(md|mdx|rst|adoc|txt)$|(^|/)(LICENSE|CHANGELOG|AUTHORS|NOTICE)", re.I), 6.0),
    ("infra_ci", re.compile(r"(^|/)(\.github|\.gitlab|\.circleci|\.buildkite|deploy|k8s|helm|terraform|infra|ops)/", re.I), 5.0),
    ("infra_ci", re.compile(r"(\.gitlab-ci\.ya?ml|Dockerfile|docker-compose[\w.-]*|Makefile|Procfile|Jenkinsfile|\.tf|\.hcl|vercel\.json|netlify\.toml|"
                            r"package\.json|pyproject\.toml|setup\.(py|cfg)|requirements[\w.-]*\.(txt|in)|tsconfig[\w.-]*\.json|"
                            r"(vite|webpack|rollup|babel|jest|vitest|eslint|prettier)\.config\.\w+|\.gitignore|\.env[\w.]*|\.npmrc|\.nvmrc|"
                            r"dbt_project\.yml|profiles\.yml|packages\.yml)$", re.I), 5.0),
    ("infra_ci", re.compile(r"\.(sh|bash|ya?ml|toml|ini|cfg)$", re.I), 2.0),
    ("schema_migrations", re.compile(r"(^|/)(migrations?|alembic|migrate|schema|ddl)(/|\.)|\.prisma$|schema\.(sql|graphql|json)$", re.I), 5.0),
    ("sql_data", re.compile(r"\.sql$", re.I), 3.5),
    ("sql_data", re.compile(r"(^|/)(dbt|models|queries|query|repositor(y|ies)|dao|db|database|warehouse|semantic)(/|\.|_)", re.I), 1.5),
    ("auth_security", re.compile(r"(auth|login|logout|session|oauth|token|crypto|security|permission|acl|secret|pkce|jwt|guard|credential|passw|sso|saml|redact)", re.I), 4.5),
    ("state_concurrency", re.compile(r"(store|state|reducer|redux|queue|worker|engine|player|cache|sync|scheduler|concurren|thread|lock|debounce)", re.I), 2.5),
    ("api_contracts", re.compile(r"(^|/)(api|apis|routes?|endpoints?|handlers?|controllers?|server|openapi|swagger|graphql|proto|sdk|clients?|sources)/", re.I), 3.0),
    ("api_contracts", re.compile(r"(^|/)(types?|interfaces?|contracts?|schemas?)\.(ts|py|go)$|\.proto$|openapi\.(ya?ml|json)$", re.I), 3.0),
    ("ui_frontend", re.compile(r"\.(tsx|jsx|vue|svelte|css|scss|sass|less|html|htm)$", re.I), 3.0),
    ("ui_frontend", re.compile(r"(^|/)(components?|pages|views?|styles?|ui|layouts?|public|static|assets)/", re.I), 2.0),
]

# (domain, regex, weight per match) applied to changed (and, at low weight, context) lines.
_CONTENT_RULES: list[tuple[str, re.Pattern[str], float]] = [
    ("auth_security", re.compile(r"\b(passw(or)?d|secret|api[_-]?key|jwt|oauth|pkce|csrf|xss|sanitiz|escape|encrypt|decrypt|hmac|sha256|bcrypt|"
                                 r"crypto|permission|authori[sz]|authenticat|credential|bearer|cookie|cors|verifier|code_challenge|"
                                 r"access_token|refresh_token|id_token|rate.?limit|redact|allowlist|denylist|signature|nonce)\b", re.I), 2.2),
    ("auth_security", re.compile(r"\b(token|auth|login|session|scope)s?\b", re.I), 1.0),
    ("schema_migrations", re.compile(r"\b(CREATE|ALTER|DROP)\s+(TABLE|INDEX|VIEW|SCHEMA|COLUMN|SEMANTIC\s+VIEW)\b|\bADD\s+COLUMN\b|"
                                     r"\bop\.(add|drop|alter)_\w+|\bmigrat(e|ion)\b|\bschema_version\b|\bversionchange\b", re.I), 2.5),
    ("sql_data", re.compile(r"\b(SELECT|JOIN|WHERE|GROUP\s+BY|ORDER\s+BY|INSERT\s+INTO|UPDATE\s+\w+\s+SET|DELETE\s+FROM|UNION|"
                            r"cursor\.execute|session\.query|\.query\(|objectStore|IDBDatabase|indexedDB|ref\(|source\(|"
                            r"pd\.|DataFrame|read_sql|warehouse|snowflake|bigquery)\b", re.I), 1.6),
    ("state_concurrency", re.compile(r"\b(async|await|Promise|setTimeout|setInterval|clearTimeout|requestAnimationFrame|thread(ing)?|"
                                     r"lock|mutex|semaphore|race|atomic|concurren\w*|useEffect|useState|useRef|useReducer|reducer|"
                                     r"dispatch|subscribe|emit|listener|addEventListener|removeEventListener|queue|cache|debounce|"
                                     r"throttle|AbortController|asyncio|multiprocessing|volatile|retry|backoff|state)\b"), 1.1),
    ("api_contracts", re.compile(r"\bexport\s+(default\s+)?(interface|type|function|class|const|async\s+function|enum)\b|"
                                 r"\b(fetch|axios|requests\.(get|post|put|delete)|httpx|urllib)\b|@(app|router|api)\.(get|post|put|patch|delete|route)|"
                                 r"\b(Response|Request|endpoint|status(Code)?|res\.(json|status|send)|headers|Content-Type|payload|"
                                 r"serializ\w*|deserializ\w*|contract|schema|version)\b"), 1.2),
    ("api_contracts", re.compile(r"^\s*(def|class)\s+[A-Za-z]\w*\s*[(:]"), 0.8),
    ("ui_frontend", re.compile(r"\b(className|style=|onClick|onChange|onKeyDown|aria-\w+|role=|<(div|span|button|section|svg|input|label|img)\b|"
                               r"display:|padding:|margin:|color:|font-|grid-|flex|border|z-index|transition:|@media|px\b|rem\b)"), 0.9),
    ("infra_ci", re.compile(r"\b(docker|kubectl|helm|terraform|pip install|npm (ci|install|run)|uv (run|sync)|steps:|runs-on:|image:|"
                            r"deploy|workflow|pipeline|ENV|ARG|RUN|COPY|FROM)\b"), 1.0),
    ("tests_docs", re.compile(r"\b(assert\w*|expect\(|describe\(|it\(|test\(|pytest|unittest|mock\w*|fixture|toBe|toEqual)\b"), 1.4),
]

_GENERATED = re.compile(
    r"(^|/)(package-lock\.json|yarn\.lock|pnpm-lock\.yaml|poetry\.lock|uv\.lock|Cargo\.lock|Gemfile\.lock|composer\.lock|go\.sum)$|"
    r"\.min\.(js|css)$|\.map$|\.snap$|(^|/)(dist|build|vendor|node_modules|__generated__|generated)/|\.(svg|lock)$|"
    r"\.(pb|pb2|g)\.(py|go|ts)$",
    re.I,
)
_DATA_FILE = re.compile(r"\.(json|csv|tsv|jsonl|ndjson|geojson|xml|txt)$", re.I)
_DATA_DIR = re.compile(r"(^|/)(data|fixtures?|seeds?|snapshots?|testdata|samples?)/", re.I)

_IMPORT_LINE = re.compile(r"^\s*(import\s|from\s+[\w.]+\s+import\s|export\s+\*\s+from|export\s+\{[^}]*\}\s+from|const\s+\w+\s*=\s*require\(|use\s+[\w:]+;|#include\s)")
_COMMENT_LINE = re.compile(r"^\s*(#|//|/\*|\*|\*/|--|<!--|\"\"\"|''')")
_BRANCH_TOKENS = re.compile(r"\b(if|elif|else|for|while|case|switch|catch|except|try|match|when|unless)\b|&&|\|\||\?\?|\?(?![.?:])")
_ERROR_TOKENS = re.compile(r"\b(try|catch|except|finally|raise|throw|reject|panic|Error|Exception|assert)\b|\.catch\(")


def is_generated_path(path: str) -> bool:
    return bool(_GENERATED.search(path))


def is_data_artifact(fd: FileDiff) -> bool:
    """Large data dumps (``src/data/*.json`` etc.) behave like generated artifacts."""
    path = fd.path
    if not _DATA_FILE.search(path):
        return False
    if _DATA_DIR.search(path):
        return True
    return fd.added_count + fd.removed_count > 300


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", "", s)


@dataclass(slots=True)
class MechanicalVerdict:
    score: float
    reason: str


def detect_mechanical(fd: FileDiff, hunk: Hunk) -> MechanicalVerdict:
    """Return how *mechanical* (safe-to-skim) a hunk is, in ``[0, 1]``, with a reason."""
    path = fd.path
    if is_generated_path(path):
        return MechanicalVerdict(1.0, "generated / lockfile artifact")
    if is_data_artifact(fd):
        return MechanicalVerdict(0.95, "bulk data artifact")
    added = [a for a in hunk.added if a.strip()]
    removed = [r for r in hunk.removed if r.strip()]
    if not added and not removed:
        return MechanicalVerdict(1.0, "whitespace-only")
    if sorted(map(_norm_ws, added)) == sorted(map(_norm_ws, removed)):
        return MechanicalVerdict(1.0, "whitespace / reorder only")
    changed = added + removed
    if all(_IMPORT_LINE.match(x) for x in changed):
        return MechanicalVerdict(0.9, "import statements only")
    if all(_COMMENT_LINE.match(x) for x in changed):
        return MechanicalVerdict(0.95, "comment-only edit")
    if not added or not removed:
        return MechanicalVerdict(0.0, "")
    if len(added) > 80 or len(removed) > 80:
        return MechanicalVerdict(0.0, "")
    ratio = min(len(added), len(removed)) / max(len(added), len(removed))
    if ratio < 0.6:
        return MechanicalVerdict(0.0, "")
    branch_delta = abs(sum(len(_BRANCH_TOKENS.findall(a)) for a in added) - sum(len(_BRANCH_TOKENS.findall(r)) for r in removed))
    err_delta = abs(sum(len(_ERROR_TOKENS.findall(a)) for a in added) - sum(len(_ERROR_TOKENS.findall(r)) for r in removed))
    if branch_delta or err_delta:
        return MechanicalVerdict(0.0, "")
    sims: list[float] = []
    pool = list(added)
    for r in removed:
        best, best_i = 0.0, -1
        for i, a in enumerate(pool):
            sm = SequenceMatcher(None, r.strip(), a.strip(), autojunk=False)
            if sm.real_quick_ratio() < best or sm.quick_ratio() < best:
                continue
            s = sm.ratio()
            if s > best:
                best, best_i = s, i
        sims.append(best)
        if best_i >= 0:
            pool.pop(best_i)
    mean = sum(sims) / len(sims)
    if mean >= 0.8 and min(sims) >= 0.55:
        return MechanicalVerdict(round(min(0.95, mean), 3), "near-identical rewrite (rename / type annotation / formatting)")
    return MechanicalVerdict(0.0, "")


@dataclass(slots=True)
class DomainVerdict:
    domain: str
    confidence: float
    path_domain: str
    scores: dict[str, float] = field(default_factory=dict)
    evidence: list[str] = field(default_factory=list)
    mechanical: float = 0.0
    mechanical_reason: str = ""


def path_domain(path: str) -> tuple[str, dict[str, float]]:
    scores = {d: 0.0 for d in DOMAINS}
    for dom, rx, w in _PATH_RULES:
        if rx.search(path):
            scores[dom] += w
    best = max(DOMAINS, key=lambda d: (scores[d], -DOMAINS.index(d)))
    return (best if scores[best] > 0 else "api_contracts"), scores


def classify_hunk(fd: FileDiff, hunk: Hunk, mechanical_cutoff: float = 0.85) -> DomainVerdict:
    """Assign a hunk to a semantic domain with explainable evidence."""
    path = fd.path
    pdom, scores = path_domain(path)
    evidence: list[str] = []
    for d, v in scores.items():
        if v:
            evidence.append(f"path:{d}")
    changed = hunk.added + hunk.removed
    context = [ln.text for ln in hunk.lines if ln.kind == " "][:12]
    hits: dict[str, list[str]] = {}
    for dom, rx, w in _CONTENT_RULES:
        n = 0
        for line in changed[:400]:
            ms = list(rx.finditer(line))
            if ms:
                n += len(ms)
                for m in ms[:2]:
                    hits.setdefault(dom, []).append(m.group(0).strip()[:24])
        n_ctx = sum(1 for line in context if rx.search(line))
        # Saturating contribution: content can override weak path evidence but not strong.
        scores[dom] += w * min(n, 6) * 0.6 + 0.15 * w * min(n_ctx, 4)
    # Tests / docs paths are authoritative: assertions in a test file are still tests.
    if scores["tests_docs"] >= 6.0:
        scores["tests_docs"] += 10.0
    best = max(DOMAINS, key=lambda d: (scores[d], -DOMAINS.index(d)))
    total = sum(v for v in scores.values() if v > 0) or 1.0
    confidence = round(scores[best] / total, 3) if scores[best] > 0 else 0.0
    if scores[best] <= 0:
        best = pdom
    for dom in (best,):
        for kw in sorted(set(hits.get(dom, [])))[:5]:
            evidence.append(f"kw:{kw}")
    mech = detect_mechanical(fd, hunk)
    verdict = DomainVerdict(best, confidence, pdom, {k: round(v, 2) for k, v in scores.items() if v}, evidence, mech.score, mech.reason)
    if mech.score >= mechanical_cutoff:
        verdict.domain = "mechanical_refactor"
        verdict.confidence = round(mech.score, 3)
        verdict.evidence = [f"mech:{mech.reason}"] + verdict.evidence[:3]
    return verdict


def branch_count(lines: list[str]) -> int:
    return sum(len(_BRANCH_TOKENS.findall(x)) for x in lines if not _COMMENT_LINE.match(x))


def error_count(lines: list[str]) -> int:
    return sum(len(_ERROR_TOKENS.findall(x)) for x in lines if not _COMMENT_LINE.match(x))


_SWALLOW = re.compile(r"catch\s*(\([^)]*\))?\s*\{\s*\}|except(\s+\w+(\s+as\s+\w+)?)?\s*:\s*pass\b|\.catch\(\s*\(\)\s*=>\s*(\{\s*\}|undefined|null)\s*\)")


_EXCEPT_OPEN = re.compile(r"^\s*(except\b[^:]*:|\}?\s*catch\s*(\([^)]*\))?\s*\{)\s*$")
_SWALLOW_BODY = re.compile(r"^\s*(pass|\.\.\.|\}|return\s*;?|continue)\s*$")


def swallowed_errors(lines: list[str]) -> int:
    """Count swallowed exceptions (``except: pass``, empty ``catch {}``), single- or multi-line."""
    n = sum(1 for x in lines if _SWALLOW.search(x))
    for i, x in enumerate(lines[:-1]):
        if _EXCEPT_OPEN.match(x) and _SWALLOW_BODY.match(lines[i + 1]):
            n += 1
    return n


def nesting_delta(hunk: Hunk) -> int:
    """Increase in maximum indentation depth of added vs removed lines (2/4-space aware)."""

    def depth(lines: list[str]) -> int:
        best = 0
        for x in lines:
            if not x.strip():
                continue
            ind = len(x) - len(x.lstrip(" \t"))
            best = max(best, ind // 2)
        return best

    if not hunk.added:
        return 0
    return max(0, depth(hunk.added) - depth(hunk.removed or [ln.text for ln in hunk.lines if ln.kind == " "]))


_TEST_DIR = re.compile(r"(^|/)(tests?|__tests__|spec|specs|e2e|testing)/", re.I)


def is_test_path(path: str) -> bool:
    return bool(_TEST_DIR.search(path) or _PATH_RULES[1][1].search(path)) and not is_doc_path(path)


def is_doc_path(path: str) -> bool:
    return bool(_PATH_RULES[2][1].search(path))
