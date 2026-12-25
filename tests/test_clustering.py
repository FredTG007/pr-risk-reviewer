from __future__ import annotations

import pytest

from pr_risk_reviewer.clustering import classify_hunk, detect_mechanical, is_generated_path, swallowed_errors
from pr_risk_reviewer.models import DOMAINS, DiffLine, FileDiff, Hunk


def mk(path: str, added: list[str], removed: list[str] | None = None, context: list[str] | None = None, status: str = "modified") -> tuple[FileDiff, Hunk]:
    lines = [DiffLine(" ", c, i + 1, i + 1) for i, c in enumerate(context or [])]
    lines += [DiffLine("-", r, 100 + i, None) for i, r in enumerate(removed or [])]
    lines += [DiffLine("+", a, None, 100 + i) for i, a in enumerate(added)]
    h = Hunk(1, len(removed or []), 1, len(added), "", lines)
    return FileDiff(path, path, status, hunks=[h]), h


@pytest.mark.parametrize(
    "path,added,expected",
    [
        ("src/auth/oauth.py", ["token = jwt.encode(payload, SECRET)", "if not verify_signature(token):", "    raise PermissionError()"], "auth_security"),
        ("app/login.ts", ["const verifier = await pkceChallenge()", "headers.Authorization = `Bearer ${access_token}`"], "auth_security"),
        ("db/migrations/0042_add_col.py", ["op.add_column('users', sa.Column('age', sa.Integer()))"], "schema_migrations"),
        ("sql/schema.sql", ["ALTER TABLE orders ADD COLUMN total numeric;"], "schema_migrations"),
        ("models/marts/fct_orders.sql", ["select o.id, sum(p.amount) from {{ ref('stg_orders') }} o", "join payments p on p.order_id = o.id", "group by 1"], "sql_data"),
        ("src/player/engine.ts", ["await this.queue.flush()", "setTimeout(() => this.dispatch({ type: 'next' }), 100)", "this.lock.release()"], "state_concurrency"),
        ("api/routes/users.py", ["@app.get('/users/{id}')", "def get_user(id: int) -> Response:", "    return Response(status=200, payload=serialize(user))"], "api_contracts"),
        (".github/workflows/ci.yml", ["runs-on: ubuntu-latest", "steps:", "  - run: npm ci"], "infra_ci"),
        ("Dockerfile", ["FROM python:3.13-slim", "RUN pip install -r requirements.txt"], "infra_ci"),
        ("src/components/Button.tsx", ["<button className=\"btn\" onClick={onClick} aria-label={label}>", "</button>"], "ui_frontend"),
        ("styles/main.css", [".card { padding: 12px; border-radius: 8px; }"], "ui_frontend"),
        ("tests/test_auth.py", ["def test_token():", "    assert make_token('x') != make_token('y')"], "tests_docs"),
        ("docs/architecture.md", ["## Token refresh", "The session token is rotated every hour."], "tests_docs"),
        ("src/lib/logic.test.ts", ["expect(queue.next()).toBe(3)", "await flush()"], "tests_docs"),
    ],
)
def test_domain_classification(path, added, expected):
    fd, h = mk(path, added)
    v = classify_hunk(fd, h)
    assert v.domain == expected, (v.domain, v.scores)
    assert v.domain in DOMAINS
    assert 0.0 < v.confidence <= 1.0
    assert v.evidence


def test_mechanical_whitespace_and_reorder():
    fd, h = mk("src/app.py", ["    x = foo(a, b)", "y = 2"], ["x=foo(a,b)", "    y = 2"])
    assert detect_mechanical(fd, h).score == 1.0
    assert classify_hunk(fd, h).domain == "mechanical_refactor"


def test_mechanical_import_only_and_comment_only():
    fd, h = mk("src/app.ts", ["import { a, b } from './x'", "import c from './c'"], ["import { a } from './x'"])
    assert detect_mechanical(fd, h).score >= 0.9
    fd, h = mk("src/app.py", ["# clarified comment", "# second line"], ["# old comment"])
    assert detect_mechanical(fd, h).score >= 0.9


def test_mechanical_rename_vs_logic_change():
    fd, h = mk("src/engine.ts", ["const nextTrack = queue.peekNext(state)", "return render(nextTrack, options)"],
               ["const next = queue.peekNext(state)", "return render(next, options)"])
    v = detect_mechanical(fd, h)
    assert v.score >= 0.8 and "rename" in v.reason
    fd, h = mk("src/engine.ts", ["if (state.paused && !force) {", "  return null", "}"], ["return render(next, options)"])
    assert detect_mechanical(fd, h).score == 0.0


def test_generated_and_data_artifacts():
    assert is_generated_path("package-lock.json") and is_generated_path("web/dist/app.min.js") and is_generated_path("uv.lock")
    assert not is_generated_path("src/package.py")
    fd, h = mk("package-lock.json", ['"left-pad": "1.3.0",'])
    assert classify_hunk(fd, h).domain == "mechanical_refactor"
    fd, h = mk("src/data/catalog.json", ['{"id": 1}'] * 5)
    assert detect_mechanical(fd, h).score >= 0.9


def test_security_keywords_beat_weak_path_evidence():
    fd, h = mk("src/sources/spotify/client.ts", ["const res = await fetch(TOKEN_URL, { body: new URLSearchParams({ code_verifier: verifier, refresh_token }) })",
                                                  "localStorage.setItem('access_token', json.access_token)"])
    assert classify_hunk(fd, h).domain == "auth_security"


def test_swallowed_errors_detection():
    assert swallowed_errors(["try { x() } catch (e) {}", "except Exception: pass", ".catch(() => {})"]) == 3
    assert swallowed_errors(["catch (e) { log(e) }"]) == 0
