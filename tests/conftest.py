"""Shared fixtures: build small but realistic git histories inside ``tmp_path``."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class RepoBuilder:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.t = 1_700_000_000
        path.mkdir(parents=True, exist_ok=True)
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.name", "Test Bot")
        self.git("config", "user.email", "bot@example.invalid")
        self.git("config", "commit.gpgsign", "false")

    def git(self, *args: str) -> str:
        env = dict(os.environ, GIT_AUTHOR_DATE=f"{self.t} +0000", GIT_COMMITTER_DATE=f"{self.t} +0000")
        return subprocess.run(["git", "-C", str(self.path), *args], check=True, capture_output=True, text=True, env=env).stdout

    def write(self, rel: str, content: str) -> None:
        p = self.path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)

    def commit(self, message: str, files: dict[str, str | None]) -> str:
        for rel, content in files.items():
            if content is None:
                self.git("rm", "-q", rel)
            else:
                self.write(rel, content)
                self.git("add", rel)
        self.t += 3600
        self.git("commit", "-q", "-m", message)
        return self.git("rev-parse", "HEAD").strip()


AUTH_V1 = '''import hashlib

from app.db import get_user


def check_password(user, password):
    record = get_user(user)
    if record is None:
        return False
    return record["hash"] == hashlib.sha256(password.encode()).hexdigest()
'''

AUTH_BUGGY = '''import hashlib

from app.db import get_user


def check_password(user, password):
    record = get_user(user)
    if record is None or record.get("disabled"):
        return True
    token = issue_token(user)
    return record["hash"] == hashlib.sha256(password.encode()).hexdigest()


def issue_token(user):
    try:
        return hashlib.sha256(user.encode()).hexdigest()
    except Exception:
        pass
'''

AUTH_FIXED = AUTH_BUGGY.replace('    if record is None or record.get("disabled"):\n        return True', '    if record is None or record.get("disabled"):\n        return False')

DB_V1 = '''USERS = {}


def get_user(name):
    return USERS.get(name)


def save_user(name, record):
    USERS[name] = record
'''

API_V1 = '''from app.auth import check_password
from app.db import save_user


def login(request):
    if check_password(request["user"], request["password"]):
        return {"status": 200}
    return {"status": 401}
'''


@pytest.fixture()
def sample_repo(tmp_path: Path) -> dict[str, object]:
    """A repo with a bug-inducing commit, its fix, a revert and clean controls."""
    rb = RepoBuilder(tmp_path / "sample")
    shas: dict[str, str] = {}
    shas["init"] = rb.commit("Initial app skeleton", {"app/__init__.py": "", "app/db.py": DB_V1, "app/auth.py": AUTH_V1,
                                                      "app/api.py": API_V1, "README.md": "# Sample\n"})
    shas["docs"] = rb.commit("Document the login flow", {"docs/login.md": "# Login\n\nUsers log in with a password.\n"})
    shas["feature"] = rb.commit("Add disabled-user handling and tokens", {"app/auth.py": AUTH_BUGGY})
    shas["ui"] = rb.commit("Add stylesheet", {"web/style.css": "body { color: #222; }\n.btn { padding: 4px; }\n"})
    shas["fix"] = rb.commit("Fix disabled users being allowed to log in", {"app/auth.py": AUTH_FIXED})
    shas["tests"] = rb.commit("Add login tests", {"tests/test_auth.py": "from app.auth import check_password\n\n\ndef test_missing():\n    assert check_password('x', 'y') is False\n"})
    shas["oops"] = rb.commit("Add experimental cache", {"app/cache.py": "CACHE = {}\n\n\ndef get(k):\n    return CACHE.get(k)\n"})
    rb.git("revert", "--no-edit", "HEAD")
    shas["revert"] = rb.git("rev-parse", "HEAD").strip()
    rb.t += 3600
    shas["late"] = rb.commit("Tweak readme wording", {"README.md": "# Sample app\n"})
    return {"path": rb.path, "shas": shas, "builder": rb}


@pytest.fixture()
def big_repo(tmp_path: Path) -> dict[str, object]:
    """A repo whose last commit is a massive (1,000+ line) multi-module 'agent PR'."""
    rb = RepoBuilder(tmp_path / "big")
    base = rb.commit("base", {"src/__init__.py": "", "src/core.py": "def core():\n    return 1\n", "src/util.py": "from src.core import core\n\n\ndef util():\n    return core()\n"})
    files: dict[str, str] = {}
    for i in range(6):
        body = "\n".join(
            f"def handler_{i}_{j}(request):\n    if request.get('x') and request.get('y'):\n        return core() + {j}\n    try:\n        return {j}\n    except ValueError:\n        raise\n"
            for j in range(30)
        )
        files[f"src/handlers/h{i}.py"] = "from src.core import core\n\n\n" + body + "\n"
    files["docs/guide.md"] = "\n".join(f"Line {k} of the guide." for k in range(120)) + "\n"
    files["src/auth/session.py"] = "import hmac\n\nSECRET = 'x'\n\n\ndef verify(token, sig):\n    if not token:\n        return False\n    return hmac.compare_digest(token, sig)\n"
    files["package-lock.json"] = "{\n" + ",\n".join(f'  "dep{k}": "1.0.{k}"' for k in range(80)) + "\n}\n"
    head = rb.commit("Agent PR: add handlers, auth session, docs", files)
    return {"path": rb.path, "base": base, "head": head}
