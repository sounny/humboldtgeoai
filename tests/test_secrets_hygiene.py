"""Local environment files must never be tracked; only the template may be."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout


@pytest.fixture(scope="module")
def tracked_files():
    try:
        return set(_git("ls-files").splitlines())
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")


def test_dot_env_is_not_tracked(tracked_files):
    assert ".env" not in tracked_files


def test_dot_env_is_gitignored_but_template_is_not():
    try:
        ignored = subprocess.run(["git", "check-ignore", ".env"], cwd=REPO_ROOT, capture_output=True, text=True)
        template = subprocess.run(["git", "check-ignore", ".env.example"], cwd=REPO_ROOT, capture_output=True, text=True)
    except OSError:
        pytest.skip("git unavailable")
    assert ignored.returncode == 0
    assert template.returncode == 1


def test_env_template_exists_and_holds_no_real_key(tracked_files):
    assert ".env.example" in tracked_files
    text = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    for line in text.splitlines():
        if line.startswith("OPENAI_API_KEY=") or line.startswith("GEMINI_API_KEY=") or line.startswith("OPENROUTER_API_KEY="):
            value = line.split("=", 1)[1].strip().strip('"').strip("'")
            assert value in ("", "unused", "your-key-here", "sk-...") or value.startswith("your"), line


def test_gitignore_blocks_env_variants():
    text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".env" in text
    assert ".env.*" in text and "!.env.example" in text
