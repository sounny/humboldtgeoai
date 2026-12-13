"""Guard against bare ``except:`` and a growing number of blind ``except Exception`` handlers.

Tools that call upstream services catch ``Exception`` at the tool boundary so they can return a structured
error payload instead of crashing the agent loop. That is intentional, so the count is a ratchet: it may only
go down. Bare ``except:`` (which also catches KeyboardInterrupt and SystemExit) is never allowed.
"""

import ast
from pathlib import Path

MAX_BLIND_EXCEPT_EXCEPTION = 46


def _handlers(base_dir: Path):
    py_files = sorted(base_dir.glob("src/humboldt_geoai/*.py")) + sorted(base_dir.glob("src/humboldt_geoai/plugins/*.py"))
    for file_path in py_files:
        tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                yield file_path.name, node


def test_no_bare_except():
    base_dir = Path(__file__).parent.parent
    bare = [f"{name}:{node.lineno}" for name, node in _handlers(base_dir) if node.type is None]
    assert not bare, f"Bare except found (use a specific exception type): {bare}"


def test_blind_except_exception_count_does_not_grow():
    base_dir = Path(__file__).parent.parent
    blind = [
        f"{name}:{node.lineno}"
        for name, node in _handlers(base_dir)
        if isinstance(node.type, ast.Name) and node.type.id == "Exception"
    ]
    assert len(blind) <= MAX_BLIND_EXCEPT_EXCEPTION, (
        f"`except Exception` handlers grew to {len(blind)} (limit {MAX_BLIND_EXCEPT_EXCEPTION}). "
        f"Catch specific exceptions or lower the limit as handlers are removed: {blind}"
    )
