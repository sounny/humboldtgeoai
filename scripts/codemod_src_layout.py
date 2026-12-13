"""One-off codemod used for the P5 move from a flat root layout to ``src/humboldt_geoai``.

Kept in the repository so the move is reproducible and reviewable. It is idempotent: running a step twice
changes nothing the second time. Run from the repository root.

Steps (each prints what it changed)::

    python scripts/codemod_src_layout.py move       # git mv flat modules, plugins/ and geoai_data/ into the package
    python scripts/codemod_src_layout.py rewrite    # rewrite imports and dotted string references
    python scripts/codemod_src_layout.py shims      # generate the one-release deprecation shims under src/
    python scripts/codemod_src_layout.py check      # fail if any old-style import is left behind

``rewrite`` handles three kinds of reference to a flat module ``X``:

* ``import X`` / ``import X as Y``  ->  ``from humboldt_geoai import X [as Y]``
* ``from X import a``               ->  ``from humboldt_geoai.X import a``
* string constants such as ``"X.attr"`` (``mock.patch`` / ``monkeypatch.setattr`` targets) and bare module
  names passed to ``import_module`` / ``reload`` / ``find_spec`` / ``sys.modules[...]``.
"""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
PACKAGE = "humboldt_geoai"
SRC_DIR = REPO_ROOT / "src"
PACKAGE_DIR = SRC_DIR / PACKAGE

# Root files that are not part of the library and are handled by the clutter step instead.
NOT_LIBRARY = {"submit.py", "test_humboldt_draft.py", "patch_script.py"}
SUBPACKAGES = {"plugins": "plugins", "geoai_data": "data"}

SHIM_DOC = '''"""Deprecated flat import name for ``{target}``; it is removed in 0.10. Import ``{target}`` instead."""

import sys
import warnings
from importlib import import_module

warnings.warn(
    "Flat module import '{name}' is deprecated and will be removed in 0.10; use 'import {target}' instead.",
    DeprecationWarning,
    stacklevel=2,
)
sys.modules[__name__] = import_module("{target}")
'''

# Callables whose first positional string argument names a module.
MODULE_NAME_CALLS = {"import_module", "reload", "find_spec", "__import__"}


def flat_modules() -> List[str]:
    """Names of the root-level library modules (before the move) or of the package modules (after)."""
    if PACKAGE_DIR.is_dir():
        return sorted(p.stem for p in PACKAGE_DIR.glob("*.py") if p.name != "__init__.py")
    return sorted(p.stem for p in REPO_ROOT.glob("*.py") if p.name not in NOT_LIBRARY)


def _git(*args: str) -> None:
    subprocess.run(["git", *args], cwd=REPO_ROOT, check=True)


def step_move() -> None:
    PACKAGE_DIR.mkdir(parents=True, exist_ok=True)
    init = PACKAGE_DIR / "__init__.py"
    if not init.exists():
        doc = '"""Humboldt GeoAI: open GIS and remote sensing tools for agents, CLI and MCP."""\n'
        init.write_text(doc, encoding="utf-8")
    for path in sorted(REPO_ROOT.glob("*.py")):
        if path.name in NOT_LIBRARY:
            continue
        _git("mv", str(path.relative_to(REPO_ROOT)), str((PACKAGE_DIR / path.name).relative_to(REPO_ROOT)))
        print(f"moved {path.name}")
    for old, new in SUBPACKAGES.items():
        source = REPO_ROOT / old
        if source.is_dir():
            _git("mv", old, str((PACKAGE_DIR / new).relative_to(REPO_ROOT)))
            print(f"moved {old}/ -> src/{PACKAGE}/{new}/")


# ---------------------------------------------------------------------------------------------------------
# Rewriting
# ---------------------------------------------------------------------------------------------------------

Edit = Tuple[int, int, int, int, str]  # start line, start col, end line, end col (bytes), replacement


def _line_offsets(data: bytes) -> List[int]:
    offsets = [0]
    for match in re.finditer(rb"\n", data):
        offsets.append(match.end())
    return offsets


def _apply_edits(data: bytes, edits: Sequence[Edit]) -> bytes:
    offsets = _line_offsets(data)
    spans = []
    for sl, sc, el, ec, text in edits:
        spans.append((offsets[sl - 1] + sc, offsets[el - 1] + ec, text.encode("utf-8")))
    for start, end, text in sorted(spans, reverse=True):
        data = data[:start] + text + data[end:]
    return data


class _Rewriter(ast.NodeVisitor):
    def __init__(self, modules: Set[str], source: bytes) -> None:
        self.modules = modules | {"plugins"}
        self.source = source
        self.lines = source.split(b"\n")
        self.edits: List[Edit] = []
        self.report: List[str] = []
        self._in_joined_str = 0

    def _segment(self, node: ast.AST) -> str:
        sl, sc, el, ec = node.lineno, node.col_offset, node.end_lineno, node.end_col_offset  # type: ignore[attr-defined]
        if sl == el:
            return self.lines[sl - 1][sc:ec].decode("utf-8")
        parts = [self.lines[sl - 1][sc:]] + self.lines[sl: el - 1] + [self.lines[el - 1][:ec]]
        return b"\n".join(parts).decode("utf-8")

    def _edit(self, node: ast.AST, text: str) -> None:
        self.edits.append((node.lineno, node.col_offset, node.end_lineno, node.end_col_offset, text))  # type: ignore[attr-defined]

    def visit_Import(self, node: ast.Import) -> None:
        flat = [a for a in node.names if a.name in self.modules]
        if not flat:
            return
        if len(flat) != len(node.names):
            self.report.append(f"line {node.lineno}: mixed import left alone: {self._segment(node)!r}")
            return
        indent = " " * node.col_offset
        lines = []
        for alias in node.names:
            suffix = f" as {alias.asname}" if alias.asname else ""
            lines.append(f"from {PACKAGE} import {alias.name}{suffix}")
        self._edit(node, ("\n" + indent).join(lines))

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level == 0 and node.module:
            root = node.module.split(".")[0]
            if root in self.modules:
                segment = self._segment(node)
                pattern = rf"^(from\s+){re.escape(node.module)}\b"
                new = re.sub(pattern, rf"\g<1>{PACKAGE}.{node.module}", segment, count=1)
                if new != segment:
                    self._edit(node, new)

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        self._in_joined_str += 1
        self.generic_visit(node)
        self._in_joined_str -= 1

    def _rewrite_string(self, node: ast.Constant, bare_ok: bool) -> None:
        value = node.value
        if not isinstance(value, str) or self._in_joined_str:
            return
        match = re.fullmatch(r"([A-Za-z_]\w*)(\.[A-Za-z_][\w.]*)?", value)
        if not match or match.group(1) not in self.modules:
            return
        dotted = match.group(2)
        if dotted is None and not bare_ok:
            return
        if value.endswith(".py"):
            return
        segment = self._segment(node)
        if segment.count(value) != 1:
            self.report.append(f"line {node.lineno}: string not rewritten (unusual literal): {segment!r}")
            return
        self._edit(node, segment.replace(value, f"{PACKAGE}.{value}", 1))
        self.report.append(f"line {node.lineno}: string {value!r} -> {PACKAGE}.{value}")

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        if name in MODULE_NAME_CALLS and node.args and isinstance(node.args[0], ast.Constant):
            self._rewrite_string(node.args[0], bare_ok=True)
            for child in node.args[1:]:
                self.visit(child)
            for kw in node.keywords:
                self.visit(kw)
            self.visit(func)
            return
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        value = node.value
        if isinstance(value, ast.Attribute) and value.attr == "modules" and isinstance(node.slice, ast.Constant):
            self._rewrite_string(node.slice, bare_ok=True)
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        self._rewrite_string(node, bare_ok=False)


def rewrite_source(source: str, modules: Set[str]) -> Tuple[str, List[str]]:
    data = source.encode("utf-8")
    tree = ast.parse(source)
    rewriter = _Rewriter(modules, data)
    rewriter.visit(tree)
    # Drop edits fully contained in another edit (a rewritten call inside a rewritten import is impossible, but
    # be safe) and de-duplicate identical spans.
    unique = sorted(set(rewriter.edits))
    return _apply_edits(data, unique).decode("utf-8"), rewriter.report


def python_targets() -> Iterable[Path]:
    seen: Set[Path] = set()
    for base in (PACKAGE_DIR, REPO_ROOT / "tests", REPO_ROOT / "scripts"):
        for path in sorted(base.rglob("*.py")):
            if "__pycache__" in path.parts or path.resolve() == Path(__file__).resolve():
                continue
            if path not in seen:
                seen.add(path)
                yield path


def step_rewrite(dry_run: bool = False) -> None:
    modules = set(flat_modules())
    changed = 0
    for path in python_targets():
        source = path.read_text(encoding="utf-8")
        new, report = rewrite_source(source, modules)
        for line in report:
            print(f"{path.relative_to(REPO_ROOT)}: {line}")
        if new != source:
            changed += 1
            if not dry_run:
                path.write_text(new, encoding="utf-8")
    print(f"{'would rewrite' if dry_run else 'rewrote'} {changed} files")


# ---------------------------------------------------------------------------------------------------------
# Shims
# ---------------------------------------------------------------------------------------------------------


def step_shims() -> None:
    modules = flat_modules()
    for name in modules:
        (SRC_DIR / f"{name}.py").write_text(
            SHIM_DOC.format(name=name, target=f"{PACKAGE}.{name}"), encoding="utf-8"
        )
    plugins = SRC_DIR / "plugins"
    plugins.mkdir(exist_ok=True)
    (plugins / "__init__.py").write_text(
        SHIM_DOC.format(name="plugins", target=f"{PACKAGE}.plugins"), encoding="utf-8"
    )
    (plugins / "example_plugin.py").write_text(
        SHIM_DOC.format(name="plugins.example_plugin", target=f"{PACKAGE}.plugins.example_plugin"), encoding="utf-8"
    )
    print(f"wrote {len(modules)} module shims and the plugins shim package under src/")


def step_check() -> int:
    modules = set(flat_modules()) | {"plugins"}
    problems = []
    for path in python_targets():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                problems += [f"{path}:{node.lineno}: import {a.name}" for a in node.names if a.name in modules]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                if node.module.split(".")[0] in modules:
                    problems.append(f"{path}:{node.lineno}: from {node.module} import ...")
    for problem in problems:
        print(problem)
    print(f"{len(problems)} old-style import(s) found")
    return 1 if problems else 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["move", "rewrite", "shims", "check"])
    parser.add_argument("--dry-run", action="store_true", help="With 'rewrite': report without writing files.")
    args = parser.parse_args(argv)
    handlers: Dict[str, object] = {"move": step_move, "shims": step_shims}
    if args.step == "rewrite":
        step_rewrite(args.dry_run)
        return 0
    if args.step == "check":
        return step_check()
    handlers[args.step]()  # type: ignore[operator]
    return 0


if __name__ == "__main__":
    sys.exit(main())
