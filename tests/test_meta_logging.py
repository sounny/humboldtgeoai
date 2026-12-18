"""Importing a module must not configure the root logger.

``logging.basicConfig`` belongs in entry points (``main()`` functions or an ``if __name__ == "__main__"``
block). A call at import time silently changes logging for every program that imports the module.
"""

import ast
from glob import glob


def _is_main_guard(node: ast.If) -> bool:
    test = node.test
    return (
        isinstance(test, ast.Compare)
        and isinstance(test.left, ast.Name)
        and test.left.id == "__name__"
        and len(test.comparators) == 1
        and isinstance(test.comparators[0], ast.Constant)
        and test.comparators[0].value == "__main__"
    )


def _is_basicconfig(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "basicConfig"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "logging"
    )


def import_time_basicconfig_calls(tree: ast.Module) -> list[int]:
    """Return line numbers of basicConfig calls that run at import time."""
    found: list[int] = []

    def visit(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            return
        if isinstance(node, ast.If) and _is_main_guard(node):
            return
        if _is_basicconfig(node):
            found.append(node.lineno)
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(tree)
    return found


def test_no_logging_basicconfig_at_import_time():
    errors = []
    for filepath in sorted(glob("src/humboldt_geoai/*.py") + glob("src/humboldt_geoai/plugins/*.py")):
        with open(filepath, "r", encoding="utf-8") as handle:
            tree = ast.parse(handle.read(), filename=filepath)
        for lineno in import_time_basicconfig_calls(tree):
            errors.append(f"{filepath}:{lineno}: logging.basicConfig() runs at import time")
    assert not errors, "\n".join(errors)


def test_detector_flags_module_level_call_and_ignores_entry_points():
    flagged = ast.parse("import logging\nlogging.basicConfig(level=10)\n")
    assert import_time_basicconfig_calls(flagged) == [2]

    in_function = ast.parse("import logging\ndef main():\n    logging.basicConfig(level=10)\n")
    assert import_time_basicconfig_calls(in_function) == []

    in_guard = ast.parse('import logging\nif __name__ == "__main__":\n    logging.basicConfig(level=10)\n')
    assert import_time_basicconfig_calls(in_guard) == []
