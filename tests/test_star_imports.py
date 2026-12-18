import ast
import glob

def test_no_star_imports():
    """
    Test that no top-level module or plugin uses 'from module import *'.
    Includes an allowlist for current offenders.
    """
    allowlist = []  # Add files here if they need an exception (e.g., 'plugins/old_plugin.py')

    files_to_check = glob.glob("src/humboldt_geoai/*.py") + glob.glob("src/humboldt_geoai/plugins/*.py")
    offenders = []
    parse_failures = []

    for file_path in files_to_check:
        if file_path in allowlist:
            continue

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                tree = ast.parse(f.read(), filename=file_path)
        except (OSError, SyntaxError) as e:
            parse_failures.append(f"{file_path}: {e}")
            continue

        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if any(alias.name == "*" for alias in node.names):
                    offenders.append(f"{file_path}:{node.lineno}")

    assert not parse_failures, "Could not parse: " + "; ".join(parse_failures)
    assert not offenders, f"Found 'from module import *' in the following files:\n" + "\n".join(offenders)
