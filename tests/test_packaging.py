import ast
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).parent.parent


def _imported_packages() -> set[str]:
    """Top-level names of every third-party package that the source code imports."""
    names = set()
    for path in (ROOT / "src").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names.add(node.module.split(".")[0])
    return names - set(sys.stdlib_module_names) - {"alloy_rag"}


def test_every_imported_package_is_a_declared_dependency():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    # A package is installed as "sentence-transformers" but imported as "sentence_transformers".
    declared = {re.split(r"[<>=!~ ]", dep)[0].lower().replace("-", "_") for dep in project["dependencies"]}
    assert _imported_packages() <= declared
    assert project["description"] != "Add your description here"
