"""Check the API reference pages against the package sources.

Reads the sources with ast and never imports the scientific packages. For each
page it checks that:

- the command table matches the package's [project.scripts];
- every "## module" heading names a module file;
- every "### name" heading names a top-level function, class or constant there;
- every {py:function} signature and every docstring block matches the code.

    python docs/scripts/check_api_pages.py          # exit 1 on any difference
    python docs/scripts/check_api_pages.py --fix    # rewrite signatures and docstrings from the code
"""

import ast
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAGES = {
    "io-api.md": "casm_io",
    "vis-analysis-api.md": "casm_vis_analysis",
    "calibrator-api.md": "casm_calibrator",
}
COMMAND_ROW = re.compile(r"^\| `([\w.-]+)` \| `([\w.:]+)` \|$")
FUNCTION = re.compile(r"^```\{py:function\} (.+)$")
DOC_START, DOC_END = "````text", "````"


def module_file(package_dir, module):
    """The module's source file, in a flat or a src/ layout."""
    parts = module.removesuffix(".__init__").split(".")
    for root in (package_dir, package_dir / "src"):
        base = root.joinpath(*parts)
        for path in (base.with_suffix(".py"), base / "__init__.py"):
            if path.is_file():
                return path
    return None


def top_level(tree):
    """name -> node for functions, classes and assigned names at module level."""
    names = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names[node.name] = node
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    names[target.id] = node
    return names


def signature(node):
    text = f"{node.name}({ast.unparse(node.args)})"
    return text + (f" -> {ast.unparse(node.returns)}" if node.returns else "")


def docstring(node):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return (ast.get_docstring(node) or "").strip()
    return None


def check_page(page, package, fix):
    package_dir = ROOT / "packages" / package
    scripts = tomllib.loads((package_dir / "pyproject.toml").read_text())["project"].get("scripts", {})
    lines = page.read_text().splitlines()
    problems, documented = [], {}
    module, names, node = None, {}, None
    i = 0
    while i < len(lines):
        line, where = lines[i], f"{page.name}:{i + 1}"
        if row := COMMAND_ROW.match(line):
            documented[row[1]] = row[2]
        elif line.startswith("## "):
            module, names, node = line[3:].strip(), {}, None
            if module != package and not module.startswith(package + "."):
                module = None  # a prose section, not a module
            elif (path := module_file(package_dir, module)) is None:
                problems.append(f"{where}: no module file for {module}")
                module = None
            else:
                names = top_level(ast.parse(path.read_text()))
        elif line.startswith("### ") and module:
            node = names.get(line[4:].strip())
            if node is None:
                problems.append(f"{where}: {module} has no top-level {line[4:].strip()}")
        elif (directive := FUNCTION.match(line)) and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if signature(node) != directive[1]:
                problems.append(f"{where}: signature differs from the code")
                lines[i] = f"```{{py:function}} {signature(node)}"
        elif line == DOC_START and node is not None and (code_doc := docstring(node)) is not None:
            end = lines.index(DOC_END, i + 1)
            if "\n".join(lines[i + 1:end]).strip() != code_doc:
                problems.append(f"{where}: docstring differs from the code")
                lines[i + 1:end] = code_doc.splitlines()
                end = i + 1 + len(code_doc.splitlines())
            node, i = None, end
        i += 1
    for command in sorted(set(scripts) | set(documented)):
        if scripts.get(command) != documented.get(command):
            problems.append(f"{page.name}: command {command} is {documented.get(command)} in the page, "
                            f"{scripts.get(command)} in pyproject.toml")
    if fix:
        page.write_text("\n".join(lines) + "\n")
    return problems


def main(argv):
    pages = [(ROOT / "docs" / "docs" / "packages" / name, package) for name, package in PAGES.items()]
    if "--fix" in argv:
        for page, package in pages:
            check_page(page, package, fix=True)
    # After --fix, what is left needs a hand edit: command tables, headings, names.
    problems = [p for page, package in pages for p in check_page(page, package, fix=False)]
    for problem in problems:
        print(problem)
    print(f"check_api_pages: {len(problems)} difference(s) in {len(pages)} pages")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
