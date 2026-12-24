"""Format checks per task, and a parse check for code tasks."""

import ast
import json
import re
import statistics

CODE_TASKS = {"unit-test", "lint-fix", "docstring"}
FENCE = re.compile(r"```(?:python|py)?\n(.*?)```", re.DOTALL)
JS_FENCE = re.compile(
    r"^ {0,3}```(?:javascript|typescript|js|jsx|ts|tsx)[ \t]*\r?\n(.*?)^ {0,3}```[ \t]*\r?$",
    re.MULTILINE | re.DOTALL,
)
# Skip comments and quoted examples before looking for a standalone Jest/Vitest call.
JS_NON_CODE = re.compile(
    r"""//[^\n]*|/\*.*?(?:\*/|\Z)|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|`(?:\\.|[^`\\])*`"""
    r"""|/(?:\\.|\[(?:\\.|[^\]\\\n]){,99}\]|[^/\\\[\n])+/""",  # a regex like /[/*]/ doesn't open a comment
    re.DOTALL,
)
# What a JSDoc comment can sit on. Above an import or "use strict" it's a file header.
JSDOC_TARGET = re.compile(r"""\s*(?!import\b|["']use )[\w$@#*\["']""")
JS_TEST_CALL = re.compile(
    r"(?:^|[;{])[ \t]*(?:(?:test|describe|it)\.each|(?:it|test)\.only|test|it|describe)\s*\(", re.MULTILINE
)
# a line that starts a new markdown block (list, heading, quote, fence, rule)
BLOCK = re.compile(r" {0,3}(?:[-*+]\s|\d+[.)]\s|#|>|```|~~~|(?:\*[ \t]*){3,}$|(?:_[ \t]*){3,}$)")


def _json(s: str):
    try:
        return json.loads(s)
    except ValueError:
        return None


def commit_message(s: str) -> bool:
    first = s.strip().splitlines()[0] if s.strip() else ""
    return 0 < len(first) <= 72 and not first.startswith(("#", "*", "`", "-"))


def pr_description(s: str) -> bool:
    lines = s.strip().splitlines()
    if not lines or re.match(r"#{1,6}(?:\s|$)|```|~~~", lines[0]):
        return False
    for ln in lines[1:]:
        if re.fullmatch(r" {0,3}(?:=+|-+)[ \t]*", ln):
            return False
        if not ln.strip() or BLOCK.match(ln):
            break
    return True


def generic(s: str, teacher: list[str]) -> bool:
    """Match the shape of the teacher's answers: JSON keys, one line or not, rough length."""
    s = s.strip()
    if not s:
        return False
    objs = [_json(t) for t in teacher]
    if sum(isinstance(o, dict) for o in objs) >= 0.8 * len(objs):
        keys = statistics.mode(tuple(sorted(o)) for o in objs if isinstance(o, dict))
        got = _json(s)
        return isinstance(got, dict) and tuple(sorted(got)) == keys
    if all("\n" not in t.strip() for t in teacher) and "\n" in s:
        return False
    mid = statistics.median(len(t) for t in teacher)
    return mid / 4 <= len(s) <= mid * 4


def _is_test_func(node: ast.stmt) -> bool:
    return isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")


def _is_test_class(node: ast.ClassDef) -> bool:
    if node.name.startswith("Test"):
        return True
    return any(
        (isinstance(base, ast.Name) and base.id == "TestCase")
        or (isinstance(base, ast.Attribute) and base.attr == "TestCase")
        for base in node.bases
    )


def unit_test(s: str) -> bool:
    """A fenced Jest/Vitest call or Python that parses and defines a collectable test.

    Only module-level test_* functions and test_* methods directly on a
    supported test class (Test* or a TestCase subclass) count; a test_*
    nested in a helper or on a plain class is never collected.
    """
    for block in JS_FENCE.findall(s):
        if JS_TEST_CALL.search(JS_NON_CODE.sub(" ", block)):
            return True

    blocks = FENCE.findall(s) or [s]
    found = False
    for b in blocks:
        try:
            tree = ast.parse(b)
        except SyntaxError:
            return False
        found = found or any(
            _is_test_func(node)
            or (
                isinstance(node, ast.ClassDef) and _is_test_class(node) and any(map(_is_test_func, node.body))
            )
            for node in tree.body
        )
    return found


def valid(task: str, s: str, teacher: list[str]) -> bool:
    if task == "commit-message":
        return commit_message(s)
    if task == "unit-test":
        return unit_test(s)
    if task == "pr-description":
        return pr_description(s)
    if task == "docstring":
        return docstring(s)
    return generic(s, teacher)


def _has_jsdoc(block: str) -> bool:
    """A /** ... */ comment that says something, right above code."""
    return any(
        m[0].startswith("/**") and m[0].strip("/* \t\r\n") and JSDOC_TARGET.match(block, m.end())
        for m in JS_NON_CODE.finditer(block)
    )


def docstring(s: str) -> bool:
    """Look for a docstring (Python) or JSDoc comment (JS/TS) on a function, method, or class."""
    if any(_has_jsdoc(block) for block in JS_FENCE.findall(s)):
        return True
    for block in FENCE.findall(s) or [s.strip()]:
        try:
            tree = ast.parse(block)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and ast.get_docstring(
                node
            ):
                return True
    return False


def parses(s: str) -> bool:
    """Python in the answer (fenced blocks, or the whole thing) parses."""
    # SHORTCUT: parse check only. The plan's runs_ok applies the output in a temp
    # checkout and runs tests; that needs repo state we don't capture yet.
    blocks = FENCE.findall(s) or [s]
    try:
        for b in blocks:
            ast.parse(b)
    except SyntaxError:
        return False
    return True
