"""Format checks per task, and a parse check for code tasks."""

import ast
import json
import re
import statistics

CODE_TASKS = {"unit-test", "lint-fix", "docstring", "type-hints"}
# Pair every complete fence before deciding whether its language is Python.
# Otherwise a non-Python fence's closing line can look like an unlabeled opener.
FENCE = re.compile(
    r"^ {0,3}(```|~~~(?!~))([^`\r\n]*)\r?\n(.*?)^ {0,3}\1[ \t]*\r?$",
    re.MULTILINE | re.DOTALL,
)
JS_FENCE = re.compile(
    r"^ {0,3}```[ \t]*(?i:javascript|typescript|js|jsx|ts|tsx)[ \t]*\r?\n(.*?)^ {0,3}```[ \t]*\r?$",
    re.MULTILINE | re.DOTALL,
)
# A JSDoc comment that says something, with code after it. An import or a string only counts as the name
# of a member, so a file header above an import or 'use strict' doesn't pass. With a quote or a slash
# before it on the line, the comment is quoted or commented out.
JSDOC = re.compile(
    r"""^[^"'`/\n]*/\*\*(?!/|[\s*]*\*/)(?>.*?\*/)"""
    r"""(?:\s|//[^\n]*|/\*(?!\*)(?>.*?\*/))*+"""  # a lint or compiler comment may come in between
    r"""(?:(?!import\b)[\w$@#*\[]|(?:import|"[^"\n]*"|'[^'\n]*')\s*[(<:=?])""",
    re.MULTILINE | re.DOTALL,
)
# Skip comments and quoted examples before looking for a standalone Jest/Vitest call.
# Only template literals can span unescaped line endings.
JS_NON_CODE = re.compile(
    r"""//[^\n]*|/\*.*?(?:\*/|\Z)|"(?:\\(?:\r\n|.)|[^"\\\r\n])*"|'(?:\\(?:\r\n|.)|[^'\\\r\n])*'|`(?:\\.|[^`\\])*`""",
    re.DOTALL,
)
JS_TEST_CALL = re.compile(
    r"(?:^|[;{])[ \t]*(?:(?:test|describe|it)\.each|(?:it|test)\.(?:only|concurrent)|test|it|describe)\s*\(",
    re.MULTILINE,
)
# a line that starts a new markdown block (list, heading, quote, fence, rule)
BLOCK = re.compile(r" {0,3}(?:[-*+]\s|\d+[.)]\s|#|>|```|~~~|(?:\*[ \t]*){3,}$|(?:_[ \t]*){3,}$)")


def _json(s: str):
    try:
        return json.loads(s)
    except ValueError:
        return None


# A chatty opening can fill a line by itself. On the same line as the
# subject, only reject a commit message label ("Commit message: fix ...").
COMMIT_MESSAGE_PREAMBLE = re.compile(
    r"(?:sure|certainly|of course)[.!]?$"
    r"|(?:sure|certainly|of course|here(?:['’]s| is| are)|to (?:create|write|summari[sz]e))\b.*:$"
    r"|(?:(?:sure|certainly|of course)[!,.]?\s+)?"
    r"(?:here(?:['’]s|\s+is)\s+(?:a|the|your)\s+[^:]*?)?"
    r"(?:suggested )?commit message(?:\s+for\s+[^:]+)?\s*:",
    re.IGNORECASE,
)


def commit_message(s: str) -> bool:
    first = s.strip().splitlines()[0] if s.strip() else ""
    return (
        0 < len(first) <= 72
        and not first.startswith(("#", "*", "`", "-", "~~~"))
        and not COMMIT_MESSAGE_PREAMBLE.match(first)
    )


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
        (isinstance(base, ast.Name) and base.id in {"TestCase", "IsolatedAsyncioTestCase"})
        or (isinstance(base, ast.Attribute) and base.attr in {"TestCase", "IsolatedAsyncioTestCase"})
        for base in node.bases
    )


def _python_blocks(s: str) -> list[str]:
    return [
        block
        for _, label, block in FENCE.findall(s)
        if label.strip().lower() in {"", "python", "python3", "py"}
    ]


def unit_test(s: str) -> bool:
    """A fenced Jest/Vitest call or Python that parses and defines a collectable test.

    Only module-level test_* functions and test_* methods directly on a
    supported test class (Test*, TestCase or IsolatedAsyncioTestCase) count; a test_*
    nested in a helper or on a plain class is never collected.
    """
    for block in JS_FENCE.findall(s):
        if JS_TEST_CALL.search(JS_NON_CODE.sub(" ", block)):
            return True

    blocks = _python_blocks(s) or [s]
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


def docstring(s: str) -> bool:
    """Look for a docstring (Python) or JSDoc comment (JS/TS) on a function, method, or class."""
    if JSDOC.search(s):
        return True
    for block in _python_blocks(s) or [s.strip()]:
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
    blocks = _python_blocks(s) or [s]
    try:
        for b in blocks:
            ast.parse(b)
    except SyntaxError:
        return False
    return True
