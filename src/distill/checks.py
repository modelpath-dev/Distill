"""Format checks per task, and a parse check for code tasks."""

import ast
import json
import re
import statistics

CODE_TASKS = {"unit-test", "lint-fix", "docstring"}
FENCE = re.compile(r"```(?:python|py)?\n(.*?)```", re.DOTALL)


def _json(s: str):
    try:
        return json.loads(s)
    except ValueError:
        return None


def commit_message(s: str) -> bool:
    first = s.strip().splitlines()[0] if s.strip() else ""
    return 0 < len(first) <= 72 and not first.startswith(("#", "*", "`", "-"))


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


def unit_test(s: str) -> bool:
    """Python that parses and defines at least one test_* function or Test* method."""
    blocks = FENCE.findall(s) or [s]
    found = False
    for b in blocks:
        try:
            tree = ast.parse(b)
        except SyntaxError:
            return False
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                found = True
    return found


def valid(task: str, s: str, teacher: list[str]) -> bool:
    if task == "commit-message":
        return commit_message(s)
    if task == "unit-test":
        return unit_test(s)
    return generic(s, teacher)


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
