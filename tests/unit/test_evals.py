import json
import sqlite3
import statistics
import subprocess

import httpx
import numpy as np
import pytest
from typer.testing import CliRunner

from distill import checks, config, evals, notify, store, tasks
from distill.cli import app
from distill.cli.evals import show
from distill.evals import Scores

R = config.Ready()  # match 0.50, format 0.98, runs_ok_delta 0.05
OK = {"n": 30, "match": 0.50, "base": 0.49, "fmt": 0.98}


def test_gate_passes_at_the_thresholds():
    assert evals.gate(Scores(**OK), R) == []
    # a messy teacher lowers the format bar to its own rate
    assert evals.gate(Scores(**{**OK, "fmt": 0.90, "teacher_fmt": 0.90}), R) == []
    assert evals.gate(Scores(**OK, runs_ok=0.85, teacher_runs_ok=0.90), R) == []


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"n": 29}, "holdout"),
        ({"match": 0.499, "base": 0.40}, "match"),
        ({"base": 0.50}, "untrained"),  # equal to the base model isn't better
        ({"fmt": 0.979}, "format"),
        ({"fmt": 0.899, "teacher_fmt": 0.90}, "format"),
        ({"runs_ok": 0.849, "teacher_runs_ok": 0.90}, "code"),
    ],
)
def test_gate_fails_just_past_each_threshold(change, reason):
    why = evals.gate(Scores(**{**OK, **change}), R)
    assert len(why) == 1 and reason in why[0]


@pytest.mark.parametrize(
    ("s", "ok"),
    [
        ("Fix crash on empty input", True),
        ("Fix crash on empty input\n\nLonger body here.", True),
        ("Here's a commit message:\n\nfix: handle empty input", False),
        ("Here is the commit message for this diff:", False),
        ("Sure! Here's a commit message:", False),
        ("Sure!\n\nfix: handle empty input", False),
        ("Of course.\n\nfix: handle empty input", False),
        ("Sure up test coverage", True),
        ("Commit message: fix: handle empty input", False),
        ("  HERE’S THE COMMIT MESSAGE :\nfix: handle empty input", False),
        ("Sure, here is a commit message for your changes: fix: handle empty input", False),
        ("Here's a suggested commit message: fix: handle empty input", False),
        ("Here's a clear and concise commit message:", False),
        ("Here is a commit message based on the diff:", False),
        ("To summarize the changes in the `tasks.py` file:", False),
        ("To be able to test it, split the parser", True),
        ("sure: fix compatibility with Python 3.12", True),
        ("Edited Django 1.4 release notes:", True),
        ("Commit message parser: handle colons", True),
        ("Here's a commit message parser: add tests", True),
        ('Fix: reject "Here\'s a commit message:" in subjects', True),
        ("Fix crash on empty input\n\nHere is the commit message for this diff:", True),
        ("Here is a commit message parser", True),
        ("x" * 73, False),
        ("**feat**: add thing", False),
        ("# Summary", False),
        ("~~~\nfix: handle empty input\n~~~", False),
        ("\n  ~~~text\nfix: handle empty input\n~~~", False),
        ("~~~~text\nfix: handle empty input\n~~~~", False),
        ("~5% faster startup", True),
        ("~~draft~~", True),
        ("Fix parser\n\n~~~text\nexample\n~~~", True),
        ("", False),
    ],
)
def test_commit_message_format(s, ok):
    assert checks.valid("commit-message", s, []) is ok


@pytest.mark.parametrize(
    ("s", "ok"),
    [
        ("def test_add():\n    assert add(1, 2) == 3", True),
        ("```python\ndef test_add():\n    assert add(1, 2) == 3\n```", True),
        ("```py\nasync def test_fetch():\n    assert await fetch()\n```", True),
        ("class TestAdd:\n    def test_add(self):\n        assert add(1, 2) == 3", True),
        ("Here are the tests:\n\n```python\ndef test_add():\n    assert add(1, 2) == 3\n```", True),
        ("def add(a, b):\n    return a + b", False),
        ("class TestAdd:\n    def helper(self):\n        return 3", False),
        (
            "class AddTests(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(1, 2), 3)",
            True,
        ),
        (
            "class FetchTests(unittest.IsolatedAsyncioTestCase):\n    async def test_fetch(self):\n        pass",
            True,
        ),
        (
            "class FetchTests(IsolatedAsyncioTestCase):\n    async def test_fetch(self):\n        pass",
            True,
        ),
        (
            "class FetchTests(MyIsolatedAsyncioTestCase):\n    async def test_fetch(self):\n        pass",
            False,
        ),
        # Like TestCase, any qualified base ending in the exact class name
        # counts, so a re-exported IsolatedAsyncioTestCase still works.
        (
            "class FetchTests(custom.IsolatedAsyncioTestCase):\n    async def test_fetch(self):\n        pass",
            True,
        ),
        ("def helper():\n    def test_add():\n        assert add(1, 2) == 3", False),
        ("class Helper:\n    def test_add(self):\n        assert add(1, 2) == 3", False),
        ("def test_add(:\n    assert True", False),
        ("```text\n~~~ts\ntest('example', () => {})\n~~~\n```", False),
        ('```python\nsample = """\n~~~ts\ntest("example", () => {})\n~~~\n"""\n```', False),
        ('```\nsample = """\n~~~ts\ntest("example", () => {})\n~~~\n"""\n```', False),
        ("```python\nx = 1\n```\n~~~js\ntest('add', () => {})\n~~~", True),
        ("~~~js\ntest('add', () => {})\n~~~", True),
        ("~~~typescript\r\nit('add', () => {})\r\n~~~", True),
        ("~~~ts\ntest('add', () => {})\n```", False),
        ("```ts\ntest('add', () => {})\n~~~", False),
        ("~~~tsx\n// test('add', () => {})\n~~~", False),
        ("```js\ntest('add', () => {})\n```", True),
        ("```ts\nimport { test } from 'vitest';\ntest('adds', () => { expect(1 + 1).toBe(2) })\n```", True),
        ("```tsx\ndescribe('add', () => {})\n```", True),
        ("```jsx\nit('adds', () => {})\n```", True),
        (
            (
                "```tsx\nconst Note = () => <p>Don't close this tab</p>\n\n"
                "test('shows the note', () => {\n"
                "  render(<Note />)\n"
                "  expect(screen.getByText(/close this tab/)).toBeVisible()\n"
                "})\n```"
            ),
            True,
        ),
        (
            '```jsx\nconst Note = () => <p>Say "hello</p>\n\ntest("shows the note", () => {})\n```',
            True,
        ),
        ("```js\nconst example = `Example:\ntest('hidden', () => {})\n`\n```", False),
        ("```js\nconst example = 'Example:\\\ntest(\"hidden\", () => {})'\n```", False),
        ("```js\r\nconst example = 'Example:\\\r\ntest(\"hidden\", () => {})'\r\n```", False),
        ("```javascript\ntest('adds', () => { expect(1 + 2).toBe(3) })\n```", True),
        ("```typescript\nit('adds', () => { expect(1 + 2).toBe(3) })\n```", True),
        ("```JavaScript\ntest('adds', () => {})\n```", True),
        ("```TypeScript\r\nit('adds', () => {})\r\n```", True),
        ("```JS\ntest('adds', () => {})\n```", True),
        ("```JsX\nit('renders', () => {})\n```", True),
        ("```TS\r\ntest('adds', () => {})\r\n```", True),
        ("```TSX\r\ndescribe('button', () => {})\r\n```", True),
        ("```JavaScript\n// test('adds', () => {})\n```", False),
        ("```TSX\n\"test('adds', () => {})\"\n```", False),
        ("```JS\nTEST('adds', () => {})\n```", False),
        ("``` js\ntest('adds', () => {})\n```", True),
        ("``` TypeScript\r\nit('adds', () => {})\r\n```", True),
        ("```\tjavascript\ntest('adds', () => {})\n```", True),
        ("```  jsx\nit('renders', () => {})\n```", True),
        ("``` \tts\ndescribe('adds', () => {})\n```", True),
        ("```\tTSX\r\ndescribe('button', () => {})\r\n```", True),
        ("``` js\n// test('adds', () => {})\n```", False),
        ("```\ttsx\nconst example = \"test('adds', () => {})\"\n```", False),
        ("``` JS\nTEST('adds', () => {})\n```", False),
        ("``` text\ntest('adds', () => {})\n```", False),
        ("``` \njs\ntest('adds', () => {})\n```", False),
        ("``` python\ndef test_add(): pass\n```", True),
        ("```json\ntest('adds', () => {})\n```", False),
        ("```js\ntest.each([[1, 2, 3]])('adds %i and %i', (a, b, total) => {})\n```", True),
        ("```ts\ndescribe.each([1, 2])('value %i', (value) => {})\n```", True),
        ("```js\nit.only('adds', () => { expect(1 + 2).toBe(3) })\n```", True),
        ("```js\nit.each([[1, 2, 3]])('adds %i and %i', (a, b, total) => {})\n```", True),
        ("```ts\ntest.only('adds', () => { expect(1 + 2).toBe(3) })\n```", True),
        ("```js\ntest.concurrent('adds', async () => { expect(1 + 1).toBe(2) })\n```", True),
        ("```ts\nit.concurrent('adds', async () => { expect(1 + 1).toBe(2) })\n```", True),
        ("```ts\n// test.concurrent('adds', async () => { expect(1 + 1).toBe(2) })\n```", False),
        ("```ts\nobj.test.concurrent('adds', async () => { expect(1 + 1).toBe(2) })\n```", False),
        ("```ts\nconst x = 1\n```", False),
        ("```js\nlatest()\n```", False),
        ("```js\n/abc/.test(value)\n```", False),
        ("```ts\n// test('add', () => {})\n```", False),
        ("```jsx\n/*\nit('add', () => {})\n*/\n```", False),
        ("```tsx\nconst example = \"describe('add', () => {})\"\n```", False),
        ("test('add', () => {})", False),
        ("```python\ntest('add')\n```", False),
        ("", False),
        ("I would write a test for add.", False),
    ],
)
def test_unit_test_format(s, ok):
    assert checks.valid("unit-test", s, []) is ok


@pytest.mark.parametrize(
    ("answer", "ok"),
    [
        ("Fix retry handling\n\n## Tests\n- Unit tests pass.", True),
        ("  \n  #123: Fix retry handling  ", True),
        ("\n  ", False),
        ("  ## Summary\nFix retry handling", False),
        ("Summary\n=======\nFix retry handling", False),
        ("Fix retry handling\nacross requests\n===\n\nTests pass.", False),
        ("Fix X:\n- item\n---\nTests pass.", True),
        ("Fix X.\n***\nTests\n-----\nAll pass.", True),
        ("```markdown\nFix retry handling\n```", False),
        ("~~~md\nFix retry handling\n~~~", False),
    ],
)
def test_pr_description_format(answer, ok):
    assert checks.valid("pr-description", answer, [answer]) is ok


@pytest.mark.parametrize(
    ("answer", "ok"),
    [
        ('def f():\n    """Return one."""\n    return 1', True),
        ('Example:\n```py\nasync def fetch():\n    """Fetch the data."""\n```', True),
        ('class Record:\n    """Store a record."""', True),
        ('class Record:\n    def read(self):\n        """Read a record."""', True),
        ('"""Module docstring only."""\ndef f():\n    pass', False),
        ('def f():\n    pass\n    """Too late to be a docstring."""', False),
        ('def f():\n    """   """', False),
        ('```python\ndef f(:\n    """Invalid Python."""\n```', False),
        ('"""Docstring without a definition."""', False),
        ("```ts\n/** Adds two numbers. */\nfunction add(a: number, b: number) { return a + b }\n```", True),
        ("```js\n/**\n * Reads a record.\n */\nexport async function read() {}\n```", True),
        ("```tsx\n/** Store. */\nexport class Store {}\n```", True),
        ("```js\nclass A {\n  /** Reads. */\n  read(id) { return id }\n}\n```", True),
        ("```ts\n/** Adds. */\nconst add = (a: number) => a\n```", True),
        ("```ts\n/** Adds. */\nexport const add = (a: number, b: number): number => a + b\n```", True),
        ("```ts\nclass A {\n  /** Size in bytes. */\n  get size() { return 1 }\n}\n```", True),
        ("```ts\n/** A user. */\nexport interface User { id: string }\n```", True),
        ("```ts\n/** Lists users. */\n@Component({ selector: 'users' })\nexport class Users {}\n```", True),
        ("/** Adds. */\nfunction add(a, b) { return a + b }", True),
        ("```\n/** Adds. */\nfunction add(a, b) { return a + b }\n```", True),
        ("```ts\n/** /health handler. */\nexport function health() {}\n```", True),
        ("```js\nclass Store {\n  /** Adds rows. */\n  import(rows) {}\n}\n```", True),
        ("```js\n/** Adds. */\n```\nPut this above the function.", False),
        ("```yaml\npaths:\n  - src/**/*.ts\n  - test/**/*.ts\n```", False),
        ("```js\n/** */\nfunction add(a, b) { return a + b }\n```", False),
        ('```js\nconst s = "/** Adds. */ function add() {}"\n```', False),
        ("```js\n// /** Adds. */ function add() {}\n```", False),
        (
            "```tsx\nconst A = () => <p>Don't</p>\n\n/** Shows b. */\nconst B = () => <p>Can't</p>\n```",
            True,
        ),
        (
            "```js\nconst glob = /[/*]/\n\n/** Finds a glob. */\nfunction isGlob(p) { return glob.test(p) }\n```",
            True,
        ),
        ("```js\nclass Jobs {\n  /** Starts one. */\n  'run-job'() {}\n}\n```", True),
        ("```js\n/** Adds. */\n// eslint-disable-next-line\nfunction add(a, b) { return a + b }\n```", True),
        ("```js\n/** Licence: MIT. */\nimport a from 'a'\nfunction add(a, b) { return a + b }\n```", False),
        ("```js\n/** Licence: MIT. */\n'use strict'\nfunction add(a, b) { return a + b }\n```", False),
        ("```ts\n/* Adds two numbers. */\nfunction add(a, b) { return a + b }\n```", False),
        ("```ts\nfunction add(a, b) { return a + b }\n```", False),
        ("```ts\nfunction add(a, b) { return a + b }\n/** Too late. */\n```", False),
    ],
)
def test_docstring_format(answer, ok):
    assert checks.valid("docstring", answer, [answer]) is ok


def test_generic_format_follows_teacher_shape():
    teacher = ['{"title": "Fix login"}', '{"title": "Add tests"}']
    assert checks.valid("cluster-1", '{"title": "Rename util"}', teacher)
    assert not checks.valid("cluster-1", '{"name": "x"}', teacher)
    assert not checks.valid("cluster-1", "Rename util", teacher)
    one_line = ["red, green, blue", "cat, dog, bird"]
    assert checks.valid("cluster-2", "one, two, three", one_line)
    assert not checks.valid("cluster-2", "one,\ntwo", one_line)
    assert not checks.valid("cluster-2", "x" * 200, one_line)


def test_parses():
    assert checks.parses("```python\ndef f():\n    return 1\n```")
    assert not checks.parses("```python\ndef f(:\n```")
    assert checks.parses("x = 1")


def test_parses_checks_every_fenced_block():
    # a broken second block must fail the answer, not only the first one
    two = "```python\nx = 1\n```\ntext\n```python\ndef f(:\n```"
    assert not checks.parses(two)


@pytest.mark.parametrize("label", ["python", "python3", "python  ", "py", "", "Python", "PYTHON3", "Py"])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("marker", ["```", "~~~"])
def test_python_fence_labels(label, newline, marker):
    answer = newline.join(
        [f"{marker}{label}", "def test_add():", '    """Test addition."""', "    assert 1 + 1 == 2", marker]
    )
    assert checks.unit_test(answer)
    assert checks.parses(answer)
    assert checks.docstring(answer)


@pytest.mark.parametrize("label", ["python3", "Python", "PYTHON3", "Py"])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_parses_checks_a_broken_python_block(label, newline):
    broken = newline.join([f"```{label}", "def f(:", "```"])
    two = "```python\ndef test_a():\n    pass\n```\ntext\n" + broken
    assert not checks.parses(two)
    assert not checks.unit_test(two)


@pytest.mark.parametrize("label", ["python", "PYTHON3", "Py", ""])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_python_follows_non_python_fence(label, newline):
    prefix = newline.join(["```text", "Example output", "```", "", ""])
    valid = newline.join([f"```{label}", "def test_ok():", '    """An example."""', "    assert True", "```"])
    broken = newline.join([f"```{label}", "def broken(:", "```"])
    assert checks.parses(prefix + valid)
    assert checks.unit_test(prefix + valid)
    assert checks.docstring(prefix + valid)
    assert not checks.parses(prefix + broken)


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize(("first", "last"), [("```", "```"), ("```", "~~~"), ("~~~", "```"), ("~~~", "~~~")])
def test_non_python_fence_between_python_blocks(newline, first, last):
    valid = newline.join([f"{first}Python", "def test_ok():", "    assert True", first])
    text = newline.join([f"{last}text", "Example output", last])
    broken = newline.join([f"{last}PYTHON3", "def broken(:", f"{last} "])
    mixed = (newline * 2).join([valid, text, broken])
    assert not checks.parses(mixed)
    assert not checks.unit_test(mixed)


@pytest.mark.parametrize(("opening", "closing"), [("```", "~~~"), ("~~~", "```")])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_mismatched_python_fence_markers(opening, closing, newline):
    answer = newline.join(
        [f"{opening}python", "def test_ok():", '    """Check a sum."""', "    assert 1 + 1 == 2", closing]
    )
    assert not checks.parses(answer)
    assert not checks.unit_test(answer)
    assert not checks.docstring(answer)


def test_bare_python_still_parses():
    assert checks.unit_test("def test_add():\n    assert 1 + 1 == 2")
    assert checks.parses("def test_add():\n    assert 1 + 1 == 2")


class Tok:
    def encode(self, text, add_special_tokens=False):
        return text.split(" ")

    def decode(self, ids):
        return " ".join(ids)


def emb(texts):
    # same text -> same vector; "good" answers line up with the teacher
    return np.array([[1.0, 0.0] if "fix" in t.lower() else [0.0, 1.0] for t in texts])


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("DISTILL_HOME", str(tmp_path))
    cfg = config.Config(min_examples=1, holdout_fraction=0.5, notify="macos")
    config.save(cfg)
    db = store.connect()
    for i in range(80):
        req = {"messages": [{"role": "user", "content": f"Write a commit message for change {i}"}]}
        store.add(
            db,
            {
                "source": "t",
                "model": "claude-opus-5-5",
                "request": req,
                "response": {"content": [{"type": "text", "text": f"Fix bug {i}"}]},
            },
        )
    tasks.group(db, cfg.holdout_fraction)
    tid = db.execute("select id from tasks").fetchone()[0]
    db.execute(
        "insert into runs (task_id, base_model, precision, adapter_path, started_at, finished_at, n_train)"
        " values (?, 'mlx-community/Qwen3-4B-Instruct-2507-4bit', '4bit', '/a', 1, 2, 40)",
        (tid,),
    )
    db.commit()
    sent = []
    monkeypatch.setattr(notify, "send", lambda target, text: sent.append(text) or True)
    yield db, cfg, tid, sent
    db.close()


def gen_with(student):
    return lambda repo, adapter, msgs, cap, precision: (
        student if adapter else "**Update** the code as requested in a long way"
    )


def status(db, tid):
    return db.execute("select status from tasks where id = ?", (tid,)).fetchone()[0]


def test_sim_retains_each_cosine_and_handles_zero_vectors():
    vectors = {"a": [2.0, 0.0], "b": [0.0, 3.0], "c": [-1.0, 0.0], "d": [0.0, 0.0]}
    actual = evals._sim(["a", "b", "c", "d"], ["a"] * 4, lambda texts: [vectors[t] for t in texts])
    np.testing.assert_array_equal(actual, [1.0, 0.0, -1.0, 0.0])


def test_match_interval_resamples_pairs():
    # Every trained score improves its paired base score by 1/8; resampling the two
    # populations independently would introduce variability that does not exist.
    base = np.tile([0.25, 0.75], 20)
    assert evals._match_interval(base + 0.125, base) == pytest.approx((0.125, 0.125))
    assert evals._match_interval(base, base + 0.125) == pytest.approx((-0.125, -0.125))
    assert evals._match_interval(base, base) == pytest.approx((0.0, 0.0))


def test_match_interval_small_lead_can_cross_zero():
    base = np.full(40, 0.5)
    student = np.array([0.8] * 19 + [0.3] * 21)
    low, high = evals._match_interval(student, base)
    assert low < 0 < high  # observed lead is only 3.75 percentage points
    assert -0.2 < low < high < 0.3
    assert (low, high) == evals._match_interval(student, base)


def test_match_interval_one_example_has_no_range():
    assert evals._match_interval(np.array([0.8]), np.array([0.5])) == (None, None)


def test_evaluate_reports_uncertainty_without_changing_readiness(env, monkeypatch):
    db, _cfg, tid, _sent = env
    # Stable example order: an approximately even mixture of +0.3 and -0.2
    # improvements, so the aggregate lead is positive but its interval spans zero.
    examples = evals.train.examples(db, tid, "holdout")
    by_prompt = {prompt: i for i, (_, prompt, _) in enumerate(examples)}

    def generate(repo, adapter, msgs, cap, precision):
        i = by_prompt[msgs[0]["content"]]
        return f"Fix trained {i}" if adapter else "Fix baseline"

    def embeddings(texts):
        vecs = []
        for text in texts:
            if text == "Fix baseline":
                cosine = 0.5
            elif text.startswith("Fix trained"):
                cosine = 0.8 if int(text.split()[-1]) % 2 == 0 else 0.3
            else:
                cosine = 1.0
            vecs.append([cosine, (1 - cosine * cosine) ** 0.5])
        return np.array(vecs)

    monkeypatch.setattr(evals.engine, "generate", generate)
    monkeypatch.setattr(evals.engine, "tokenizer", lambda repo: Tok())
    monkeypatch.setattr(evals.tasks, "embed", embeddings)
    runner = CliRunner()
    summary = runner.invoke(app, ["eval", "commit-message", "--scores-only"])
    assert summary.exit_code == 0, summary.output
    row = evals.latest(db, tid)
    expected = np.mean([0.8 if i % 2 == 0 else 0.3 for i in range(len(examples))])
    assert row["match_score"] == pytest.approx(expected)
    assert row["base_match"] == pytest.approx(0.5)
    assert row["n_holdout"] >= 30 and row["passed"] == 1 and status(db, tid) == "ready"
    assert row["match_diff_low"] < 0 < row["match_diff_high"]
    assert "95%" in summary.output and "points" in summary.output and "READY" in summary.output
    lead = 100 * (row["match_score"] - row["base_match"])
    interval = (
        f"{lead:+.1f} points ({100 * row['match_diff_low']:+.1f} to {100 * row['match_diff_high']:+.1f})"
    )
    assert interval in summary.output and "example 1" not in summary.output
    full = runner.invoke(app, ["eval", "commit-message"])
    assert full.exit_code == 0, full.output
    assert interval in full.output and "example 1" in full.output
    assert evals.latest(db, tid)["id"] == row["id"]  # reading the saved interval does not rerun evaluation


def test_eval_cli_omits_range_for_saved_legacy_eval(env, monkeypatch):
    db, _cfg, tid, _sent = env
    run = evals.train.last_run(db, tid)
    db.execute(
        "insert into evals (run_id, created_at, match_score, base_match, format_valid, teacher_format,"
        " n_holdout, passed, reasons, samples_json) values (?, 1, 0.55, 0.51, 1, 1, 40, 1, '[]', '[]')",
        (run["id"],),
    )
    db.commit()
    monkeypatch.setattr(evals, "evaluate", lambda *a, **k: pytest.fail("must not rerun a historical eval"))
    result = CliRunner().invoke(app, ["eval", "commit-message", "--scores-only"])
    assert result.exit_code == 0, result.output
    assert "55%" in result.output and "51%" in result.output and "READY" in result.output
    assert "95% range" not in result.output and "points" not in result.output


def test_evaluate_ready_notifies_once(env):
    db, cfg, tid, sent = env
    q = {"emb": emb, "tok": Tok(), "log": lambda s: None}
    eid = evals.evaluate(db, cfg, tid, gen=gen_with("Fix the bug"), **q)
    e = db.execute("select * from evals where id = ?", (eid,)).fetchone()
    assert e["passed"] == 1
    assert (e["match_score"], e["base_match"], e["format_valid"]) == (1.0, 0.0, 1.0)
    assert (e["match_diff_low"], e["match_diff_high"]) == (1.0, 1.0)
    assert e["n_holdout"] >= 30 and len(json.loads(e["samples_json"])) == 5
    assert status(db, tid) == "ready"
    assert len(sent) == 1 and "commit-message is ready" in sent[0]

    evals.evaluate(db, cfg, tid, gen=gen_with("Fix the bug"), **q)  # still passing: no second popup
    assert len(sent) == 1

    evals.evaluate(db, cfg, tid, gen=gen_with("Update stuff"), **q)  # fails: re-arms
    assert status(db, tid) == "training"
    evals.evaluate(db, cfg, tid, gen=gen_with("Fix the bug"), **q)
    assert len(sent) == 2
    kinds = [r[0] for r in db.execute("select kind from events order by id")]
    assert kinds == ["ready", "notified", "ready", "notified"]


def test_evaluate_persists_median_student_generation_time(env, monkeypatch):
    db, cfg, tid, _sent = env
    n = len(evals.train.examples(db, tid, "holdout"))
    ticks = iter(value for i in range(1, n + 1) for value in (float(i), i + i / 1000))
    monkeypatch.setattr(evals.time, "perf_counter", lambda: next(ticks))

    eid = evals.evaluate(db, cfg, tid, gen=gen_with("Fix the bug"), emb=emb, tok=Tok(), log=lambda s: None)

    row = db.execute("select median_generation_ms from evals where id = ?", (eid,)).fetchone()
    assert row["median_generation_ms"] == pytest.approx(statistics.median(range(1, n + 1)))


def test_connect_adds_new_eval_columns_to_existing_database(tmp_path):
    path = tmp_path / "old.db"
    with sqlite3.connect(path) as old_db:
        old_db.execute(
            "create table evals (id integer primary key, run_id integer not null, created_at real not null,"
            " match_score real not null, base_match real not null, format_valid real not null,"
            " teacher_format real not null, runs_ok real, teacher_runs_ok real, n_holdout integer not null,"
            " passed integer not null, reasons text not null, samples_json text not null)"
        )
        old_db.execute("insert into evals values (1, 1, 1, 0.55, 0.51, 1, 1, null, null, 40, 1, '[]', '[]')")

    for _ in range(2):
        db = store.connect(path)
        try:
            columns = {row[1] for row in db.execute("pragma table_info(evals)")}
            assert {"median_generation_ms", "match_diff_low", "match_diff_high"} <= columns
            row = db.execute("select * from evals where id = 1").fetchone()
            assert (row["match_score"], row["base_match"], row["passed"]) == (0.55, 0.51, 1)
            assert row["match_diff_low"] is None and row["match_diff_high"] is None
        finally:
            db.close()


def test_evaluate_not_ready_when_no_better_than_base(env):
    db, cfg, tid, sent = env
    same = lambda repo, adapter, msgs, cap, precision: "Fix the bug"
    eid = evals.evaluate(db, cfg, tid, gen=same, emb=emb, tok=Tok(), log=lambda s: None)
    e = db.execute("select * from evals where id = ?", (eid,)).fetchone()
    assert not e["passed"] and "untrained" in e["reasons"]
    assert sent == [] and status(db, tid) == "collecting"


def test_live_task_untouched(env):
    db, cfg, tid, sent = env
    db.execute("update tasks set status = 'live' where id = ?", (tid,))
    db.commit()
    evals.evaluate(db, cfg, tid, gen=gen_with("nope"), emb=emb, tok=Tok(), log=lambda s: None)
    assert status(db, tid) == "live" and sent == []


def test_eval_cli_shows_scores_and_samples(env, monkeypatch):
    db, _cfg, tid, _sent = env
    first = db.execute(
        "select capture_id from splits where task_id = ? and split = 'holdout' order by capture_id limit 1",
        (tid,),
    ).fetchone()[0]
    db.execute("update captures set model = 'gpt-6' where id = ?", (first,))
    db.commit()
    monkeypatch.setattr(evals.engine, "generate", gen_with("Fix the bug"))
    monkeypatch.setattr(evals.engine, "tokenizer", lambda repo: Tok())
    monkeypatch.setattr(evals.tasks, "embed", emb)
    r = CliRunner().invoke(app, ["eval", "commit-message"])
    assert r.exit_code == 0, r.output
    assert "READY" in r.output and "example 5" in r.output
    assert "median generation time" in r.output and "ms" in r.output
    assert "claude-opus-5-5  Fix bug" in r.output and "Qwen3 4B  Fix the bug" in r.output
    assert "gpt-6  Fix bug" in r.output  # each answer keeps the model that wrote it
    db.execute("update captures set model = 'claude-sonnet-5-5'")  # newer captures, same saved eval
    db.commit()
    r = CliRunner().invoke(app, ["eval", "commit-message"])
    assert "claude-sonnet-5-5" not in r.output and "(gpt-6 / claude-opus-5-5 100%)" in r.output
    assert "teacher" not in r.output and "student" not in r.output
    r = CliRunner().invoke(app, ["status"])
    assert "READY → distill approve" in r.output


@pytest.mark.parametrize(
    ("answer", "verdict"),
    [("Fix sample-913", "READY"), ("Update sample-913", "no better than the untrained model")],
)
def test_eval_scores_only_keeps_summary_and_omits_samples(env, monkeypatch, answer, verdict):
    db, _cfg, tid, _sent = env
    monkeypatch.setattr(evals.engine, "generate", gen_with(answer))
    monkeypatch.setattr(evals.engine, "tokenizer", lambda repo: Tok())
    monkeypatch.setattr(evals.tasks, "embed", emb)
    runner = CliRunner()
    args = ["eval", "commit-message"]
    summary = runner.invoke(app, [*args, "--scores-only"])
    assert summary.exit_code == 0, summary.output
    saved = evals.latest(db, tid)
    assert "match (Qwen3 4B, trained)" in summary.output
    assert "format valid" in summary.output and "median generation time" in summary.output
    assert "held-out examples" in summary.output and str(saved["n_holdout"]) in summary.output
    assert verdict in summary.output

    full = runner.invoke(app, args)
    assert full.exit_code == 0, full.output
    for text in ("example 1", "Write a commit message for change", "Fix bug", answer):
        assert text in full.output
        assert text not in summary.output
    assert evals.latest(db, tid)["samples_json"] == saved["samples_json"]


def test_slack_failure_never_logs_the_webhook(monkeypatch, caplog):
    def bad(url, **k):
        return httpx.Response(403, request=httpx.Request("POST", url))

    monkeypatch.setattr(notify.httpx, "post", bad)
    assert not notify.send("slack://hooks.slack.com/services/T0/B0/hushhush", "x")
    assert "hushhush" not in caplog.text and "403" in caplog.text


def test_webhook_is_not_kept_in_the_event_log(env):
    db, cfg, tid, _ = env
    cfg.notify = "slack://hooks.slack.com/services/T0/B0/hushhush"
    evals.evaluate(db, cfg, tid, gen=gen_with("Fix the bug"), emb=emb, tok=Tok(), log=lambda s: None)
    rows = db.execute("select kind, detail from events").fetchall()
    assert ("notified", "slack") in [tuple(r) for r in rows]
    assert "hushhush" not in str([tuple(r) for r in rows])


def test_samples_skip_captures_deleted_during_the_eval(env):
    db, cfg, tid, _ = env
    gone = []

    def gen(repo, adapter, msgs, cap, precision):
        if not gone:  # retention runs in the proxy while we generate
            gone.append(
                db.execute("select min(capture_id) from splits where split = 'holdout'").fetchone()[0]
            )
            db.execute("delete from captures where id = ?", gone)
            db.commit()
        return "Fix the bug" if adapter else "**Update** the code"

    eid = evals.evaluate(db, cfg, tid, gen=gen, emb=emb, tok=Tok(), log=lambda s: None)
    samples = json.loads(db.execute("select samples_json from evals where id = ?", (eid,)).fetchone()[0])
    assert samples and gone[0] not in [s["id"] for s in samples]


def test_retention_waits_while_samples_are_written(env, monkeypatch, tmp_path):
    import sqlite3

    db, cfg, tid, _ = env
    real, tried = store.exists, []

    def exists(conn, cid):
        found = real(conn, cid)
        if not tried:  # the proxy prunes right after we checked
            other = sqlite3.connect(tmp_path / "distill.db", timeout=0.05)
            try:
                other.execute("delete from captures where id = ?", (cid,))
                other.commit()
                tried.append("deleted")
            except sqlite3.OperationalError:
                tried.append("waited")
            other.close()
        return found

    monkeypatch.setattr(store, "exists", exists)
    evals.evaluate(db, cfg, tid, gen=gen_with("Fix the bug"), emb=emb, tok=Tok(), log=lambda s: None)
    assert tried == ["waited"]


def test_notify_targets(monkeypatch):
    ran, posted = [], []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **k: ran.append(cmd))

    class Resp:
        def raise_for_status(self):
            pass

    monkeypatch.setattr(notify.httpx, "post", lambda url, json, timeout: posted.append((url, json)) or Resp())
    # "macos" is the old name of "desktop"
    for target in ("desktop", "macos"):
        monkeypatch.setattr(notify.platform, "system", lambda: "Darwin")
        assert notify.send(target, 'say "hi"')
        script = ran.pop()
        assert script[:2] == ["osascript", "-e"] and '"say \\"hi\\""' in script[2]
        monkeypatch.setattr(notify.platform, "system", lambda: "Linux")
        assert notify.send(target, "--ready")
        assert ran.pop() == ["notify-send", "--app-name=distill", "--", "distill", "--ready"]
    assert notify.send("slack://hooks.slack.com/services/T/B/x", "hello")
    assert posted == [("https://hooks.slack.com/services/T/B/x", {"text": "hello"})]
    assert not notify.send("none", "x")


@pytest.mark.parametrize(
    "error",
    [
        FileNotFoundError(2, "No such file or directory", "notify-send"),
        subprocess.CalledProcessError(1, ["notify-send"]),  # no desktop to show it on, as over SSH
        subprocess.TimeoutExpired(["notify-send"], 10),
    ],
    ids=["missing", "no desktop", "hangs"],
)
def test_desktop_notification_that_fails_is_only_logged(monkeypatch, caplog, error):
    def boom(*a, **k):
        raise error

    monkeypatch.setattr(notify.platform, "system", lambda: "Linux")
    monkeypatch.setattr(notify.subprocess, "run", boom)
    assert notify.send("desktop", "hi") is False
    assert "notification failed" in caplog.text


def test_notify_failure_is_quiet(monkeypatch):
    def boom(*a, **k):
        raise notify.httpx.ConnectError("down")

    monkeypatch.setattr(notify.httpx, "post", boom)
    assert notify.send("slack://x", "hi") is False


def test_failed_notification_is_retried_once(env, monkeypatch):
    db, cfg, tid, _sent = env
    calls = []
    monkeypatch.setattr(notify, "send", lambda target, text: calls.append(text) or len(calls) > 1)
    q = {"gen": gen_with("Fix the bug"), "emb": emb, "tok": Tok(), "log": lambda s: None}
    evals.evaluate(db, cfg, tid, **q)  # send fails
    evals.evaluate(db, cfg, tid, **q)  # retried, works
    evals.evaluate(db, cfg, tid, **q)  # already delivered
    assert len(calls) == 2
    kinds = [r[0] for r in db.execute("select kind from events order by id")]
    assert kinds == ["ready", "notified"]


def test_ready_transition_happens_once_even_from_a_stale_view(env):
    db, cfg, tid, sent = env
    s = Scores(n=40, match=0.9, base=0.1, fmt=1.0)
    evals.after(db, cfg, tid, "commit-message", s, [])
    evals.after(db, cfg, tid, "commit-message", s, [])  # e.g. a second eval that started earlier
    assert len(sent) == 1
    assert db.execute("select count(*) from events where kind = 'ready'").fetchone()[0] == 1


def test_eval_cli_waits_for_training(env):
    from distill.cli import train as cli

    with cli.lock() as ok:
        assert ok
        r = CliRunner().invoke(app, ["eval", "commit-message"])
    assert r.exit_code == 1 and "training is running" in r.output


def test_eval_cli_prints_captured_text_literally(env, monkeypatch):
    monkeypatch.setattr(evals.engine, "generate", gen_with("Fix [/bold] and [red]x[/red]"))
    monkeypatch.setattr(evals.engine, "tokenizer", lambda repo: Tok())
    monkeypatch.setattr(evals.tasks, "embed", emb)
    r = CliRunner().invoke(app, ["eval", "commit-message"])
    assert r.exit_code == 0, r.output
    assert "Fix [/bold] and [red]x[/red]" in r.output


@pytest.mark.parametrize("scores_only", [False, True])
@pytest.mark.parametrize(
    ("big", "small"),
    [("cloud[beta]", "local[small]"), ("cloud[/bold]", "local[/bold]")],  # a style tag, an unmatched close
)
def test_show_prints_model_names_literally(capsys, big, small, scores_only):
    e = {
        "match_score": 0.8,
        "base_match": 0.5,
        "match_diff_low": None,
        "match_diff_high": None,
        "format_valid": 1,
        "teacher_format": 1,
        "median_generation_ms": None,
        "runs_ok": 0.9,
        "teacher_runs_ok": 1,
        "n_holdout": 10,
        "passed": True,
        "reasons": "[]",
        "samples_json": json.dumps([{"prompt": "p", "teacher": "Fix a", "student": "Fix b"}]),
    }
    show(e, big, small, scores_only=scores_only)
    text = capsys.readouterr().out
    assert f"match ({small}, trained)" in text and f"match ({small}, untrained)" in text
    assert f"100% ({big} 100%)" in text and f"90% ({big} 100%)" in text
    assert "READY" in text
    assert ("example 1" in text) is not scores_only


def test_scheduled_run_tests_leftover_runs_and_survives_errors(env, monkeypatch):
    from distill import sched, train

    db, _cfg, tid, _sent = env
    monkeypatch.setattr(sched, "due", lambda db, cfg: (False, "last run was under a week ago"))
    monkeypatch.setattr(sched, "free", lambda cfg: (True, "due"))
    monkeypatch.setattr(train, "auto", lambda *a, **k: pytest.fail("not due"))
    tried, real = [], evals.evaluate

    def flaky(db, cfg, t, **k):
        tried.append(t)
        if len(tried) == 1:
            raise RuntimeError("model went away")
        return real(db, cfg, t, gen=gen_with("Fix the bug"), emb=emb, tok=Tok(), log=lambda s: None)

    monkeypatch.setattr(evals, "evaluate", flaky)
    for _ in range(2):
        r = CliRunner().invoke(app, ["train", "--auto"])
        assert r.exit_code == 0, r.output
    assert tried == [tid, tid] and not evals.needs_eval(db, tid)
    r = CliRunner().invoke(app, ["train", "--auto"])  # nothing left to test
    assert tried == [tid, tid]


def test_scheduled_run_skips_tests_while_machine_busy(env, monkeypatch):
    from distill import sched

    monkeypatch.setattr(sched, "due", lambda db, cfg: (False, "machine in use"))
    monkeypatch.setattr(sched, "free", lambda cfg: (False, "machine in use"))
    monkeypatch.setattr(evals, "evaluate", lambda *a, **k: pytest.fail("ran while busy"))
    r = CliRunner().invoke(app, ["train", "--auto"])
    assert r.exit_code == 0, r.output


def test_manual_schedule_runs_nothing_on_its_own(env, monkeypatch):
    from distill import sched

    _, cfg, _, _ = env
    cfg.train_schedule = "manual"
    config.save(cfg)
    monkeypatch.setattr(sched, "free", lambda cfg: (True, ""))  # idle and plugged in
    monkeypatch.setattr(evals, "evaluate", lambda *a, **k: pytest.fail("tested on a manual schedule"))
    r = CliRunner().invoke(app, ["train", "--auto"])
    assert r.exit_code == 0, r.output


def code_env(tmp_path, monkeypatch, teacher):
    monkeypatch.setenv("DISTILL_HOME", str(tmp_path / "code"))
    cfg = config.Config(min_examples=1, holdout_fraction=0.5)
    config.save(cfg)
    db = store.connect()
    for i in range(80):
        req = {"messages": [{"role": "user", "content": f"Write unit tests for f{i}"}]}
        resp = {"content": [{"type": "text", "text": teacher(i)}]}
        store.add(db, {"source": "t", "request": req, "response": resp})
    tasks.group(db, cfg.holdout_fraction)
    tid = db.execute("select id from tasks where name = 'unit-test'").fetchone()[0]
    db.execute(
        "insert into runs (task_id, base_model, precision, adapter_path, started_at, finished_at, n_train)"
        " values (?, 'm', '4bit', '/a', 1, 2, 40)",
        (tid,),
    )
    db.commit()
    return db, cfg, tid


PY, JS, BAD = (
    "```python\ndef test_f():\n    assert f()\n```",
    "```js\ntest('f', () => {})\n```",
    "def test_f(:",
)


def code_eval(db, cfg, tid, student):
    gen = lambda repo, adapter, msgs, cap, precision: student(msgs[0]["content"]) if adapter else "nothing"
    same = lambda xs: np.array([[0.0, 1.0] if x == "nothing" else [1.0, 0.0] for x in xs])
    eid = evals.evaluate(db, cfg, tid, gen=gen, emb=same, tok=Tok(), log=lambda s: None)
    return db.execute("select runs_ok, reasons from evals where id = ?", (eid,)).fetchone()


def test_code_in_unchecked_languages_is_not_scored(tmp_path, monkeypatch):
    db, cfg, tid = code_env(tmp_path, monkeypatch, lambda i: JS)
    e = code_eval(db, cfg, tid, lambda p: BAD)
    assert e["runs_ok"] is None


def test_code_must_parse_where_the_cloud_models_did(tmp_path, monkeypatch):
    db, cfg, tid = code_env(tmp_path, monkeypatch, lambda i: PY if i % 2 else JS)
    # parses only where the cloud model wrote JS, never where it wrote Python
    e = code_eval(db, cfg, tid, lambda p: BAD if int(p.rsplit("f", 1)[1]) % 2 else PY)
    assert e["runs_ok"] == 0
    assert any("code parses" in r for r in json.loads(e["reasons"]))


def test_retests_once_the_holdout_is_big_enough(env, monkeypatch):
    db, cfg, tid, _ = env
    monkeypatch.setattr(evals, "MIN_HOLDOUT", 60)
    q = {"emb": emb, "tok": Tok(), "log": lambda s: None}
    evals.evaluate(db, cfg, tid, gen=gen_with("Fix the bug"), **q)  # ~40 held out
    assert not evals.needs_eval(db, tid)
    for i in range(80, 200):
        req = {"messages": [{"role": "user", "content": f"Write a commit message for change {i}"}]}
        resp = {"content": [{"type": "text", "text": f"Fix bug {i}"}]}
        store.add(db, {"source": "t", "request": req, "response": resp})
    tasks.group(db, cfg.holdout_fraction)
    assert evals.needs_eval(db, tid)
    evals.evaluate(db, cfg, tid, gen=gen_with("Fix the bug"), **q)
    assert not evals.needs_eval(db, tid)
