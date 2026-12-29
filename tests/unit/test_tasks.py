import json

import numpy as np
import pytest
from typer.testing import CliRunner

import distill
from distill import checks, config, store, tasks
from distill.cli import app


def anth(text, system="", **extra):
    return {"model": "m", "system": system, "messages": [{"role": "user", "content": text}], **extra}


# hand-labelled instructions -> expected detector (None = no built-in match)
LABELLED = [
    ("Write a commit message formatter in Python", None),
    ("Create a docstring formatter", None),
    ("Write commit message formatters", None),
    ("Write a commit message for the formatter fix", "commit-message"),
    ("Add type hints formatter.py", "type-hints"),
    ("Write a commit message\nformatter changes", "commit-message"),
    ("Write a commit message for the staged changes", "commit-message"),
    ("generate a concise commit msg for this diff:\n+def f(): pass", "commit-message"),
    ("Commit message for the following diff", "commit-message"),
    ("Please suggest a good conventional commit message", "commit-message"),
    ("Draft a PR description for these changes", "pr-description"),
    ("write the pull request body summarising the commits", "pr-description"),
    ("Write a changelog entry for this", "changelog"),
    ("Could you draft a brief changelog entry for the fix?", "changelog"),
    ("Generate the changelog entries from these commits", "changelog"),
    ("Write release notes for v1.2", "release-notes"),
    ("Draft the release notes from these commits", "release-notes"),
    ("Create docstrings for this function", "docstring"),
    ("Add Python docstrings to this module", "docstring"),
    ("Add Google-style docstrings to foo.py", "docstring"),
    ("Write a NumPy-style docstring for parse_items", "docstring"),
    ("Add NumPy-style docstrings to helpers.py", "docstring"),
    ("Write a NumPy-style docstring linter", None),
    ("Add the missing docstrings", "docstring"),
    ("Write a Google-style docstring linter", None),
    ("Add docstrings to every public function in utils.py", "docstring"),
    ("write a docstring for this function", "docstring"),
    ("Write unit tests for parse_date", "unit-test"),
    ("add tests for the retry helper", "unit-test"),
    ("Write vitest tests for the slug helper", "unit-test"),
    ("Write a unit test that covers the empty cart", "unit-test"),
    ("Add tests covering the retry path", "unit-test"),
    ("Add tests that cover the retry path", "unit-test"),
    ("Add tests to cover the missing file case", "unit-test"),
    ("Add tests to CI", None),
    ("Write a test cover page", None),
    ("Fix the mypy errors in models.py", "lint-fix"),
    ("Fix the tsc errors in cart.ts", "lint-fix"),
    ("Fix the TypeScript errors in cart.ts", "lint-fix"),
    ("Fix these TypeScript compiler errors", "lint-fix"),
    ("Fix this TypeScript error in cart.ts", "lint-fix"),
    ("Fix these TypeScript errors: TS2322", "lint-fix"),
    ("Explain these TypeScript errors", "explain"),
    ("Fix the TypeScript parser", None),
    ("Fix TypeScript issues", None),
    ("Fix the TypeScript error handler", None),
    ("Fix the TypeScript error parser", None),
    ("Fix the TypeScript error reporter", None),
    ("Fix the TypeScript compiler error formatter", None),
    ("Fix the TypeScript error messages in our login form", None),
    ("fix these eslint warnings", "lint-fix"),
    ("Fix the type errors reported by pyright", "lint-fix"),
    ("Add return type hints to these functions", "type-hints"),
    ("Add the missing type annotations in models.py", "type-hints"),
    ("Create a type annotation parser", None),
    ("Create the missing return type hints", "type-hints"),
    ("Add type hints to this function", "type-hints"),
    ("Add type annotations to utils.py", "type-hints"),
    ("Please add missing type hints to this code", "type-hints"),
    ("Could you write a type annotation for this parameter?", "type-hints"),
    ("Fix the type errors", "lint-fix"),
    ("Explain type hints", "explain"),
    ("Write tests for the type hints parser", "unit-test"),
    ("Add a type annotation parser", None),
    ("Add a type hints generator", None),
    ("Don't add type hints here", None),
    ("Explain this regex", "explain"),
    ("What does this function do?", "explain"),
    ("Summarize the following file", "explain"),
    ("Add a REST endpoint for users", None),
    ("Why is the commit hook failing?", None),
    ("rename the tests folder", None),
    ("The docstring style guide says what?", None),
    ("Check the changelog entry for typos", None),
    ("Don't write a changelog entry yet", None),
    ("Write tests for the changelog entry parser", "unit-test"),
    ("I committed the message already, now push", None),
    ("refactor the payment module", None),
    ("can you run the tests", None),
    ("what does pytest -x mean", None),
    ("please write a commit message for this", "commit-message"),
    ("Explain how to write a commit message", "explain"),
    ("Write tests for the commit message parser", "unit-test"),
    ("Write a changelog entry parser in Python", None),
    ("Write a commit message parser in Python", None),
    ("Create a commit message validator", None),
    ("Write a changelog entry generator", None),
    ("Write a commit message linter", None),
    ("Write a commit message template", None),
    ("Write a commit message using this template", "commit-message"),
    ("Write a commit message\nhook up the retry", "commit-message"),
    ("Add type hints hooks.py", "type-hints"),
    ("Write a commit message hook in bash", None),
    ("Create a PR description template for our repo", None),
    ("Write a docstring linter in Python", None),
    ("Generate a docstring validator", None),
    ("Write a PR description generator", None),
    ("Create a pull request summary parser", None),
    ("Write a release notes generator", None),
    ("Check the release notes for typos", None),
    ("Write a commit message for the parser fix", "commit-message"),
    ("Don't write a commit message, just stage it", None),
    ("never add docstrings here", None),
    ("I want you to fix the bug, not the lint errors", None),
    ("Write no docstrings for this function", None),
    ("Fix everything except lint errors", None),
    ("add missing docstrings", "docstring"),
    ("fix all remaining mypy errors", "lint-fix"),
]


@pytest.mark.parametrize(("text", "want"), LABELLED)
def test_detectors(text, want):
    assert tasks.detect(anth(text)) == want


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("Explain this ticket:\n\nAdd tests for the retry path", "explain"),
        ("Summarize this patch:  \r\nWrite a commit message for foo", "explain"),
        ("Add tests for this helper:\nWrite a docstring for foo", "unit-test"),
        ("Draft release notes:\nWrite a changelog entry for v2", "release-notes"),
        ("Ticket:\nWrite a commit message for foo", "commit-message"),
        ("diff --git a b\n+one\n\nExplain this diff", "explain"),
        ("EXPLAIN ANALYZE\nSELECT 1;\nWrite a commit message for this SQL", "commit-message"),
        ("explain:\n\tpsql -f plan.sql\nWrite a commit message for this Makefile", "commit-message"),
        ("explain :\n\tpsql -f plan.sql\nWrite a commit message for this Makefile", "commit-message"),
        ("explain plan:\n\tpsql -f plan.sql\nWrite a commit message for this Makefile", "commit-message"),
        ("explain plan:\n\n\tpsql -f plan.sql\nWrite a commit message for this Makefile", "commit-message"),
        ("Explain this ticket:\n\tAcceptance criteria:\nAdd tests for the retry path", "explain"),
    ],
)
def test_instruction_with_pasted_text(text, want):
    assert tasks.detect(anth(text)) == want


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("Write a git commit message for this diff", "commit-message"),
        ("Write a one line commit message", "commit-message"),
        ("Summarize this diff as a commit message", "commit-message"),
        ("Summarize these changes as a commit message", "commit-message"),
        ("Summarize the diff in a commit message", "commit-message"),
        ("Please summarise my changes into a concise git commit message", "commit-message"),
        ("Summarize this change in a one line commit message", "commit-message"),
        ("Summarize my diff into a commit msg", "commit-message"),
        ("Write a one-line commit message", "commit-message"),
        ("Please generate a concise git commit msg", "commit-message"),
        ("Could you draft a one line conventional git commit message?", "commit-message"),
        ("SUMMARISE THIS DIFF AS A COMMIT MESSAGE", "commit-message"),
        (
            "Context: this follows a bug fix.\nPlease summarise this diff as a short commit message",
            "commit-message",
        ),
        ("Summarize this diff", "explain"),
        ("Summarize the changes in this file", "explain"),
        ("Summarize these changes", "explain"),
        ("Summarize my diff", "explain"),
        ("Summarize the changes into a commit message parser", "explain"),
        ("Summarize these changes in a commit message generator", "explain"),
        ("Explain how to summarize these changes as a commit message", "explain"),
        ("Explain how to write a git commit message", "explain"),
        ("Write tests for the git commit message parser", "unit-test"),
        ("Write a git commit message parser in Python", None),
        ("Create a one line commit message validator", None),
        ("Write a git commit message linter", None),
        ("Create a one line commit message generator", None),
        ("Summarize this diff as a commit message parser", "explain"),
        ("Don't write a git commit message, just stage it", None),
        ("Write a git PR description", None),
        ("Write a one line changelog entry", None),
    ],
)
def test_commit_message_prompt_variants(text, want):
    req = anth(text)
    assert tasks.detect(req) == want
    resp = {"content": [{"type": "text", "text": "synthetic reply"}]}
    assert tasks.route(req, resp) == ((f"builtin:{want}", want) if want else None)


def test_type_hints_route_enables_code_parse_check():
    result = tasks.route(
        anth("Add type hints to this function"), {"content": [{"type": "text", "text": "ok"}]}
    )
    assert result == ("builtin:type-hints", "type-hints")
    assert result[1] in checks.CODE_TASKS


def test_detector_ignores_system_reminders():
    text = "<system-reminder>write a commit message</system-reminder>\nrefactor the payment module"
    assert tasks.detect(anth(text)) is None


@pytest.mark.parametrize(
    ("req", "resp"),
    [
        (  # anthropic: tool_result in history
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "tool_result", "tool_use_id": "t", "content": "ok"}],
                    }
                ]
            },
            {"content": [{"type": "text", "text": "done"}]},
        ),
        (anth("fix it"), {"content": [{"type": "tool_use", "id": "t", "name": "Bash", "input": {}}]}),
        ({"messages": [{"role": "tool", "content": "x"}]}, {"choices": [{"message": {"content": "y"}}]}),
        (anth("go"), {"choices": [{"message": {"tool_calls": [{"id": "x"}]}}]}),
        ({"input": [{"type": "function_call_output", "output": "1"}]}, {"output_text": "z"}),
        ({"input": "go"}, {"output": [{"type": "function_call", "name": "shell"}]}),
        ({"input": "go"}, {"output": [{"type": "custom_tool_call", "name": "apply_patch"}]}),
        ({"input": [{"type": "custom_tool_call_output", "output": "ok"}]}, {"output_text": "z"}),
        (  # anthropic server tools: the search ran on their side, the answer depends on it
            anth("explain what changed in python 3.14"),
            {
                "content": [
                    {
                        "type": "server_tool_use",
                        "id": "s",
                        "name": "web_search",
                        "input": {"query": "python 3.14"},
                    },
                    {"type": "web_search_tool_result", "tool_use_id": "s", "content": []},
                    {"type": "text", "text": "Python 3.14 adds..."},
                ]
            },
        ),
        (
            {
                "messages": [
                    {"role": "assistant", "content": [{"type": "mcp_tool_use", "id": "m", "name": "x"}]}
                ]
            },
            {"content": [{"type": "text", "text": "ok"}]},
        ),
    ],
)
def test_agentic(req, resp):
    from distill import prompt

    assert prompt.agentic(req, resp)


def test_not_agentic():
    from distill import prompt

    assert not prompt.agentic(
        anth("Write a commit message"), {"content": [{"type": "text", "text": "fix: x"}]}
    )


@pytest.mark.parametrize(
    "req",
    [
        {
            "messages": [
                {"role": "user", "content": "Write a commit message"},
                {"role": "assistant", "content": "fix: x"},
                {"role": "user", "content": "shorter"},
            ]
        },
        {"input": [{"role": "assistant", "content": "fix: x"}, {"role": "user", "content": "shorter"}]},
        {"previous_response_id": "resp_1", "input": "shorter"},  # history kept server-side
    ],
)
def test_follow_ups_are_never_trained(req):
    # the student only sees the last message, so "shorter" alone can't teach it anything
    assert tasks.route(req, {"content": [{"type": "text", "text": "fix"}]}) == ("complex", tasks.OTHER)


def test_holdout_is_stable_and_near_fraction():
    picks = [tasks.holdout(i, 0.15) for i in range(1, 5001)]
    assert picks == [tasks.holdout(i, 0.15) for i in range(1, 5001)]
    assert 0.13 < sum(picks) / len(picks) < 0.17


def fake_embed(texts):
    # one axis per "kind" of call, so similar prompts land together
    kinds = ["naming a coding session", "bash command prefix", "summarize the conversation"]
    out = []
    for t in texts:
        v = np.array([1.0 if k in t else 0.0 for k in kinds] + [0.01])
        out.append(v)
    return np.array(out)


@pytest.fixture
def db(tmp_path):
    d = store.connect(tmp_path / "d.db")
    yield d
    d.close()


def add(db, req, resp=None):
    return store.add(db, {"source": "claude-code", "request": req, "response": resp or {"content": "ok"}})


def names(db):
    return dict(
        db.execute(
            "select c.id, t.name from captures c join tasks t on t.id = c.task_id order by c.id"
        ).fetchall()
    )


def test_group_routes_and_clusters(db):
    title = "You are naming a coding session so the user can pick it out"
    tools = {"tools": [{"name": "Bash"}]}
    a = add(db, anth("Write a commit message for this diff", system="You are an agent", **tools))
    q = add(db, anth("<session>Write a commit message</session>", system=title))
    b = add(db, anth("<session>hi</session>", system=title))
    c = add(db, anth("<session>bye</session>", system=title))
    d = add(db, anth("ls -la", system="Detect the bash command prefix"))
    e = add(db, anth("x"), {"content": [{"type": "tool_use", "id": "t", "name": "Bash", "input": {}}]})
    assert tasks.group(db, 0.15, fake_embed) == 6
    got = names(db)
    assert got[a] == "commit-message"
    assert got[e] == "other"
    assert got[b] == got[c] == got[q] != got[d]
    assert got[b].startswith("cluster-")

    # later captures join the existing cluster; nothing is regrouped
    f = add(db, anth("<session>later</session>", system=title))
    assert tasks.group(db, 0.15, fake_embed) == 1
    assert names(db)[f] == got[b]
    assert tasks.group(db, 0.15, fake_embed) == 0


def test_commit_message_prompt_variants_group_with_existing_examples(db):
    first = add(db, anth("Write a commit message for this diff"))
    messages = [
        add(db, anth("Write a git commit message for this diff")),
        add(db, anth("Write a one line commit message")),
        add(db, anth("Summarize this diff as a commit message")),
        add(db, anth("Summarize these changes as a commit message")),
    ]
    summaries = [add(db, anth("Summarize this diff")), add(db, anth("Summarize the changes in this file"))]

    def no_embed(_texts):
        pytest.fail("all of these prompts should match built-in detectors")

    assert tasks.group(db, 0.15, no_embed) == 7
    assert names(db) == {cid: "commit-message" for cid in [first, *messages]} | {
        cid: "explain" for cid in summaries
    }


def test_splits_fixed_after_rename(db):
    ids = [add(db, anth(f"Write unit tests for f{i}")) for i in range(40)]
    tasks.group(db, 0.5, fake_embed)
    before = dict(db.execute("select capture_id, split from splits").fetchall())
    assert set(before) == set(ids)
    assert set(before.values()) == {"train", "holdout"}
    tasks.rename(db, "unit-test", "tests")
    assert dict(db.execute("select capture_id, split from splits").fetchall()) == before


def test_rename_rules(db):
    add(db, anth("Write unit tests for f"))
    add(db, anth("x"), {"content": [{"type": "tool_use", "id": "t", "name": "Bash", "input": {}}]})
    tasks.group(db, 0.15, fake_embed)
    for old, new in [("unit-test", "Bad Name"), ("other", "x"), ("nope", "y"), ("unit-test", "other")]:
        with pytest.raises(ValueError):
            tasks.rename(db, old, new)
    tasks.rename(db, "unit-test", "tests-for-f")
    assert set(names(db).values()) == {"tests-for-f", "other"}


def test_rename_rejects_trailing_newline(db):
    cid = add(db, anth("Write unit tests for f"))
    tasks.group(db, 0.15, fake_embed)

    with pytest.raises(ValueError, match="names are lowercase letters, digits and dashes"):
        tasks.rename(db, "unit-test", "demo\n")
    assert names(db) == {cid: "unit-test"}

    tasks.rename(db, "unit-test", "demo-2")
    assert names(db) == {cid: "demo-2"}


@pytest.mark.parametrize("name", ["missing", "demo[red]", "demo[/red]"])
@pytest.mark.parametrize("command", ["eval", "train", "approve", "tasks rename"])
def test_missing_task_name_printed_literally(tmp_path, monkeypatch, command, name):
    monkeypatch.setenv("DISTILL_HOME", str(tmp_path))
    config.save(config.Config())
    args = [*command.split(), name]
    message = f"no task named {name!r}"
    if command == "tasks rename":
        args.append("demo")
    else:
        message += "; see `distill status`"

    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2, result.exception
    expected = ("", message + "\n") if command == "approve" else (message + "\n", "")
    assert (result.stdout, result.stderr) == expected


@pytest.mark.parametrize("sample", ["use items[index]", "print [/bold]"])
def test_status_literal_cluster_example(tmp_path, monkeypatch, sample):
    monkeypatch.setenv("DISTILL_HOME", str(tmp_path))
    monkeypatch.setattr(tasks, "embed", fake_embed)
    config.save(config.Config())
    db = store.connect()
    for _ in range(3):
        add(db, anth(sample, system="bash command prefix"))
    db.close()
    result = CliRunner().invoke(app, ["status"], env={"COLUMNS": "140"})
    assert result.exit_code == 0, result.exception
    assert sample in result.output


def test_status_cli(tmp_path, monkeypatch):
    monkeypatch.setenv("DISTILL_HOME", str(tmp_path))
    monkeypatch.setattr(tasks, "embed", fake_embed)
    config.save(config.Config(min_examples=3))
    db = store.connect()
    for _ in range(4):
        add(db, anth("Write a commit message"))
    add(db, anth("Explain this"))
    add(db, anth("x"), {"content": [{"type": "tool_use", "id": "t", "name": "Bash", "input": {}}]})
    db.execute("update captures set model = 'claude-opus-5-5'")
    db.commit()
    db.close()
    r = CliRunner().invoke(app, ["status"])
    assert r.exit_code == 0, r.output
    lines = {ln.split()[0]: ln for ln in r.output.splitlines() if ln.strip()}
    assert "4" in lines["commit-message"] and "ready to train" in lines["commit-message"]
    assert "collecting (needs 3)" in lines["explain"]
    assert "stays on claude-opus-5-5" in lines["other"]


@pytest.mark.parametrize(
    ("captures", "days", "line"),
    [
        (1, 1, "Captured: 1 task over 1 day"),
        (2, 1, "Captured: 2 tasks over 1 day"),
        (1, 2, "Captured: 1 task over 2 days"),
        (2, 2, "Captured: 2 tasks over 2 days"),
    ],
)
def test_status_singular_and_plural_counts(tmp_path, monkeypatch, captures, days, line):
    from types import SimpleNamespace

    from distill.cli import tasks as tasks_cli

    now = 1_750_000_000.0
    monkeypatch.setenv("DISTILL_HOME", str(tmp_path))
    monkeypatch.setattr(tasks, "embed", fake_embed)
    monkeypatch.setattr(tasks_cli, "time", SimpleNamespace(time=lambda: now))
    config.save(config.Config(model="test-model", precision="8bit"))
    db = store.connect()
    for _ in range(captures):
        add(db, anth("Write a commit message"))
    db.execute("update captures set ts = ?", (now - days * 86400,))
    db.commit()
    db.close()
    r = CliRunner().invoke(app, ["status"])
    assert r.exit_code == 0, r.output
    assert r.output.splitlines()[0] == f"{line} · model: test-model (8bit)"


@pytest.mark.parametrize(
    ("systems", "label"),
    [
        (["bash command prefix"], "1 small cluster"),
        (["bash command prefix"] * 2, "1 small cluster"),
        (["bash command prefix", "summarize the conversation"], "2 small clusters"),
    ],
)
def test_status_unsorted_cluster_count(tmp_path, monkeypatch, systems, label):
    monkeypatch.setenv("DISTILL_HOME", str(tmp_path))
    monkeypatch.setattr(tasks, "embed", fake_embed)
    config.save(config.Config())
    db = store.connect()
    for i, system in enumerate(systems):
        add(db, anth(f"request {i}", system=system))
    db.close()
    r = CliRunner().invoke(app, ["status"], env={"COLUMNS": "120"})
    assert r.exit_code == 0, r.output
    assert f"unsorted ({label}) {len(systems)} " in " ".join(r.output.split())


def test_status_shows_tokens_per_task(tmp_path, monkeypatch):
    monkeypatch.setenv("DISTILL_HOME", str(tmp_path))
    monkeypatch.setattr(tasks, "embed", fake_embed)
    config.save(config.Config())
    db = store.connect()
    counts = {
        add(db, anth("Write a commit message")): (16_204, 9),
        add(db, anth("Write a commit message for this")): (1_000, 1_000),
        add(db, anth("Write a commit message for that")): (None, None),
        add(db, anth("Explain this")): (None, None),
        add(db, anth("Write a changelog entry for this")): (0, None),
        add(db, anth("Write release notes for v1.2")): (None, 0),
        add(db, anth("first", system="bash command prefix")): (20, 2),
        add(db, anth("second", system="summarize the conversation")): (30, None),
    }
    for cid, (tin, tout) in counts.items():
        db.execute("update captures set tokens_in = ?, tokens_out = ? where id = ?", (tin, tout, cid))
    db.commit()
    db.close()
    result = CliRunner().invoke(app, ["status", "--json"])
    assert result.exit_code == 0, result.output
    assert {t["name"]: (t["tokens_in"], t["tokens_out"]) for t in json.loads(result.stdout)["tasks"]} == {
        "commit-message": (17_204, 1_009),
        "explain": (None, None),
        "changelog": (0, None),
        "release-notes": (None, 0),
        "cluster-1": (20, 2),
        "cluster-2": (30, None),
    }
    r = CliRunner().invoke(app, ["status"], env={"COLUMNS": "120"})
    assert r.exit_code == 0, r.output
    lines = {ln.split()[0]: " ".join(ln.split()) for ln in r.output.splitlines() if ln.strip()}
    assert "Tokens (in / out)" in lines["Task"]
    assert lines["commit-message"].startswith("commit-message 3 17,204 / 1,009 —")
    assert lines["explain"].startswith("explain 1 — —")
    assert lines["changelog"].startswith("changelog 1 0 / — —")
    assert lines["release-notes"].startswith("release-notes 1 — / 0 —")
    assert "2 50 / 2 — collecting" in lines["unsorted"]


def test_status_json_empty(tmp_path, monkeypatch):
    monkeypatch.setenv("DISTILL_HOME", str(tmp_path))
    config.save(config.Config(model="test-model", precision="8bit"))
    result = CliRunner().invoke(app, ["status", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {
        "total_captured": 0,
        "model": "test-model",
        "precision": "8bit",
        "tasks": [],
    }


def test_status_json_groups_without_snippets(tmp_path, monkeypatch):
    def noisy_embed(texts):
        print("embedding progress")
        return fake_embed(texts)

    monkeypatch.setenv("DISTILL_HOME", str(tmp_path))
    monkeypatch.setattr(tasks, "embed", noisy_embed)
    config.save(config.Config())
    db = store.connect()
    for i in range(3):
        add(db, anth(f"private request {i}", system="naming a coding session"), {"content": "private reply"})
    add(db, anth("first", system="bash command prefix"))
    add(db, anth("second", system="summarize the conversation"))
    db.close()
    result = CliRunner().invoke(app, ["status", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["total_captured"] == 5
    assert "embedding progress" in result.stderr
    assert "private" not in result.stdout
    assert {t["name"]: t["example_count"] for t in data["tasks"]} == {
        "cluster-1": 3,
        "cluster-2": 1,
        "cluster-3": 1,
    }
    for task in data["tasks"]:
        assert task["detector"] == "cluster"
        assert task["latest_match_score"] is None


@pytest.mark.parametrize("score", [0.0, 0.8765])
def test_status_json_reports_stored_status_and_latest_score(tmp_path, monkeypatch, score):
    monkeypatch.setenv("DISTILL_HOME", str(tmp_path))
    config.save(config.Config())
    db = store.connect()
    add(db, anth("Write a commit message"))
    tasks.group(db, 0.15, fake_embed)
    tid = db.execute("select id from tasks").fetchone()[0]
    db.execute("update tasks set status = 'training', name = 'renamed'")
    run_id = db.execute(
        "insert into runs (task_id, base_model, precision, adapter_path, started_at, n_train)"
        " values (?, 'model', '4bit', '/adapter', 1, 1)",
        (tid,),
    ).lastrowid
    for value in (0.25, score):
        db.execute(
            "insert into evals (run_id, created_at, match_score, base_match, format_valid, teacher_format,"
            " n_holdout, passed, reasons, samples_json) values (?, 1, ?, 0, 1, 1, 1, 0, '[]', '[]')",
            (run_id, value),
        )
    db.commit()
    db.close()
    result = CliRunner().invoke(app, ["status", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["tasks"] == [
        {
            "id": tid,
            "name": "renamed",
            "detector": "builtin",
            "status": "training",
            "example_count": 1,
            "tokens_in": None,
            "tokens_out": None,
            "latest_match_score": score,
        }
    ]


def test_agent_requests_cluster_by_instruction():
    agent = {"system": "You are a coding agent " * 50, "tools": [{"name": "Bash"}]}
    a = tasks.key(anth("Name three colors", **agent))
    b = tasks.key(anth("What is 17*3?", **agent))
    assert a == "Name three colors" and b == "What is 17*3?"
    title = tasks.key(anth("<session>x</session>", system="You are naming a coding session"))
    assert title.startswith("You are naming a coding session")


def test_rename_keeps_routing(db):
    add(db, anth("Write unit tests for f"))
    tasks.group(db, 0.15, fake_embed)
    tasks.rename(db, "unit-test", "my-tests")
    cid = add(db, anth("Write unit tests for g"))
    tasks.group(db, 0.15, fake_embed)
    assert names(db)[cid] == "my-tests"
    assert db.execute("select count(*) from tasks").fetchone()[0] == 1
    tasks.rename(db, "my-tests", "unit-test")  # a built-in may take its own name back


def test_cluster_cant_take_builtin_name(db):
    add(db, anth("<session>x</session>", system="You are naming a coding session"))
    tasks.group(db, 0.15, fake_embed)
    with pytest.raises(ValueError, match="reserved"):
        tasks.rename(db, "cluster-1", "commit-message")


def test_name_taken_before_it_was_built_in(db):
    mine = add(db, anth("<session>x</session>", system="You are naming a coding session"))
    tasks.group(db, 0.15, fake_embed)
    with db:
        db.execute("update tasks set name = 'release-notes'")  # what rename allowed back then
    new = add(db, anth("Write release notes for v1.2"))
    tasks.group(db, 0.15, fake_embed)
    assert names(db) == {mine: "release-notes", new: "release-notes"}


def test_group_survives_concurrent_changes(db, tmp_path):
    title = "You are naming a coding session"
    a = add(db, anth("<session>a</session>", system=title))
    b = add(db, anth("<session>b</session>", system=title))
    c = add(db, anth("<session>c</session>", system=title))
    other = store.connect(tmp_path / "d.db")

    def emb(texts):
        # while we embed (no lock held), retention deletes a and another run groups b
        other.execute("delete from captures where id = ?", (a,))
        other.execute("insert into tasks (key, name, detector, created_at) values ('x', 'x', 'cluster', 0)")
        other.execute(
            "update captures set task_id = (select id from tasks where key = 'x') where id = ?", (b,)
        )
        other.commit()
        return fake_embed(texts)

    assert tasks.group(db, 0.15, emb) == 1
    assert names(db) == {b: "x", c: "cluster-2"}  # "x" counts as cluster 1
    assert db.execute("select count(*) from tasks").fetchone()[0] == 2
    assert [r[0] for r in db.execute("select n from centroids")] == [1]
    other.close()


def test_group_in_batches(db, monkeypatch):
    monkeypatch.setattr(tasks, "BATCH", 7)
    ids = [add(db, anth("Write unit tests for f")) for _ in range(30)]
    assert tasks.group(db, 0.15, fake_embed) == 30
    assert set(names(db)) == set(ids)


def test_version_flag():
    r = CliRunner().invoke(app, ["--version"])
    assert r.exit_code == 0
    assert r.output.strip() == f"distill {distill.__version__}"
