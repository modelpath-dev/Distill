import json
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

from distill import config, store, tasks
from distill.cli import takeover

EXAMPLE = Path(__file__).parents[2] / "examples" / "commit_history.py"
TOKEN = "ghp_" + "a1B2c3D4e5F6" * 3  # made up


def git(repo, *args):
    who = ["-c", "user.name=t", "-c", "user.email=t@t"]
    return subprocess.run(
        ["git", "-C", str(repo), *who, *args], check=True, capture_output=True
    ).stdout.decode()


def commit(repo, msg, body, author="Ann"):
    (repo / "a.txt").write_text(body)
    git(repo, "add", ".")
    git(repo, "commit", "-qm", msg, "--author", f"{author} <a@a>")


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setenv("DISTILL_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")  # not the developer's own settings
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    config.save(config.Config())
    git(tmp_path, "init", "-q", "repo")
    return tmp_path / "repo"


def saved(repo, **options):
    """Run the example, then (task, request, answer) for each capture."""
    runpy.run_path(str(EXAMPLE))["main"](str(repo), **options)
    db = store.connect()
    tasks.group(db, 0.15)
    rows = db.execute(
        "select t.name, c.request_json, c.response_json from captures c"
        " join tasks t on t.id = c.task_id order by c.id"
    ).fetchall()
    db.close()
    return [
        (name, json.loads(q)["messages"][0]["content"], json.loads(a)["content"][0]["text"])
        for name, q, a in rows
    ]


def test_past_commits_become_commit_message_examples(repo):
    commit(repo, "fix: handle empty input (#12)", "one\n")
    commit(repo, "chore: bump deps", "two\n", author="renovate[bot]")
    commit(repo, "chore: bump more deps", "three\n", author="renovate\t[bot]")
    commit(repo, "x" * 51, "four\n")
    commit(repo, "docs: a\u2028b", "five\n")
    commit(repo, "x" * 50, "six\n")
    commit(repo, "docs: explain setup", f"token = {TOKEN}\n")
    commit(repo, "feat: add a huge file", "seven\n" * 2000)

    rows = saved(repo)
    assert {r[0] for r in rows} == {"commit-message"}
    assert [r[2] for r in rows] == [
        "docs: explain setup",
        "x" * 50,
        "docs: a\u2028b",
        "fix: handle empty input",
    ]
    assert "+token = <SECRET_1>" in rows[0][1]


def test_limit_counts_only_eligible_commits(repo):
    commit(repo, "docs: oldest", "one\n")
    commit(repo, "docs: middle", "two\n")
    commit(repo, "chore: bot", "three\n", author="renovate[bot]")
    commit(repo, "docs: newest", "four\n")

    assert [row[2] for row in saved(repo, limit=2)] == ["docs: newest", "docs: middle"]


def test_empty_commit_skipped_and_full_subject_survives_pr_suffix(repo):
    subject = "docs: " + "a" * 44
    assert len(subject) == 50
    commit(repo, subject + " (#123)", "one\n")
    git(repo, "commit", "--allow-empty", "-qm", "chore: marker")
    commit(repo, "docs: newest", "two\n")
    assert [row[2] for row in saved(repo, limit=2)] == ["docs: newest", subject]


def test_zero_limit_imports_no_commits(repo):
    commit(repo, "docs: example", "one\n")

    assert saved(repo, limit=0) == []


def test_requests_match_what_the_commit_hook_sends(repo, tmp_path, monkeypatch):
    fake = tmp_path / "distill"
    fake.write_text('#!/bin/sh\ncat > "$0.$$"\necho "docs: explain setup"\n')
    fake.chmod(0o755)
    monkeypatch.chdir(repo)
    monkeypatch.setenv("GIT_EDITOR", "true")
    takeover.install_hook(str(fake))
    (repo / "a.txt").write_text("one\n" * 9)
    git(repo, "add", ".")
    git(repo, "commit", "-q")
    git(repo, "mv", "a.txt", "b.txt")
    (repo / "b.txt").write_text("one\n" * 8 + "two\n")
    git(repo, "add", ".")
    git(repo, "commit", "-q")

    sent = {p.read_text().strip() for p in tmp_path.glob("distill.*")}
    assert len(sent) == 2
    assert {r[1] for r in saved(repo)} == sent


def test_git_settings_dont_change_the_diff(repo, tmp_path):
    ran = tmp_path / "ran"
    git(repo, "config", "color.ui", "always")
    git(repo, "config", "diff.up.textconv", f"touch '{ran}'; tr a-z A-Z <")
    git(repo, "config", "diff.external", f"touch '{ran}'; echo")
    (repo / ".gitattributes").write_text("*.txt diff=up\n")
    commit(repo, "docs: explain setup", "one\n")

    [(_, ask, _)] = saved(repo)
    assert "\n+one" in ask and "\x1b" not in ask
    assert not ran.exists()


def test_a_path_without_commits_gets_gits_own_error(repo, tmp_path, monkeypatch):
    # Git translates its own errors; pin the C locale for this test only so
    # the English phrases below hold whatever language Git is set to.
    monkeypatch.setenv("LC_ALL", "C")
    for path, err in ((tmp_path, "not a git repository"), (repo, "does not have any commits")):
        p = subprocess.run(
            [sys.executable, str(EXAMPLE), str(path)], capture_output=True, text=True, check=False
        )
        assert p.returncode == 1
        assert err in p.stderr and "Traceback" not in p.stderr
