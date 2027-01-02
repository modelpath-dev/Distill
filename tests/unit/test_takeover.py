import os
import resource
import signal
import subprocess

import pytest
from rich.text import Text
from typer.testing import CliRunner

from distill import config, engine, store, tasks, train
from distill.cli import app, takeover

R = CliRunner()


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("DISTILL_HOME", str(tmp_path / "home"))
    cfg = config.Config(min_examples=1, holdout_fraction=0.5)
    config.save(cfg)
    db = store.connect()
    for i in range(10):
        req = {"messages": [{"role": "user", "content": f"Write a commit message for change {i}"}]}
        resp = {"content": [{"type": "text", "text": f"Fix bug {i}"}]}
        store.add(db, {"source": "t", "request": req, "response": resp})
    tasks.group(db, cfg.holdout_fraction)
    tid = db.execute("select id from tasks").fetchone()[0]
    for n in (1, 2):
        db.execute(
            "insert into runs (task_id, base_model, precision, adapter_path, started_at, finished_at, n_train)"
            " values (?, ?, '4bit', ?, 1, 2, 5)",
            (tid, f"m{n}", f"/a{n}"),
        )
    db.commit()
    yield db, tid
    db.close()


def evaluated(db, tid, run_id, passed=True):
    db.execute(
        "insert into evals (run_id, created_at, match_score, base_match, format_valid, teacher_format,"
        " n_holdout, passed, reasons, samples_json) values (?, 1, .9, .1, 1, 1, 40, ?, '[]', '[]')",
        (run_id, passed),
    )
    db.execute("update tasks set status = ? where id = ?", ("ready" if passed else "training", tid))
    db.commit()


def status(db, tid):
    return db.execute("select status from tasks where id = ?", (tid,)).fetchone()[0]


@pytest.fixture
def fake_model(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")  # `run` sets it to 1; monkeypatch restores the original
    calls = []
    monkeypatch.setattr(
        engine, "tokenizer", lambda repo: type("T", (), {"encode": lambda s, t, **k: t.split()})()
    )

    def gen(repo, adapter, msgs, max_tokens, precision):
        calls.append((adapter.as_posix(), msgs[0]["content"], os.environ.get("HF_HUB_OFFLINE"), max_tokens))
        return "Fix the parser"

    monkeypatch.setattr(engine, "generate", gen)
    return calls


def test_approve_needs_a_passing_eval(env):
    db, tid = env
    r = R.invoke(app, ["approve", "commit-message"])
    assert r.exit_code == 1 and status(db, tid) == "collecting"
    evaluated(db, tid, 1, passed=False)
    assert R.invoke(app, ["approve", "commit-message"]).exit_code == 1


def test_run_uses_the_approved_adapter_offline(env, fake_model):
    db, tid = env
    assert R.invoke(app, ["run", "commit-message", "diff"]).exit_code == 1  # not approved yet
    evaluated(db, tid, 1)  # run 1 passed; run 2 is newer but untested
    r = R.invoke(app, ["approve", "commit-message"])
    assert r.exit_code == 0, r.output
    assert "now runs on m1:" in r.output  # the approved run, not the newer run 2
    assert status(db, tid) == "live"
    assert "live (m1)" in R.invoke(app, ["status"]).output
    r = R.invoke(app, ["run", "commit-message"], input="Write a commit message for: x")
    assert r.exit_code == 0, r.output
    assert r.stdout.strip() == "Fix the parser"
    assert fake_model == [("/a1", "Write a commit message for: x", "1", train.MAX_NEW)]


def test_run_reads_the_whole_piped_diff_with_indentation(env, fake_model):
    db, tid = env
    assert R.invoke(app, ["run", "commit-message", "diff"]).exit_code == 1
    evaluated(db, tid, 1)
    assert R.invoke(app, ["approve", "commit-message"]).exit_code == 0
    diff = "Write a commit message\n\n-old\n+    new"
    r = R.invoke(app, ["run", "commit-message"], input=diff + "\n")
    assert r.exit_code == 0, r.output
    assert r.stdout.strip() == "Fix the parser"
    assert len(fake_model) == 1
    model_id, prompt, version, max_new = fake_model[0]
    assert model_id == "/a1"
    assert prompt == diff
    assert version == "1" and max_new == train.MAX_NEW


@pytest.mark.parametrize("value", ["0", "-1"])
def test_run_rejects_invalid_max_tokens_before_lookup(tmp_path, monkeypatch, value):
    home = tmp_path / "empty-home"
    monkeypatch.setenv("DISTILL_HOME", str(home))
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    r = R.invoke(app, ["run", "commit-message", "diff", "--max-tokens", value])
    assert r.exit_code == 2, r.output
    # Typer highlights option fragments separately on color-enabled terminals.
    message = Text.from_ansi(r.output).plain
    assert "--max-tokens" in message
    assert "greater than or equal to 1" in message or "x>=1" in message
    assert "no task named" not in message
    assert not home.exists()
    assert os.environ["HF_HUB_OFFLINE"] == "0"


@pytest.mark.parametrize("value", ["0", "-1"])
def test_run_rejects_invalid_max_tokens_before_generation(env, fake_model, value):
    db, tid = env
    evaluated(db, tid, 1)
    assert R.invoke(app, ["approve", "commit-message"]).exit_code == 0
    r = R.invoke(app, ["run", "commit-message", "diff", "--max-tokens", value])
    assert r.exit_code == 2, r.output
    assert "--max-tokens" in Text.from_ansi(r.output).plain
    assert not fake_model


@pytest.mark.parametrize(("args", "stdin"), [([""], "ignored"), (["   "], "ignored"), ([], ""), ([], "  \n")])
def test_run_rejects_blank_input_before_lookup(tmp_path, monkeypatch, args, stdin):
    home = tmp_path / "empty-home"
    monkeypatch.setenv("DISTILL_HOME", str(home))
    r = R.invoke(app, ["run", "commit-message", *args], input=stdin)
    assert r.exit_code == 2, r.output
    assert r.stdout == ""
    message = Text.from_ansi(r.stderr).plain
    assert "non-empty input" in message
    assert "no task named" not in message
    assert not home.exists()


@pytest.mark.parametrize(("args", "stdin"), [([""], "ignored"), (["   "], "ignored"), ([], ""), ([], "  \n")])
def test_run_rejects_blank_input_before_generation(env, fake_model, args, stdin):
    db, tid = env
    evaluated(db, tid, 1)
    assert R.invoke(app, ["approve", "commit-message"]).exit_code == 0
    r = R.invoke(app, ["run", "commit-message", *args], input=stdin)
    assert r.exit_code == 2, r.output
    assert r.stdout == ""
    assert "non-empty input" in Text.from_ansi(r.stderr).plain
    assert not fake_model


@pytest.mark.parametrize(("args", "expected"), [(["--max-tokens", "1"], 1), ([], train.MAX_NEW)])
def test_run_allows_valid_max_tokens(env, fake_model, args, expected):
    db, tid = env
    evaluated(db, tid, 1)
    assert R.invoke(app, ["approve", "commit-message"]).exit_code == 0
    r = R.invoke(app, ["run", "commit-message", "diff", *args])
    assert r.exit_code == 0, r.output
    assert fake_model == [("/a1", "diff", "1", expected)]


def test_run_loads_the_base_at_the_approved_precision(env, monkeypatch):
    db, tid = env
    evaluated(db, tid, 1)
    assert R.invoke(app, ["approve", "commit-message"]).exit_code == 0
    config.save(config.Config(precision="8bit"))  # changed after the 4-bit run passed its eval
    monkeypatch.setattr(engine, "tokenizer", lambda repo: type("T", (), {"encode": lambda s, t, **k: []})())
    seen = []
    monkeypatch.setattr(engine, "generate", lambda *a, precision: seen.append(precision) or "ok")
    assert R.invoke(app, ["run", "commit-message", "x"]).exit_code == 0
    assert seen == ["4bit"]


def test_run_finds_a_renamed_builtin(env, fake_model):
    db, tid = env
    evaluated(db, tid, 1)
    R.invoke(app, ["approve", "commit-message"])
    db.execute("update tasks set name = 'commits' where id = ?", (tid,))
    db.commit()
    assert R.invoke(app, ["run", "commit-message", "x"]).exit_code == 0


def test_rollback_hands_back(env, fake_model):
    db, tid = env
    evaluated(db, tid, 1)
    R.invoke(app, ["approve", "commit-message"])
    r = R.invoke(app, ["rollback", "commit-message"])
    assert r.exit_code == 0 and "back on the cloud model" in r.output  # captures here have no model name
    assert status(db, tid) == "ready"  # its eval still passes
    assert R.invoke(app, ["run", "commit-message", "x"]).exit_code == 1
    kinds = [r[0] for r in db.execute("select kind from events order by id")]
    assert kinds == ["approved", "rolled_back"]
    assert R.invoke(app, ["approve", "commit-message"]).exit_code == 0


def test_approve_a_live_task_without_an_approved_run(env):
    db, tid = env
    db.execute("update tasks set status = 'live' where id = ?", (tid,))
    db.commit()
    r = R.invoke(app, ["approve", "commit-message"])
    assert r.exit_code == 0 and "now runs on the local model" in r.output


def test_rollback_after_failed_eval_needs_retraining(env, fake_model):
    db, tid = env
    evaluated(db, tid, 1)
    R.invoke(app, ["approve", "commit-message"])
    evaluated(db, tid, 2, passed=False)
    db.execute("update tasks set status = 'live' where id = ?", (tid,))  # evals leave live tasks alone
    db.commit()
    R.invoke(app, ["rollback", "commit-message"])
    assert status(db, tid) == "training"
    assert R.invoke(app, ["approve", "commit-message"]).exit_code == 1


def git(repo, *args, **kw):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True, **kw)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")  # not the developer's own settings
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    d = tmp_path / "repo"
    d.mkdir()
    git(d, "init", "-q")
    git(d, "config", "user.email", "t@t")  # temp repo only
    git(d, "config", "user.name", "t")
    monkeypatch.chdir(d)
    return d


def test_hook_fills_only_an_empty_message(repo, tmp_path):
    fake = tmp_path / "fake-distill"
    fake.write_text('#!/bin/sh\ncat > "$0.in"\necho "Add hello"\n')
    fake.chmod(0o755)
    takeover.install_hook(str(fake))

    (repo / "a.txt").write_text("hello\n")
    git(repo, "add", "a.txt")
    git(repo, "commit", "-q", env={**os.environ, "GIT_EDITOR": "true"})
    assert git(repo, "log", "-1", "--format=%B").stdout.strip() == "Add hello"
    sent = (tmp_path / "fake-distill.in").read_text()
    assert sent.startswith("Write a commit message for this diff:") and "+hello" in sent

    (repo / "a.txt").write_text("bye\n")
    git(repo, "commit", "-qam", "Mine")
    assert git(repo, "log", "-1", "--format=%B").stdout.strip() == "Mine"


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("color.ui", "always"),
        ("diff.external", "echo external diff"),
        ("diff.test.textconv", "sed s/hello/converted/"),
    ],
)
def test_hook_sends_plain_cached_diff(repo, tmp_path, key, value):
    fake = tmp_path / "fake-distill"
    fake.write_text('#!/bin/sh\ncat > "$0.in"\necho "Add hello"\n')
    fake.chmod(0o755)
    takeover.install_hook(str(fake))

    git(repo, "config", key, value)
    (repo / ".gitattributes").write_text("*.txt diff=test\n")
    (repo / "a.txt").write_text("hello\n")
    git(repo, "add", "a.txt")
    git(repo, "commit", "-q", env={**os.environ, "GIT_EDITOR": "true"})

    sent = (tmp_path / "fake-distill.in").read_text()
    assert "\x1b" not in sent
    assert "a.txt | 1 +" in sent
    assert "\n+hello\n" in sent


def test_hook_uses_the_distill_home_it_was_installed_with(repo, tmp_path, monkeypatch):
    fake = tmp_path / "fake-distill"
    fake.write_text('#!/bin/sh\necho "home=$DISTILL_HOME"\n')
    fake.chmod(0o755)
    monkeypatch.setenv("DISTILL_HOME", str(tmp_path / "custom home"))
    takeover.install_hook(str(fake))
    (repo / "a.txt").write_text("x\n")
    git(repo, "add", "a.txt")
    env = {k: v for k, v in os.environ.items() if k != "DISTILL_HOME"}
    git(repo, "commit", "-q", env={**env, "GIT_EDITOR": "true"})
    assert git(repo, "log", "-1", "--format=%B").stdout.strip() == f"home={tmp_path / 'custom home'}"


def test_hook_failure_leaves_message_alone(repo, tmp_path):
    takeover.install_hook(str(tmp_path / "missing"))
    (repo / "a.txt").write_text("x\n")
    git(repo, "add", "a.txt")
    p = subprocess.run(
        ["git", "commit", "-q"],
        check=False,
        env={**os.environ, "GIT_EDITOR": "true", "LC_ALL": "C"},
        capture_output=True,
    )
    assert p.returncode != 0  # git's own "empty message" abort, not a hook crash
    assert b"empty commit message" in p.stderr.lower() or b"aborting" in p.stderr.lower()


def test_hook_never_replaces_a_foreign_one(repo):
    h = repo / ".git" / "hooks" / "prepare-commit-msg"
    h.write_text("#!/bin/sh\necho theirs\n")
    with pytest.raises(RuntimeError, match="isn't ours"):
        takeover.install_hook("distill")
    assert "theirs" in h.read_text()
    h.unlink()
    takeover.install_hook("distill")
    takeover.install_hook("distill")  # ours: reinstall is fine


def test_approve_hook_flag(env, repo):
    db, tid = env
    evaluated(db, tid, 1)
    r = R.invoke(app, ["approve", "commit-message", "--hook"])
    assert r.exit_code == 0, r.output
    assert (repo / ".git" / "hooks" / "prepare-commit-msg").exists()


def test_approve_hook_existing_error_keeps_brackets_in_path(env, repo):
    db, tid = env
    evaluated(db, tid, 1)
    hooks_dir = repo / "hooks[demo]"
    hooks_dir.mkdir()
    hook = hooks_dir / "prepare-commit-msg"
    marker = b"#!/bin/sh\necho custom\n"
    hook.write_bytes(marker)
    git(repo, "config", "core.hooksPath", "hooks[demo]")

    r = R.invoke(app, ["approve", "commit-message", "--hook"])

    assert r.exit_code == 1
    plain = Text.from_ansi(r.stderr).plain
    unwrapped = "".join(plain.splitlines())
    assert str(hook.resolve()) in unwrapped
    assert hook.read_bytes() == marker


def test_reapprove_switches_to_a_newer_tested_run(env, fake_model):
    db, tid = env
    evaluated(db, tid, 1)
    R.invoke(app, ["approve", "commit-message"])
    db.execute("update tasks set status = 'live' where id = ?", (tid,))
    evaluated(db, tid, 2, passed=False)
    db.execute("update tasks set status = 'live' where id = ?", (tid,))
    db.commit()
    R.invoke(app, ["approve", "commit-message"])  # latest eval failed: keep run 1
    R.invoke(app, ["run", "commit-message", "x"])
    evaluated(db, tid, 2)
    db.execute("update tasks set status = 'live' where id = ?", (tid,))
    db.commit()
    R.invoke(app, ["approve", "commit-message"])
    R.invoke(app, ["run", "commit-message", "x"])
    assert [c[0] for c in fake_model] == ["/a1", "/a2"]


def fake_distill(d, name="fake-distill"):
    fake = d / name
    fake.write_text('#!/bin/sh\necho "Add hello"\n')
    fake.chmod(0o755)
    return fake


def editor(msg):
    return {**os.environ, "GIT_EDITOR": f'f() {{ echo {msg} > "$1"; }}; f'}


def test_hook_with_odd_exe_path_and_hooks_path(repo, tmp_path):
    odd = tmp_path / "it's here"
    odd.mkdir()
    git(repo, "config", "core.hooksPath", "githooks")
    path = takeover.install_hook(str(fake_distill(odd)))
    assert path == (repo / "githooks" / "prepare-commit-msg").resolve()
    (repo / "a.txt").write_text("hi\n")
    git(repo, "add", "a.txt")
    git(repo, "commit", "-q", env={**os.environ, "GIT_EDITOR": "true"})
    assert git(repo, "log", "-1", "--format=%B").stdout.strip() == "Add hello"


def test_hook_leaves_amend_alone(repo, tmp_path):
    takeover.install_hook(str(fake_distill(tmp_path)))
    (repo / "a.txt").write_text("hi\n")
    git(repo, "add", "a.txt")
    git(repo, "commit", "-qm", "Mine")
    git(repo, "commit", "-q", "--amend", env={**os.environ, "GIT_EDITOR": "true"})
    assert git(repo, "log", "-1", "--format=%B").stdout.strip() == "Mine"


def test_hook_write_failure_doesnt_block_the_commit(repo, tmp_path):
    takeover.install_hook(str(fake_distill(tmp_path)))
    (repo / ".git" / "COMMIT_EDITMSG.distill").mkdir()  # the temp file can't be written
    (repo / "a.txt").write_text("hi\n")
    git(repo, "add", "a.txt")
    git(repo, "commit", "-q", env=editor("Manual"))
    assert git(repo, "log", "-1", "--format=%B").stdout.strip() == "Manual"
    assert (repo / ".git" / "COMMIT_EDITMSG.distill").is_dir()  # not ours to delete


def test_hook_never_installs_a_partly_written_message(repo, tmp_path):
    fake = tmp_path / "fake-distill"
    fake.write_text('#!/bin/sh\nprintf "A%.0s" $(seq 2000)\n')
    fake.chmod(0o755)
    hook = takeover.install_hook(str(fake))
    (repo / "a.txt").write_text("hi\n")
    git(repo, "add", "a.txt")
    msg = tmp_path / "MSG"
    msg.write_text("")

    def small_files():  # writes past 512 bytes fail instead of killing the shell
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
        resource.setrlimit(resource.RLIMIT_FSIZE, (512, 512))

    p = subprocess.run([str(hook), str(msg), ""], check=False, preexec_fn=small_files, capture_output=True)
    assert p.returncode == 0
    assert msg.read_text() == ""


def test_export_writes_the_approved_run(env, fake_model, monkeypatch, tmp_path):
    db, tid = env
    done = []
    monkeypatch.setattr(engine, "fuse", lambda repo, adapter, to: done.append((repo, adapter.as_posix(), to)))
    evaluated(db, tid, 1)
    R.invoke(app, ["approve", "commit-message"])
    out = tmp_path / "m"
    r = R.invoke(app, ["export", "commit-message", "-o", str(out)])
    assert r.exit_code == 0, r.output
    assert done == [("m1", "/a1", out)]  # approved run, not the newer run 2
    out.mkdir()
    assert R.invoke(app, ["export", "commit-message", "-o", str(out)]).exit_code == 1
    assert len(done) == 1


def test_export_reports_existing_directory_literally(env, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "model[backup]"
    out.mkdir()
    marker = out / "keep.txt"
    marker.write_text("original")
    monkeypatch.setattr(engine, "fuse", lambda *args: pytest.fail("unexpected export"))

    result = R.invoke(app, ["export", "commit-message", "--out", out.name])

    assert result.exit_code == 1
    assert "model[backup] already exists" in Text.from_ansi(result.stderr).plain
    assert marker.read_text() == "original"


@pytest.mark.parametrize(
    "message",
    ["export failed: adapter[backup]", "export failed: bad [/missing]", "export failed: plain"],
)
def test_export_reports_merge_failure_literally(env, monkeypatch, tmp_path, message):
    def fail_merge(*args):
        raise RuntimeError(message)

    monkeypatch.setattr(engine, "fuse", fail_merge)
    result = R.invoke(app, ["export", "commit-message", "--out", str(tmp_path / "model")])

    assert result.exit_code == 1
    assert message in Text.from_ansi(result.stderr).plain
    assert "wrote " not in result.output
    assert not (tmp_path / "model").exists()


def test_export_without_approval_uses_latest_run(env, monkeypatch, tmp_path):
    done = []
    monkeypatch.setattr(engine, "fuse", lambda repo, adapter, to: done.append(adapter.as_posix()))
    assert R.invoke(app, ["export", "commit-message", "-o", str(tmp_path / "m")]).exit_code == 0
    assert done == ["/a2"]


def test_run_allows_answers_as_long_as_the_eval_did(env, monkeypatch):
    import json

    from distill import evals

    db, tid = env
    long = "Fix the parser\n\n" + " ".join(["word"] * 700)
    db.execute(
        "update captures set response_json = ?", (json.dumps({"content": [{"type": "text", "text": long}]}),)
    )
    db.commit()
    tok = type("T", (), {"encode": lambda s, t, **k: t.split()})()
    caps = []
    monkeypatch.setattr(engine, "tokenizer", lambda repo: tok)
    monkeypatch.setattr(
        engine, "generate", lambda repo, ad, msgs, n, precision: caps.append(n) or (long if ad else "no")
    )
    emb = lambda xs: [[1.0, 0.0] if x == long else [0.0, 1.0] for x in xs]
    monkeypatch.setattr(evals, "MIN_HOLDOUT", 1)
    evals.evaluate(db, config.load(), tid, emb=emb, log=lambda s: None)
    assert R.invoke(app, ["approve", "commit-message"]).exit_code == 0
    seen = max(caps)
    caps.clear()
    assert R.invoke(app, ["run", "commit-message", "diff"]).exit_code == 0
    assert caps[0] >= seen
