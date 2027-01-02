import json
import sqlite3
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from distill import config, sched, store, tasks, train
from distill.cli import app


def cap(db, text, answer="fix: x"):
    req = {"model": "m", "messages": [{"role": "user", "content": text}]}
    return store.add(
        db, {"source": "t", "request": req, "response": {"content": [{"type": "text", "text": answer}]}}
    )


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("DISTILL_HOME", str(tmp_path))
    cfg = config.Config(min_examples=10, holdout_fraction=0.2)
    config.save(cfg)
    db = store.connect()
    yield db, cfg
    db.close()


class Tok:
    """Word-level stand-in for a real tokenizer."""

    def encode(self, text, add_special_tokens=False):
        return text.split(" ")

    def decode(self, ids):
        return " ".join(ids)


TOK = Tok()


def fake_train(calls):
    def f(repo, data, out, iters, log, precision):
        va = data / "valid.jsonl"
        calls.append(
            (repo, iters, (data / "train.jsonl").read_text(), va.read_text() if va.exists() else None)
        )
        (out / "adapters.safetensors").write_bytes(b"x")

    return f


def tid(db, name):
    return db.execute("select id from tasks where name = ?", (name,)).fetchone()[0]


def test_shorten_caps_prompt_tokens():
    msgs = train.shorten("  Write a commit message " + "x " * 5000, TOK)
    assert len(msgs) == 1 and msgs[0]["role"] == "user"
    assert msgs[0]["content"].startswith("Write a commit message")
    assert len(TOK.encode(msgs[0]["content"])) == train.PROMPT_TOKENS


def test_fit_leaves_room_for_the_answer():
    long_ans = "word " * 1000
    huge_ans = "word " * 2000
    got = train.fit([(1, "diff " * 3000, long_ans), (2, "short", huge_ans), (3, "short", "ok")], TOK)
    assert [c for c, _, _ in got] == [1, 3]  # 2: the answer alone fills the window
    p1 = len(TOK.encode(got[0][1][0]["content"]))
    assert p1 + len(TOK.encode(long_ans)) <= train.SEQ - train.OVERHEAD
    assert got[1][1][0]["content"] == "short"


def test_duplicates_across_splits_stay_out_of_training(env):
    db, _ = env
    for _ in range(30):
        cap(db, "Write a commit message for the same diff", "fix: same")
    cap(db, "Write a commit message for another diff", "fix: other")
    tasks.group(db, 0.5)
    t = tid(db, "commit-message")
    # older versions split by capture id, so identical captures sit on both sides
    db.execute("update splits set split = case capture_id % 2 when 0 then 'holdout' else 'train' end")
    db.commit()
    tr = {(x, a) for _, x, a in train.examples(db, t, "train")}
    ho = {(x, a) for _, x, a in train.examples(db, t, "holdout")}
    assert ("Write a commit message for the same diff", "fix: same") in ho
    assert not tr & ho


def test_examples_train_split_only_deduped(env):
    db, cfg = env
    for i in range(40):
        cap(db, f"Write a commit message for change {i}", f"fix: change {i}")
    cap(db, "Write a commit message for change 0", "fix: change 0")  # duplicate
    cap(db, "Write a commit message for nothing", "")  # empty answer
    tasks.group(db, cfg.holdout_fraction)
    t = tid(db, "commit-message")
    tr, ho = train.examples(db, t, "train"), train.examples(db, t, "holdout")
    assert not {c for c, _, _ in tr} & {c for c, _, _ in ho}
    assert len(tr) + len(ho) == 40  # the duplicate and the empty answer are dropped
    assert all(a for _, _, a in tr)


def test_run_skips_below_min_unless_forced(env):
    db, cfg = env
    for i in range(5):
        cap(db, f"Write a commit message for {i}")
    tasks.group(db, cfg.holdout_fraction)
    calls = []
    t = tid(db, "commit-message")
    assert train.run(db, cfg, t, train_fn=fake_train(calls), log=lambda s: None, tok=TOK) is None
    assert calls == []
    assert train.run(db, cfg, t, force=True, train_fn=fake_train(calls), log=lambda s: None, tok=TOK)
    assert len(calls) == 1
    assert calls[0][3] is None  # too few for a validation set: no valid.jsonl at all


def test_run_writes_data_and_records_run(env):
    db, cfg = env
    for i in range(60):
        cap(db, f"Write a commit message for change {i}", f"fix: change {i}")
    tasks.group(db, cfg.holdout_fraction)
    t = tid(db, "commit-message")
    calls = []
    rid = train.run(db, cfg, t, train_fn=fake_train(calls), log=lambda s: None, tok=TOK)
    repo, iters, tr, va = calls[0]
    assert repo == "mlx-community/Qwen3-4B-Instruct-2507-4bit"
    rows = [json.loads(x) for x in (tr + (va or "")).splitlines()]
    n_train = len(train.examples(db, t, "train"))
    assert len(rows) == n_train
    assert len(va.splitlines()) == n_train // 10
    assert rows[0]["messages"][0]["role"] == "user" and rows[0]["messages"][1]["role"] == "assistant"
    holdout = {a for _, _, a in train.examples(db, t, "holdout")}
    assert not holdout & {r["messages"][1]["content"] for r in rows}
    assert iters == train.iters(n_train - n_train // 10)
    run = db.execute("select * from runs where id = ?", (rid,)).fetchone()
    assert run["finished_at"] and run["n_train"] == n_train
    assert not (train.adapters(t) / str(rid) / "data").exists()  # plaintext copy gone; the adapter stays
    assert (train.adapters(t) / str(rid) / "adapters.safetensors").exists()
    assert db.execute("select status from tasks where id = ?", (t,)).fetchone()[0] == "training"


def test_failed_training_leaves_run_unfinished(env):
    db, cfg = env
    for i in range(20):
        cap(db, f"Write a commit message for {i}")
    tasks.group(db, cfg.holdout_fraction)

    def boom(*a, **k):
        raise RuntimeError("training failed")

    with pytest.raises(RuntimeError):
        train.run(db, cfg, tid(db, "commit-message"), train_fn=boom, log=lambda s: None, tok=TOK)
    assert db.execute("select finished_at from runs").fetchone()[0] is None
    assert not list(train.adapters(tid(db, "commit-message")).glob("*/data"))


def test_auto_only_retrains_on_new_data(env, monkeypatch):
    db, cfg = env
    for i in range(30):
        cap(db, f"Write a commit message for {i}", f"fix {i}")
    cap(db, "x", "y")  # an agent step: never trained
    db.execute(
        "update captures set response_json = ? where id = (select max(id) from captures)",
        (json.dumps({"content": [{"type": "tool_use", "id": "t", "name": "Bash", "input": {}}]}),),
    )
    db.commit()
    calls = []
    monkeypatch.setattr(train.engine, "train", fake_train(calls))
    quiet = {"log": lambda s: None, "tok": TOK}
    assert len(train.auto(db, cfg, **quiet)) == 1
    assert train.auto(db, cfg, **quiet) == []
    for i in range(30, 45):
        cap(db, f"Write a commit message for {i}", f"fix {i}")
    assert len(train.auto(db, cfg, **quiet)) == 1
    cfg.precision = "8bit"  # new base model: retrain even with the same data
    assert len(train.auto(db, cfg, **quiet)) == 1
    cfg.model = "phi-4-mini"
    assert len(train.auto(db, cfg, **quiet)) == 1
    assert train.auto(db, cfg, **quiet) == []
    assert len(calls) == 4


def test_auto_retrains_on_cuda_when_only_precision_changes(env, monkeypatch):
    db, cfg = env
    cfg.engine = "cuda"  # one full-precision repo for both: precision is the only difference
    for i in range(30):
        cap(db, f"Write a commit message for {i}", f"fix {i}")
    calls = []
    monkeypatch.setattr(train.engine, "train", fake_train(calls))
    quiet = {"log": lambda s: None, "tok": TOK}
    assert len(train.auto(db, cfg, **quiet)) == 1
    cfg.precision = "8bit"
    assert len(train.auto(db, cfg, **quiet)) == 1
    assert train.auto(db, cfg, **quiet) == []
    assert [r[0] for r in db.execute("select precision from runs order by id")] == ["4bit", "8bit"]


def test_auto_retrains_when_examples_change_but_not_their_count(env, monkeypatch):
    db, cfg = env
    for i in range(30):
        cap(db, f"Write a commit message for {i}", f"fix {i}")
    calls = []
    monkeypatch.setattr(train.engine, "train", fake_train(calls))
    quiet = {"log": lambda s: None, "tok": TOK}
    assert len(train.auto(db, cfg, **quiet)) == 1
    t = tid(db, "commit-message")
    gone = train.examples(db, t, "train")[0][0]
    db.execute("delete from splits where capture_id = ?", (gone,))
    db.execute("delete from captures where id = ?", (gone,))  # retention
    db.commit()
    i = next(
        i
        for i in range(30, 200)
        if not tasks.holdout(f"Write a commit message for {i}", cfg.holdout_fraction)
    )
    cap(db, f"Write a commit message for {i}", f"fix {i}")  # one new train example: same count as before
    assert len(train.auto(db, cfg, **quiet)) == 1


def test_auto_skips_task_that_just_failed(env, monkeypatch):
    db, cfg = env
    for i in range(20):
        cap(db, f"Write a commit message for {i}", f"fix {i}")
    tasks.group(db, cfg.holdout_fraction)
    db.execute(
        "insert into runs (task_id, base_model, precision, adapter_path, started_at, n_train)"
        " values (1, 'm', '4bit', '', strftime('%s','now') - 60, 1)"
    )
    db.commit()
    monkeypatch.setattr(train.engine, "train", fake_train([]))
    assert train.auto(db, cfg, log=lambda s: None, tok=TOK) == []


def test_auto_keeps_going_after_a_failed_task(env, monkeypatch):
    db, cfg = env
    for i in range(20):
        cap(db, f"Write a commit message for {i}", f"fix {i}")
        cap(db, f"Write unit tests for f{i}", f"def test_{i}(): pass")
    seen = []

    def flaky(repo, data, out, iters, log, precision):
        seen.append(out)
        if len(seen) == 1:
            raise RuntimeError("training failed")

    monkeypatch.setattr(train.engine, "train", flaky)
    assert len(train.auto(db, cfg, log=lambda s: None, tok=TOK)) == 1
    assert len(seen) == 2


@pytest.mark.parametrize(
    ("schedule", "last_age", "ac", "idle", "ok"),
    [
        ("manual", 1e9, True, 1e9, False),
        ("nightly", 3600, True, 1e9, False),
        ("nightly", 90000, False, 1e9, False),
        ("nightly", 90000, True, 60, False),
        ("nightly", 90000, True, 1e9, True),
        ("weekly", 90000, True, 1e9, False),
        ("weekly", 8 * 86400, True, 1e9, True),
    ],
)
def test_due(env, monkeypatch, schedule, last_age, ac, idle, ok):
    db, cfg = env
    cfg.train_schedule = schedule
    cap(db, "Write a commit message for x")
    tasks.group(db, 0.1)
    db.execute(
        "insert into runs (task_id, base_model, precision, adapter_path, started_at, finished_at, n_train)"
        " values (1, 'm', '4bit', '', strftime('%s','now') - ?, 1, 1)",
        (last_age,),
    )
    monkeypatch.setattr(sched, "on_ac", lambda: ac)
    monkeypatch.setattr(sched, "idle_secs", lambda: idle)
    assert sched.due(db, cfg)[0] is ok


def test_retry_is_per_task(env, monkeypatch):
    db, cfg = env
    cfg.train_schedule, cfg.train_when = "weekly", "always"
    cap(db, "Write a commit message for x")
    cap(db, "Write unit tests for f")
    tasks.group(db, 0.1)
    a, b = tid(db, "commit-message"), tid(db, "unit-test")

    def runs(*rows):
        db.execute("delete from runs")
        for task, age, finished in rows:
            db.execute(
                "insert into runs (task_id, base_model, precision, adapter_path, started_at, finished_at, n_train)"
                " values (?, 'm', '4bit', '', strftime('%s','now') - ?, ?, 1)",
                (task, age, 1 if finished else None),
            )

    now = __import__("time").time()
    runs((a, 7 * 3600, True), (b, 8 * 3600, False))  # a's success doesn't block b's retry
    assert sched.due(db, cfg)[0]
    assert not sched.failed_recently(db, b, now)
    runs((a, 7 * 3600, True), (b, 3600, False))
    assert not sched.due(db, cfg)[0]
    assert sched.failed_recently(db, b, now) and not sched.failed_recently(db, a, now)
    runs((b, 9 * 3600, False), (b, 8 * 3600, True))  # failed, then succeeded: nothing to retry
    assert not sched.due(db, cfg)[0]


def test_lock_blocks_a_second_training(env):
    from distill.cli import train as cli

    with cli.lock() as first:
        assert first
        r = CliRunner().invoke(app, ["train"])
        assert "already running" in r.output
    with cli.lock() as again:
        assert again


def test_due_ignores_power_when_rule_off(env, monkeypatch):
    db, cfg = env
    cfg.train_schedule, cfg.train_when = "nightly", "always"
    monkeypatch.setattr(sched, "on_ac", lambda: False)
    assert sched.due(db, cfg)[0]


@pytest.mark.parametrize("args", [[], [""], ["--force", ""]])
def test_cli_train_distinguishes_empty_task_from_no_task(env, monkeypatch, args):
    eligible = Mock(return_value=[{"id": 7}, {"id": 9}])
    run = Mock(return_value=None)
    monkeypatch.setattr(train, "trainable", eligible)
    monkeypatch.setattr(train, "run", run)

    r = CliRunner().invoke(app, ["train", *args])
    if not args:
        assert r.exit_code == 0
        eligible.assert_called_once()
        assert [c.args[2] for c in run.call_args_list] == [7, 9]
    else:
        assert r.exit_code == 2 and "no task named ''" in r.output
        eligible.assert_not_called()
        run.assert_not_called()


def test_cli_train_reports_no_trainable_tasks(env, monkeypatch):
    run = Mock()
    monkeypatch.setattr(train, "run", run)

    r = CliRunner().invoke(app, ["train"])

    assert r.exit_code == 0
    assert "no trainable tasks yet" in r.output
    assert "distill status" in r.output
    run.assert_not_called()


@pytest.mark.parametrize(
    "message", ["Cannot load demo[red]", "Cannot load demo[/red]", "Cannot load demo plain"]
)
def test_cli_train_prints_error_literally(env, monkeypatch, message):
    monkeypatch.setattr(train, "trainable", Mock(return_value=[{"id": 7}]))
    run = Mock(side_effect=RuntimeError(message))
    monkeypatch.setattr(train, "run", run)
    r = CliRunner().invoke(app, ["train"])
    assert r.exit_code == 1
    assert isinstance(r.exception, SystemExit)
    assert message in r.output.splitlines()
    run.assert_called_once()


def test_cli_train_rejects_unknown_and_other(env):
    db, _ = env
    cap(db, "x")
    db.execute(
        "update captures set response_json = ?",
        (json.dumps({"content": [{"type": "tool_use", "id": "t", "name": "Bash", "input": {}}]}),),
    )
    db.commit()
    r = CliRunner().invoke(app, ["train", "nope"])
    assert r.exit_code == 2
    r = CliRunner().invoke(app, ["train", "other"])
    assert r.exit_code == 2 and "never trained" in r.output


def test_prune_drops_old_captures_and_their_eval_samples(env):
    db, cfg = env
    old = cap(db, "Write a commit message for old")
    new = cap(db, "Write a commit message for new")
    db.execute("update captures set ts = 0 where id = ?", (old,))
    db.commit()
    tasks.group(db, cfg.holdout_fraction)
    db.execute(
        "insert into runs (task_id, base_model, precision, adapter_path, started_at, n_train)"
        " values (?, 'm', '4bit', '/a', 1, 1)",
        (tid(db, "commit-message"),),
    )
    samples = [{"id": old, "teacher": "a"}, {"id": new, "teacher": "b"}, {"teacher": "no id: before 0.1.4"}]
    db.execute(
        "insert into evals (run_id, created_at, match_score, base_match, format_valid, teacher_format,"
        " n_holdout, passed, reasons, samples_json) values (1, 0, 1, 0, 1, 1, 1, 1, '[]', ?)",
        (json.dumps(samples),),
    )
    db.commit()
    assert store.prune(db, 90) == 1
    left = json.loads(db.execute("select samples_json from evals").fetchone()[0])
    assert [s["teacher"] for s in left] == ["b"]
    db.execute("delete from captures where id = ?", (new,))  # already gone before an upgrade
    db.commit()
    assert store.prune(db, 90) == 0
    assert db.execute("select samples_json from evals").fetchone()[0] == "[]"


def test_prune_keeps_a_capture_exactly_at_the_retention_cutoff(env, monkeypatch):
    db, _ = env
    now = 1_700_000_000
    monkeypatch.setattr(store, "time", Mock(time=lambda: now))
    cutoff = now - 2 * 86400
    before = cap(db, "Write a commit message for before")
    at = cap(db, "Write a commit message for at")
    after = cap(db, "Write a commit message for after")
    for cid, ts in [(before, cutoff - 1), (at, cutoff), (after, cutoff + 1)]:
        db.execute("update captures set ts = ? where id = ?", (ts, cid))
    db.commit()
    assert store.prune(db, 2) == 1
    left = [row[0] for row in db.execute("select id from captures order by id")]
    assert left == [at, after]
    assert store.prune(db, 2) == 0


def test_distill_home_is_private(tmp_path):
    import subprocess
    import sys

    home = tmp_path / "h"
    home.mkdir(mode=0o755)
    code = "import sys; from distill.cli import main; sys.argv = ['distill', 'tasks', 'rename', 'a', 'b']; main()"
    env = {**__import__("os").environ, "DISTILL_HOME": str(home)}
    subprocess.run(
        [sys.executable, "-c", code], check=False, capture_output=True, env=env
    )  # exits 2: no task "a"
    assert home.stat().st_mode & 0o777 == 0o700
    assert (home / "distill.db").stat().st_mode & 0o777 == 0o600


def test_train_command_removes_leftover_training_sets(env):
    left = train.adapters(9) / "3" / "data"
    left.mkdir(parents=True)
    (left / "train.jsonl").write_text("{}\n")
    CliRunner().invoke(app, ["train"])
    assert not left.exists()


@pytest.mark.parametrize(
    "resp",
    [
        {"content": [{"type": "text", "text": "fix: half"}], "stop_reason": "max_tokens"},
        {"content": [{"type": "text", "text": "fix: half"}], "stop_reason": "incomplete"},
        {"content": [{"type": "text", "text": "fix: half"}], "stop_reason": "pause_turn"},
        {"choices": [{"message": {"content": "fix: half"}, "finish_reason": "length"}]},
        {"output_text": "fix: half", "status": "incomplete"},
        {"output_text": "fix: half", "status": "failed"},
        {"output_text": "fix: half", "status": "queued"},
        {"output_text": "fix: half", "status": "in_progress"},
        {"output_text": "fix: half", "status": "cancelled"},
    ],
)
@pytest.mark.parametrize("split,frac", [("train", 0.0), ("holdout", 1.0)])
def test_unfinished_answers_are_not_examples(env, resp, split, frac):
    db, _ = env
    for label, response in (
        ("partial", resp),
        ("completed", {"output_text": "fix: done", "status": "completed"}),
        ("no status", {"output_text": "fix: other"}),
    ):
        text = f"Write a commit message for {label}"
        req = {"model": "m", "messages": [{"role": "user", "content": text}]}
        store.add(db, {"source": "t", "request": req, "response": response})
    tasks.group(db, frac)
    t = tid(db, "commit-message")
    assert [a for _, _, a in train.examples(db, t, split)] == ["fix: done", "fix: other"]


def test_follow_ups_grouped_by_older_versions_are_not_examples(env):
    db, cfg = env
    first = {"model": "m", "messages": [{"role": "user", "content": "Write a commit message for x"}]}
    for _ in range(20):
        store.add(
            db,
            {"source": "t", "request": first, "response": {"content": [{"type": "text", "text": "fix: x"}]}},
        )
    tasks.group(db, cfg.holdout_fraction)
    t = tid(db, "commit-message")
    more = {
        "model": "m",
        "messages": [
            *first["messages"],
            {"role": "assistant", "content": "fix: x"},
            {"role": "user", "content": "Write a commit message for x, shorter"},
        ],
    }
    db.execute("update captures set request_json = ?", (json.dumps(more),))
    db.commit()
    assert train.examples(db, t, "train") == [] and train.examples(db, t, "holdout") == []


def test_one_input_never_sits_on_both_sides_of_the_holdout(env):
    db, cfg = env
    for i in range(40):  # each input answered twice, differently
        req = {
            "model": "m",
            "messages": [{"role": "user", "content": f"Write a commit message for change {i}"}],
        }
        for ans in ("fix: a", "fix: b"):
            store.add(
                db, {"source": "t", "request": req, "response": {"content": [{"type": "text", "text": ans}]}}
            )
    tasks.group(db, cfg.holdout_fraction)
    t = tid(db, "commit-message")
    held = {x for _, x, _ in train.examples(db, t, "holdout")}
    seen = {x for _, x, _ in train.examples(db, t, "train")}
    assert held and seen and not held & seen


def test_older_splits_never_train_on_a_holdout_input(env):
    db, cfg = env
    for i in range(20):
        cap(db, "Write a commit message for the same diff", f"fix: take {i}")
    tasks.group(db, cfg.holdout_fraction)
    t = tid(db, "commit-message")
    db.execute("update splits set split = case capture_id % 2 when 0 then 'holdout' else 'train' end")
    db.commit()
    assert train.examples(db, t, "holdout") and train.examples(db, t, "train") == []


def test_webhooks_logged_by_older_versions_are_removed(tmp_path):
    p = tmp_path / "old.db"
    db = store.connect(p)
    db.execute(
        "insert into events (ts, kind, detail) values (1, 'notified', 'slack://hooks.slack.com/x/hush')"
    )
    db.commit()
    db.close()
    db = store.connect(p)
    assert db.execute("select detail from events").fetchall()[0][0] == "slack"


def test_databases_from_older_versions_get_fingerprints(tmp_path):
    p = tmp_path / "old.db"
    old = sqlite3.connect(p)
    old.execute(
        "create table runs (id integer primary key, task_id integer not null, base_model text not null,"
        " precision text not null, adapter_path text not null, started_at real not null,"
        " finished_at real, n_train integer not null)"
    )
    old.close()
    db = store.connect(p)
    assert "fp" in {r[1] for r in db.execute("pragma table_info(runs)")}
    store.connect(p).close()  # and opening it again is fine


def test_auto_retrains_when_retention_reuses_capture_ids(env, monkeypatch):
    db, cfg = env
    for i in range(30):
        cap(db, f"Write a commit message for {i}", f"fix {i}")
    calls = []
    monkeypatch.setattr(train.engine, "train", fake_train(calls))
    quiet = {"log": lambda s: None, "tok": TOK}
    assert len(train.auto(db, cfg, **quiet)) == 1
    db.execute("delete from splits")
    db.execute("delete from captures")  # everything aged out; sqlite hands out id 1 again
    db.commit()
    for i in range(30):
        cap(db, f"Write a commit message for {i}", f"feat: new {i}")
    assert len(train.auto(db, cfg, **quiet)) == 1


def test_runs_from_before_fingerprints_are_retrained_once(env, monkeypatch):
    db, cfg = env
    for i in range(30):
        cap(db, f"Write a commit message for {i}", f"fix {i}")
    calls = []
    monkeypatch.setattr(train.engine, "train", fake_train(calls))
    quiet = {"log": lambda s: None, "tok": TOK}
    assert len(train.auto(db, cfg, **quiet)) == 1
    db.execute("update runs set fp = null")  # as an upgraded database has them
    db.commit()
    assert len(train.auto(db, cfg, **quiet)) == 1
    assert train.auto(db, cfg, **quiet) == []


def test_upgrade_wipes_text_older_versions_deleted(tmp_path):
    p = tmp_path / "old.db"
    old = sqlite3.connect(p)
    old.execute("pragma secure_delete = off")  # some builds (Debian, Ubuntu) default it on
    old.execute(
        "create table captures (id integer primary key, ts real not null, source text not null, user text,"
        " session_id text, request_json text not null, response_json text not null, model text,"
        " tokens_in integer, tokens_out integer, latency_ms integer, task_id integer)"
    )
    for i in range(50):
        old.execute(
            "insert into captures (ts, source, request_json, response_json) values (1, 't', ?, '{}')",
            (f"OLDSECRET {i}",),
        )
    old.commit()
    old.execute("delete from captures")
    old.commit()
    old.close()
    assert b"OLDSECRET" in p.read_bytes()
    idle = store.connect(p)  # the proxy, already running the new version
    db = store.connect(p)
    store.prune(db, 30)  # what the proxy does at startup and every hour
    assert b"OLDSECRET" not in b"".join(f.read_bytes() for f in tmp_path.glob("old.db*"))
    idle.close()


def test_capture_ids_are_never_reused(env):
    db, _ = env
    a = cap(db, "Write a commit message for a")
    db.execute("delete from captures where id = ?", (a,))
    db.commit()
    assert cap(db, "Write a commit message for b") != a


def test_old_capture_tables_keep_their_rows_and_stop_reusing_ids(tmp_path):
    p = tmp_path / "old.db"
    db = store.connect(p)
    db.executescript(
        "drop table splits; drop table captures;"
        "create table captures (id integer primary key, ts real not null, source text not null, user text,"
        " session_id text, request_json text not null, response_json text not null, model text,"
        " tokens_in integer, tokens_out integer, latency_ms integer, task_id integer);"
        "create table splits (capture_id integer primary key references captures(id) on delete cascade,"
        " task_id integer not null references tasks(id), split text not null);"
        "insert into tasks (id, key, name, detector, created_at) values (1, 'k', 'n', 'd', 1);"
        "insert into captures (id, ts, source, request_json, response_json, task_id) values (7, 1, 't', '{}', '{}', 1);"
        "insert into splits values (7, 1, 'train');"
    )
    db.close()
    db = store.connect(p)
    assert db.execute("select id from captures").fetchall()[0][0] == 7
    assert db.execute("select capture_id from splits").fetchall()[0][0] == 7
    db.execute("delete from captures where id = 7")
    db.commit()
    assert db.execute("select count(*) from splits").fetchone()[0] == 0  # cascade still works
    assert store.add(db, {"source": "t", "request": {}, "response": {}}) == 8


def test_pruned_text_is_gone_from_the_files(env, tmp_path):
    db, _ = env
    for i in range(50):
        store.add(db, {"ts": 1, "source": "t", "request": {"q": f"TOPSECRETPLAN {i}"}, "response": {}})
    store.add(db, {"source": "t", "request": {"q": "fresh"}, "response": {}})
    other = store.connect()  # the proxy keeps its own connection open
    store.prune(db, 30)
    raw = b"".join(f.read_bytes() for f in tmp_path.glob("distill.db*"))
    other.close()
    assert b"TOPSECRETPLAN" not in raw and b"fresh" in raw


def test_tool_work_grouped_by_older_versions_is_not_an_example(env):
    db, cfg = env
    for i in range(20):
        cap(db, f"Write a commit message for {i}", "fix: x")
    tasks.group(db, cfg.holdout_fraction)
    t = tid(db, "commit-message")
    tool = {
        "content": [
            {"type": "server_tool_use", "id": "s", "name": "web_search"},
            {"type": "text", "text": "fix: x"},
        ]
    }
    db.execute("update captures set response_json = ?", (json.dumps(tool),))
    db.commit()
    assert train.examples(db, t, "train") == [] and train.examples(db, t, "holdout") == []


def test_text_held_back_by_a_reader_is_wiped_on_a_later_prune(env, tmp_path):
    db, _ = env
    for i in range(50):
        store.add(db, {"ts": 1, "source": "t", "request": {"q": f"TOPSECRETPLAN {i}"}, "response": {}})
    timeout = db.execute("pragma busy_timeout").fetchone()[0]
    assert timeout > 0
    reader = store.connect()
    reader.execute("begin")
    reader.execute("select count(*) from captures").fetchone()  # holds a snapshot: checkpoint can't finish
    store.prune(db, 30)
    assert db.execute("pragma busy_timeout").fetchone()[0] == timeout
    reader.rollback()
    store.prune(db, 30)  # nothing new to delete, but the cleanup is still owed
    assert db.execute("pragma busy_timeout").fetchone()[0] == timeout
    raw = b"".join(f.read_bytes() for f in tmp_path.glob("distill.db*"))
    reader.close()
    assert b"TOPSECRETPLAN" not in raw
