"""Test a trained adapter on its task's holdout set and decide readiness.

match_score is the mean embedding similarity between student and teacher
answers. The untrained base model is scored the same way, and a task is only
ready if the student beats it: similarity alone can't tell whether training
helped (both land around 0.5 on commit messages), the format checks can.
"""

import json
import sqlite3
import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from distill import checks, config, engine, notify, store, tasks, train

MIN_HOLDOUT = 30
SAMPLES = 5


@dataclass
class Scores:
    n: int
    match: float
    base: float
    fmt: float
    teacher_fmt: float = 1.0
    runs_ok: float | None = None  # code tasks only
    teacher_runs_ok: float | None = None
    median_generation_ms: float | None = None


def gate(s: Scores, r: config.Ready) -> list[str]:
    """Reasons the task isn't ready; empty means it passed."""
    why = []
    if s.n < MIN_HOLDOUT:
        why.append(f"needs {MIN_HOLDOUT} holdout examples, has {s.n}")
    if s.match < r.match_score:
        why.append(f"match {s.match:.0%} < {r.match_score:.0%}")
    if s.match <= s.base:
        why.append(f"no better than the untrained model ({s.match:.0%} vs {s.base:.0%})")
    need = min(r.format_valid, s.teacher_fmt)  # can't ask for tidier than the teacher
    if s.fmt < need:
        why.append(f"format {s.fmt:.0%} < {need:.0%}")
    if s.runs_ok is not None and s.runs_ok < s.teacher_runs_ok - r.runs_ok_delta:
        why.append(f"code parses {s.runs_ok:.0%} vs {s.teacher_runs_ok:.0%} for the cloud model")
    return why


def _model(db: sqlite3.Connection, cid: int) -> str | None:
    row = db.execute("select model from captures where id = ?", (cid,)).fetchone()
    return row[0] if row else None  # pruned while we were generating


def _sim(a: list[str], b: list[str], emb) -> float:
    va, vb = (np.asarray(emb(x), dtype=np.float32) for x in (a, b))
    va /= np.linalg.norm(va, axis=1, keepdims=True).clip(1e-9)
    vb /= np.linalg.norm(vb, axis=1, keepdims=True).clip(1e-9)
    return float(np.mean(np.sum(va * vb, axis=1)))


def evaluate(
    db: sqlite3.Connection,
    cfg: config.Config,
    tid: int,
    gen: Callable | None = None,
    emb: Callable | None = None,
    tok=None,
    log: Callable[[str], None] = print,
) -> int | None:
    """Score the task's latest finished run. Returns the eval id."""
    gen, emb = gen or engine.generate, emb or tasks.embed
    run = train.last_run(db, tid)
    task = db.execute("select name, key, status from tasks where id = ?", (tid,)).fetchone()
    if not run:
        log(f"{task['name']}: not trained yet")
        return None
    ho = train.examples(db, tid, "holdout")
    if not ho:
        log(f"{task['name']}: no holdout examples")
        return None

    repo = run["base_model"]
    tok = tok or engine.tokenizer(repo)
    teacher = [a for _, _, a in ho]
    cap = min(train.MAX_NEW, max(64, 2 * max(len(tok.encode(a, add_special_tokens=False)) for a in teacher)))
    log(f"{task['name']}: testing on {len(ho)} held-out examples")
    student = []
    generation_times = []
    for _, prompt, _ in ho:
        messages = train.shorten(prompt, tok)
        started = time.perf_counter()
        student.append(gen(repo, run["adapter_path"], messages, cap, precision=run["precision"]))
        generation_times.append((time.perf_counter() - started) * 1000)
    base = [gen(repo, None, train.shorten(t, tok), cap, precision=run["precision"]) for _, t, _ in ho]

    name = task["key"].removeprefix("builtin:")
    s = Scores(
        n=len(ho),
        match=_sim(student, teacher, emb),
        base=_sim(base, teacher, emb),
        fmt=sum(checks.valid(name, x, teacher) for x in student) / len(ho),
        teacher_fmt=sum(checks.valid(name, x, teacher) for x in teacher) / len(ho),
        median_generation_ms=statistics.median(generation_times),
    )
    # only where the cloud model's answer parses: other languages can't be checked here
    ok = [i for i, a in enumerate(teacher) if checks.parses(a)] if name in checks.CODE_TASKS else []
    if ok:
        s.runs_ok = sum(checks.parses(student[i]) for i in ok) / len(ok)
        s.teacher_runs_ok = 1.0
    why = gate(s, cfg.ready)
    with db:
        db.execute("begin immediate")  # retention can't delete a capture between this check and the insert
        samples = [
            {"id": cid, "prompt": t[:300], "teacher": a, "student": x, "model": _model(db, cid)}
            for (cid, t, a), x in zip(ho, student, strict=True)
            if store.exists(db, cid)
        ][:SAMPLES]
        eid = db.execute(
            "insert into evals (run_id, created_at, match_score, base_match, format_valid, teacher_format,"
            " runs_ok, teacher_runs_ok, n_holdout, passed, reasons, samples_json, median_generation_ms)"
            " values (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                run["id"], time.time(), s.match, s.base, s.fmt, s.teacher_fmt, s.runs_ok, s.teacher_runs_ok,
                s.n, not why, json.dumps(why), json.dumps(samples), s.median_generation_ms,
            ),
        ).lastrowid  # fmt: skip
    after(db, cfg, tid, task["name"], s, why)
    return eid


def after(db, cfg, tid: int, name: str, s: Scores, why: list[str]) -> None:
    """Notify once when a task first passes. A failed send is retried on the next
    passing eval; a later failure re-arms the notification. Live tasks are left alone."""
    with db:
        if why:
            db.execute("update tasks set status = 'training' where id = ? and status = 'ready'", (tid,))
            return
        moved = db.execute(
            "update tasks set status = 'ready' where id = ? and status not in ('ready', 'live')", (tid,)
        ).rowcount
        if moved:
            event(db, tid, "ready", f"match {s.match:.0%}")
    if not unsent(db, tid):
        return
    if notify.send(cfg.notify, f"{name} is ready ({s.match:.0%} match). Run `distill approve {name}`"):
        with db:
            event(db, tid, "notified", cfg.notify.split("://")[0])  # never the webhook itself


def unsent(db: sqlite3.Connection, tid: int) -> bool:
    """The task is ready and nobody has been told since it got there."""
    ready, told = db.execute(
        "select max(case when kind = 'ready' then id end), max(case when kind = 'notified' then id end)"
        " from events where task_id = ?",
        (tid,),
    ).fetchone()
    status = db.execute("select status from tasks where id = ?", (tid,)).fetchone()[0]
    return status == "ready" and ready is not None and (told is None or told < ready)


def event(db: sqlite3.Connection, tid: int, kind: str, detail: str = "") -> None:
    db.execute(
        "insert into events (ts, task_id, kind, detail) values (?, ?, ?, ?)", (time.time(), tid, kind, detail)
    )


def latest(db: sqlite3.Connection, tid: int) -> sqlite3.Row | None:
    return db.execute(
        "select e.* from evals e join runs r on r.id = e.run_id where r.task_id = ? order by e.id desc limit 1",
        (tid,),
    ).fetchone()


def pending(db: sqlite3.Connection) -> list[int]:
    """Tasks whose latest finished run hasn't been tested, or was tested on too few examples."""
    return [r[0] for r in db.execute("select id from tasks order by id") if needs_eval(db, r[0])]


def needs_eval(db: sqlite3.Connection, tid: int) -> bool:
    run = train.last_run(db, tid)
    if not run:
        return False
    e = db.execute(
        "select n_holdout from evals where run_id = ? order by id desc limit 1", (run["id"],)
    ).fetchone()
    if not e:
        return True
    return e[0] < MIN_HOLDOUT and len(train.examples(db, tid, "holdout")) >= MIN_HOLDOUT
