"""SQLite store for captures."""

import json
import sqlite3
import time
from pathlib import Path

from distill import config

CAPTURES = """
create table if not exists {name} (
    id integer primary key autoincrement,  -- never reused, so an id always names one capture
    ts real not null,
    source text not null,
    user text,
    session_id text,
    request_json text not null,
    response_json text not null,
    model text,
    tokens_in integer,
    tokens_out integer,
    latency_ms integer,
    task_id integer
);
"""
INDEXES = """
create index if not exists captures_ts on captures(ts);
create index if not exists captures_task on captures(task_id);
"""
SCHEMA = (
    CAPTURES.format(name="captures")
    + INDEXES
    + """
create table if not exists tasks (
    id integer primary key,
    key text not null unique,
    name text not null unique,
    detector text not null,
    created_at real not null,
    status text not null default 'collecting'
);

create table if not exists splits (
    capture_id integer primary key references captures(id) on delete cascade,
    task_id integer not null references tasks(id),
    split text not null check (split in ('train', 'holdout'))
);

create table if not exists runs (
    id integer primary key,
    task_id integer not null references tasks(id),
    base_model text not null,
    precision text not null,
    adapter_path text not null,
    started_at real not null,
    finished_at real,
    n_train integer not null,
    fp text
);

create table if not exists evals (
    id integer primary key,
    run_id integer not null references runs(id),
    created_at real not null,
    match_score real not null,
    base_match real not null,
    format_valid real not null,
    teacher_format real not null,
    runs_ok real,
    teacher_runs_ok real,
    n_holdout integer not null,
    median_generation_ms real,
    passed integer not null,
    reasons text not null,
    samples_json text not null
);

create table if not exists events (
    id integer primary key,
    ts real not null,
    task_id integer references tasks(id),
    kind text not null,
    detail text
);

create table if not exists centroids (
    task_id integer primary key references tasks(id),
    vec blob not null,
    n integer not null
);
"""
)


def path() -> Path:
    return config.home() / "distill.db"


def connect(p: Path | None = None) -> sqlite3.Connection:
    p = p or path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.parent.chmod(0o700)  # captures hold code and prompts; other local users stay out
    db = sqlite3.connect(p, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("pragma journal_mode=wal")
    db.execute("pragma secure_delete=on")  # deleted captures are overwritten, not just unlinked
    db.executescript(SCHEMA)
    db.execute("begin immediate")  # another process may be migrating too
    try:
        sql = db.execute("select sql from sqlite_master where name = 'captures'").fetchone()[0]
        if "autoincrement" not in sql:  # before 0.1.4 sqlite could hand a deleted id to a new capture
            _rebuild_captures(db)
        if "fp" not in {r[1] for r in db.execute("pragma table_info(runs)")}:  # added in 0.1.4
            db.execute("alter table runs add column fp text")
        if "median_generation_ms" not in {r[1] for r in db.execute("pragma table_info(evals)")}:
            db.execute("alter table evals add column median_generation_ms real")
        # up to 0.1.3 the event log kept the whole Slack webhook URL, which is its credential
        db.execute("update events set detail = 'slack' where kind = 'notified' and detail like 'slack://%'")
        db.commit()
    except BaseException:
        db.rollback()
        raise
    if db.execute("pragma user_version").fetchone()[0] < 1:
        # older versions left deleted captures readable in free pages. vacuum writes the
        # clean copy to the WAL; the next prune's checkpoint moves it into the file
        try:
            db.execute("vacuum")
            db.execute("pragma user_version = 1")
        except sqlite3.OperationalError:  # busy elsewhere: tried again on the next connect
            pass
    db.execute("pragma foreign_keys=on")  # off until now, so the rebuild can't cascade into splits
    return db


def _rebuild_captures(db: sqlite3.Connection) -> None:
    cols = ", ".join(r[1] for r in db.execute("pragma table_info(captures)"))
    db.execute(CAPTURES.format(name="captures_new"))
    db.execute(f"insert into captures_new ({cols}) select {cols} from captures")
    db.execute("drop table captures")
    db.execute("alter table captures_new rename to captures")
    for stmt in INDEXES.strip().splitlines():
        db.execute(stmt)


def add(db: sqlite3.Connection, c: dict) -> int:
    with db:
        cur = db.execute(
            "insert into captures (ts, source, user, session_id, request_json, response_json,"
            " model, tokens_in, tokens_out, latency_ms) values (?,?,?,?,?,?,?,?,?,?)",
            (
                c.get("ts", time.time()),
                c["source"],
                c.get("user"),
                c.get("session_id"),
                json.dumps(c["request"]),
                json.dumps(c["response"]),
                c.get("model"),
                c.get("tokens_in"),
                c.get("tokens_out"),
                c.get("latency_ms"),
            ),
        )
    return cur.lastrowid


def prune(db: sqlite3.Connection, days: int) -> int:
    """Delete captures older than the retention window, and eval samples quoting them."""
    with db:
        n = db.execute("delete from captures where ts < ?", (time.time() - days * 86400,)).rowcount
        for eid, js in db.execute("select id, samples_json from evals").fetchall():
            old = json.loads(js)
            keep = [s for s in old if s.get("id") and exists(db, s["id"])]
            if keep != old:
                db.execute("update evals set samples_json = ? where id = ?", (json.dumps(keep), eid))
    # the WAL still holds pages as they were written; fold it into the file and empty it.
    # Every time, not just when rows went: a reader may have blocked the last attempt.
    # Don't wait on readers; the next prune (within the hour) tries again
    db.execute("pragma busy_timeout = 0")
    try:
        db.execute("pragma wal_checkpoint(truncate)")
    finally:
        db.execute("pragma busy_timeout = 10000")  # connect's timeout=10
    return n


def exists(db: sqlite3.Connection, cid: int) -> bool:
    return db.execute("select 1 from captures where id = ?", (cid,)).fetchone() is not None
