"""Group captures into task types.

1. Steps of multi-step agent sessions go to `other` and are never trained.
2. Built-in detectors catch common chores with high precision. They skip
   fixed-purpose calls (own system prompt, no tools): e.g. Claude Code's
   session-title call quotes the user's prompt, but its task is the title.
3. Everything else is clustered by embedding the system prompt + instruction.

Each task has a stable `key` (builtin:commit-message, cluster:3, complex) that
routing uses, and a display `name` the user can change.
"""

import hashlib
import json
import re
import sqlite3
import time
from collections.abc import Callable

import numpy as np

from distill import prompt

OTHER = "other"
SIM = 0.8  # cosine similarity to join an existing cluster
BATCH = 200
EMBED_MODEL = "minishlab/potion-base-8M"

# Detectors only fire on an actual request at the start of a line: "Write a
# commit message", not "write tests for the commit message parser".
_p = r"^(?:please\s+|pls\s+|can you\s+|could you\s+)?"
_verb = r"(?:write|generate|create|draft|suggest|give me|propose)"
_add = r"(?:add|write|generate|create)\s+(?:(?:a|the|some|missing)\s+)*"
_adj_words = r"good|short|concise|clear|better|conventional|one-line|brief|detailed"
_adj = rf"(?:(?:{_adj_words})\s+)*"
_commit_adj = rf"(?:(?:{_adj_words}|git|one line)\s+)*"
_art = r"(?:(?:a|an|the|me a|me an)\s+)?"
# A request for a parser (etc.) is about writing software, not drafting the artifact.
_not_tool = (
    r"(?![^\S\r\n]+(?:(?:parser|validator|linter|generator)s?|(?:template|hook|formatter)s?(?!\.\w))\b)"
)
_commit_message = rf"{_art}{_commit_adj}commit (?:message|msg)\b{_not_tool}"
DETECTORS = {
    "commit-message": rf"{_p}(?:{_verb}\s+{_commit_message}"
    rf"|summari[sz]e (?:this|the|these|my) (?:diff|changes?) (?:as|in|into) {_commit_message}"
    r"|commit message (?:for|from)\b)",
    "pr-description": rf"{_p}{_verb}\s+{_art}{_adj}(?:pr|pull request) (?:description|body|summary)\b{_not_tool}",
    "changelog": rf"{_p}{_verb}\s+{_art}{_adj}changelog entr(?:y|ies)\b{_not_tool}",
    "release-notes": rf"{_p}{_verb}\s+{_art}{_adj}release notes\b{_not_tool}",
    "docstring": rf"{_p}{_add}{_adj}(?:(?:Python|Google-style|NumPy-style)\s+)?docstrings?\b{_not_tool}",
    "type-hints": rf"{_p}{_add}{_adj}(?:return\s+)?type (?:hints?|annotations?)\b{_not_tool}",
    "unit-test": rf"{_p}(?:write|add|generate|create)\s+(?:(?:a|some|the)\s+)?"
    r"(?:(?:unit|pytest|jest|vitest)\s+)?tests?\s+(?:for|covering|that covers?|to cover)\b",
    "lint-fix": rf"{_p}fix\s+(?:(?:the|these|all|this|remaining)\s+)*"
    r"(?:lint|linter|ruff|eslint|flake8|mypy|pyright|tsc|type) (?:errors?|warnings?|issues?)\b",
    "explain": rf"{_p}(?:explain|summari[sz]e)\b|{_p}what does (?:this|the following) (?:code|function|file|snippet)\b",
}
DETECTORS = {k: re.compile(v, re.IGNORECASE | re.MULTILINE) for k, v in DETECTORS.items()}
RESERVED = {OTHER, "unsorted", *DETECTORS}

Embed = Callable[[list[str]], np.ndarray]


def detect(req: dict) -> str | None:
    text = prompt.instruction(req)[:2000]
    # An opening request like "Explain this ticket:" takes priority over pasted
    # instructions. Skip single-word labels and Makefile targets followed by a tabbed recipe.
    head, _, rest = text.partition("\n")
    head = head.rstrip()
    body = rest.lstrip("\r\n").partition("\n")[0].rstrip()
    recipe = body.startswith("\t") and not body.endswith(":")
    if rest and head.endswith(":") and len(head[:-1].split()) > 1 and not recipe:
        for name, rx in DETECTORS.items():
            if rx.match(head):
                return name
    for name, rx in DETECTORS.items():
        if rx.search(text):
            return name
    return None


def fixed(req: dict) -> bool:
    """A single-purpose call whose system prompt defines the task."""
    return not req.get("tools") and bool(prompt.system(req))


def key(req: dict) -> str:
    """What clustering compares.

    For a fixed-purpose call the system prompt says what the task is. An agent's
    system prompt is the same for every request, so there only the instruction counts.
    """
    if fixed(req):
        return (prompt.system(req)[:1500] + "\n" + prompt.instruction(req)[:500]).strip()
    return prompt.instruction(req)[:1500]


def route(req: dict, resp: dict) -> tuple[str, str] | None:
    """(task key, name) for agent steps and built-ins; None means cluster it."""
    if prompt.agentic(req, resp) or prompt.followup(req):
        return "complex", OTHER
    if not fixed(req) and (name := detect(req)):
        return f"builtin:{name}", name
    return None


def holdout(ident: str | int, frac: float) -> bool:
    # hash-based, so the same input is always in the same split
    h = int(hashlib.sha1(str(ident).encode()).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < frac


_model = None


def embed(texts: list[str]) -> np.ndarray:
    global _model
    if _model is None:
        from model2vec import StaticModel

        _model = StaticModel.from_pretrained(EMBED_MODEL)
    return _model.encode(texts)


def _norm(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n == 0, 1, n)


def task_id(db: sqlite3.Connection, tkey: str, name: str, detector: str) -> int:
    # by name too: someone may have renamed a cluster to this before it was built in. Theirs stays,
    # with its captures and its model, and gets the new requests
    row = db.execute(
        "select id from tasks where key = ? or name = ? order by key = ? desc", (tkey, name, tkey)
    ).fetchone()
    if row:
        return row[0]
    return db.execute(
        "insert into tasks (key, name, detector, created_at) values (?, ?, ?, ?)",
        (tkey, name, detector, time.time()),
    ).lastrowid


def _new_cluster(db: sqlite3.Connection) -> int:
    n = db.execute("select count(*) from tasks where detector = 'cluster'").fetchone()[0] + 1
    while db.execute(
        "select 1 from tasks where key = ? or name = ?", (f"cluster:{n}", f"cluster-{n}")
    ).fetchone():
        n += 1
    return task_id(db, f"cluster:{n}", f"cluster-{n}", "cluster")


def group(db: sqlite3.Connection, frac: float, emb: Embed | None = None) -> int:
    """Assign a task (and a train/holdout split) to every new capture. Returns how many.

    Reading and embedding happen outside any write transaction, so the proxy
    can keep writing captures meanwhile. The commit rechecks each capture, so
    one deleted by retention or grouped by another run is skipped.
    """
    emb = emb or embed
    done = 0
    last = 0
    while True:
        rows = db.execute(
            "select id, request_json, response_json from captures where task_id is null and id > ? order by id limit ?",
            (last, BATCH),
        ).fetchall()
        if not rows:
            return done
        last = rows[-1][0]
        fixed_route, todo = {}, []
        for cid, rq, rs in rows:
            r = route(json.loads(rq), json.loads(rs))
            if r:
                fixed_route[cid] = r
            else:
                todo.append((cid, key(json.loads(rq))))
        vecs = _norm(np.asarray(emb([k for _, k in todo]), dtype=np.float32)) if todo else []
        done += _commit(db, fixed_route, [c for c, _ in todo], vecs, frac)


def _assign(db: sqlite3.Connection, cid: int, tid: int, frac: float) -> bool:
    cur = db.execute("update captures set task_id = ? where id = ? and task_id is null", (tid, cid))
    if cur.rowcount != 1:
        return False
    rq = db.execute("select request_json from captures where id = ?", (cid,)).fetchone()[0]
    split = "holdout" if holdout(prompt.instruction(json.loads(rq)).strip(), frac) else "train"
    db.execute(
        "insert or ignore into splits (capture_id, task_id, split) values (?, ?, ?)", (cid, tid, split)
    )
    db.execute("update splits set task_id = ? where capture_id = ?", (tid, cid))
    return True


def _commit(db: sqlite3.Connection, routed: dict, ids: list[int], vecs, frac: float) -> int:
    db.execute("begin immediate")
    try:
        n = 0
        for cid, (tkey, name) in routed.items():
            n += _assign(db, cid, task_id(db, tkey, name, tkey.split(":")[0]), frac)
        cents = {
            tid: (np.frombuffer(v, dtype=np.float32).copy(), c)
            for tid, v, c in db.execute("select task_id, vec, n from centroids")
        }
        touched = set()
        for cid, v in zip(ids, vecs, strict=True):
            if not db.execute("select 1 from captures where id = ? and task_id is null", (cid,)).fetchone():
                continue  # deleted by retention or grouped by another run meanwhile
            best, sim = None, -1.0
            for tid, (c, _) in cents.items():
                s = float(_norm(c) @ v)
                if s > sim:
                    best, sim = tid, s
            if best is None or sim < SIM:
                best = _new_cluster(db)
            _assign(db, cid, best, frac)
            c, k = cents.get(best, (v, 0))
            cents[best] = ((c * k + v) / (k + 1), k + 1)  # running mean
            touched.add(best)
            n += 1
        for tid in touched:
            c, k = cents[tid]
            db.execute(
                "insert into centroids (task_id, vec, n) values (?, ?, ?) "
                "on conflict(task_id) do update set vec = excluded.vec, n = excluded.n",
                (tid, c.astype(np.float32).tobytes(), k),
            )
        db.commit()
        return n
    except BaseException:
        db.rollback()
        raise


NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,40}$")


def teacher(db: sqlite3.Connection, tid: int) -> str:
    """The cloud model(s) that answered this task, most used first."""
    rows = db.execute(
        "select model from captures where task_id = ? and model is not null"
        " group by model order by count(*) desc limit 2",
        (tid,),
    ).fetchall()
    return " / ".join(r[0] for r in rows) or "the cloud model"


def rename(db: sqlite3.Connection, old: str, new: str) -> None:
    if not NAME.fullmatch(new):
        raise ValueError("names are lowercase letters, digits and dashes")
    if old == OTHER:
        raise ValueError(f"can't rename {OTHER!r}")
    with db:
        row = db.execute("select key from tasks where name = ?", (old,)).fetchone()
        if new in RESERVED and not (row and row[0] == f"builtin:{new}"):
            raise ValueError(f"{new!r} is reserved")
        if db.execute("select 1 from tasks where name = ?", (new,)).fetchone():
            raise ValueError(f"{new!r} already exists")
        if db.execute("update tasks set name = ? where name = ?", (new, old)).rowcount == 0:
            raise ValueError(f"no task named {old!r}")
