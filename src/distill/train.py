"""Build datasets from captures and train one LoRA adapter per task."""

import hashlib
import json
import math
import random
import shutil
import sqlite3
import time
from collections.abc import Callable
from pathlib import Path

from distill import config, engine, models, prompt, sched, tasks

EPOCHS = 3
SEQ = int(engine.LORA["--max-seq-length"])
PROMPT_TOKENS = 1536  # the rest of SEQ is left for the answer
OVERHEAD = 64  # chat template tokens around the messages
MAX_NEW = 1024  # longest answer eval and `distill run` let the model write


def clip(text: str, tok, n: int) -> str:
    ids = tok.encode(text, add_special_tokens=False)
    return text if len(ids) <= n else tok.decode(ids[:n])


def shorten(text: str, tok, budget: int = PROMPT_TOKENS) -> list[dict]:
    """The prompt the student sees: just the instruction, without the teacher's
    long system prompt and tool list. Training and `distill run` both use this.
    """
    return [{"role": "user", "content": clip(text.strip(), tok, budget)}]


def examples(db: sqlite3.Connection, tid: int, split: str) -> list[tuple[int, str, str]]:
    """(capture id, instruction, teacher answer) for one split of a task.

    Duplicates are dropped, and a train example with the same input as a
    holdout one is left out so the holdout really is unseen.
    """
    rows = db.execute(
        "select c.id, c.request_json, c.response_json, s.split from captures c "
        "join splits s on s.capture_id = c.id where s.task_id = ? order by c.id",
        (tid,),
    )
    parts: dict[str, list] = {"train": [], "holdout": []}
    for cid, rq, rs, sp in rows:
        req, resp = json.loads(rq), json.loads(rs)
        if not prompt.finished(resp) or prompt.followup(req) or prompt.agentic(req, resp):
            continue
        text = prompt.instruction(req).strip()
        ans = prompt.answer(resp).strip()
        if text and ans:
            parts[sp].append((cid, text, ans))
    held = {t for _, t, _ in parts["holdout"]}
    out, seen = [], set()
    for cid, text, ans in parts[split]:
        k = (text, ans)
        if k in seen or (split == "train" and text in held):
            continue
        seen.add(k)
        out.append((cid, text, ans))
    return out


def fit(exs: list, tok) -> list[tuple[int, list[dict], str]]:
    """Student prompts that leave room for the whole answer within SEQ tokens."""
    out = []
    for cid, text, ans in exs:
        budget = min(PROMPT_TOKENS, SEQ - OVERHEAD - len(tok.encode(ans, add_special_tokens=False)))
        if budget >= 32:  # otherwise the answer alone nearly fills the window
            out.append((cid, shorten(text, tok, budget), ans))
    return out


def fingerprint(exs: list) -> str:
    """What a run trained on; a new one means the data changed. Content, not just
    ids: sqlite reuses ids once retention empties the table."""
    return hashlib.sha1(json.dumps(exs).encode()).hexdigest()


def write_data(exs: list, d: Path) -> int:
    """train.jsonl + valid.jsonl (10%, from the train split, never the holdout)."""
    d.mkdir(parents=True, exist_ok=True)
    rows = [{"messages": [*p, {"role": "assistant", "content": a}]} for _, p, a in exs]
    random.Random(0).shuffle(rows)
    nv = len(rows) // 10 if len(rows) >= 20 else 0
    for name, part in (("valid", rows[:nv]), ("train", rows[nv:])):
        if part:  # mlx-lm skips a missing file but crashes on an empty one
            (d / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in part))
    return len(rows) - nv


def iters(n: int) -> int:
    steps = math.ceil(EPOCHS * n / int(engine.LORA["--batch-size"]))
    return max(20, min(1000, steps))


def adapters(tid: int) -> Path:
    return config.home() / "adapters" / str(tid)


def clean_data() -> None:
    """Remove plaintext training sets left by older versions or a killed run. Call under the train lock."""
    for d in (config.home() / "adapters").glob("*/*/data"):
        shutil.rmtree(d, ignore_errors=True)


def trainable(db: sqlite3.Connection) -> list[sqlite3.Row]:
    return db.execute(
        "select id, name from tasks where key != 'complex' order by name",
    ).fetchall()


def last_run(db: sqlite3.Connection, tid: int) -> sqlite3.Row | None:
    return db.execute(
        "select * from runs where task_id = ? and finished_at is not null order by id desc limit 1", (tid,)
    ).fetchone()


def run(
    db: sqlite3.Connection,
    cfg: config.Config,
    tid: int,
    force: bool = False,
    log: Callable[[str], None] = print,
    train_fn=None,
    tok=None,
) -> int | None:
    """Train one task. Returns the run id, or None if there wasn't enough data."""
    train_fn = train_fn or engine.train
    repo = models.repo(cfg.model, cfg.precision, math.inf, cfg.engine)
    tok = tok or engine.tokenizer(repo)
    name = db.execute("select name from tasks where id = ?", (tid,)).fetchone()[0]
    exs = fit(examples(db, tid, "train"), tok)
    if len(exs) < cfg.min_examples and not force:
        log(f"{name}: {len(exs)} examples, needs {cfg.min_examples} (use --force to train anyway)")
        return None
    if not exs:
        log(f"{name}: no usable examples")
        return None

    with db:
        rid = db.execute(
            "insert into runs (task_id, base_model, precision, adapter_path, started_at, n_train, fp)"
            " values (?, ?, ?, '', ?, ?, ?)",
            (tid, repo, cfg.precision, time.time(), len(exs), fingerprint(exs)),
        ).lastrowid
        out = adapters(tid) / str(rid)
        db.execute("update runs set adapter_path = ? where id = ?", (str(out), rid))
    try:
        n = write_data(exs, out / "data")
        log(f"{name}: training on {n} examples ({iters(n)} steps) with {repo}")
        train_fn(repo, out / "data", out, iters(n), log, precision=cfg.precision)
    finally:
        shutil.rmtree(
            out / "data", ignore_errors=True
        )  # a plaintext copy of captures; retention can't see it
    with db:
        db.execute("update runs set finished_at = ? where id = ?", (time.time(), rid))
        db.execute("update tasks set status = 'training' where id = ? and status = 'collecting'", (tid,))
    log(f"{name}: done, adapter in {out}")
    return rid


def auto(
    db: sqlite3.Connection, cfg: config.Config, log: Callable[[str], None] = print, tok=None
) -> list[int]:
    """Scheduled training: every task with enough data whose last run is stale
    (new examples, or a different base model / precision)."""
    tasks.group(db, cfg.holdout_fraction)
    repo = models.repo(cfg.model, cfg.precision, math.inf, cfg.engine)
    tok = tok or engine.tokenizer(repo)
    done = []
    for t in trainable(db):
        exs = fit(examples(db, t["id"], "train"), tok)
        last = last_run(db, t["id"])
        if len(exs) < cfg.min_examples or (
            last
            and (last["base_model"], last["precision"], last["fp"]) == (repo, cfg.precision, fingerprint(exs))
        ):
            continue
        if sched.failed_recently(db, t["id"], time.time()):
            log(f"{t['name']}: last run failed recently; retrying later")
            continue
        try:
            rid = run(db, cfg, t["id"], log=log, tok=tok)
        except RuntimeError as e:  # one bad task shouldn't stop the rest
            log(f"{t['name']}: {e}")
            continue
        if rid:
            done.append(rid)
    return done
