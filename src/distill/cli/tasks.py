import json
import sys
import time
from contextlib import nullcontext, redirect_stdout
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from distill import config, evals, models, prompt, store, tasks
from distill.cli.takeover import live_run

app = typer.Typer(no_args_is_help=True, help="Manage task types.")
out = Console()

MIN_SHOWN = 3  # smaller clusters are lumped together in status


def _example(db, tid: int) -> str:
    row = db.execute(
        "select request_json from captures where task_id = ? order by id limit 1", (tid,)
    ).fetchone()
    text = prompt.instruction(json.loads(row[0])) if row else ""
    text = " ".join(text.split())
    return text[:50] + ("…" if len(text) > 50 else "")


def _state(db, r, need: int) -> tuple[str, str]:
    """(match, status) columns."""
    if r["name"] == tasks.OTHER:
        return "—", f"stays on {tasks.teacher(db, r['id'])}"
    e = evals.latest(db, r["id"])
    match = f"{e['match_score']:.0%}" if e else "—"
    if r["status"] == "live":
        run = live_run(db, r["id"])
        return match, f"live ({models.label(run['base_model'])})" if run else "live"
    if r["status"] == "ready":
        return match, f"READY → distill approve {r['name']}"
    if e:
        return match, "not ready: " + (json.loads(e["reasons"]) or ["see distill eval"])[0]
    if r["n"] < need:
        return match, f"collecting (needs {need})"
    return match, "ready to train"


def _tokens(rows) -> str:
    """Input and output tokens of the rows; requests without counts are left out."""
    sums = [[r[c] for r in rows if r[c] is not None] for c in ("tokens_in", "tokens_out")]
    return " / ".join(f"{sum(s):,}" if s else "—" for s in sums) if any(sums) else "—"


def _json_task(db, row) -> dict:
    latest = evals.latest(db, row["id"])
    return {
        "id": row["id"],
        "name": row["name"],
        "detector": row["detector"],
        "status": row["status"],
        "example_count": row["n"],
        "tokens_in": row["tokens_in"],
        "tokens_out": row["tokens_out"],
        "latest_match_score": latest["match_score"] if latest is not None else None,
    }


def status(
    json_output: Annotated[bool, typer.Option("--json", help="Print task metadata as JSON.")] = False,
) -> None:
    """Task types, example counts and readiness."""
    cfg = config.load()
    db = store.connect()
    try:
        # Model loading can print progress while grouping new captures.
        with redirect_stdout(sys.stderr) if json_output else nullcontext():
            tasks.group(db, cfg.holdout_fraction)
        total, first = db.execute("select count(*), min(ts) from captures").fetchone()
        rows = db.execute(
            "select t.id, t.name, t.detector, t.status, count(c.id) n, "
            "sum(c.tokens_in) tokens_in, sum(c.tokens_out) tokens_out "
            "from tasks t join captures c on c.task_id = t.id "
            "group by t.id order by t.name = 'other', n desc"
        ).fetchall()
        if json_output:
            report = {
                "total_captured": total,
                "model": cfg.model,
                "precision": cfg.precision,
                "tasks": [_json_task(db, row) for row in rows],
            }
            print(json.dumps(report))
            return
        if not total:
            out.print("No captures yet. Run `distill start` and use Claude Code or Codex as usual.")
            return
        days = max(1, round((time.time() - first) / 86400))
        task_word = "task" if total == 1 else "tasks"
        day_word = "day" if days == 1 else "days"
        out.print(
            f"Captured: {total:,} {task_word} over {days} {day_word} · model: {cfg.model} ({cfg.precision})\n"
        )

        t = Table(box=None)
        for col in ("Task type", "Examples", "Tokens (in / out)", "Match", "Status"):
            t.add_column(col)
        small = [r for r in rows if r["detector"] == "cluster" and r["n"] < MIN_SHOWN]
        for r in rows:
            if r in small:
                continue
            name = r["name"]
            if r["detector"] == "cluster":
                name += f'  (e.g. "{_example(db, r["id"])}")'
            elif r["name"] == tasks.OTHER:
                name += " (complex)"
            t.add_row(name, str(r["n"]), _tokens([r]), *_state(db, r, cfg.min_examples))
        if small:
            cluster_word = "cluster" if len(small) == 1 else "clusters"
            t.add_row(
                f"unsorted ({len(small)} small {cluster_word})",
                str(sum(r["n"] for r in small)),
                _tokens(small),
                "—",
                "collecting",
            )
        out.print(t)
    finally:
        db.close()


@app.command("rename")
def rename(old: str, new: str) -> None:
    """Give a task type a readable name, e.g. `distill tasks rename cluster-7 session-title`."""
    db = store.connect()
    try:
        tasks.rename(db, old, new)
    except ValueError as e:
        out.print(f"[red]{e}[/red]")
        raise typer.Exit(2) from None
    finally:
        db.close()
    out.print(f"renamed {old} → {new}")
