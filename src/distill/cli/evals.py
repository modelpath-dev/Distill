import json

import typer
from rich.console import Console
from rich.table import Table
from rich.text import Text

from distill import config, evals, models, store, tasks
from distill.cli.train import lock
from distill.cli.tube import busy

out = Console()


def show(e, big: str, small: str, *, scores_only: bool = False) -> None:
    """big: the cloud model that answered; small: the local model that was trained."""
    t = Table(box=None, show_header=False)
    t.add_row(f"match ({small}, trained)", f"{e['match_score']:.0%}")
    t.add_row(f"match ({small}, untrained)", f"{e['base_match']:.0%}")
    t.add_row("format valid", f"{e['format_valid']:.0%} ({big} {e['teacher_format']:.0%})")
    if e["median_generation_ms"] is not None:
        t.add_row("median generation time", f"{e['median_generation_ms']:.1f} ms")
    if e["runs_ok"] is not None:
        t.add_row("code parses", f"{e['runs_ok']:.0%} ({big} {e['teacher_runs_ok']:.0%})")
    t.add_row("held-out examples", str(e["n_holdout"]))
    out.print(t)
    why = json.loads(e["reasons"])
    out.print("[green]READY[/green]" if e["passed"] else "not ready: " + "; ".join(why))
    if scores_only:
        return
    for i, s in enumerate(json.loads(e["samples_json"]), 1):
        out.rule(f"example {i}")
        # captured text is shown as-is, never parsed as markup
        out.print(Text(s["prompt"], style="dim"))
        out.print(Text.assemble((s.get("model") or big, "bold"), "  ", s["teacher"]))  # older evals: no model
        out.print(Text.assemble((small, "bold"), "  ", s["student"]))


def cmd(
    task: str,
    rerun: bool = typer.Option(False, "--rerun", help="Test again even if the latest run was already tested"),
    scores_only: bool = typer.Option(
        False, "--scores-only", help="Show scores and readiness without example prompts or answers"
    ),
) -> None:
    """Show scores and side-by-side examples: cloud model vs the trained local model."""
    cfg = config.load()
    db = store.connect()
    try:
        row = db.execute("select id from tasks where name = ?", (task,)).fetchone()
        if not row:
            out.print(f"[red]no task named {task!r}; see `distill status`[/red]")
            raise typer.Exit(2)
        tid = row["id"]
        if rerun or evals.needs_eval(db, tid):
            with lock() as ok:  # shares the training lock: one model run at a time
                if not ok:
                    out.print("training is running; try again when it finishes")
                    raise typer.Exit(1)
                with busy(out, "Testing on held-out examples…"):
                    evals.evaluate(db, cfg, tid, log=out.print)
        e = evals.latest(db, tid)
        if not e:
            out.print(f"{task}: nothing to show yet; run `distill train {task}` first")
            raise typer.Exit(1)
        repo = db.execute("select base_model from runs where id = ?", (e["run_id"],)).fetchone()[0]
        # the models in this eval's own samples; older evals didn't save them
        seen = [m for m in dict.fromkeys(s.get("model") for s in json.loads(e["samples_json"])) if m]
        show(e, " / ".join(seen[:2]) or tasks.teacher(db, tid), models.label(repo), scores_only=scores_only)
    finally:
        db.close()
