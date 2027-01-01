"""Hand a task to the local model (approve), give it back (rollback), and run it."""

import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.text import Text

from distill import config, evals, models, store, tasks, train
from distill.cli.tube import busy

out = Console(stderr=True)  # stdout is the answer for `distill run`

MARK = "# added by distill"
HOOK = """#!/bin/sh
{mark}: fills in an empty commit message from the local model
[ -z "$2" ] || exit 0  # -m, -F, merge, amend...: leave it alone
msg=$({{ printf 'Write a commit message for this diff:\\n\\n'; git diff --cached --no-color --no-ext-diff --no-textconv --stat; echo
       git diff --cached --no-color --no-ext-diff --no-textconv; }} | DISTILL_HOME={home} {exe} run commit-message 2>/dev/null) || exit 0
[ -n "$msg" ] || exit 0
# mv only replaces the message once the new one is fully written
{{ printf '%s\\n' "$msg" && cat "$1"; }} > "$1.distill" 2>/dev/null && mv "$1.distill" "$1" 2>/dev/null ||
  rm -f "$1.distill" 2>/dev/null
exit 0
"""


def _task(db, name: str):
    """By name, or by built-in key so hooks survive a rename."""
    row = db.execute(
        "select * from tasks where name = ? or key = ? order by name = ? desc limit 1",
        (name, f"builtin:{name}", name),
    ).fetchone()
    if not row:
        out.print(Text(f"no task named {name!r}; see `distill status`", style="red"))
        raise typer.Exit(2)
    return row


def live_run(db, tid: int):
    """The run approved for this task, if it's live."""
    row = db.execute(
        "select r.* from events e join runs r on r.id = cast(e.detail as integer)"
        " join tasks t on t.id = e.task_id"
        " where e.task_id = ? and e.kind = 'approved' and t.status = 'live' order by e.id desc limit 1",
        (tid,),
    ).fetchone()
    return row


def install_hook(exe: str) -> Path:
    """prepare-commit-msg in the current repo; never replaces someone else's hook."""
    p = subprocess.run(
        ["git", "rev-parse", "--git-path", "hooks/prepare-commit-msg"],
        check=False,
        capture_output=True,
        text=True,
    )
    if p.returncode:
        raise RuntimeError("not inside a git repository")
    path = Path(p.stdout.strip()).resolve()
    if path.exists() and MARK not in path.read_text(errors="replace"):
        raise RuntimeError(f"{path} already exists and isn't ours; not touching it")
    path.parent.mkdir(parents=True, exist_ok=True)
    home = shlex.quote(str(config.home().absolute()))  # the data this approval lives in
    path.write_text(HOOK.format(mark=MARK, exe=shlex.quote(exe), home=home))
    path.chmod(0o755)
    return path


def _exe() -> str:
    """Absolute path to this distill, so the hook works without PATH. Not resolved:
    brew's bin symlink survives upgrades, the Cellar path doesn't."""
    me = Path(sys.argv[0])
    if me.name == "distill" and me.exists():
        return str(me.absolute())
    return shutil.which("distill") or "distill"


def approve(
    task: str,
    hook: bool = typer.Option(False, "--hook", help="Also fill in commit messages in this git repo"),
) -> None:
    """Hand a task to the trained local model."""
    db = store.connect()
    try:
        t = _task(db, task)
        e = evals.latest(db, t["id"])
        if t["status"] != "live" and not (e and e["passed"]):
            out.print(f"[red]{t['name']} isn't ready; see `distill eval {t['name']}`[/red]")
            raise typer.Exit(1)
        if hook and t["key"] != "builtin:commit-message":
            out.print("[red]--hook is only for commit-message[/red]")
            raise typer.Exit(2)
        cur = live_run(db, t["id"])
        if e and e["passed"] and (not cur or cur["id"] != e["run_id"]):  # new, or a newer tested run
            with db:
                db.execute("update tasks set status = 'live' where id = ?", (t["id"],))
                evals.event(db, t["id"], "approved", str(e["run_id"]))
        run = live_run(db, t["id"])
        who = models.label(run["base_model"]) if run else "the local model"
        print(f"{t['name']} now runs on {who}: distill run {t['name']} <input>")
        if hook:
            try:
                path = install_hook(_exe())
            except RuntimeError as err:
                out.print(Text(str(err), style="red"))
                raise typer.Exit(1) from None
            print(f"installed {path}")
    finally:
        db.close()


def rollback(task: str) -> None:
    """Hand a task back to the cloud model (Claude or GPT)."""
    db = store.connect()
    try:
        t = _task(db, task)
        if t["status"] != "live":
            print(f"{t['name']} isn't live")
            return
        e = evals.latest(db, t["id"])
        back = "ready" if e and e["passed"] else "training"  # still passing: can be approved again
        with db:
            db.execute("update tasks set status = ? where id = ?", (back, t["id"]))
            evals.event(db, t["id"], "rolled_back")
        print(f"{t['name']} is back on {tasks.teacher(db, t['id'])}; its git hooks now do nothing")
    finally:
        db.close()


def run(
    task: str,
    text: str = typer.Argument(None, help="Input (default: read stdin)"),
    max_tokens: int = typer.Option(train.MAX_NEW, "--max-tokens", min=1),
) -> None:
    """Run the trained local model directly (used by git hooks and scripts)."""
    os.environ["HF_HUB_OFFLINE"] = "1"  # the model is already downloaded; never phone home
    from distill import engine

    if text is None:
        if sys.stdin.isatty():
            out.print("[red]give the input as an argument or on stdin[/red]")
            raise typer.Exit(2)
        text = sys.stdin.read()
    if not text.strip():
        out.print("[red]give non-empty input as an argument or on stdin[/red]")
        raise typer.Exit(2)
    db = store.connect()
    try:
        t = _task(db, task)
        r = live_run(db, t["id"])
        if not r:
            out.print(f"[red]{t['name']} isn't approved; see `distill status`[/red]")
            raise typer.Exit(1)
        msgs = train.shorten(text, engine.tokenizer(r["base_model"]))
        print(
            engine.generate(
                r["base_model"], Path(r["adapter_path"]), msgs, max_tokens, precision=r["precision"]
            )
        )
    finally:
        db.close()


def export(
    task: str,
    to: Path = typer.Option(None, "--out", "-o", help="Directory to write (default: ./<task>-model)"),
) -> None:
    """Write the trained model to a directory for use elsewhere (mlx-lm, or transformers on Linux)."""
    from distill import engine

    db = store.connect()
    try:
        t = _task(db, task)
        r = live_run(db, t["id"]) or train.last_run(db, t["id"])
    finally:
        db.close()
    if not r:
        out.print(f"[red]{t['name']} hasn't been trained yet[/red]")
        raise typer.Exit(1)
    to = to or Path(f"{t['name']}-model")
    if to.exists():
        out.print(Text(f"{to} already exists", style="red"))
        raise typer.Exit(1)
    try:
        with busy(out, f"Writing {to}…"):
            engine.fuse(r["base_model"], Path(r["adapter_path"]), to)
    except RuntimeError as e:
        out.print(f"[red]{e}[/red]")
        raise typer.Exit(1) from None
    print(f"wrote {to} ({'a transformers' if engine.CUDA else 'an mlx-lm'} model directory)")
