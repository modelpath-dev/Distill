import os

# before any Hugging Face import: the test tube shows progress instead
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import typer

import distill
from distill import config
from distill.cli import evals, init, model, service, takeover, tasks, train

app = typer.Typer(
    no_args_is_help=True, add_completion=False, help="Distill a big model into a small local one."
)


def _version(v: bool) -> None:
    if v:
        print(f"distill {distill.__version__}")
        raise typer.Exit()


@app.callback()
def _root(
    version: bool = typer.Option(
        False, "--version", callback=_version, is_eager=True, help="Show the version."
    ),
) -> None:
    pass


app.command("init")(init.run)
app.command("start")(service.start)
app.command("stop")(service.stop)
app.command("status")(tasks.status)
app.command("train")(train.cmd)
app.command("eval")(evals.cmd)
app.command("approve")(takeover.approve)
app.command("rollback")(takeover.rollback)
app.command("run")(takeover.run)
app.command("export")(takeover.export)
app.command("proxy", hidden=True)(service.run_proxy)
app.add_typer(model.app, name="model")
app.add_typer(tasks.app, name="tasks")


def main() -> None:
    os.umask(0o077)  # everything distill writes (db, logs, adapters, config) is private to this user
    try:
        app()
    except (config.ConfigError, config.MissingConfigError) as e:
        typer.secho(" ".join(str(e).splitlines()), fg=typer.colors.RED, err=True)
        raise SystemExit(1) from None
