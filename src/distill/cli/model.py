import json
from typing import Annotated, Literal

import typer
from rich.console import Console
from rich.table import Table

from distill import config, hw, models

app = typer.Typer(no_args_is_help=True, help="Show or switch the small local model.")
out = Console()
Prec = Literal["4bit", "8bit"] | None


def table(mem_gb: float, prec: str) -> Table:
    t = Table(box=None)
    for col in ("", "Model Key", f"Size ({prec})", "Fits?", "Good for"):
        t.add_column(col)
    for i, m in enumerate(models.CATALOG, 1):
        ok = "yes" if models.fits(m, prec, mem_gb) else "no"
        t.add_row(f"{i})", m.key, f"~{m.sizes[prec]} GB", ok, m.note)
    t.add_row(f"{len(models.CATALOG) + 1})", "Custom", "", "", "any Hugging Face model")
    return t


@app.command("list")
def ls(
    precision: Prec = typer.Option(None, help="Default: from config"),
    json_output: Annotated[bool, typer.Option("--json", help="Print the catalog as JSON.")] = False,
) -> None:
    """Show models and whether they fit this machine."""
    prec = precision
    if prec is None:
        try:
            prec = config.load().precision
        except config.MissingConfigError:
            prec = "4bit"
    mem_gb = hw.detect().mem_gb
    if json_output:
        print(
            json.dumps(
                [
                    {
                        "key": m.key,
                        "name": m.name,
                        "precision": prec,
                        "size_gb": m.sizes[prec],
                        "fits": models.fits(m, prec, mem_gb),
                    }
                    for m in models.CATALOG
                ]
            )
        )
        return
    out.print(table(mem_gb, prec))


@app.command("set")
def set_(key: str, precision: Prec = typer.Option(None)) -> None:
    """Switch the small local model. Takes a catalog key or a Hugging Face repo id."""
    cfg = config.load()
    cfg.precision = precision or cfg.precision
    try:
        models.repo(key, cfg.precision, hw.detect().mem_gb, cfg.engine)
    except (KeyError, ValueError) as e:
        out.print(f"[red]{e}[/red]")
        raise typer.Exit(2) from None
    cfg.model = key
    config.save(cfg)
    out.print(f"model set to {key} ({cfg.precision}). Captured data will be retrained on the next run.")
