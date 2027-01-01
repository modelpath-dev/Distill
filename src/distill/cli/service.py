import platform
import sqlite3
import time

import httpx
import typer
from rich.console import Console
from rich.prompt import Confirm
from rich.text import Text

from distill import config, proxy, service, store
from distill.cli.init import ask_apps

out = Console()


def notes(apps: list[str], claude: bool, codex: bool) -> list[str]:
    """What each app the user codes in gets from this start, from what actually got set up."""
    tools = " and ".join(t for t, ok in (("Claude Code", claude), ("Codex", codex)) if ok)
    lines = []
    for a in apps:
        if a == "terminal" and tools:
            lines.append(f"terminal: new {tools} sessions are captured")
        elif a in ("vscode", "cursor") and tools:
            lines.append(
                f"{'VS Code' if a == 'vscode' else 'Cursor'}: reload the window; {tools} are captured"
            )
        elif a == "jetbrains" and claude:
            lines.append("JetBrains: restart the IDE; the Claude Code plugin is captured")
        elif a == "t3" and claude:
            lines.append("T3 Code: Claude chats started from now on are captured")
        if a == "cursor":
            lines.append("Cursor: its own chat and agent run on Cursor's servers and can't be captured")
        if a == "t3" and codex:
            lines.append("T3 Code: its built-in Codex keeps its own config and isn't captured")
    return lines


def wait_up(port: int, secs: float = 30) -> bool:
    end = time.monotonic() + secs
    while time.monotonic() < end:
        try:
            if (
                httpx.get(f"http://127.0.0.1:{port}/distill/health", timeout=1, trust_env=False).status_code
                == 200
            ):
                return True
        except httpx.HTTPError:
            pass
        time.sleep(0.2)
    return False


def start(
    foreground: bool = typer.Option(False, "--foreground", help="Run in this terminal"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Update shell and Codex config without asking"),
) -> None:
    """Start the capture proxy in the background."""
    cfg = config.load()
    port = cfg.proxy_port
    if foreground:
        run_proxy(port)
        return
    system = platform.system()
    if system not in {"Darwin", "Linux"}:
        out.print("Background mode requires macOS or systemd on Linux. Use `distill start --foreground`.")
        raise typer.Exit(1)

    try:
        service.install(port)
    except RuntimeError as e:
        out.print(Text(str(e), style="red"))
        out.print(
            "The proxy isn't running, but Claude Code / Codex may still point at it.\n"
            "Run `distill start` again, or `distill stop` to point them back at the provider."
        )
        raise typer.Exit(1) from None
    if not wait_up(port):
        logs = (
            f"`journalctl --user -u {service.SYSTEMD_UNIT}`"
            if system == "Linux"
            else str(config.home() / "proxy.log")
        )
        out.print(Text(f"proxy didn't come up; see {logs}", style="red"))
        raise typer.Exit(1)
    out.print(f"capture proxy running on http://localhost:{port}")
    if names := service.proxy_env():  # never the values: a proxy URL can have a password in it
        out.print(f"using {', '.join(names)} from this shell")
    if cfg.train_schedule != "manual":
        try:
            service.install_trainer()
        except RuntimeError as e:
            out.print(Text(str(e), style="red"))
        else:
            out.print(f"training scheduled {cfg.train_schedule} ({cfg.train_when.replace('_', ' ')})")
    else:
        _remove_trainer()  # one left from an earlier schedule

    if not cfg.apps and not yes:
        cfg.apps = ask_apps()
        config.save(cfg)

    claude = codex = False
    if "claude-code" in cfg.capture:
        p = service.claude_path()
        if yes or Confirm.ask(f"Point Claude Code at the proxy ({p})?", default=True):
            try:
                changed = service.set_claude(p, port)
            except ValueError as e:
                out.print(f"  [red]{e}[/red]")
            else:
                claude = True
                out.print(
                    "  Claude Code settings updated" if changed else "  Claude Code already points here"
                )
    if "api" in cfg.capture:
        p = service.profile()
        if yes or Confirm.ask(f"Add ANTHROPIC_BASE_URL to {p} (for scripts using the SDK)?", default=True):
            try:
                added = service.add_env(p, port)
            except ValueError as e:
                out.print(f"  [red]{e}[/red]")
            else:
                out.print(
                    f"  added to {p}; open a new shell (or `source {p}`)" if added else f"  already in {p}"
                )
    if "codex" in cfg.capture:
        p = service.codex_path()
        if yes or Confirm.ask(f"Point Codex at the proxy ({p})?", default=True):
            try:
                bak = service.set_codex(p, port)
            except ValueError as e:
                out.print(f"  [red]{e}[/red]")
            else:
                codex = True
                out.print(f"  Codex config updated{f' (backup: {bak})' if bak else ''}")
                out.print("  [dim]Codex only routes through the proxy with API-key login.[/dim]")

    lines = notes(cfg.apps or ["terminal"], claude, codex)
    if lines:
        out.print("\nAlready-open sessions keep the old setting. Then:")
        for ln in lines:
            out.print(f"  {ln}")


def _remove_trainer() -> None:
    try:
        service.uninstall(service.TRAINER)
    except RuntimeError as e:
        if platform.system() == "Linux":
            out.print(f"[red]trainer: {e}[/red]")
        # launchd reports an error even when the job is already absent.


def stop(
    keep_config: bool = typer.Option(
        False, "--keep-config", help="Leave shell and Codex config pointing here"
    ),
) -> None:
    """Stop the proxy and point Claude Code / Codex back at the provider."""
    try:
        service.uninstall()
        out.print("proxy stopped")
    except RuntimeError as e:
        out.print(f"proxy: {e}")
    _remove_trainer()
    if keep_config:
        return
    steps = [
        (
            lambda: service.unset_claude(service.claude_path()),
            "Claude Code settings restored; restart open sessions",
        ),
        *(
            (lambda p=p: service.remove_env(p), f"removed ANTHROPIC_BASE_URL from {p}; open a new shell")
            for p in service.profiles_to_clean()
        ),
        (lambda: service.unset_codex(service.codex_path()), "Codex config restored"),
    ]
    for undo, done in steps:  # one file that keeps changing shouldn't leave the others pointing here
        try:
            if undo():
                out.print(f"  {done}")
        except (ValueError, OSError) as e:
            out.print(f"  [red]{e}[/red]")


def run_proxy(
    port: int = typer.Option(None, min=1, max=65535, help="Default: proxy_port from config"),
) -> None:
    """Run the proxy in the foreground."""
    cfg = config.load()
    try:
        db = store.connect()
        n = store.prune(db, cfg.retention_days)
        db.close()
        if n:
            print(f"pruned {n} captures older than {cfg.retention_days} days")
    except sqlite3.Error as e:
        # forwarding matters more than capture; keep going without pruning
        print(f"store unavailable ({e}); proxy will forward but captures may fail")
    proxy.serve(cfg.proxy_port if port is None else port, cfg.retention_days)
