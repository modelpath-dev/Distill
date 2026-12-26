"""When scheduled training is allowed to run."""

import platform
import re
import sqlite3
import subprocess
import time
from pathlib import Path

from distill import config

PERIOD = {"nightly": 86400, "weekly": 7 * 86400}
IDLE_SECS = 600
RETRY = 6 * 3600  # after a failed run
POWER_SUPPLY = Path("/sys/class/power_supply")


def _optional_attr(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except FileNotFoundError:
        return None


def _linux_on_ac() -> bool:
    """A readable, battery-free desktop counts as AC; batteries need online power."""
    battery = external = online = False
    try:
        for supply in POWER_SUPPLY.iterdir():
            scope = _optional_attr(supply / "scope")
            if scope == "Device":
                continue  # peripheral supply, not the machine's power source
            if scope not in (None, "System"):
                return False
            kind = (supply / "type").read_text().strip()
            if kind == "Battery":
                present = _optional_attr(supply / "present")
                if present not in (None, "0", "1"):
                    return False
                battery |= present != "0"  # missing present may mean an installed battery
            elif kind == "UPS":
                battery = True  # its online bit isn't AC evidence
            elif kind in ("Mains", "USB", "Wireless", "Apple_Brick_ID") or kind.startswith("USB_"):
                external = True
                connected = _optional_attr(supply / "online")
                if connected not in ("0", "1"):
                    return False
                online |= connected == "1"
            else:
                return False  # incomplete or unknown supply data
    except (OSError, UnicodeError):
        return False
    return online or not (battery or external)


def on_ac() -> bool:
    if platform.system() == "Linux":
        return _linux_on_ac()
    out = subprocess.run(["pmset", "-g", "ps"], capture_output=True, text=True, check=False).stdout
    return "AC Power" in out


def _linux_idle_secs() -> float:
    """Use logind's machine-wide hint, not just the current graphical session."""
    try:
        result = subprocess.run(
            [
                "busctl",
                "--system",
                "get-property",
                "org.freedesktop.login1",
                "/org/freedesktop/login1",
                "org.freedesktop.login1.Manager",
                "IdleHint",
                "IdleSinceHintMonotonic",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        fields = result.stdout.split()
        if result.returncode or len(fields) != 4 or fields[:3] != ["b", "true", "t"]:
            return 0.0
        # logind reports microseconds on CLOCK_MONOTONIC, independent of wall-clock changes.
        if not re.fullmatch(r"[0-9]+", fields[3]):
            return 0.0
        since = int(fields[3])
        now = time.monotonic_ns() // 1000
        if not 0 < since <= now:
            return 0.0
        return (now - since) / 1_000_000
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return 0.0  # missing logind/busctl, malformed data, or an unreachable system bus


def idle_secs() -> float:
    if platform.system() == "Linux":
        return _linux_idle_secs()
    out = subprocess.run(["ioreg", "-c", "IOHIDSystem"], capture_output=True, text=True, check=False).stdout
    m = re.search(r'"HIDIdleTime"\s*=\s*(\d+)', out)
    return int(m.group(1)) / 1e9 if m else 0.0


def failed_recently(db: sqlite3.Connection, tid: int, now: float) -> bool:
    """The task's latest run failed (or is still going) less than RETRY ago."""
    row = db.execute(
        "select started_at, finished_at from runs where task_id = ? order by id desc limit 1", (tid,)
    ).fetchone()
    return bool(row) and row[1] is None and now - row[0] < RETRY


def retries(db: sqlite3.Connection, now: float) -> bool:
    """Some task's latest run failed long enough ago to try again."""
    rows = db.execute(
        "select started_at from runs r where finished_at is null and id = "
        "(select max(id) from runs where task_id = r.task_id)"
    ).fetchall()
    return any(now - r[0] >= RETRY for r in rows)


def due(db: sqlite3.Connection, cfg: config.Config) -> tuple[bool, str]:
    """(ok, reason). Checks schedule first, then the idle-and-plugged-in rule."""
    if cfg.train_schedule not in PERIOD:
        return False, "schedule is manual"
    now = time.time()
    ok = db.execute("select max(started_at) from runs where finished_at is not null").fetchone()[0] or 0
    if now - ok < PERIOD[cfg.train_schedule] and not retries(db, now):
        return False, f"last run was under a {cfg.train_schedule.removesuffix('ly')} ago"
    return free(cfg)


def free(cfg: config.Config) -> tuple[bool, str]:
    """(ok, reason) for the idle-and-plugged-in rule, when it's on."""
    if cfg.train_when == "idle_and_plugged_in":
        if not on_ac():
            return False, "on battery"
        if idle_secs() < IDLE_SECS:
            return False, "machine in use"
    return True, "due"
