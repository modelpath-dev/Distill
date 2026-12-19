import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml

ENGINES = ("mlx", "cuda")
PRECISIONS = ("4bit", "8bit")
SOURCES = ("claude-code", "codex", "api")
SCHEDULES = ("weekly", "nightly", "manual")
JUDGES = ("embeddings",)
WHEN = ("idle_and_plugged_in", "always")
APPS = ("terminal", "vscode", "cursor", "jetbrains", "t3")  # where Claude Code / Codex get used
RETIRED = {"fallback", "scrub_secrets"}  # older configs have these; they never did anything


def home() -> Path:
    return Path(os.environ.get("DISTILL_HOME", Path.home() / ".distill"))


def path() -> Path:
    return home() / "config.yaml"


@dataclass
class Ready:
    match_score: float = 0.50  # embedding similarity; the student must also beat the base model
    format_valid: float = 0.98
    runs_ok_delta: float = 0.05


@dataclass
class Config:
    model: str = "qwen3-4b"
    precision: str = "4bit"
    engine: str = "mlx"
    capture: list[str] = field(default_factory=lambda: ["claude-code", "codex"])
    apps: list[str] = field(default_factory=list)  # empty: not asked yet
    proxy_port: int = 7777
    train_schedule: str = "weekly"
    train_when: str = "idle_and_plugged_in"
    min_examples: int = 100
    holdout_fraction: float = 0.15
    ready: Ready = field(default_factory=Ready)
    judge: str = "embeddings"
    notify: str = "macos"
    retention_days: int = 90

    def check(self) -> None:
        def bad(key, val):
            raise ValueError(f"config: bad value for {key}: {val!r}")

        if self.precision not in PRECISIONS:
            bad("precision", self.precision)
        if self.engine not in ENGINES:
            bad("engine", self.engine)
        if self.train_schedule not in SCHEDULES:
            bad("train_schedule", self.train_schedule)
        if self.train_when not in WHEN:
            bad("train_when", self.train_when)
        if self.judge not in JUDGES:
            bad("judge", self.judge)
        for s in self.capture:
            if s not in SOURCES:
                bad("capture", s)
        for a in self.apps:
            if a not in APPS:
                bad("apps", a)
        if not (self.notify in ("macos", "none") or self.notify.startswith("slack://")):
            bad("notify", self.notify)
        if not 1 <= self.proxy_port <= 65535:
            bad("proxy_port", self.proxy_port)
        if not 0 < self.holdout_fraction < 1:
            bad("holdout_fraction", self.holdout_fraction)
        if self.min_examples < 1:
            bad("min_examples", self.min_examples)
        if self.retention_days < 1:
            bad("retention_days", self.retention_days)
        for k, v in asdict(self.ready).items():
            if not 0 <= v <= 1:
                bad(f"ready.{k}", v)


def _build(cls, raw: dict):
    known = {f.name: f for f in fields(cls)}
    raw = {k: v for k, v in raw.items() if k not in RETIRED}
    extra = set(raw) - set(known)
    if extra:
        raise ValueError(f"config: unknown keys: {', '.join(sorted(extra))}")
    out = {}
    for k, v in raw.items():
        out[k] = _build(Ready, v or {}) if k == "ready" else v
    return cls(**out)


def load(p: Path | None = None) -> Config:
    p = p or path()
    if not p.exists():
        raise FileNotFoundError(f"no config at {p}, run `distill init` first")
    raw = yaml.safe_load(p.read_text()) or {}
    cfg = _build(Config, raw)
    cfg.check()
    return cfg


def save(cfg: Config, p: Path | None = None) -> Path:
    cfg.check()
    p = p or path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(asdict(cfg), sort_keys=False))
    return p
