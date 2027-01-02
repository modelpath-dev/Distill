"""Catalog of small models that init offers."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Model:
    key: str
    name: str
    repos: dict[str, str]  # precision -> Hugging Face repo id
    sizes: dict[str, float]  # precision -> download size in GB
    note: str
    hf: str  # full-precision repo; the cuda engine quantizes it on load

    def repo(self, prec: str, engine: str = "mlx") -> str:
        return self.hf if engine == "cuda" else self.repos[prec]


def _mlx(base: str) -> dict[str, str]:
    return {p: f"mlx-community/{base}-{p}" for p in ("4bit", "8bit")}


CATALOG = [
    Model(
        "qwen2.5-coder-1.5b",
        "Qwen2.5-Coder 1.5B",
        _mlx("Qwen2.5-Coder-1.5B-Instruct"),
        {"4bit": 0.9, "8bit": 1.7},
        "fastest, simple tasks only",
        "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    ),
    Model(
        "qwen2.5-coder-3b",
        "Qwen2.5-Coder 3B",
        _mlx("Qwen2.5-Coder-3B-Instruct"),
        {"4bit": 1.8, "8bit": 3.3},
        "good for code",
        "Qwen/Qwen2.5-Coder-3B-Instruct",
    ),
    Model(
        "qwen3-4b",
        "Qwen3 4B",
        _mlx("Qwen3-4B-Instruct-2507"),
        {"4bit": 2.3, "8bit": 4.3},
        "recommended: best balance",
        "Qwen/Qwen3-4B-Instruct-2507",
    ),
    Model(
        "gemma-3-4b",
        "Gemma 3 4B",
        _mlx("gemma-3-4b-it"),
        {"4bit": 3.4, "8bit": 5.7},
        "good general writing",
        "unsloth/gemma-3-4b-it",  # ungated copy of google/gemma-3-4b-it
    ),
    Model(
        "phi-4-mini",
        "Phi-4-mini",
        _mlx("Phi-4-mini-instruct"),
        {"4bit": 2.2, "8bit": 4.1},
        "good reasoning",
        "microsoft/Phi-4-mini-instruct",
    ),
    Model(
        "qwen2.5-coder-7b",
        "Qwen2.5-Coder 7B",
        _mlx("Qwen2.5-Coder-7B-Instruct"),
        {"4bit": 4.3, "8bit": 8.1},
        "stronger, slower to train",
        "Qwen/Qwen2.5-Coder-7B-Instruct",
    ),
]

DEFAULT = "qwen3-4b"


def get(key: str) -> Model:
    for m in CATALOG:
        if m.key == key:
            return m
    raise KeyError(f"unknown model: {key}")


def label(repo: str) -> str:
    """Display name for a repo id: the catalog name, or the repo itself."""
    return next((m.name for m in CATALOG if repo in (*m.repos.values(), m.hf)), repo)


def fits(m: Model, prec: str, mem_gb: float) -> bool:
    # SHORTCUT: rough rule (weights x3 for LoRA training + 4 GB for the OS).
    # Replace with measured peak memory once Phase 4 training runs exist.
    return m.sizes[prec] * 3 + 4 <= mem_gb


def best(prec: str, mem_gb: float) -> str | None:
    """The default model if it fits, else the largest one that does."""
    ok = [m for m in CATALOG if fits(m, prec, mem_gb)]
    if any(m.key == DEFAULT for m in ok):
        return DEFAULT
    return max(ok, key=lambda m: m.sizes[prec]).key if ok else None


def repo(key: str, prec: str, mem_gb: float, engine: str = "mlx") -> str:
    """Hugging Face repo for a model key. Anything with a slash is a custom repo."""
    if "/" in key:
        from huggingface_hub.errors import HFValidationError
        from huggingface_hub.utils import validate_repo_id

        if key.count("/") != 1 or not all(key.split("/")):
            raise ValueError(f"invalid model id {key!r}: expected org/name")
        try:
            validate_repo_id(key)
        except HFValidationError as exc:
            raise ValueError(f"invalid model id {key!r}: expected org/name") from exc
        return key
    m = get(key)
    if not fits(m, prec, mem_gb):
        raise ValueError(
            f"{m.name} ({prec}) needs more memory than this machine has; see `distill model list`"
        )
    return m.repo(prec, engine)


def on_hub(repo: str) -> bool | None:
    """Is this model on Hugging Face? None when we can't tell (offline)."""
    from huggingface_hub import errors, model_info

    try:
        model_info(repo)
    except (errors.RepositoryNotFoundError, errors.HFValidationError):
        return False
    except (errors.HTTPError, OSError):
        return None
    return True
