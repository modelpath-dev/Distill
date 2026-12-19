"""Training and generation with PEFT + transformers (Linux, NVIDIA GPU).

The same jobs as mlx-lm in engine.py: `python -m distill.cuda train|fuse ...` runs
in a subprocess, and generate() runs in-process.
"""

import json
import os
import random
import sys
from pathlib import Path

from distill import engine

LORA_R, LORA_ALPHA = 8, 16


def load(repo: str, precision: str | None):
    """The base model, quantized to `precision` ("4bit" or "8bit"); None loads it unquantized."""
    os.environ.setdefault("USE_HUB_KERNELS", "NO")  # transformers 5 otherwise downloads kernels at load
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    q = None
    if precision == "8bit":
        q = BitsAndBytesConfig(load_in_8bit=True)
    elif precision:
        q = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
        )
    return AutoModelForCausalLM.from_pretrained(
        repo, quantization_config=q, dtype=torch.bfloat16, device_map="cuda"
    )


def encode(tok, messages: list[dict], seq: int) -> tuple[list[int], list[int]]:
    """Token ids and labels; only the answer is learned (like mlx-lm's --mask-prompt)."""
    prompt = tok.apply_chat_template(messages[:-1], add_generation_prompt=True, tokenize=False)
    full = tok.apply_chat_template(messages, tokenize=False)
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    ids = tok(full, add_special_tokens=False)["input_ids"][:seq]
    return ids, [-100 if i < len(p) else t for i, t in enumerate(ids)]


def read(data: Path, name: str, tok, seq: int) -> list:
    f = data / f"{name}.jsonl"
    rows = f.read_text().splitlines() if f.exists() else []
    return [encode(tok, json.loads(r)["messages"], seq) for r in rows]


def train(repo: str, data: Path, out: Path, iters: int, precision: str) -> None:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    opt = engine.LORA
    seq, accum = int(opt["--max-seq-length"]), int(opt["--grad-accumulation-steps"])
    report = int(opt["--steps-per-report"])
    tok = engine.tokenizer(repo)
    model = prepare_model_for_kbit_training(load(repo, precision), use_gradient_checkpointing=True)
    lora = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, target_modules="all-linear", task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    k, total = model.get_nb_trainable_parameters()
    print(f"Trainable parameters: {100 * k / total:.3f}% ({k / 1e6:.3f}M/{total / 1e6:.3f}M)", flush=True)

    def loss(ids, labels):
        t = torch.tensor([ids], device=model.device)
        return model(input_ids=t, labels=torch.tensor([labels], device=model.device)).loss

    rows, valid = read(data, "train", tok, seq), read(data, "valid", tok, seq)
    optim = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=float(opt["--learning-rate"])
    )
    order, losses = [], []
    model.train()
    for it in range(1, iters + 1):
        if not order:
            order = random.Random(it).sample(rows, len(rows))
        step = loss(*order.pop())
        (step / accum).backward()
        losses.append(step.item())
        if it % accum == 0 or it == iters:
            optim.step()
            optim.zero_grad()
        if it % report == 0 or it == iters:
            print(f"{it:6d} {sum(losses) / len(losses):8.3f}", flush=True)
            losses = []
    if valid:
        model.eval()
        with torch.no_grad():
            v = [loss(*r).item() for r in valid]
        print(f"{iters:6d}    val {sum(v) / len(v):.3f}", flush=True)
    model.save_pretrained(out)


def fuse(repo: str, adapter: Path, out: Path) -> None:
    from peft import PeftModel

    model = PeftModel.from_pretrained(load(repo, None), str(adapter)).merge_and_unload()
    model.save_pretrained(out)
    engine.tokenizer(repo).save_pretrained(out)


_loaded: dict = {}


def generate(repo: str, adapter: Path | None, messages: list[dict], max_tokens: int, precision: str) -> str:
    import torch
    from peft import PeftModel

    k = (repo, str(adapter), precision)
    if k not in _loaded:
        _loaded.clear()  # one model in memory at a time
        torch.cuda.empty_cache()
        model = load(repo, precision)
        _loaded[k] = PeftModel.from_pretrained(model, str(adapter)) if adapter else model
    model, tok = _loaded[k], engine.tokenizer(repo)
    text = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    ids = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0][ids["input_ids"].shape[1] :], skip_special_tokens=True)


if __name__ == "__main__":
    cmd, repo, *rest = sys.argv[1:]
    if cmd == "train":
        train(repo, Path(rest[0]), Path(rest[1]), int(rest[2]), rest[3])
    else:
        fuse(repo, Path(rest[0]), Path(rest[1]))
