from distill import engine


def test_only_empty_think_wrapper_is_stripped():
    assert engine.THINK.sub("", "<think>\n\n</think>\n\nfix: x") == "fix: x"
    kept = "<think>use a lock</think> here"
    assert engine.THINK.sub("", kept) == kept


class Tok:
    """Chat template "<role>text" per message, one token per character."""

    def apply_chat_template(self, msgs, add_generation_prompt=False, tokenize=False):
        return "".join(f"<{m['role']}>{m['content']}" for m in msgs) + ("<assistant>" * add_generation_prompt)

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


def test_cuda_learns_only_the_answer():
    from distill import cuda

    msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "ok"}]
    ids, labels = cuda.encode(Tok(), msgs, 2048)
    assert "".join(chr(i) for i in ids) == "<user>q<assistant>ok"
    assert [chr(x) for x in labels if x != -100] == ["o", "k"]
    ids, labels = cuda.encode(Tok(), msgs, 5)
    assert len(ids) == len(labels) == 5


def test_cuda_trains_in_a_subprocess(tmp_path, monkeypatch):
    calls = []

    class P:
        returncode = 0
        stdout = iter(["Trainable parameters: 0.1%\n", "noise\n", "    10    2.500\n"])

        def __init__(self, cmd, **k):
            calls.append(cmd)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

    monkeypatch.setattr(engine, "CUDA", True)
    monkeypatch.setattr(engine.subprocess, "Popen", P)
    logged = []
    engine.train(
        "Qwen/Qwen3-4B-Instruct-2507", tmp_path / "data", tmp_path, 10, logged.append, precision="8bit"
    )
    assert calls[0][1:] == ["-m", "distill.cuda", "train", "Qwen/Qwen3-4B-Instruct-2507"] + [
        str(tmp_path / "data"),
        str(tmp_path),
        "10",
        "8bit",
    ]
    assert logged == ["Trainable parameters: 0.1%", "    10    2.500"]
