"""Turn a streamed (SSE) reply back into the single response it stands for."""

import contextlib
import json


def events(text: str) -> list[dict]:
    """Parse an SSE body. Data lines within one event are joined, per the spec."""
    out = []
    normalized = text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    for block in normalized.split("\n\n"):
        data = [ln[5:].removeprefix(" ") for ln in block.split("\n") if ln.startswith("data:")]
        if not data:
            continue
        with contextlib.suppress(ValueError):
            ev = json.loads("\n".join(data))
            if isinstance(ev, dict):
                out.append(ev)
    return out


def anthropic(evs: list[dict]) -> dict:
    msg: dict = {}
    blocks: dict[int, dict] = {}
    for e in evs:
        t = e.get("type")
        if t == "message_start":
            msg = dict(e.get("message", {}))
        elif t == "content_block_start":
            blocks[e["index"]] = dict(e.get("content_block", {}))
        elif t == "content_block_delta":
            b = blocks.setdefault(e["index"], {})
            d = e.get("delta", {})
            kind = d.get("type")
            if kind == "text_delta":
                b["text"] = b.get("text", "") + d.get("text", "")
            elif kind == "thinking_delta":
                b["thinking"] = b.get("thinking", "") + d.get("thinking", "")
            elif kind == "input_json_delta":
                b["_json"] = b.get("_json", "") + d.get("partial_json", "")
            elif kind == "signature_delta":
                b["signature"] = d.get("signature", "")
        elif t == "message_delta":
            msg.update(e.get("delta", {}))
            msg["usage"] = {**msg.get("usage", {}), **e.get("usage", {})}
    for b in blocks.values():
        if "_json" in b:
            raw = b.pop("_json")
            try:
                b["input"] = json.loads(raw) if raw else {}
            except ValueError:
                b["input"] = raw
    msg["content"] = [blocks[i] for i in sorted(blocks)]
    if not any(e.get("type") == "message_stop" for e in evs):
        msg["stop_reason"] = "incomplete"  # the stream broke off; the text is partial
    return msg


def responses(evs: list[dict]) -> dict | None:
    # OpenAI Responses API: the final event carries the whole response
    for e in reversed(evs):
        if e.get("type") in ("response.completed", "response.incomplete", "response.failed"):
            return e.get("response")
    return None


def chat(evs: list[dict]) -> dict:
    choices: dict[int, dict] = {}
    out: dict = {"id": None, "model": None}
    for e in evs:
        if not out.get("id") and e.get("id"):
            out["id"] = e["id"]
        if not out.get("model") and e.get("model"):
            out["model"] = e["model"]
        if e.get("usage"):
            out["usage"] = e["usage"]
        for c in e.get("choices") or []:
            ch = choices.setdefault(
                c.get("index", 0),
                {"message": {"role": "assistant", "content": ""}, "calls": {}, "finish": None},
            )
            d = c.get("delta") or {}
            ch["message"]["content"] += d.get("content") or ""
            for tc in d.get("tool_calls") or []:
                cur = ch["calls"].setdefault(
                    tc.get("index", 0), {"id": None, "type": "function", "function": {}}
                )
                cur["id"] = tc.get("id") or cur["id"]
                fn = tc.get("function", {})
                for k in ("name", "arguments"):
                    if fn.get(k):
                        cur["function"][k] = cur["function"].get(k, "") + fn[k]
            ch["finish"] = c.get("finish_reason") or ch["finish"]
    out["choices"] = []
    for i in sorted(choices):
        ch = choices[i]
        if ch["calls"]:
            ch["message"]["tool_calls"] = [ch["calls"][j] for j in sorted(ch["calls"])]
        out["choices"].append(
            {"index": i, "message": ch["message"], "finish_reason": ch["finish"] or "incomplete"}
        )
    return out


def assemble(evs: list[dict]) -> dict | None:
    """The final response, or None if we can't rebuild it safely.

    Raw events are never kept: a secret split across deltas would slip past
    the scrubber, so a stream we don't understand is simply not captured.
    """
    if any(e.get("type") == "message_start" for e in evs):
        return anthropic(evs)
    if any(str(e.get("type", "")).startswith("response.") for e in evs):
        return responses(evs)
    if any(isinstance(e.get("choices"), list) for e in evs):
        return chat(evs)
    return None
