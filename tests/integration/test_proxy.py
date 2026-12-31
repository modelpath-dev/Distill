import json
import sqlite3

import httpx
import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from distill import prompt, proxy

GH = "ghp" + "_aB3dEfGh1jKlMn0pQrStUvWxYz0123456789"  # split so scanners skip it

# trimmed from a real Anthropic streaming reply
SSE = [
    (
        b'event: message_start\ndata: {"type":"message_start","message":{"model":"claude-x",'
        b'"usage":{"input_tokens":12,"output_tokens":1}}}\n\n'
    ),
    (
        b'event: content_block_start\ndata: {"type":"content_block_start","index":0,'
        b'"content_block":{"type":"text","text":""}}\n\n'
    ),
    (
        b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
        b'"delta":{"type":"text_delta","text":"fix: handle empty input"}}\n\n'
    ),
    b'event: message_delta\ndata: {"type":"message_delta","usage":{"output_tokens":7}}\n\n',
    b'event: message_stop\ndata: {"type":"message_stop"}\n\n',
]


async def messages(req):
    async def gen():
        for c in SSE:
            yield c

    return StreamingResponse(gen(), media_type="text/event-stream")


async def responses(req):
    body = await req.json()
    return JSONResponse({"output_text": "ok", "echo": body, "usage": {"input_tokens": 3, "output_tokens": 2}})


async def models(req):
    return JSONResponse({"data": [], "auth": req.headers.get("x-api-key")})


async def denied(req):
    return Response(b'{"error":"bad key"}', status_code=401, media_type="application/json")


fake = Starlette(
    routes=[
        Route("/v1/messages", messages, methods=["POST"]),
        Route("/v1/responses", responses, methods=["POST"]),
        Route("/v1/models", models),
        Route("/v1/chat/completions", denied, methods=["POST"]),
    ]
)


@pytest.fixture
def db(tmp_path):
    return tmp_path / "d.db"


def client(db, **kw):
    up = httpx.AsyncClient(transport=httpx.ASGITransport(app=fake))
    app = proxy.make_app({"anthropic": "http://up", "openai": "http://up"}, db_path=db, client=up)
    return TestClient(app, **kw)


def rows(db):
    if not db.exists():
        return []
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    return con.execute("select * from captures").fetchall()


def test_stream_passthrough_and_capture(db):
    body = {"model": "claude-x", "stream": True, "messages": [{"role": "user", "content": f"key {GH}"}]}
    with client(db) as c:
        r = c.post("/v1/messages", json=body, headers={"x-api-key": "k"})
        assert r.status_code == 200
        assert r.content == b"".join(SSE)
        assert r.headers["content-type"].startswith("text/event-stream")
    (row,) = rows(db)
    assert row["source"] == "claude-code"
    assert row["model"] == "claude-x"
    assert (row["tokens_in"], row["tokens_out"]) == (12, 7)
    req = json.loads(row["request_json"])
    assert req["messages"][0]["content"] == "key <SECRET_1>"
    resp = json.loads(row["response_json"])
    assert resp["content"] == [{"type": "text", "text": "fix: handle empty input"}]
    assert resp["usage"] == {"input_tokens": 12, "output_tokens": 7}


def test_openai_prefix_routes_and_tags(db):
    with client(db) as c:
        r = c.post("/openai/v1/responses", json={"model": "gpt-x", "input": "hi"})
        assert r.json()["echo"] == {"model": "gpt-x", "input": "hi"}
    (row,) = rows(db)
    assert row["source"] == "codex"
    assert (row["tokens_in"], row["tokens_out"]) == (3, 2)


def test_other_paths_pass_through_without_capture(db):
    with client(db) as c:
        r = c.get("/v1/models", headers={"x-api-key": "abc"})
        assert r.json() == {"data": [], "auth": "abc"}
    assert rows(db) == []


def test_errors_passed_back_not_captured(db):
    with client(db) as c:
        r = c.post("/openai/v1/chat/completions", json={"model": "m"})
        assert r.status_code == 401
        assert r.content == b'{"error":"bad key"}'
    assert rows(db) == []


def test_store_failure_does_not_break_request(db, monkeypatch):
    calls = []

    def boom(*a, **k):
        calls.append(1)
        raise sqlite3.OperationalError("disk full")

    monkeypatch.setattr(proxy.store, "add", boom)
    with client(db) as c:
        r = c.post("/v1/messages", json={"model": "claude-x", "messages": []})
        assert r.status_code == 200
        assert r.content == b"".join(SSE)
    assert calls == [1]


def test_upstream_down_gives_502(db):
    up = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: (_ for _ in ()).throw(httpx.ConnectError("x")))
    )
    app = proxy.make_app({"anthropic": "http://up", "openai": "http://up"}, db_path=db, client=up)
    with TestClient(app) as c:
        assert c.post("/v1/messages", json={}).status_code == 502


def sse_route(chunks):
    async def h(req):
        async def gen():
            for c in chunks:
                yield c

        return StreamingResponse(gen(), media_type="text/event-stream")

    return h


def app_with(path, chunks, db):
    up = Starlette(routes=[Route(path, sse_route(chunks), methods=["POST"])])
    http = httpx.AsyncClient(transport=httpx.ASGITransport(app=up))
    return TestClient(
        proxy.make_app({"anthropic": "http://up", "openai": "http://up"}, db_path=db, client=http)
    )


def test_secret_split_across_deltas_is_scrubbed(db):
    half = len(GH) // 2

    def delta(t):
        d = {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": t}}
        return f"data: {json.dumps(d)}\n\n".encode()

    chunks = [SSE[0], delta("token " + GH[:half]), delta(GH[half:]), SSE[-1]]
    with app_with("/v1/messages", chunks, db) as c:
        c.post("/v1/messages", json={"model": "m", "messages": []})
    (row,) = rows(db)
    assert GH not in row["response_json"]
    assert json.loads(row["response_json"])["content"][0]["text"] == "token <SECRET_1>"


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        (
            {
                "input_tokens": 4,
                "cache_creation_input_tokens": 1200,
                "cache_read_input_tokens": 15000,
                "output_tokens": 9,
            },
            (16204, 9),
        ),
        ({"input_tokens": 4, "cache_creation_input_tokens": None, "cache_read_input_tokens": 0}, (4, None)),
        ({"input_tokens": 50, "input_tokens_details": {"cached_tokens": 40}, "output_tokens": 2}, (50, 2)),
        (
            {"prompt_tokens": 50, "prompt_tokens_details": {"cached_tokens": 40}, "completion_tokens": 2},
            (50, 2),
        ),
        ({"output_tokens": 2}, (None, 2)),
        (None, (None, None)),
    ],
)
def test_usage_counts_cached_input_once(usage, expected):
    assert proxy.usage({"usage": usage}) == expected


def test_openai_responses_stream(db):
    done = {
        "type": "response.completed",
        "response": {"output_text": "hi", "usage": {"input_tokens": 5, "output_tokens": 1}},
    }
    chunks = [
        b'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"hi"}\n\n',
        f"event: response.completed\ndata: {json.dumps(done)}\n\n".encode(),
    ]
    with app_with("/v1/responses", chunks, db) as c:
        c.post("/openai/v1/responses", json={"model": "gpt-x", "input": "x", "stream": True})
    (row,) = rows(db)
    assert json.loads(row["response_json"])["output_text"] == "hi"
    assert (row["tokens_in"], row["tokens_out"]) == (5, 1)


@pytest.mark.parametrize("status", ["incomplete", "failed"])
def test_openai_responses_stream_unsuccessful_terminal(db, status):
    event = "response." + status
    reply = {"status": status, "output_text": "hi", "usage": {"input_tokens": 5, "output_tokens": 1}}
    chunks = [
        b'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"hi"}\n\n',
        f"event: {event}\ndata: {json.dumps({'type': event, 'response': reply})}\n\n".encode(),
    ]
    with app_with("/v1/responses", chunks, db) as c:
        r = c.post("/openai/v1/responses", json={"model": "gpt-x", "input": "x", "stream": True})
        assert r.status_code == 200
        assert r.content == b"".join(chunks)
    (row,) = rows(db)
    saved = json.loads(row["response_json"])
    assert saved["output_text"] == "hi"
    assert saved["status"] == status
    assert saved["usage"] == reply["usage"]
    assert (row["tokens_in"], row["tokens_out"]) == (5, 1)
    assert prompt.finished(saved) is False


def test_openai_responses_stream_without_terminal(db):
    chunks = [
        b'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"hi"}\n\n',
    ]
    with app_with("/v1/responses", chunks, db) as c:
        r = c.post("/openai/v1/responses", json={"model": "gpt-x", "input": "x", "stream": True})
        assert r.status_code == 200
        assert r.content == b"".join(chunks)
    assert rows(db) == []


@pytest.mark.parametrize("tail_choices", ["[]", "null"], ids=["empty", "null"])
def test_openai_chat_stream(db, tail_choices):
    chunks = [
        b'data: {"id":"c1","model":"g","choices":[{"delta":{"role":"assistant","content":"he"}}]}\n\n',
        b'data: {"id":"c1","model":"g","choices":[{"delta":{"content":"llo"},"finish_reason":"stop"}]}\n\n',
        (
            f'data: {{"id":"c1","choices":{tail_choices},"usage":{{"prompt_tokens":4,"completion_tokens":2}}}}\n\n'
        ).encode(),
        b"data: [DONE]\n\n",
    ]
    with app_with("/v1/chat/completions", chunks, db) as c:
        r = c.post("/openai/v1/chat/completions", json={"model": "g", "messages": [], "stream": True})
        assert r.content == b"".join(chunks)
    (row,) = rows(db)
    resp = json.loads(row["response_json"])
    assert resp["choices"][0]["message"]["content"] == "hello"
    assert resp["choices"][0]["finish_reason"] == "stop"
    assert (row["tokens_in"], row["tokens_out"]) == (4, 2)


def test_old_captures_pruned_while_running(db):
    from distill import store

    con = store.connect(db)
    store.add(con, {"source": "t", "ts": 0, "request": {}, "response": {}})
    con.close()
    up = httpx.AsyncClient(transport=httpx.ASGITransport(app=fake))
    app = proxy.make_app(
        {"anthropic": "http://up", "openai": "http://up"}, db_path=db, client=up, keep_days=90
    )
    body = {"model": "claude-x", "stream": True, "messages": [{"role": "user", "content": "hi"}]}
    with TestClient(app) as c:
        c.post("/v1/messages", json=body, headers={"x-api-key": "k"})
    assert [r["source"] for r in rows(db)] == ["claude-code"]
