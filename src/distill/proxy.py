"""Capture proxy.

Forwards requests to the real provider and streams the reply back untouched.
Once a reply has finished, the pair is scrubbed and written to the store in a
background thread. Capture problems are logged and never reach the client.
"""

import asyncio
import contextlib
import json
import logging
import math
import os
import time

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from distill import sse, store
from distill.scrub import Scrubber

log = logging.getLogger("distill.proxy")

UPSTREAM = {"anthropic": "https://api.anthropic.com", "openai": "https://api.openai.com"}
SOURCE = {"anthropic": "claude-code", "openai": "codex"}
CAPTURE = ("/v1/messages", "/v1/chat/completions", "/v1/responses")
PRUNE_SECS = 3600
METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"]

# hop-by-hop headers plus ones httpx sets itself. Accept-Encoding is replaced
# with identity so the captured body is always readable.
SKIP_REQ = {"host", "content-length", "connection", "keep-alive", "transfer-encoding", "accept-encoding"}
SKIP_RESP = {"content-length", "connection", "keep-alive", "transfer-encoding"}


def parse(body: bytes, ctype: str) -> dict | None:
    text = body.decode("utf-8", "replace")
    if "text/event-stream" in ctype:
        return sse.assemble(sse.events(text))
    try:
        out = json.loads(text)
    except ValueError:
        return {"text": text}
    return out if isinstance(out, dict) else {"json": out}


def usage(resp: dict) -> tuple[int | None, int | None]:
    """Token counts from an Anthropic or OpenAI response."""
    u = resp.get("usage")
    if not isinstance(u, dict):
        return None, None
    tin = u.get("input_tokens", u.get("prompt_tokens"))
    if tin is not None:
        # Anthropic counts cached input apart from input_tokens; OpenAI's count already includes it
        tin += (u.get("cache_creation_input_tokens") or 0) + (u.get("cache_read_input_tokens") or 0)
    return tin, u.get("output_tokens", u.get("completion_tokens"))


def record(db_path, source: str, req: dict, resp: dict, ms: int, prune: int | None = None) -> None:
    req, resp = Scrubber()(req, resp)
    tin, tout = usage(resp)
    db = store.connect(db_path)
    try:
        store.add(
            db,
            {
                "source": source,
                "user": os.environ.get("USER"),
                "request": req,
                "response": resp,
                "model": req.get("model"),
                "tokens_in": tin,
                "tokens_out": tout,
                "latency_ms": ms,
            },
        )
        if prune:
            store.prune(db, prune)
    finally:
        db.close()


def make_app(
    upstream: dict | None = None,
    db_path=None,
    client: httpx.AsyncClient | None = None,
    keep_days: int | None = None,
) -> Starlette:
    up = upstream or UPSTREAM
    tasks: set[asyncio.Task] = set()
    http = client or httpx.AsyncClient(timeout=httpx.Timeout(10, read=600))

    pruned = [-math.inf]

    def save(source, req, resp, ms):
        prune = None
        if (
            keep_days and time.monotonic() - pruned[0] > PRUNE_SECS
        ):  # retention holds while the proxy runs for months
            pruned[0], prune = time.monotonic(), keep_days

        async def run():
            try:
                await asyncio.to_thread(record, db_path, source, req, resp, ms, prune)
            except Exception:
                log.exception("capture failed")

        t = asyncio.create_task(run())
        tasks.add(t)
        t.add_done_callback(tasks.discard)

    async def forward(request: Request) -> Response:
        path = "/" + request.path_params["path"]
        prov = "anthropic"
        if path.startswith("/openai/"):
            prov, path = "openai", path[len("/openai") :]
        body = await request.body()
        headers = {k: v for k, v in request.headers.items() if k.lower() not in SKIP_REQ}
        headers["accept-encoding"] = "identity"
        url = up[prov] + path
        if request.url.query:
            url += "?" + request.url.query

        t0 = time.monotonic()
        try:
            r = await http.send(
                http.build_request(request.method, url, headers=headers, content=body), stream=True
            )
        except httpx.HTTPError as e:
            return JSONResponse({"error": {"type": "proxy_error", "message": str(e)}}, status_code=502)

        want = request.method == "POST" and path in CAPTURE
        try:
            req_json = json.loads(body) if want else None
        except ValueError:
            want = False

        async def stream():
            buf = bytearray()
            ok = False
            try:
                async for chunk in r.aiter_raw():
                    if want:
                        buf += chunk
                    yield chunk
                ok = True
            finally:
                await r.aclose()
                if want and ok and r.status_code == 200:
                    try:
                        if r.headers.get("content-encoding", "identity") != "identity":
                            raise ValueError("upstream ignored accept-encoding: identity")
                        resp = parse(bytes(buf), r.headers.get("content-type", ""))
                        if resp is None:
                            log.info("skipped capture of %s: stream not recognised", path)
                        else:
                            save(SOURCE[prov], req_json, resp, int((time.monotonic() - t0) * 1000))
                    except Exception:
                        log.exception("capture failed")

        hdrs = {k: v for k, v in r.headers.items() if k.lower() not in SKIP_RESP}
        return StreamingResponse(stream(), status_code=r.status_code, headers=hdrs)

    async def health(request: Request) -> Response:
        return JSONResponse({"ok": True})

    @contextlib.asynccontextmanager
    async def life(app):
        yield
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await http.aclose()

    routes = [
        Route("/distill/health", health),
        Route("/{path:path}", forward, methods=METHODS),
    ]
    return Starlette(routes=routes, lifespan=life)


def serve(port: int, keep_days: int | None = None) -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    uvicorn.run(make_app(keep_days=keep_days), host="127.0.0.1", port=port, log_level="warning")
