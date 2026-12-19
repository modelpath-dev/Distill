"""Exercise the real capture proxy with a synthetic teacher, entirely in-process."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from distill import proxy, store, tasks

ANSWER = {
    "content": [{"type": "text", "text": "fix: handle empty input"}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 12, "output_tokens": 7},
}


async def teacher(request):
    return JSONResponse(ANSWER)


def no_embeddings(texts):
    raise RuntimeError("The demo prompt should use a built-in detector, not download embeddings")


def main():
    # Made-up token, split to avoid flagging the fixture as a real credential.
    token = "ghp" + "_aB3dEfGh1jKlMn0pQrStUvWxYz0123456789"
    req = {
        "model": "synthetic-demo-teacher",
        "messages": [
            {"role": "user", "content": f"Write a commit message for: handle empty input. Token: {token}"}
        ],
    }
    fake = Starlette(routes=[Route("/v1/messages", teacher, methods=["POST"])])
    up = httpx.AsyncClient(transport=httpx.ASGITransport(app=fake))
    with TemporaryDirectory(prefix="distill-demo-") as tmp:
        path = Path(tmp) / "demo.db"
        app = proxy.make_app({"anthropic": "http://demo"}, db_path=path, client=up)
        with TestClient(app) as client:
            response = client.post("/v1/messages", json=req)
            assert response.status_code == 200
            assert response.content == JSONResponse(ANSWER).body
        # Leaving the app context waits for the background capture to finish.
        db = store.connect(path)
        try:
            grouped = tasks.group(db, 0.15, emb=no_embeddings)
            assert grouped == 1
            row = db.execute("select request_json, response_json from captures").fetchone()
            assert token not in row[0] + row[1]
            prompt = json.loads(row[0])["messages"][0]["content"]
            assert "<SECRET_1>" in prompt
            name, state = db.execute("select name, status from tasks").fetchone()
            assert (name, state) == ("commit-message", "collecting")
            print("Synthetic teacher. No API key, model download, or external request.\n")
            print(f"Teacher reply: {response.json()['content'][0]['text']}")
            print("Reply passed through unchanged: yes")
            print("Captured examples: 1")
            print(f"Stored prompt: {prompt}")
            print(f"Task: {name} ({state})")
            print("\nDemo database removed on exit. No training or readiness score is claimed.")
        finally:
            db.close()


if __name__ == "__main__":
    main()
