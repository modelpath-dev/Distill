import pytest

from distill import sse


def test_multiline_data_joined():
    text = 'event: x\ndata: {"a":\ndata: 1}\n\ndata: [DONE]\n\n'
    assert sse.events(text) == [{"a": 1}]


@pytest.mark.parametrize("end", ["\n", "\r\n", "\r"])
def test_events_supports_lf_crlf_and_cr_line_endings(end):
    body = end.join([
        'data: {"n": 1}',
        "",
        'data: {"n":',
        'data: 2, "text": "a\\rb\\nc"}',
        "",
        "data: [DONE]",
        "",
        "",
    ])
    assert sse.events(body) == [{"n": 1}, {"n": 2, "text": "a\rb\nc"}]


def test_anthropic_tool_use():
    evs = [
        {"type": "message_start", "message": {"id": "m1", "model": "c", "usage": {"input_tokens": 9}}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Reading."}},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "tool_use", "id": "t", "name": "Read", "input": {}},
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": '{"path": "a'},
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": '.py"}'},
        },
        {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 4}},
        {"type": "message_stop"},
    ]
    msg = sse.assemble(evs)
    assert msg["content"] == [
        {"type": "text", "text": "Reading."},
        {"type": "tool_use", "id": "t", "name": "Read", "input": {"path": "a.py"}},
    ]
    assert msg["stop_reason"] == "tool_use"
    assert msg["usage"] == {"input_tokens": 9, "output_tokens": 4}


def test_chat_tool_calls():
    evs = [
        {
            "id": "c",
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "id": "x", "function": {"name": "f", "arguments": '{"a"'}}
                        ]
                    }
                }
            ],
        },
        {
            "id": "c",
            "choices": [
                {
                    "delta": {"tool_calls": [{"index": 0, "function": {"arguments": ": 1}"}}]},
                    "finish_reason": "tool_calls",
                }
            ],
        },
    ]
    msg = sse.assemble(evs)["choices"][0]
    assert msg["message"]["tool_calls"] == [
        {"id": "x", "type": "function", "function": {"name": "f", "arguments": '{"a": 1}'}}
    ]
    assert msg["finish_reason"] == "tool_calls"


def test_unknown_or_partial_stream_not_kept():
    assert sse.assemble([{"foo": 1}]) is None
    partial = [{"type": "response.output_text.delta", "delta": "ghp_abc"}, {"type": "error"}]
    assert sse.assemble(partial) is None


def test_chat_choices_kept_apart():
    evs = [
        {"choices": [{"index": 0, "delta": {"content": "a"}}, {"index": 1, "delta": {"content": "b"}}]},
        {"choices": [{"index": 1, "delta": {"content": "c"}}]},
    ]
    got = [c["message"]["content"] for c in sse.assemble(evs)["choices"]]
    assert got == ["a", "bc"]


def test_stream_cut_off_before_the_end_is_marked_incomplete():
    evs = [
        {"type": "message_start", "message": {"model": "m"}},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Fix the"}},
    ]
    assert sse.assemble(evs)["stop_reason"] == "incomplete"
    chat = [{"choices": [{"index": 0, "delta": {"content": "Fix"}}]}]
    assert sse.assemble(chat)["choices"][0]["finish_reason"] == "incomplete"
