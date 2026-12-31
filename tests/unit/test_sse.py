import pytest

from distill import sse


@pytest.mark.parametrize("ending", ["\n", "\r\n", "\r"], ids=["LF", "CRLF", "CR"])
def test_multiline_data_joined(ending):
    text = ending.join(
        [
            "event: x",
            'data: {"a":',
            r'data: "first\r\nsecond"}',
            "",
            "data: [DONE]",
            "",
            'data: {"b": 2}',
            "",
            "",
        ]
    )
    assert sse.events(text) == [{"a": "first\r\nsecond"}, {"b": 2}]


def test_mixed_line_endings_keep_unicode_separator_in_data():
    text = 'data: {"a": 1}\r\rdata: {"b":\r\ndata: "first\u2028second"}\n\n'
    assert sse.events(text) == [{"a": 1}, {"b": "first\u2028second"}]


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


def test_chat_id_and_model_can_arrive_after_first_chunk():
    evs = [
        {"choices": []},
        {"id": "chat-1", "choices": [{"delta": {"content": "Hi"}}]},
        {
            "model": "some-model",
            "choices": [{"delta": {"content": " there"}, "finish_reason": "stop"}],
            "usage": {"total_tokens": 3},
        },
    ]
    msg = sse.assemble(evs)
    assert msg["id"] == "chat-1"
    assert msg["model"] == "some-model"
    assert msg["choices"][0]["message"]["content"] == "Hi there"
    assert msg["choices"][0]["finish_reason"] == "stop"
    assert msg["usage"] == {"total_tokens": 3}


def test_chat_id_and_model_stay_none_when_they_never_arrive():
    evs = [
        {"choices": [{"delta": {"content": "Hi"}, "finish_reason": "stop"}]},
    ]
    assert sse.assemble(evs) == {
        "id": None,
        "model": None,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hi"},
                "finish_reason": "stop",
            }
        ],
    }


def test_chat_null_stream_keeps_text():
    stream = (
        'data: {"choices":[{"delta":{"content":"Hi","tool_calls":null}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"!"},"finish_reason":"stop"}]}\n\n'
    )
    msg = sse.assemble(sse.events(stream))["choices"][0]
    assert msg["message"]["content"] == "Hi!"
    assert msg["finish_reason"] == "stop"
    assert "tool_calls" not in msg["message"]


@pytest.mark.parametrize(("finish", "expected"), [("stop", "stop"), (None, "incomplete")])
def test_chat_null_delta_keeps_reply(finish, expected):
    evs = [
        {"choices": [{"index": 0, "delta": {"content": "Hi"}}]},
        {"choices": [{"index": 0, "delta": None, "finish_reason": finish}]},
        {"choices": [], "usage": {"total_tokens": 3}},
    ]
    reply = sse.assemble(evs)
    choice = reply["choices"][0]
    assert choice["message"]["content"] == "Hi"
    assert choice["finish_reason"] == expected
    assert reply["usage"] == {"total_tokens": 3}


def test_chat_null_between_tool_call_fragments():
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
            "choices": [{"delta": {"content": "skip", "tool_calls": None}}],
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
    assert msg["message"]["content"] == "skip"
    assert msg["message"]["tool_calls"] == [
        {"id": "x", "type": "function", "function": {"name": "f", "arguments": '{"a": 1}'}}
    ]
    assert msg["finish_reason"] == "tool_calls"


@pytest.mark.parametrize("ending", ["\n", "\r\n", "\r"], ids=["LF", "CRLF", "CR"])
def test_events_strip_only_the_initial_bom(ending):
    first = '\ufeffdata: {"text": "first"}'
    second = 'data: {"text": "a\ufeffb"}'
    stream = ending.join([first, "", second, "", ""])
    assert sse.events(stream) == [{"text": "first"}, {"text": "a\ufeffb"}]
    assert sse.events("\ufeff" + stream) == [{"text": "a\ufeffb"}]

def test_chat_interleaved_tool_calls_keep_their_own_arguments():
    parts = [
        {"index": 1, "id": "b", "function": {"name": "count", "arguments": '{"n":'}},
        {"index": 0, "id": "a", "function": {"name": "color", "arguments": '{"rgb":'}},
        {"index": 1, "function": {"arguments": "2}"}},
        {"index": 0, "function": {"arguments": "[1,2,3]}"}},
    ]
    evs = [{"choices": [{"index": 0, "delta": {"tool_calls": [part]}}]} for part in parts]
    evs[-1]["choices"][0]["finish_reason"] = "tool_calls"

    choice = sse.assemble(evs)["choices"][0]

    assert choice["message"]["tool_calls"] == [
        {
            "id": "a",
            "type": "function",
            "function": {"name": "color", "arguments": '{"rgb":[1,2,3]}'},
        },
        {
            "id": "b",
            "type": "function",
            "function": {"name": "count", "arguments": '{"n":2}'},
        },
    ]
    assert choice["finish_reason"] == "tool_calls"

