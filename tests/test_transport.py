import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import transport


def test_user_and_system_split():
    system, rest = transport.split_system_messages(
        [
            {"role": "system", "content": "be terse"},
            {"role": "developer", "content": [{"type": "text", "text": "more rules"}]},
            {"role": "user", "content": "hello"},
        ]
    )
    assert system == "be terse\n\nmore rules"
    assert rest == [{"role": "user", "content": "hello"}]
    assert transport.to_wire_messages(rest, "m") == [
        {"role": "user", "content": [{"type": "text", "text": "hello"}]}
    ]


def test_assistant_tool_and_tool_result():
    messages = [
        {"role": "user", "content": "weather?"},
        {
            "role": "assistant",
            "content": "checking",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
        {"role": "tool", "tool_call_id": "call_1", "content": "22C"},
    ]
    wire = transport.to_wire_messages(messages, "deepseek/deepseek-v4-flash")
    assert wire[0] == {"role": "user", "content": [{"type": "text", "text": "weather?"}]}
    assert wire[1]["role"] == "assistant"
    assert {"type": "tool-call", "toolCallId": "call_1", "toolName": "get_weather",
            "input": {"city": "Paris"}} in wire[1]["content"]
    assert any(part["type"] == "reasoning" for part in wire[1]["content"])
    assert len(wire) == 3
    results = wire[2]["content"]
    assert [entry["toolCallId"] for entry in results] == ["call_1", "call_1"]
    assert all(entry["toolName"] == "get_weather" for entry in results)
    assert [entry["output"]["value"] for entry in results] == ["sunny", "22C"]


def test_non_reasoning_model_gets_no_placeholder():
    wire = transport.to_wire_messages(
        [
            {"role": "assistant", "content": "hi"},
        ],
        "gpt-4o-mini",
    )
    assert all(part["type"] != "reasoning" for part in wire[0]["content"])


def test_tools_openai_shape():
    assert transport.to_wire_tools(
        [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "weather",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
    ) == [
        {
            "name": "get_weather",
            "description": "weather",
            "input_schema": {"type": "object", "properties": {}},
        }
    ]


def test_image_part():
    wire = transport.to_wire_messages(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "look"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                ],
            }
        ],
        "m",
    )
    assert wire[0]["content"] == [
        {"type": "text", "text": "look"},
        {"type": "image", "image": "data:image/png;base64,AAAA", "mimeType": "image/png"},
    ]


def test_finish_reason_mapping():
    assert transport.map_finish_reason("tool-calls") == "tool_calls"
    assert transport.map_finish_reason("tool_calls") == "tool_calls"
    assert transport.map_finish_reason("max_tokens") == "length"
    assert transport.map_finish_reason("refusal") == "stop"
    assert transport.map_finish_reason("content_filter") == "stop"
    assert transport.map_finish_reason("something_new") == "stop"
    assert transport.map_finish_reason("error") == "error"


def test_sse_parser_accepts_prefixed_and_raw_lines():
    events = list(
        transport.iter_sse_events(
            [
                '{"type":"start"}',
                'data: {"type":"text-delta","text":"OK"}',
                "",
                "[DONE]",
                "not json",
            ]
        )
    )
    assert events == [{"type": "start"}, {"type": "text-delta", "text": "OK"}]


def test_usage_namespace():
    usage = transport.usage_namespace(
        {
            "inputTokens": 10,
            "outputTokens": 4,
            "totalTokens": 14,
            "inputTokenDetails": {"cacheReadTokens": 3},
            "outputTokenDetails": {"reasoningTokens": 2},
        }
    )
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (10, 4, 14)
    assert usage.prompt_tokens_details.cached_tokens == 3
    assert usage.completion_tokens_details.reasoning_tokens == 2


def test_provider_messages_reasoning_replay():
    wire = transport.provider_messages(
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "x", "reasoning": "think"},
        ],
        "deepseek/deepseek-v4-flash",
    )
    assert wire[1]["reasoning_content"] == "think"
    assert "reasoning" not in wire[1]
    assert "reasoning_details" not in wire[1]


def test_provider_messages_placeholder_when_missing():
    wire = transport.provider_messages(
        [{"role": "assistant", "content": None, "tool_calls": []}],
        "zai-org/GLM-5.3",
    )
    assert wire[0]["reasoning_content"] == transport.PLACEHOLDER_REASONING


def test_openai_usage_namespace():
    usage = transport.openai_usage_namespace(
        {
            "prompt_tokens": 10,
            "completion_tokens": 4,
            "total_tokens": 14,
            "prompt_tokens_details": {"cached_tokens": 3},
            "completion_tokens_details": {"reasoning_tokens": 2},
        }
    )
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (10, 4, 14)
    assert usage.prompt_tokens_details.cached_tokens == 3
    assert usage.completion_tokens_details.reasoning_tokens == 2


def test_openai_tools_passthrough():
    tool = {"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}
    assert transport.openai_tools([tool]) == [tool]
