#!/usr/bin/env python3
"""Record a weather-agent run and check behavior, schema, and cost.

The agent itself is a stand-in. AgentCheck stores the events you pass in.
It does not call a model.
"""

from agentcheck import Session, StructuredOutput, expect

WEATHER = {
    "type": "object",
    "additionalProperties": False,
    "required": ["city", "temp_f", "conditions"],
    "properties": {
        "city": {"type": "string"},
        "temp_f": {"type": "number"},
        "conditions": {"type": "string", "enum": ["sunny", "cloudy", "rain", "snow"]},
    },
}


def main() -> None:
    session = Session("weather-agent")
    session.user("What's the weather in Boston?")
    session.tool_call("get_weather", {"city": "Boston"}, call_id="call_1")
    session.tool_result(
        "get_weather",
        {"temp_f": 42, "conditions": "cloudy"},
        call_id="call_1",
    )
    output = {"city": "Boston", "temp_f": 42, "conditions": "cloudy"}
    session.assistant("Boston is cloudy and 42 F.")
    session.model(
        model="gpt-4o-mini",
        content="Boston is cloudy and 42 F.",
        prompt_tokens=80,
        completion_tokens=24,
        latency_ms=412,
        finish_reason="stop",
    )
    session.api_call(
        method="POST",
        url="https://api.openai.com/v1/chat/completions",
        status=200,
        elapsed_ms=412,
        request_headers={"Authorization": "Bearer sk-test-secret"},
        request_body={"model": "gpt-4o-mini"},
        response_body={"usage": {"prompt_tokens": 80, "completion_tokens": 24}},
    )
    session.succeed()

    parsed = StructuredOutput(WEATHER).check(output)
    expect(session).tool("get_weather").called_once().called_with(city="Boston")
    expect(session).tools_resolved()
    expect(session).no_tool_errors()
    expect(session).final_message("assistant").contains("42")
    expect(session).succeeded()
    expect(session).finish_reason("stop")

    report = session.report()
    assert parsed["city"] == "Boston"
    assert session.api.exchanges[0].request_headers["Authorization"] == "***"
    assert "Status: succeeded" in report
    assert "get_weather: 1" in report
    assert "cost: $0.000026" in report
    assert "80 prompt + 24 completion = 104" in report
    print(report, end="")
    print("quickstart passed")


if __name__ == "__main__":
    main()
