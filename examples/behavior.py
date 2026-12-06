#!/usr/bin/env python3
"""Tool-call assertions, including a repeated-call failure and a passing run."""

from agentcheck import AgentTrace, ToolAssertionError, expect


def main() -> None:
    looping = AgentTrace("search-loop")
    looping.tool_call("search_flights", {"destination": "NYC"})
    looping.tool_call("search_flights", {"destination": "NYC"})
    try:
        expect(looping).no_repeated_calls()
    except ToolAssertionError as exc:
        print(exc)
    else:
        raise SystemExit("expected the repeated search to fail")

    trace = AgentTrace("flight-agent")
    trace.message("user", "Book a flight to NYC")
    trace.tool_call("search_flights", {"destination": "NYC", "cabin": "economy"}, call_id="call_search")
    trace.tool_result("search_flights", {"flight_id": "AA100"}, call_id="call_search")
    trace.tool_call("book_flight", '{"flight_id": "AA100"}', call_id="call_book")
    trace.tool_result("book_flight", {"confirmation": "ABC123"}, call_id="call_book")
    trace.message("assistant", "Booked AA100. Confirmation ABC123.")
    trace.succeed()

    expect(trace).tool_sequence(["search_flights", "book_flight"])
    expect(trace).tool_subsequence(["search_flights", "book_flight"])
    expect(trace).only_tools(["search_flights", "book_flight"])
    expect(trace).used_tools(["book_flight"])
    expect(trace).tool("book_flight").called_once().called_with_exact({"flight_id": "AA100"})
    expect(trace).tool("search_flights").called_with(destination="NYC")
    expect(trace).tool("delete_reservation").not_called()
    expect(trace).tools_resolved()
    expect(trace).no_tool_errors()
    expect(trace).final_message("assistant").matches(r"ABC\d+")
    expect(trace).succeeded()
    expect(trace).signature(
        {
            "status": "succeeded",
            "tools": [
                {"name": "search_flights", "arguments": {"destination": "NYC", "cabin": "economy"}},
                {"name": "book_flight", "arguments": {"flight_id": "AA100"}},
            ],
            "assistant": "Booked AA100. Confirmation ABC123.",
        }
    )
    print("behavior example passed")


if __name__ == "__main__":
    main()
