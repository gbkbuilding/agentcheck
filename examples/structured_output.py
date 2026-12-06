#!/usr/bin/env python3
"""Validate model output against a JSON Schema subset."""

from agentcheck import SchemaError, assert_valid, validate_output

SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["city", "temp_f"],
    "$defs": {
        "city": {"type": "string", "minLength": 1},
    },
    "properties": {
        "city": {"$ref": "#/$defs/city"},
        "temp_f": {"type": "number"},
    },
}


def main() -> None:
    parsed = assert_valid('{"city": "Paris", "temp_f": 18.5}', SCHEMA)
    assert parsed == {"city": "Paris", "temp_f": 18.5}

    result = validate_output('{"city": "", "temp_c": 12}', SCHEMA)
    assert not result
    print(result.format())

    try:
        assert_valid("not json", SCHEMA)
    except SchemaError as exc:
        print(exc)
    else:
        raise SystemExit("expected invalid JSON to fail")
    print("structured output example passed")


if __name__ == "__main__":
    main()
