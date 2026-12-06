"""JSON Schema validation for structured model output.

This is a practical subset of JSON Schema draft 2020-12. It has no third-party
dependency. Keywords that would change the result and are not implemented raise
:class:`SchemaDefinitionError` instead of being ignored. Annotation keywords
such as ``title`` and ``description`` are accepted and ignored.

Supported keywords: ``type``, ``enum``, ``const``, ``properties``,
``required``, ``additionalProperties``, ``minProperties``, ``maxProperties``,
``items``, ``prefixItems``, ``minItems``, ``maxItems``, ``uniqueItems``,
``minLength``, ``maxLength``, ``pattern``, ``format``, ``minimum``,
``maximum``, ``exclusiveMinimum``, ``exclusiveMaximum``, ``multipleOf``,
``anyOf``, ``oneOf``, ``allOf``, ``not``, ``$ref``, ``$defs``, and
``definitions``. Boolean schemas (``true`` / ``false``) are supported.
``exclusiveMinimum`` and ``exclusiveMaximum`` are numbers, as in draft 2020-12.

``format`` is enforced for ``date-time``, ``date``, ``time``, ``email``,
``uri``, and ``uuid``. ``date-time`` must include a timezone offset, as in
RFC 3339. Email checks are practical, not a full RFC parser.
Local ``$ref`` pointers (``#/...``) are resolved. External refs are rejected.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Optional, Sequence
from urllib.parse import urlparse

from agentcheck.errors import SchemaDefinitionError, SchemaError

_MAX_DEPTH = 64
_MAX_ISSUES = 20

_TYPES = {"object", "array", "string", "number", "integer", "boolean", "null"}
_FORMATS = {"date-time", "date", "time", "email", "uri", "uuid"}
_IGNORED = {
    "title",
    "description",
    "default",
    "examples",
    "deprecated",
    "$schema",
    "$id",
    "$comment",
    "readOnly",
    "writeOnly",
}
_KNOWN = _IGNORED | {
    "type",
    "enum",
    "const",
    "properties",
    "required",
    "additionalProperties",
    "minProperties",
    "maxProperties",
    "items",
    "prefixItems",
    "minItems",
    "maxItems",
    "uniqueItems",
    "minLength",
    "maxLength",
    "pattern",
    "format",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "anyOf",
    "oneOf",
    "allOf",
    "not",
    "$ref",
    "$defs",
    "definitions",
}
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_UUID = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)


@dataclass(frozen=True)
class SchemaIssue:
    """One reason a value failed validation."""

    path: str
    message: str

    def __str__(self) -> str:
        return f"{self.path}: {self.message}"


@dataclass
class ValidationResult:
    """Outcome of :func:`validate_output`.

    ``data`` is the parsed value when the input was JSON text or bytes, and the
    original value otherwise. It is present even when validation fails, unless
    the text was not JSON. The result is truthy when validation succeeded.
    """

    ok: bool
    issues: list[SchemaIssue]
    data: Any

    def __bool__(self) -> bool:
        return self.ok

    def format(self) -> str:
        """Return a multi-line message suitable for an assertion."""

        if self.ok:
            return "structured output matches the schema"
        lines = ["structured output failed schema validation:"]
        for issue in self.issues:
            lines.append(f"  {issue}")
        return "\n".join(lines)

    def raise_for_issues(self) -> Any:
        """Return the parsed data, or raise :class:`SchemaError`."""

        if not self.ok:
            raise SchemaError(self.format(), issues=self.issues)
        return self.data


class StructuredOutput:
    """Reusable check for one schema."""

    def __init__(self, schema: Mapping[str, Any] | bool) -> None:
        check_schema(schema)
        self.schema = schema

    def validate(self, data: Any) -> ValidationResult:
        """Validate ``data`` without raising."""

        return validate_output(data, self.schema, _checked=True)

    def check(self, data: Any) -> Any:
        """Return parsed data, or raise :class:`SchemaError`."""

        return self.validate(data).raise_for_issues()


def assert_valid(data: Any, schema: Mapping[str, Any] | bool) -> Any:
    """Raise :class:`SchemaError` unless ``data`` matches ``schema``.

    Returns the parsed value. JSON strings and UTF-8 bytes are decoded first.
    """

    return StructuredOutput(schema).check(data)


def validate_output(
    data: Any,
    schema: Mapping[str, Any] | bool,
    *,
    _checked: bool = False,
) -> ValidationResult:
    """Validate structured output against a JSON Schema subset.

    Strings and bytes are parsed as JSON. A JSON decode error is a validation
    failure, not an exception, so a model that returned prose is reported the
    same way as a model that returned the wrong fields.
    """

    if not _checked:
        check_schema(schema)
    if isinstance(data, (bytes, bytearray)):
        try:
            data = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            return ValidationResult(False, [SchemaIssue("$", f"invalid UTF-8: {exc.reason}")], None)
    parsed = data
    if isinstance(data, str):
        try:
            parsed = json.loads(data)
        except json.JSONDecodeError as exc:
            message = f"invalid JSON: {exc.msg} at line {exc.lineno} column {exc.colno}"
            return ValidationResult(False, [SchemaIssue("$", message)], None)
    issues: list[SchemaIssue] = []
    _validate(parsed, schema, schema, "$", issues, 0, ())
    return ValidationResult(not issues, issues, parsed)


def check_schema(schema: Any, *, _seen: Optional[set[int]] = None, _depth: int = 0) -> None:
    """Raise :class:`SchemaDefinitionError` if ``schema`` is not supported."""

    if schema is True or schema is False:
        return
    if not isinstance(schema, dict):
        raise SchemaDefinitionError("schema must be an object or a boolean")
    if _depth > _MAX_DEPTH:
        raise SchemaDefinitionError("schema nesting exceeds 64")
    seen = _seen if _seen is not None else set()
    marker = id(schema)
    if marker in seen:
        return
    seen.add(marker)
    unknown = sorted(set(schema) - _KNOWN)
    if unknown:
        raise SchemaDefinitionError(
            "unsupported schema keywords: " + ", ".join(unknown)
        )
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not types or any(item not in _TYPES for item in types) or any(not isinstance(item, str) for item in types):
            raise SchemaDefinitionError(f"type must be one of {sorted(_TYPES)}")
    if "enum" in schema and not isinstance(schema["enum"], list):
        raise SchemaDefinitionError("enum must be a list")
    if "required" in schema:
        required = schema["required"]
        if not isinstance(required, list) or any(not isinstance(item, str) for item in required):
            raise SchemaDefinitionError("required must be a list of strings")
    if "properties" in schema and not isinstance(schema["properties"], dict):
        raise SchemaDefinitionError("properties must be an object")
    _check_schema_or_bool(schema.get("additionalProperties"), "additionalProperties", seen, _depth)
    _check_int(schema, "minProperties")
    _check_int(schema, "maxProperties")
    _check_int(schema, "minItems")
    _check_int(schema, "maxItems")
    _check_int(schema, "minLength")
    _check_int(schema, "maxLength")
    if "uniqueItems" in schema and not isinstance(schema["uniqueItems"], bool):
        raise SchemaDefinitionError("uniqueItems must be a boolean")
    if "items" in schema:
        _check_schema_or_bool(schema["items"], "items", seen, _depth)
    if "prefixItems" in schema:
        prefix = schema["prefixItems"]
        if not isinstance(prefix, list):
            raise SchemaDefinitionError("prefixItems must be a list of schemas")
        for item in prefix:
            _check_schema_or_bool(item, "prefixItems", seen, _depth)
    if "pattern" in schema:
        if not isinstance(schema["pattern"], str):
            raise SchemaDefinitionError("pattern must be a string")
        try:
            re.compile(schema["pattern"])
        except re.error as exc:
            raise SchemaDefinitionError(f"pattern is not a valid regular expression: {exc}") from exc
    if "format" in schema:
        if schema["format"] not in _FORMATS:
            known = ", ".join(sorted(_FORMATS))
            raise SchemaDefinitionError(f"unsupported format {schema['format']!r}; known formats: {known}")
    for keyword in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"):
        if keyword in schema and not _is_number(schema[keyword]):
            raise SchemaDefinitionError(f"{keyword} must be a number")
    if "multipleOf" in schema and schema["multipleOf"] <= 0:
        raise SchemaDefinitionError("multipleOf must be greater than 0")
    for keyword in ("anyOf", "oneOf", "allOf"):
        if keyword in schema:
            branches = schema[keyword]
            if not isinstance(branches, list) or not branches:
                raise SchemaDefinitionError(f"{keyword} must be a non-empty list")
            for branch in branches:
                _check_schema_or_bool(branch, keyword, seen, _depth)
    if "not" in schema:
        _check_schema_or_bool(schema["not"], "not", seen, _depth)
    if "$ref" in schema and not isinstance(schema["$ref"], str):
        raise SchemaDefinitionError("$ref must be a string")
    for keyword in ("$defs", "definitions"):
        block = schema.get(keyword)
        if block is None:
            continue
        if not isinstance(block, dict):
            raise SchemaDefinitionError(f"{keyword} must be an object")
        for sub in block.values():
            _check_schema_or_bool(sub, keyword, seen, _depth)
    properties = schema.get("properties")
    if isinstance(properties, dict):
        for sub in properties.values():
            _check_schema_or_bool(sub, "properties", seen, _depth)


def _check_schema_or_bool(value: Any, keyword: str, seen: set[int], depth: int) -> None:
    if value is None:
        return
    if value is True or value is False or isinstance(value, dict):
        check_schema(value, _seen=seen, _depth=depth + 1)
        return
    raise SchemaDefinitionError(f"{keyword} must be a schema or a boolean")


def _check_int(schema: Mapping[str, Any], keyword: str) -> None:
    if keyword not in schema:
        return
    value = schema[keyword]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise SchemaDefinitionError(f"{keyword} must be an integer greater than or equal to 0")


def _validate(
    instance: Any,
    schema: Any,
    root: Any,
    path: str,
    issues: list[SchemaIssue],
    depth: int,
    ref_stack: tuple[str, ...],
) -> None:
    if len(issues) >= _MAX_ISSUES:
        return
    if depth > _MAX_DEPTH:
        _fail(issues, path, "schema nesting exceeds 64")
        return
    if schema is True:
        return
    if schema is False:
        _fail(issues, path, "value is not allowed")
        return
    if not isinstance(schema, dict):
        _fail(issues, path, "schema must be an object or a boolean")
        return
    if "$ref" in schema:
        ref = schema["$ref"]
        if ref in ref_stack:
            _fail(issues, path, f"circular $ref {ref}")
            return
        target = _resolve_ref(root, ref)
        if target is _EXTERNAL:
            _fail(issues, path, f"external $ref is not supported: {ref}")
            return
        if target is None:
            _fail(issues, path, f"unresolvable $ref: {ref}")
            return
        _validate(instance, target, root, path, issues, depth + 1, ref_stack + (ref,))
        rest = {key: value for key, value in schema.items() if key != "$ref"}
        if rest:
            _validate(instance, rest, root, path, issues, depth + 1, ref_stack)
        return

    for index, branch in enumerate(schema.get("allOf", [])):
        before = len(issues)
        _validate(instance, branch, root, path, issues, depth + 1, ref_stack)
        if len(issues) > before:
            issues[before] = SchemaIssue(issues[before].path, f"allOf[{index}]: {issues[before].message}")

    if "anyOf" in schema:
        _match_union(instance, schema["anyOf"], root, path, issues, depth, ref_stack, "anyOf", minimum=1)
    if "oneOf" in schema:
        _match_union(instance, schema["oneOf"], root, path, issues, depth, ref_stack, "oneOf", exact=1)
    if "not" in schema:
        child: list[SchemaIssue] = []
        _validate(instance, schema["not"], root, path, child, depth + 1, ref_stack)
        if not child:
            _fail(issues, path, "value must not match the schema in not")

    if "const" in schema and instance != schema["const"]:
        _fail(issues, path, f"expected const {_preview(schema['const'])}, got {_preview(instance)}")
    if "enum" in schema and not any(instance == option for option in schema["enum"]):
        _fail(issues, path, f"expected one of {_preview(schema['enum'])}, got {_preview(instance)}")

    if "type" in schema:
        expected = schema["type"]
        names = expected if isinstance(expected, list) else [expected]
        if not any(_type_matches(instance, name) for name in names):
            _fail(issues, path, f"expected type {_preview(expected)}, got {_typename(instance)}")
            _cap(issues)
            return

    if isinstance(instance, str):
        _validate_string(instance, schema, path, issues)
    if _is_number(instance):
        _validate_number(instance, schema, path, issues)
    if isinstance(instance, list):
        _validate_array(instance, schema, root, path, issues, depth, ref_stack)
    if isinstance(instance, dict):
        _validate_object(instance, schema, root, path, issues, depth, ref_stack)
    _cap(issues)


def _match_union(
    instance: Any,
    branches: Sequence[Any],
    root: Any,
    path: str,
    issues: list[SchemaIssue],
    depth: int,
    ref_stack: tuple[str, ...],
    keyword: str,
    *,
    minimum: int = 0,
    exact: Optional[int] = None,
) -> None:
    matched: list[int] = []
    previews: list[str] = []
    for index, branch in enumerate(branches):
        child: list[SchemaIssue] = []
        _validate(instance, branch, root, path, child, depth + 1, ref_stack)
        if child:
            previews.append(f"branch {index}: {child[0]}")
        else:
            matched.append(index)
    count = len(matched)
    if exact is not None and count != exact:
        if count == 0:
            detail = "; ".join(previews)
            _fail(issues, path, f"did not match {keyword} ({detail})")
        else:
            _fail(issues, path, f"matched {count} branches of {keyword} ({', '.join(map(str, matched))}), expected {exact}")
        return
    if count < minimum:
        detail = "; ".join(previews)
        _fail(issues, path, f"did not match {keyword} ({detail})")


def _validate_string(instance: str, schema: Mapping[str, Any], path: str, issues: list[SchemaIssue]) -> None:
    if "minLength" in schema and len(instance) < schema["minLength"]:
        _fail(issues, path, f"string is shorter than minLength {schema['minLength']}")
    if "maxLength" in schema and len(instance) > schema["maxLength"]:
        _fail(issues, path, f"string is longer than maxLength {schema['maxLength']}")
    if "pattern" in schema and re.search(schema["pattern"], instance) is None:
        _fail(issues, path, f"string does not match pattern {schema['pattern']!r}")
    if "format" in schema and not _format_ok(instance, schema["format"]):
        _fail(issues, path, f"string does not match format {schema['format']}")


def _validate_number(instance: float, schema: Mapping[str, Any], path: str, issues: list[SchemaIssue]) -> None:
    if "minimum" in schema and instance < schema["minimum"]:
        _fail(issues, path, f"number is less than minimum {schema['minimum']}")
    if "maximum" in schema and instance > schema["maximum"]:
        _fail(issues, path, f"number is greater than maximum {schema['maximum']}")
    if "exclusiveMinimum" in schema and instance <= schema["exclusiveMinimum"]:
        _fail(issues, path, f"number is not greater than exclusiveMinimum {schema['exclusiveMinimum']}")
    if "exclusiveMaximum" in schema and instance >= schema["exclusiveMaximum"]:
        _fail(issues, path, f"number is not less than exclusiveMaximum {schema['exclusiveMaximum']}")
    if "multipleOf" in schema and not _is_multiple(instance, schema["multipleOf"]):
        _fail(issues, path, f"number is not a multiple of {schema['multipleOf']}")


def _validate_array(
    instance: list[Any],
    schema: Mapping[str, Any],
    root: Any,
    path: str,
    issues: list[SchemaIssue],
    depth: int,
    ref_stack: tuple[str, ...],
) -> None:
    if "minItems" in schema and len(instance) < schema["minItems"]:
        _fail(issues, path, f"array has fewer than minItems {schema['minItems']}")
    if "maxItems" in schema and len(instance) > schema["maxItems"]:
        _fail(issues, path, f"array has more than maxItems {schema['maxItems']}")
    if schema.get("uniqueItems"):
        seen: set[str] = set()
        for item in instance:
            key = json.dumps(item, sort_keys=True, default=str)
            if key in seen:
                _fail(issues, path, "array items are not unique")
                break
            seen.add(key)
    prefix = schema.get("prefixItems", [])
    for index, item in enumerate(instance):
        item_path = f"{path}[{index}]"
        if index < len(prefix):
            _validate(item, prefix[index], root, item_path, issues, depth + 1, ref_stack)
        elif "items" in schema:
            _validate(item, schema["items"], root, item_path, issues, depth + 1, ref_stack)


def _validate_object(
    instance: dict[str, Any],
    schema: Mapping[str, Any],
    root: Any,
    path: str,
    issues: list[SchemaIssue],
    depth: int,
    ref_stack: tuple[str, ...],
) -> None:
    properties = schema.get("properties", {})
    required = schema.get("required", [])
    missing = [name for name in required if name not in instance]
    if missing:
        _fail(issues, path, "missing required properties: " + ", ".join(missing))
    if "minProperties" in schema and len(instance) < schema["minProperties"]:
        _fail(issues, path, f"object has fewer than minProperties {schema['minProperties']}")
    if "maxProperties" in schema and len(instance) > schema["maxProperties"]:
        _fail(issues, path, f"object has more than maxProperties {schema['maxProperties']}")
    additional = schema.get("additionalProperties", True)
    unexpected = []
    for key, value in instance.items():
        child_path = _child_path(path, key)
        if key in properties:
            _validate(value, properties[key], root, child_path, issues, depth + 1, ref_stack)
        elif additional is False:
            unexpected.append(key)
        elif additional is not True:
            _validate(value, additional, root, child_path, issues, depth + 1, ref_stack)
    if unexpected:
        _fail(issues, path, "unexpected properties: " + ", ".join(unexpected))


def _format_ok(value: str, fmt: str) -> bool:
    if fmt == "email":
        return _EMAIL.fullmatch(value) is not None
    if fmt == "uuid":
        if _UUID.fullmatch(value) is None:
            return False
        try:
            uuid.UUID(value)
        except ValueError:
            return False
        return True
    if fmt == "uri":
        parsed = urlparse(value)
        return bool(parsed.scheme) and bool(parsed.netloc)
    if fmt == "date-time":
        return _parse_datetime(value) is not None
    if fmt == "date":
        return _parse_date(value)
    if fmt == "time":
        return _parse_time(value)
    return False


def _parse_datetime(value: str) -> Optional[datetime]:
    text = value[:-1] + "+00:00" if value.endswith(("Z", "z")) else value
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(timezone.utc)


def _parse_date(value: str) -> bool:
    if "T" in value or len(value) != 10:
        return False
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        return False
    return True


def _parse_time(value: str) -> bool:
    text = value[:-1] + "+00:00" if value.endswith(("Z", "z")) else value
    # datetime.time.fromisoformat rejects offsets on 3.9 in some forms.
    # Validate the clock with a dummy date when an offset is present.
    if "+" in text[1:] or text.count("-") > 0 and ":" in text.split("-")[-1]:
        probe = "2000-01-01T" + text
        return _parse_datetime(probe) is not None
    try:
        datetime.strptime(text, "%H:%M:%S")
        return True
    except ValueError:
        try:
            datetime.strptime(text, "%H:%M:%S.%f")
            return True
        except ValueError:
            return False


def _is_multiple(value: float, multiple: float) -> bool:
    from decimal import Decimal

    try:
        quotient = Decimal(str(value)) / Decimal(str(multiple))
    except Exception:
        return False
    return quotient == quotient.to_integral_value()


def _resolve_ref(root: Any, ref: str) -> Any:
    if not isinstance(ref, str) or not ref.startswith("#"):
        return _EXTERNAL
    if ref == "#":
        return root
    if not ref.startswith("#/"):
        return None
    node = root
    for raw in ref[2:].split("/"):
        part = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(node, dict) and part in node:
            node = node[part]
        else:
            return None
    return node


class _External:
    pass


_EXTERNAL = _External()


def _type_matches(instance: Any, name: str) -> bool:
    if name == "object":
        return isinstance(instance, dict)
    if name == "array":
        return isinstance(instance, list)
    if name == "string":
        return isinstance(instance, str)
    if name == "boolean":
        return isinstance(instance, bool)
    if name == "null":
        return instance is None
    if name == "integer":
        return _is_integer(instance)
    if name == "number":
        return _is_number(instance)
    return False


def _is_integer(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if isinstance(value, int):
        return True
    return value.is_integer()


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _typename(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _child_path(path: str, key: str) -> str:
    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
        return f"{path}.{key}"
    escaped = key.replace("\\", "\\\\").replace('"', '\\"')
    return f'{path}["{escaped}"]'


def _preview(value: Any, limit: int = 80) -> str:
    try:
        text = json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        text = repr(value)
    if len(text) > limit:
        return text[:limit] + "...(truncated)"
    return text


def _fail(issues: list[SchemaIssue], path: str, message: str) -> None:
    if len(issues) < _MAX_ISSUES:
        issues.append(SchemaIssue(path, message))


def _cap(issues: list[SchemaIssue]) -> None:
    if len(issues) > _MAX_ISSUES:
        del issues[_MAX_ISSUES:]
    if len(issues) == _MAX_ISSUES and not issues[-1].message.startswith("stopped after"):
        # Keep the collected issues. Callers stop adding once the cap is hit.
        return
