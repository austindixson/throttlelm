"""Reasoning (<think>) splitter and Qwen3.8 Hermes XML tool-call parser.

Matches live mlx-serve (`src/host/chat/reasoning/split.zig` and `tools/hermes.zig`):
- Because `chat_template.jinja` ends with `<|im_start|>assistant\n<think>\n` when
  thinking is enabled (`opened_by_template=True`), model output starts inside
  thinking without emitting `<think>`.
- If `</think>` appears, text before it (trimmed of `\n `) is `reasoning_content`
  and text after it (leading `\n ` trimmed) is `content`.
- If `</think>` never appears and `opened_by_template=True`, ALL output is
  `reasoning_content` and `content=""` (never leaks truncated thoughts).
- Hermes XML tool calls strip AT MOST ONE leading `\r\n`/`\n` and AT MOST ONE
  trailing `\r\n`/`\n` from parameter values — never stripping spaces/tabs.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from typing import Any


def split_think_block(
    text: str, *, opened_by_template: bool = True
) -> tuple[str, str]:
    """Return `(reasoning_content, visible_content)` matching mlx-serve splitThinkBlock."""
    close_tag = "</think>"
    open_tag = "<think>"

    if close_tag in text:
        idx = text.find(close_tag)
        before = text[:idx]
        if before.startswith(open_tag):
            before = before[len(open_tag) :]
        reasoning = before.strip(" \n\r")
        after = text[idx + len(close_tag) :].lstrip(" \n\r")
        return reasoning, after

    if opened_by_template:
        body = text[len(open_tag) :] if text.startswith(open_tag) else text
        return body.strip(" \n\r"), ""

    if open_tag in text:
        idx = text.find(open_tag)
        return text[idx + len(open_tag) :].strip(" \n\r"), text[:idx].rstrip()

    return "", text


class StreamingThinkSplitter:
    """Incremental streaming splitter for `<think>...</think>` deltas."""

    CLOSE_TAG = "</think>"
    OPEN_TAG = "<think>"

    def __init__(self, *, opened_by_template: bool = True):
        self.in_think = opened_by_template
        self.saw_close = False
        self._buf = ""
        self._lstrip_content = opened_by_template

    def feed(self, piece: str) -> tuple[str, str]:
        """Feed a newly decoded text chunk; return `(reasoning_delta, content_delta)`."""
        if not piece:
            return "", ""
        if not self.in_think:
            if self._lstrip_content:
                piece = piece.lstrip(" \n\r")
                if piece:
                    self._lstrip_content = False
            return "", piece

        self._buf += piece
        close_idx = self._buf.find(self.CLOSE_TAG)
        if close_idx != -1:
            r_part = self._buf[:close_idx]
            c_part = self._buf[close_idx + len(self.CLOSE_TAG) :]
            self._buf = ""
            self.in_think = False
            self.saw_close = True
            c_part = c_part.lstrip(" \n\r")
            self._lstrip_content = len(c_part) == 0
            return r_part, c_part

        # Hold back up to len(CLOSE_TAG)-1 chars in case `</think>` spans chunks
        keep = len(self.CLOSE_TAG) - 1
        if len(self._buf) > keep:
            emit = self._buf[:-keep]
            self._buf = self._buf[-keep:]
            return emit, ""
        return "", ""

    def flush(self) -> tuple[str, str]:
        if not self._buf:
            return "", ""
        rem = self._buf
        self._buf = ""
        if self.in_think:
            return rem, ""
        return "", rem


class StreamingStopFilter:
    """Incremental stop-sequence filter holding back at most `max_stop_len - 1` chars."""

    def __init__(self, stop_strs: list[str] | None = None):
        self.stop_strs = [s for s in (stop_strs or []) if s]
        self._max_keep = max((len(s) - 1 for s in self.stop_strs), default=0)
        self._buf = ""
        self.stopped = False

    def feed(self, piece: str) -> tuple[str, bool]:
        """Feed `piece`; return `(safe_to_emit, hit_stop)`."""
        if self.stopped:
            return "", True
        if not self.stop_strs:
            return piece, False
        if not piece:
            return "", False
        self._buf += piece
        earliest: int | None = None
        for st in self.stop_strs:
            idx = self._buf.find(st)
            if idx != -1 and (earliest is None or idx < earliest):
                earliest = idx
        if earliest is not None:
            emit = self._buf[:earliest]
            self._buf = ""
            self.stopped = True
            return emit, True
        if self._max_keep == 0:
            emit = self._buf
            self._buf = ""
            return emit, False
        if len(self._buf) > self._max_keep:
            emit = self._buf[: -self._max_keep]
            self._buf = self._buf[-self._max_keep :]
            return emit, False
        return "", False

    def flush(self) -> str:
        if self.stopped or not self._buf:
            self._buf = ""
            return ""
        rem = self._buf
        self._buf = ""
        return rem


def apply_stop_strings(text: str, stop_strs: list[str] | None) -> tuple[str, bool]:
    """Truncate `text` at the earliest stop sequence match; return `(text, matched)`."""
    if not stop_strs:
        return text, False
    earliest: int | None = None
    for st in stop_strs:
        if not st:
            continue
        idx = text.find(st)
        if idx != -1 and (earliest is None or idx < earliest):
            earliest = idx
    if earliest is not None:
        return text[:earliest], True
    return text, False


def _strip_one_edge_newline(val: str) -> str:
    """Strip at most ONE leading CRLF/LF and at most ONE trailing CRLF/LF (preserve spaces/tabs!)."""
    if val.startswith("\r\n"):
        val = val[2:]
    elif val.startswith("\n"):
        val = val[1:]
    if val.endswith("\r\n"):
        val = val[:-2]
    elif val.endswith("\n"):
        val = val[:-1]
    return val


def _coerce_param_value(raw_val: str, schema: dict[str, Any] | None = None) -> Any:
    val = _strip_one_edge_newline(raw_val)
    expected_type = (schema or {}).get("type")
    if isinstance(expected_type, list):
        non_null = [t for t in expected_type if t != "null"]
        expected_type = non_null[0] if non_null else None

    if expected_type == "string":
        return val

    stripped = val.strip()
    if expected_type == "integer":
        try:
            return int(stripped)
        except ValueError:
            pass
    elif expected_type == "number":
        try:
            return float(stripped)
        except ValueError:
            pass
    elif expected_type == "boolean":
        if stripped.lower() == "true":
            return True
        if stripped.lower() == "false":
            return False
    elif expected_type in ("array", "object"):
        try:
            return json.loads(stripped)
        except Exception:
            pass

    # Fallback JSON scalar / container parsing (matches hermes.zig)
    if stripped in ("true", "false", "null"):
        return json.loads(stripped)
    if stripped and (stripped[0] in "{[" or stripped[0] in "-0123456789"):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, (int, float, list, dict)):
                return parsed
        except Exception:
            pass
    return val


def _tool_param_schemas(tools: list[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not tools:
        return out
    for t in tools:
        fn = t.get("function", t) if isinstance(t, dict) else None
        if not isinstance(fn, dict):
            continue
        name = fn.get("name")
        params = fn.get("parameters", {})
        if isinstance(name, str) and isinstance(params, dict):
            props = params.get("properties", {})
            if isinstance(props, dict):
                out[name] = props
    return out


def _parse_hermes_function_block(
    block: str, param_schemas: dict[str, dict[str, Any]]
) -> dict[str, Any] | None:
    m_fn = re.search(r"<function=([^>\s]+)>", block)
    if not m_fn:
        return None
    fn_name = m_fn.group(1).strip()
    body = block[m_fn.end() :]
    end_fn = body.rfind("</function>")
    if end_fn != -1:
        body = body[:end_fn]

    props = param_schemas.get(fn_name, {})
    args: dict[str, Any] = {}
    param_starts = list(re.finditer(r"<parameter=([^>\s]+)>", body))
    for i, pm in enumerate(param_starts):
        pname = pm.group(1).strip()
        if pname in args:
            # First occurrence wins (matches hermes.zig)
            continue
        seg_start = pm.end()
        seg_end = param_starts[i + 1].start() if (i + 1) < len(param_starts) else len(body)
        segment = body[seg_start:seg_end]
        close_idx = segment.rfind("</parameter>")
        raw_val = segment[:close_idx] if close_idx != -1 else segment
        args[pname] = _coerce_param_value(raw_val, props.get(pname))

    return {
        "id": f"call_{uuid.uuid4().hex[:24]}",
        "type": "function",
        "function": {
            "name": fn_name,
            "arguments": json.dumps(args, ensure_ascii=False),
        },
    }


def extract_tool_calls(
    content: str, tools: list[dict[str, Any]] | None = None
) -> tuple[str, list[dict[str, Any]]]:
    """Parse Qwen3.8 Hermes XML `<tool_call>` blocks (and JSON fallback) from visible content.

    Returns `(clean_content, tool_calls)`.
    """
    if "<tool_call>" not in content and "<function=" not in content:
        return content, []

    param_schemas = _tool_param_schemas(tools)
    calls: list[dict[str, Any]] = []

    # Locate top-level `<tool_call>` openings while ignoring `</tool_call>` inside `<parameter=...>`
    first_tc = content.find("<tool_call>")
    if first_tc == -1:
        # Bare `<function=...>...</function>` fallback
        first_fn = content.find("<function=")
        prefix = content[:first_fn].rstrip()
        call = _parse_hermes_function_block(content[first_fn:], param_schemas)
        if call:
            calls.append(call)
            return prefix, calls
        return content, []

    prefix = content[:first_tc].rstrip()
    pos = first_tc
    n = len(content)
    while pos < n:
        start = content.find("<tool_call>", pos)
        if start == -1:
            break
        inner_start = start + len("<tool_call>")
        # Find closing `</tool_call>` that is NOT inside an unclosed `<parameter=...>`
        search_pos = inner_start
        close_pos = -1
        while True:
            cand = content.find("</tool_call>", search_pos)
            if cand == -1:
                break
            chunk = content[inner_start:cand]
            # Count parameter opens vs closes before candidate
            if chunk.count("<parameter=") <= chunk.count("</parameter>"):
                close_pos = cand
                break
            search_pos = cand + len("</tool_call>")
        if close_pos == -1:
            inner = content[inner_start:]
            pos = n
        else:
            inner = content[inner_start:close_pos]
            pos = close_pos + len("</tool_call>")

        inner_s = inner.strip()
        if "<function=" in inner_s:
            call = _parse_hermes_function_block(inner_s, param_schemas)
            if call:
                calls.append(call)
        elif inner_s.startswith("{"):
            # JSON fallback: {"name": "...", "arguments": {...}}
            try:
                obj = json.loads(inner_s)
                if isinstance(obj, dict) and "name" in obj:
                    raw_args = obj.get("arguments", {})
                    args_str = (
                        raw_args
                        if isinstance(raw_args, str)
                        else json.dumps(raw_args, ensure_ascii=False)
                    )
                    calls.append(
                        {
                            "id": f"call_{uuid.uuid4().hex[:24]}",
                            "type": "function",
                            "function": {"name": str(obj["name"]), "arguments": args_str},
                        }
                    )
            except Exception:
                pass

    if not calls:
        return content, []
    return prefix, calls


# ---------------------------------------------------------------------------
# OpenAI response_format (json_object / json_schema) helpers
# ---------------------------------------------------------------------------


def is_json_response_format(response_format: Any) -> bool:
    if not isinstance(response_format, dict):
        return False
    return response_format.get("type") in ("json_object", "json_schema")


def build_response_format_instruction(response_format: dict[str, Any] | None) -> str | None:
    """Build a concise system instruction enforcing OpenAI `response_format`."""
    if not is_json_response_format(response_format):
        return None
    assert isinstance(response_format, dict)
    rf_type = response_format.get("type")
    if rf_type == "json_object":
        return (
            "You MUST respond with a single valid JSON object only. "
            "Do NOT wrap the response in markdown code fences (no ```json or ```) "
            "and do NOT include any prose before or after the JSON object."
        )
    js = response_format.get("json_schema")
    if not isinstance(js, dict):
        js = {}
    name = str(js.get("name") or "response")
    strict = bool(js.get("strict", False))
    schema = js.get("schema")
    strict_note = " (strict)" if strict else ""
    parts = [
        f"You MUST respond with a single valid JSON value conforming to the JSON Schema '{name}'{strict_note}.",
        "Output ONLY raw JSON with NO markdown code fences (no ```json or ```) and NO extra text.",
    ]
    if isinstance(schema, dict) and schema:
        schema_str = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
        parts.append(f"JSON Schema: {schema_str}")
    return "\n".join(parts)


def inject_system_instruction(
    messages: list[dict[str, Any]], instruction: str
) -> list[dict[str, Any]]:
    """Return a shallow copy of `messages` with `instruction` merged into the leading system prompt."""
    if not instruction:
        return list(messages)
    out = [dict(m) for m in messages]
    if out and out[0].get("role") in ("system", "developer"):
        m0 = dict(out[0])
        c = m0.get("content")
        if isinstance(c, list):
            parts = list(c)
            parts.append({"type": "text", "text": f"\n\n{instruction}"})
            m0["content"] = parts
        elif isinstance(c, str) and c.strip():
            m0["content"] = f"{c.rstrip()}\n\n{instruction}"
        else:
            m0["content"] = instruction
        out[0] = m0
    else:
        out.insert(0, {"role": "system", "content": instruction})
    return out


def _extract_balanced_json(text: str) -> str | None:
    """Extract the first balanced top-level `{...}` or `[...]` block that parses as JSON."""
    for i, ch in enumerate(text):
        if ch not in "{[":
            continue
        open_ch = ch
        close_ch = "}" if ch == "{" else "]"
        depth = 0
        in_str = False
        esc = False
        for j in range(i, len(text)):
            c = text[j]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            else:
                if c == '"':
                    in_str = True
                elif c == open_ch:
                    depth += 1
                elif c == close_ch:
                    depth -= 1
                    if depth == 0:
                        cand = text[i : j + 1]
                        try:
                            json.loads(cand)
                            return cand
                        except Exception:
                            break
    return None


def strip_code_fences(text: str) -> str:
    """Strip markdown ``` / ```json code fences (and minimal surrounding wrapper) from JSON output."""
    s = text.strip()
    if not s:
        return s
    # Match fenced block anywhere if output is wrapped in ```[lang]\n...\n```
    m = re.search(r"```(?:[a-zA-Z0-9_-]+)?\s*\n(.*?)```", s, flags=re.DOTALL)
    if m:
        s = m.group(1).strip()
    elif s.startswith("```"):
        # Unclosed leading fence fallback
        first_nl = s.find("\n")
        if first_nl != -1:
            s = s[first_nl + 1 :].strip()
        if s.endswith("```"):
            s = s[:-3].strip()
    try:
        json.loads(s)
        return s
    except Exception:
        extracted = _extract_balanced_json(s)
        return extracted if extracted is not None else s


def _matches_json_type(val: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(val, dict)
    if expected == "array":
        return isinstance(val, list)
    if expected == "string":
        return isinstance(val, str)
    if expected == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if expected == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if expected == "boolean":
        return isinstance(val, bool)
    if expected == "null":
        return val is None
    return True


def _validate_schema_value(
    val: Any, schema: dict[str, Any], path: str = "$"
) -> str | None:
    if not isinstance(schema, dict):
        return None
    if "anyOf" in schema and isinstance(schema["anyOf"], list):
        errs = [_validate_schema_value(val, sub, path) for sub in schema["anyOf"]]
        if any(e is None for e in errs):
            return None
        return f"{path}: did not match anyOf ({errs[0]})"
    if "oneOf" in schema and isinstance(schema["oneOf"], list):
        ok_count = sum(
            1 for sub in schema["oneOf"] if _validate_schema_value(val, sub, path) is None
        )
        if ok_count != 1:
            return f"{path}: expected exactly one matching oneOf branch, got {ok_count}"
        return None
    if "const" in schema and val != schema["const"]:
        return f"{path}: expected constant {schema['const']!r}"
    if "enum" in schema and isinstance(schema["enum"], list):
        if val not in schema["enum"]:
            return f"{path}: value {val!r} not in enum {schema['enum']!r}"
    expected_type = schema.get("type")
    if isinstance(expected_type, str):
        if not _matches_json_type(val, expected_type):
            return f"{path}: expected type {expected_type}, got {type(val).__name__}"
    elif isinstance(expected_type, list):
        if not any(_matches_json_type(val, t) for t in expected_type if isinstance(t, str)):
            return f"{path}: expected one of types {expected_type}, got {type(val).__name__}"

    if isinstance(val, dict):
        req_keys = schema.get("required")
        if isinstance(req_keys, list):
            for k in req_keys:
                if k not in val:
                    return f"{path}: missing required property '{k}'"
        props = schema.get("properties")
        if isinstance(props, dict):
            if schema.get("additionalProperties") is False:
                extra = [k for k in val.keys() if k not in props]
                if extra:
                    return f"{path}: unexpected additional properties {extra!r}"
            for k, prop_schema in props.items():
                if k in val and isinstance(prop_schema, dict):
                    err = _validate_schema_value(val[k], prop_schema, f"{path}.{k}")
                    if err is not None:
                        return err
    elif isinstance(val, list):
        min_items = schema.get("minItems")
        max_items = schema.get("maxItems")
        if isinstance(min_items, int) and len(val) < min_items:
            return f"{path}: array shorter than minItems={min_items}"
        if isinstance(max_items, int) and len(val) > max_items:
            return f"{path}: array longer than maxItems={max_items}"
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(val):
                err = _validate_schema_value(item, item_schema, f"{path}[{idx}]")
                if err is not None:
                    return err
    return None


def validate_json_response(
    text: str, response_format: dict[str, Any] | None
) -> tuple[bool, str, str | None]:
    """Strip code fences and validate JSON (and schema when `json_schema`).

    Returns `(is_valid, cleaned_text, error_message)`.
    """
    cleaned = strip_code_fences(text)
    if not is_json_response_format(response_format):
        return True, cleaned, None
    assert isinstance(response_format, dict)
    try:
        parsed = json.loads(cleaned)
    except Exception as exc:
        return False, cleaned, f"JSON parse error: {exc}"

    rf_type = response_format.get("type")
    if rf_type == "json_object":
        if not isinstance(parsed, dict):
            return False, cleaned, "Expected top-level JSON object"
        return True, cleaned, None

    if rf_type == "json_schema":
        js = response_format.get("json_schema")
        schema = js.get("schema") if isinstance(js, dict) else None
        if isinstance(schema, dict):
            err = _validate_schema_value(parsed, schema)
            if err is not None:
                return False, cleaned, err
    return True, cleaned, None
