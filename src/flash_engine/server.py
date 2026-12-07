"""OpenAI-compatible HTTP/SSE server for throttlelm (drop-in for opencode).

Endpoints:
- GET  /health
- GET  /v1/models              (includes `"state": "ready"` matching mlx-serve probes)
- POST /v1/chat/completions    (SSE streaming + `stream_options.include_usage` +
                                `prompt_tokens_details.cached_tokens`, non-streaming,
                                `reasoning_content`, Hermes XML `tool_calls`)
- GET  /v1/cache/stats         (RAM + SSD prefix cache counters)
- POST /v1/cache/flush_ram     (spill RAM prefix cache to SSD & clear RAM for testing)
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import signal
import sys
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import mlx.core as mx

from flash_engine import EngineFlags, __version__
from flash_engine.loader import load_flash_v31_model
from flash_engine.parsers import (
    StreamingStopFilter,
    StreamingThinkSplitter,
    apply_stop_strings,
    build_response_format_instruction,
    extract_tool_calls,
    inject_system_instruction,
    is_json_response_format,
    split_think_block,
    validate_json_response,
)
from flash_engine import vision_input
from flash_engine.scheduler import GenerationRequest, InferenceScheduler, StreamEvent
from flash_engine.tokenizer import ChatTokenizer


class EngineRuntime:
    """Holds the loaded model, tokenizer, and running InferenceScheduler.

    Supports two-phase startup so the HTTP server can bind immediately and answer
    `/health` with 503 (`state="loading"`) while the 48-layer model loads.
    """

    def __init__(
        self,
        model: Any = None,
        tokenizer: Any = None,
        scheduler: InferenceScheduler | None = None,
        *,
        model_id: str = "Flash-V31-map",
        context_length: int = 32768,
        ready: bool | None = None,
    ):
        self._lock = threading.Lock()
        self.model = model
        self.tokenizer = tokenizer
        self.scheduler = scheduler
        self.model_id = model_id
        self.context_length = int(context_length)
        self.started_at = int(time.time())
        self.load_error: str | None = None
        if ready is None:
            self.ready = (
                model is not None and tokenizer is not None and scheduler is not None
            )
        else:
            self.ready = bool(ready)

    @property
    def state(self) -> str:
        with self._lock:
            if self.load_error is not None:
                return "error"
            return "ready" if self.ready else "loading"

    def set_ready(
        self, model: Any, tokenizer: Any, scheduler: InferenceScheduler
    ) -> None:
        with self._lock:
            self.model = model
            self.tokenizer = tokenizer
            self.scheduler = scheduler
            self.load_error = None
            self.ready = True

    def set_error(self, error: str) -> None:
        with self._lock:
            self.load_error = error
            self.ready = False


def _build_handler(runtime: EngineRuntime) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Concise server logs (never print request bodies or secrets)
            sys.stderr.write(f"[http] {self.command} {self.path} -> {args[1] if len(args) > 1 else ''}\n")

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            self.close_connection = True
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(body.decode("utf-8"))

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            state = runtime.state
            if path == "/health":
                if state == "ready":
                    self._send_json(HTTPStatus.OK, {"status": "ok", "state": "ready"})
                elif state == "loading":
                    self._send_json(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        {"status": "loading", "state": "loading"},
                    )
                else:
                    self._send_json(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        {
                            "status": "error",
                            "state": "error",
                            "error": runtime.load_error or "Model load failed",
                        },
                    )
                return
            if path == "/v1/models":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": runtime.model_id,
                                "object": "model",
                                "created": runtime.started_at,
                                "owned_by": "throttlelm",
                                "context_length": runtime.context_length,
                                "max_model_len": runtime.context_length,
                                "state": state,
                                "input_modalities": (
                                    ["text", "image"]
                                    if (runtime.scheduler and getattr(runtime.scheduler.model, "has_vision", False))
                                    else ["text"]
                                ),
                                "capabilities": (
                                    ["tools", "vision"]
                                    if (runtime.scheduler and getattr(runtime.scheduler.model, "has_vision", False))
                                    else ["tools"]
                                ),
                            }
                        ],
                    },
                )
                return
            if path == "/v1/cache/stats":
                if state != "ready" or runtime.scheduler is None:
                    self._send_json(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        {"error": f"Server not ready (state={state})", "state": state},
                    )
                    return
                stats = (
                    runtime.scheduler.prefix_cache.stats()
                    if runtime.scheduler.prefix_cache is not None
                    else {"enabled": False}
                )
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "version": __version__,
                        "flags": runtime.scheduler.flags.as_dict(),
                        "prefix_cache": stats,
                        "decode_steps": runtime.scheduler.total_decode_steps,
                        "batched_decode_steps": runtime.scheduler.total_batched_decode_steps,
                        "prefill_chunks": runtime.scheduler.total_prefill_chunks,
                        "mtp_total_drafts": runtime.scheduler.mtp_total_drafts,
                        "mtp_total_accepted": runtime.scheduler.mtp_total_accepted,
                        "mtp_depth_counts": {str(k): v for k, v in sorted(runtime.scheduler.mtp_depth_counts.items())},
                        "mtp_accept_rate": round(
                            runtime.scheduler.mtp_total_accepted / runtime.scheduler.mtp_total_drafts, 4
                        )
                        if runtime.scheduler.mtp_total_drafts > 0
                        else None,
                        "pld_total_hits": runtime.scheduler.pld_total_hits,
                        "pld_total_drafts": runtime.scheduler.pld_total_drafts,
                        "pld_total_accepted": runtime.scheduler.pld_total_accepted,
                        "pld_accept_rate": round(
                            runtime.scheduler.pld_total_accepted / runtime.scheduler.pld_total_drafts, 4
                        )
                        if runtime.scheduler.pld_total_drafts > 0
                        else None,
                        "mlx_active_gb": round(mx.get_active_memory() / (1 << 30), 3)
                        if mx.metal.is_available()
                        else 0.0,
                        "mlx_peak_gb": round(mx.get_peak_memory() / (1 << 30), 3)
                        if mx.metal.is_available()
                        else 0.0,
                    },
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {path}"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            state = runtime.state
            if path == "/v1/cache/flush_ram":
                if state != "ready" or runtime.scheduler is None:
                    self._send_json(
                        HTTPStatus.SERVICE_UNAVAILABLE,
                        {"error": f"Server not ready (state={state})", "state": state},
                    )
                    return
                n = 0
                if runtime.scheduler.prefix_cache is not None:
                    n = runtime.scheduler.prefix_cache.flush_ram_to_ssd()
                self._send_json(HTTPStatus.OK, {"flushed_items": n})
                return
            if path != "/v1/chat/completions":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown path: {path}"})
                return
            if state != "ready" or runtime.scheduler is None or runtime.tokenizer is None:
                self._send_json(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    {
                        "error": {
                            "message": f"Model is {state}",
                            "type": "service_unavailable",
                            "code": "model_not_ready",
                        }
                    },
                )
                return

            try:
                body = self._read_json()
            except Exception as e:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {e}"})
                return

            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                self._send_json(
                    HTTPStatus.BAD_REQUEST, {"error": "messages must be a non-empty list"}
                )
                return

            raw_tools = body.get("tools")
            tools: list[dict[str, Any]] | None = (
                raw_tools if isinstance(raw_tools, list) and raw_tools else None
            )
            tool_choice = body.get("tool_choice")
            stream = bool(body.get("stream", False))
            raw_stream_opts = body.get("stream_options")
            stream_opts = raw_stream_opts if isinstance(raw_stream_opts, dict) else {}
            include_usage = bool(stream_opts.get("include_usage", False))

            max_tokens = body.get("max_completion_tokens")
            if max_tokens is None:
                max_tokens = body.get("max_tokens")
            if max_tokens is None:
                max_tokens = 512
            max_tokens = max(1, int(max_tokens))

            raw_temp = body.get("temperature")
            temperature = float(0.0 if raw_temp is None else raw_temp)
            raw_top_p = body.get("top_p")
            top_p = float(1.0 if raw_top_p is None else raw_top_p)
            raw_top_k = body.get("top_k")
            top_k = int(0 if raw_top_k is None else raw_top_k)

            raw_ctk = body.get("chat_template_kwargs")
            ctk = raw_ctk if isinstance(raw_ctk, dict) else {}
            default_thinking = os.environ.get("FE_DEFAULT_THINKING", "0").strip().lower() not in (
                "0",
                "false",
                "no",
                "off",
                "",
            )
            raw_enable_thinking = body.get("enable_thinking")
            if raw_enable_thinking is None:
                raw_enable_thinking = ctk.get("enable_thinking")
            enable_thinking = (
                default_thinking
                if raw_enable_thinking is None
                else bool(raw_enable_thinking)
            )
            reasoning_effort = body.get("reasoning_effort")
            if reasoning_effort is None:
                reasoning_effort = ctk.get("reasoning_effort")
            raw_preserve = ctk.get("preserve_thinking")
            preserve_thinking = True if raw_preserve is None else bool(raw_preserve)

            stop_strs: list[str] = []
            raw_stop = body.get("stop")
            if isinstance(raw_stop, str) and raw_stop:
                stop_strs = [raw_stop]
            elif isinstance(raw_stop, list):
                stop_strs = [str(s) for s in raw_stop if isinstance(s, str) and s]

            raw_rf = body.get("response_format")
            if raw_rf is not None and not isinstance(raw_rf, dict):
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "response_format must be an object"},
                )
                return
            response_format: dict[str, Any] | None = raw_rf

            effective_messages = list(messages)
            effective_tools = tools
            if tool_choice == "none":
                effective_tools = None
            elif tool_choice == "required" and effective_tools:
                effective_messages = inject_system_instruction(
                    effective_messages,
                    "You MUST call at least one of the available functions using the <tool_call> format.",
                )
            elif isinstance(tool_choice, dict) and effective_tools:
                tc_fn = tool_choice.get("function")
                tc_name = tc_fn.get("name") if isinstance(tc_fn, dict) else None
                if isinstance(tc_name, str) and tc_name.strip():
                    effective_messages = inject_system_instruction(
                        effective_messages,
                        f"You MUST call the function '{tc_name.strip()}' using the <tool_call> format.",
                    )

            rf_instruction = build_response_format_instruction(response_format)
            if rf_instruction:
                effective_messages = inject_system_instruction(
                    effective_messages, rf_instruction
                )

            images = []
            try:
                if vision_input.has_images(effective_messages):
                    if not (runtime.scheduler and runtime.scheduler.model.has_vision):
                        self._send_json(
                            HTTPStatus.BAD_REQUEST,
                            {"error": "images_not_supported",
                             "message": "This Flash build is not serving the vision tower."},
                        )
                        return
                    effective_messages, images = vision_input.extract_images(effective_messages)
            except vision_input.ImageInputError as e:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "bad_image", "message": str(e)})
                return

            try:
                prompt_text, opened_think = runtime.tokenizer.render_chat(
                    effective_messages,
                    tools=effective_tools,
                    enable_thinking=bool(enable_thinking),
                    reasoning_effort=reasoning_effort,
                    preserve_thinking=bool(preserve_thinking),
                    add_generation_prompt=True,
                )
                prompt_tokens = runtime.tokenizer.encode(prompt_text)
                pixel_values = None
                if images:
                    prompt_tokens, pixel_values = vision_input.expand_image_tokens(
                        prompt_tokens, images,
                        image_token_id=int(getattr(runtime.scheduler.model.config, "image_token_id", 248056) or 248056),
                    )
            except Exception as e:
                self._send_json(
                    HTTPStatus.BAD_REQUEST, {"error": f"Chat template/tokenize error: {e}"}
                )
                return

            req_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
            extra_cps: set[int] = set()
            sys_end = runtime.tokenizer.find_system_end_token_pos(prompt_text, prompt_tokens)
            if sys_end is not None:
                bs = runtime.scheduler.flags.block_size
                aligned_sys = (sys_end // bs) * bs
                if aligned_sys > 0:
                    extra_cps.add(aligned_sys)

            req = GenerationRequest(
                request_id=req_id,
                prompt_tokens=prompt_tokens,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                stop_token_ids=set(runtime.tokenizer.eos_token_ids),
                extra_checkpoint_positions=extra_cps,
                pixel_values=pixel_values,
                has_images=bool(images),
            )
            runtime.scheduler.submit(req)

            if stream:
                self._handle_stream(
                    req,
                    opened_think=opened_think,
                    tools=effective_tools,
                    include_usage=include_usage,
                    stop_strs=stop_strs,
                    response_format=response_format,
                    effective_messages=effective_messages,
                )
            else:
                self._handle_non_stream(
                    req,
                    opened_think=opened_think,
                    tools=effective_tools,
                    stop_strs=stop_strs,
                    response_format=response_format,
                    effective_messages=effective_messages,
                )

        def _run_json_repair_once(
            self,
            *,
            base_req: GenerationRequest,
            effective_messages: list[dict[str, Any]],
            bad_output: str,
            err: str | None,
            response_format: dict[str, Any],
            stop_strs: list[str],
        ) -> tuple[str, int]:
            """Retry once with a concise repair prompt when structured JSON output is invalid."""
            assert runtime.tokenizer is not None and runtime.scheduler is not None
            repair_msgs = list(effective_messages) + [
                {"role": "assistant", "content": bad_output},
                {
                    "role": "user",
                    "content": (
                        f"Your previous output was not valid JSON ({err or 'invalid format'}). "
                        "Return ONLY valid raw JSON matching the required format/schema, "
                        "with NO markdown code fences and NO extra text."
                    ),
                },
            ]
            try:
                p_txt, r_opened_think = runtime.tokenizer.render_chat(
                    repair_msgs,
                    tools=None,
                    enable_thinking=False,
                    reasoning_effort=None,
                    preserve_thinking=False,
                    add_generation_prompt=True,
                )
                p_toks = runtime.tokenizer.encode(p_txt)
            except Exception:
                return bad_output, 0

            repair_req = GenerationRequest(
                request_id=f"{base_req.request_id}-repair",
                prompt_tokens=p_toks,
                max_tokens=base_req.max_tokens,
                temperature=0.0,
                top_p=1.0,
                top_k=0,
                stop_token_ids=set(runtime.tokenizer.eos_token_ids),
            )
            runtime.scheduler.submit(repair_req)
            rep_ids: list[int] = []
            while True:
                ev = repair_req.events.get()
                if ev.error:
                    return bad_output, len(rep_ids)
                if ev.token_id is not None:
                    rep_ids.append(ev.token_id)
                if ev.finish_reason is not None:
                    break
            raw_rep = runtime.tokenizer.decode(rep_ids, skip_special_tokens=False)
            for st in stop_strs:
                idx = raw_rep.find(st)
                if idx != -1:
                    raw_rep = raw_rep[:idx]
            _, vis_rep = split_think_block(raw_rep, opened_by_template=r_opened_think)
            ok2, cleaned2, _ = validate_json_response(vis_rep, response_format)
            if ok2 or cleaned2:
                return cleaned2, len(rep_ids)
            return bad_output, len(rep_ids)

        def _handle_non_stream(
            self,
            req: GenerationRequest,
            *,
            opened_think: bool,
            tools: list[dict[str, Any]] | None,
            stop_strs: list[str],
            response_format: dict[str, Any] | None = None,
            effective_messages: list[dict[str, Any]] | None = None,
        ) -> None:
            tok_ids: list[int] = []
            final_ev: StreamEvent | None = None
            while True:
                ev = req.events.get()
                if ev.error:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": ev.error})
                    return
                if ev.token_id is not None:
                    tok_ids.append(ev.token_id)
                if ev.finish_reason is not None:
                    final_ev = ev
                    break

            raw_text = runtime.tokenizer.decode(tok_ids, skip_special_tokens=False)
            raw_text, hit_stop_str = apply_stop_strings(raw_text, stop_strs)
            reasoning, visible = split_think_block(
                raw_text, opened_by_template=opened_think
            )
            if tools:
                clean_content, tool_calls = extract_tool_calls(visible, tools=tools)
            else:
                clean_content, tool_calls = visible, []

            extra_completion_tokens = 0
            if is_json_response_format(response_format) and not tool_calls:
                assert response_format is not None
                ok, cleaned, err = validate_json_response(clean_content, response_format)
                if ok:
                    clean_content = cleaned
                else:
                    repaired, extra_ct = self._run_json_repair_once(
                        base_req=req,
                        effective_messages=effective_messages or [],
                        bad_output=clean_content,
                        err=err,
                        response_format=response_format,
                        stop_strs=stop_strs,
                    )
                    extra_completion_tokens = extra_ct
                    clean_content = repaired or cleaned

            finish_reason = "stop" if hit_stop_str else (final_ev.finish_reason if final_ev else "stop")
            if tool_calls:
                finish_reason = "tool_calls"

            msg: dict[str, Any] = {
                "role": "assistant",
                "content": clean_content if (clean_content or not tool_calls) else None,
            }
            if reasoning:
                msg["reasoning_content"] = reasoning
                msg["reasoning"] = reasoning
            if tool_calls:
                msg["tool_calls"] = tool_calls

            pt = final_ev.prompt_tokens if final_ev else len(req.prompt_tokens)
            ct = (final_ev.completion_tokens if final_ev else len(tok_ids)) + extra_completion_tokens
            usage = {
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "total_tokens": pt + ct,
                "prompt_tokens_details": {
                    "cached_tokens": final_ev.cached_tokens if final_ev else req.cached_tokens
                },
            }
            self._send_json(
                HTTPStatus.OK,
                {
                    "id": req.request_id,
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": runtime.model_id,
                    "choices": [
                        {"index": 0, "message": msg, "finish_reason": finish_reason}
                    ],
                    "usage": usage,
                },
            )

        def _send_sse(self, payload: dict[str, Any] | str) -> None:
            if isinstance(payload, str):
                chunk = f"data: {payload}\n\n".encode("utf-8")
            else:
                chunk = f"data: {json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}\n\n".encode("utf-8")
            self.wfile.write(chunk)
            self.wfile.flush()

        def _handle_stream(
            self,
            req: GenerationRequest,
            *,
            opened_think: bool,
            tools: list[dict[str, Any]] | None,
            include_usage: bool,
            stop_strs: list[str],
            response_format: dict[str, Any] | None = None,
            effective_messages: list[dict[str, Any]] | None = None,
        ) -> None:
            self.close_connection = True
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            created = int(time.time())
            splitter = StreamingThinkSplitter(opened_by_template=opened_think)
            stop_filter = StreamingStopFilter(stop_strs)
            tok_ids: list[int] = []
            # O(1) incremental sliding-window detokenizer (replaces O(N^2) full-sequence decode)
            win_start = 0
            prev_win_decoded = ""
            # Buffer visible text once `<tool_call>` or `<function=` appears (including split-token prefixes!)
            in_tool_buf = False
            tool_pending = ""
            visible_buf = ""
            json_mode = is_json_response_format(response_format)
            json_buf = ""
            extra_completion_tokens = 0
            hit_stop_str = False
            sent_role = False
            final_ev: StreamEvent | None = None
            _TOOL_PREFIXES = ("<tool_call>", "<function=")

            def _emit_delta(delta: dict[str, Any], finish: str | None = None) -> None:
                nonlocal sent_role
                if not sent_role and delta:
                    delta = {"role": "assistant", **delta}
                    sent_role = True
                self._send_sse(
                    {
                        "id": req.request_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": runtime.model_id,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                    }
                )

            def _route_visible(c_delta: str) -> None:
                nonlocal in_tool_buf, tool_pending, visible_buf, json_buf
                if not c_delta:
                    return
                if tools:
                    if in_tool_buf:
                        visible_buf += c_delta
                        return
                    tool_pending += c_delta
                    if "<tool_call" in tool_pending or "<function=" in tool_pending:
                        in_tool_buf = True
                        visible_buf += tool_pending
                        tool_pending = ""
                        return
                    lt = tool_pending.rfind("<")
                    if lt != -1:
                        tail = tool_pending[lt:]
                        if any(p.startswith(tail) for p in _TOOL_PREFIXES):
                            head = tool_pending[:lt]
                            tool_pending = tail
                            if head:
                                if json_mode:
                                    json_buf += head
                                else:
                                    _emit_delta({"content": head})
                            return
                    emit_now = tool_pending
                    tool_pending = ""
                    if emit_now:
                        if json_mode:
                            json_buf += emit_now
                        else:
                            _emit_delta({"content": emit_now})
                elif json_mode:
                    json_buf += c_delta
                else:
                    _emit_delta({"content": c_delta})

            try:
                while True:
                    ev = req.events.get()
                    if ev.error:
                        self._send_sse({"error": ev.error})
                        return
                    if ev.token_id is not None:
                        tok_ids.append(ev.token_id)
                        win_dec = runtime.tokenizer.decode(
                            tok_ids[win_start:], skip_special_tokens=False
                        )
                        if win_dec.endswith("\ufffd"):
                            piece = ""
                        else:
                            piece = win_dec[len(prev_win_decoded) :]
                            prev_win_decoded = win_dec
                            # Advance window anchor every 16 clean tokens to stay O(1)
                            if len(tok_ids) - win_start >= 16:
                                win_start = len(tok_ids)
                                prev_win_decoded = ""
                        if piece:
                            safe_piece, stopped_now = stop_filter.feed(piece)
                            if safe_piece:
                                r_delta, c_delta = splitter.feed(safe_piece)
                                if r_delta:
                                    _emit_delta(
                                        {"reasoning_content": r_delta, "reasoning": r_delta}
                                    )
                                if c_delta:
                                    _route_visible(c_delta)
                            if stopped_now:
                                hit_stop_str = True
                                req.cancelled = True
                                if runtime.scheduler is not None:
                                    runtime.scheduler._wake_event.set()
                                break
                    if ev.finish_reason is not None:
                        final_ev = ev
                        break

                # Flush any buffered stop-filter / think-splitter / tool-prefix tail
                tail_stop = stop_filter.flush()
                if tail_stop:
                    r_t, c_t = splitter.feed(tail_stop)
                    if r_t:
                        _emit_delta({"reasoning_content": r_t, "reasoning": r_t})
                    if c_t:
                        _route_visible(c_t)

                r_rem, c_rem = splitter.flush()
                if r_rem:
                    _emit_delta({"reasoning_content": r_rem, "reasoning": r_rem})
                if c_rem:
                    _route_visible(c_rem)
                if tool_pending:
                    if in_tool_buf:
                        visible_buf += tool_pending
                    elif json_mode:
                        json_buf += tool_pending
                    else:
                        _emit_delta({"content": tool_pending})
                    tool_pending = ""

                finish_reason = "stop" if hit_stop_str else (final_ev.finish_reason if final_ev else "stop")
                if json_mode and not in_tool_buf:
                    assert response_format is not None
                    ok, cleaned, err = validate_json_response(json_buf, response_format)
                    if ok:
                        out_json = cleaned
                    else:
                        repaired, extra_ct = self._run_json_repair_once(
                            base_req=req,
                            effective_messages=effective_messages or [],
                            bad_output=json_buf,
                            err=err,
                            response_format=response_format,
                            stop_strs=stop_strs,
                        )
                        extra_completion_tokens = extra_ct
                        out_json = repaired or cleaned
                    if out_json:
                        _emit_delta({"content": out_json})

                if in_tool_buf and visible_buf:
                    clean_c, tool_calls = extract_tool_calls(visible_buf, tools=tools)
                    if clean_c:
                        _emit_delta({"content": clean_c})
                    if tool_calls:
                        finish_reason = "tool_calls"
                        for idx, tc in enumerate(tool_calls):
                            _emit_delta(
                                {
                                    "tool_calls": [
                                        {
                                            "index": idx,
                                            "id": tc["id"],
                                            "type": "function",
                                            "function": tc["function"],
                                        }
                                    ]
                                }
                            )

                _emit_delta({}, finish=finish_reason)

                if include_usage:
                    pt = final_ev.prompt_tokens if final_ev else len(req.prompt_tokens)
                    ct = (
                        final_ev.completion_tokens if final_ev else len(tok_ids)
                    ) + extra_completion_tokens
                    cached = final_ev.cached_tokens if final_ev else req.cached_tokens
                    self._send_sse(
                        {
                            "id": req.request_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": runtime.model_id,
                            "choices": [],
                            "usage": {
                                "prompt_tokens": pt,
                                "completion_tokens": ct,
                                "total_tokens": pt + ct,
                                "prompt_tokens_details": {"cached_tokens": cached},
                            },
                        }
                    )
                self._send_sse("[DONE]")
            except (BrokenPipeError, ConnectionResetError, OSError):
                req.cancelled = True
                if runtime.scheduler is not None:
                    runtime.scheduler._wake_event.set()

    return Handler


def create_http_server(
    runtime: EngineRuntime, *, host: str = "127.0.0.1", port: int = 11300
) -> ThreadingHTTPServer:
    ThreadingHTTPServer.allow_reuse_address = True
    handler = _build_handler(runtime)
    return ThreadingHTTPServer((host, port), handler)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="throttlelm OpenAI-compatible inference server")
    ap.add_argument(
        "--model",
        default=os.environ.get("FE_MODEL_DIR"),
        help="Path to the (read-only) Flash-V31-map model directory; defaults to $FE_MODEL_DIR",
    )
    ap.add_argument("--model-id", default="Flash-V31-map")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=11300)
    ap.add_argument(
        "--context-length",
        type=int,
        default=int(os.environ.get("FE_CONTEXT_LENGTH", "32768")),
    )
    args = ap.parse_args(argv)
    if not args.model:
        ap.error("--model (or FE_MODEL_DIR) is required")

    flags = EngineFlags.from_env()
    print(f"[server] starting throttlelm v{__version__} flags={flags.as_dict()}", flush=True)

    runtime = EngineRuntime(
        model_id=args.model_id,
        context_length=args.context_length,
        ready=False,
    )
    httpd = create_http_server(runtime, host=args.host, port=args.port)
    shutdown_event = threading.Event()

    def _shutdown(signum: int, _frame: Any) -> None:
        if not shutdown_event.is_set():
            print(f"[server] signal {signum}, shutting down...", flush=True)
            shutdown_event.set()
            threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    def _load_worker() -> None:
        try:
            t0 = time.perf_counter()
            tokenizer = ChatTokenizer(args.model)
            if shutdown_event.is_set():
                return
            model = load_flash_v31_model(args.model, flags=flags)
            if shutdown_event.is_set():
                return
            scheduler = InferenceScheduler(model, flags=flags, model_fp=args.model_id)
            scheduler.start()
            runtime.set_ready(model, tokenizer, scheduler)
            dt = time.perf_counter() - t0
            print(
                f"[server] model ready in {dt:.1f}s on http://{args.host}:{args.port} "
                f"(id={args.model_id}, ctx={args.context_length}, state=ready)",
                flush=True,
            )
        except Exception as exc:
            runtime.set_error(str(exc))
            print(f"[server] model load failed: {exc}", file=sys.stderr, flush=True)
            # Self-heal: a transient failure (e.g. memory preflight right after boot) must not
            # leave the live engine answering "Model is error" forever. Exit so launchd
            # (KeepAlive, ThrottleInterval 30s) restarts it and retries the load.
            if os.environ.get("FE_EXIT_ON_LOAD_FAIL", "1") == "1" and not shutdown_event.is_set():
                print("[server] exiting in 20s so the supervisor retries the load", file=sys.stderr, flush=True)
                shutdown_event.wait(20)
                if not shutdown_event.is_set():
                    os.kill(os.getpid(), signal.SIGTERM)

    loader_thread = threading.Thread(
        target=_load_worker, name="flash-engine-loader", daemon=True
    )
    loader_thread.start()

    print(
        f"[server] listening on http://{args.host}:{args.port} (state=loading)",
        flush=True,
    )
    try:
        httpd.serve_forever()
    finally:
        shutdown_event.set()
        if runtime.scheduler is not None:
            runtime.scheduler.stop()
        httpd.server_close()
        print("[server] shutdown complete", flush=True)


if __name__ == "__main__":
    main()
