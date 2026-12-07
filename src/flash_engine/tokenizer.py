"""Fast Rust `tokenizers` wrapper + exact Jinja2 `chat_template.jinja` renderer."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from jinja2 import BaseLoader
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer


def _raise_exception(message: str) -> None:
    raise ValueError(message)


def _tojson_filter(value: Any, *args: Any, **kwargs: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(", ", ": "))


def _resolve_qwen38_effort(
    effort: str | None, enable_thinking: bool, default_effort: str = "low"
) -> str:
    if not enable_thinking:
        return "low"
    if not effort:
        return default_effort
    e = str(effort).strip().lower()
    if e == "medium":
        return "medium"
    if e in ("low", "minimal", "none"):
        return "low"
    return "xhigh"


class ChatTokenizer:
    """Fast BPE tokenizer + Qwen3.8 chat_template.jinja renderer."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        default_reasoning_effort: str | None = None,
    ):
        self.model_dir = Path(model_dir)
        tok_path = self.model_dir / "tokenizer.json"
        self.tokenizer = Tokenizer.from_file(str(tok_path))
        self.default_reasoning_effort = default_reasoning_effort or os.environ.get(
            "FE_DEFAULT_REASONING_EFFORT", "low"
        )

        # Load stop token IDs from generation_config.json / tokenizer_config.json
        self.eos_token_ids: set[int] = {248046, 248044}
        gen_cfg_path = self.model_dir / "generation_config.json"
        if gen_cfg_path.exists():
            gc = json.loads(gen_cfg_path.read_text(encoding="utf-8"))
            e = gc.get("eos_token_id")
            if isinstance(e, list):
                self.eos_token_ids = {int(x) for x in e}
            elif isinstance(e, int):
                self.eos_token_ids = {int(e)}

        # Load chat_template.jinja (or fallback to tokenizer_config.json)
        tpl_path = self.model_dir / "chat_template.jinja"
        if tpl_path.exists():
            tpl_src = tpl_path.read_text(encoding="utf-8")
        else:
            tc = json.loads((self.model_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
            tpl_src = tc["chat_template"]

        env = ImmutableSandboxedEnvironment(
            loader=BaseLoader(),
            trim_blocks=False,
            lstrip_blocks=False,
        )
        env.globals["raise_exception"] = _raise_exception
        env.filters["tojson"] = _tojson_filter
        env.filters["items"] = lambda d: list(d.items()) if isinstance(d, dict) else []
        self._template = env.from_string(tpl_src)

    def render_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        enable_thinking: bool = True,
        reasoning_effort: str | None = None,
        preserve_thinking: bool = True,
        add_generation_prompt: bool = True,
    ) -> tuple[str, bool]:
        """Render messages via `chat_template.jinja`.

        Returns `(prompt_text, opened_think_by_template)`.
        """
        # Normalize message dicts so OpenAI client variants work cleanly in Jinja:
        # - `role == "developer"` mapped to `"system"`
        # - Multiple `system` messages merged into a single leading `system` message
        # - `content` as list of parts (`[{"type": "text", "text": "..."}]`) normalized safely
        # - `role == "tool"` dict content JSON-serialized if needed
        # - `assistant.reasoning` alias copied to `reasoning_content`
        # - `tool_calls[].function.arguments` JSON string parsed to dict for Jinja `|items`
        system_chunks: list[str] = []
        non_system_msgs: list[dict[str, Any]] = []

        def _extract_text_parts(content: Any) -> str:
            if content is None:
                return ""
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                out_parts: list[str] = []
                for item in content:
                    if isinstance(item, str):
                        out_parts.append(item)
                    elif isinstance(item, dict) and "text" in item:
                        out_parts.append(str(item.get("text") or ""))
                return "".join(out_parts)
            return json.dumps(content, ensure_ascii=False)

        for m in messages:
            nm = dict(m)
            role = nm.get("role")
            if role == "developer":
                role = "system"
                nm["role"] = "system"

            if role == "system":
                txt = _extract_text_parts(nm.get("content"))
                if txt.strip():
                    system_chunks.append(txt.strip())
                continue

            # Normalize list-of-parts content (keep image/video dicts intact for template)
            c = nm.get("content")
            if isinstance(c, list):
                norm_parts: list[dict[str, Any]] = []
                for item in c:
                    if isinstance(item, str):
                        norm_parts.append({"type": "text", "text": item})
                    elif isinstance(item, dict):
                        it = dict(item)
                        if "text" in it and it["text"] is None:
                            it["text"] = ""
                        norm_parts.append(it)
                nm["content"] = norm_parts
            elif role == "tool" and c is not None and not isinstance(c, str):
                nm["content"] = json.dumps(c, ensure_ascii=False)

            if role == "assistant":
                if nm.get("reasoning_content") is None and isinstance(nm.get("reasoning"), str):
                    nm["reasoning_content"] = nm["reasoning"]

            # OpenAI allows tool_calls[].function.arguments as JSON string; template iterates |items
            if nm.get("tool_calls"):
                norm_tcs = []
                for tc in nm["tool_calls"]:
                    tc_copy = dict(tc)
                    fn = tc_copy.get("function")
                    if isinstance(fn, dict):
                        fn_copy = dict(fn)
                        args = fn_copy.get("arguments")
                        if isinstance(args, str) and args.strip():
                            try:
                                fn_copy["arguments"] = json.loads(args)
                            except Exception:
                                pass
                        tc_copy["function"] = fn_copy
                    norm_tcs.append(tc_copy)
                nm["tool_calls"] = norm_tcs
            non_system_msgs.append(nm)

        norm_msgs: list[dict[str, Any]] = []
        if system_chunks:
            norm_msgs.append({"role": "system", "content": "\n\n".join(system_chunks)})
        norm_msgs.extend(non_system_msgs)

        resolved_effort = _resolve_qwen38_effort(
            reasoning_effort, enable_thinking, self.default_reasoning_effort
        )
        prompt = self._template.render(
            messages=norm_msgs,
            tools=tools,
            enable_thinking=enable_thinking,
            reasoning_effort=resolved_effort,
            preserve_thinking=preserve_thinking,
            add_generation_prompt=add_generation_prompt,
            add_vision_id=False,
        )
        opened_think = prompt.endswith("<think>\n")
        return prompt, opened_think

    def encode(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def decode(self, token_ids: list[int], *, skip_special_tokens: bool = False) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)

    def find_system_end_token_pos(
        self, prompt_text: str, prompt_tokens: list[int]
    ) -> int | None:
        """Locate token boundary right after the system block (`<|im_end|>\n`) if present."""
        if not prompt_text.startswith("<|im_start|>system\n"):
            return None
        marker = "<|im_end|>\n"
        idx = prompt_text.find(marker)
        if idx == -1:
            return None
        sys_prefix = prompt_text[: idx + len(marker)]
        sys_toks = self.encode(sys_prefix)
        if len(sys_toks) < len(prompt_tokens) and prompt_tokens[: len(sys_toks)] == sys_toks:
            return len(sys_toks)
        return None
