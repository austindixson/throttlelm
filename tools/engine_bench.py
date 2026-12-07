#!/usr/bin/env python3
"""engine_bench.py - multi-bot benchmark harness same style as the earlier two-bot script.

Runs:
- 2-bot shared-prefix (cold + warm) and unique-prefix (cold + warm)
- 4-bot shared-prefix (cold + warm) and unique-prefix (cold + warm)
- Decode throughput: solo, 2-bot concurrent, 4-bot concurrent (max_tokens=128)
- S7: short foreground turn arriving during another bot's cold 18k prefill
- SSD tier test: flush RAM cache -> SSD warm repeat
Not a formal benchmark. Port via env CONC_PORT (e.g. 11300).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request

PORT = os.environ.get("CONC_PORT", "11300")
MODEL = "Flash-V31-map"
WORDS = (
    "alpha river stone market quiet engine garden winter signal paper window forest copper violet harbor "
    "lantern pocket thunder meadow ribbon canvas anchor bridge candle desert falcon glacier hollow island jungle "
    "kettle ladder mirror needle orchard pepper quartz rocket saddle timber umbrella valley whistle yonder zephyr "
    "amber basil cedar dune ember fjord grove heron ivory juniper kelp lotus maple nectar opal prism quill raven "
    "sable tulip umber velvet willow xenon yarrow zinc"
).split()
TPW = [1.0]


def gen(seed: int, ntok: int) -> str:
    r = random.Random(seed)
    n = int(ntok / TPW[0])
    return " ".join(r.choice(WORDS) + " " + r.choice(WORDS) for _ in range(max(1, n // 2)))


def calibrate() -> None:
    t = gen(777, 1500)
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": t}],
        "max_tokens": 1,
        "temperature": 0,
        "stream": False,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        json.dumps(body).encode(),
        {"content-type": "application/json"},
    )
    r = json.load(urllib.request.urlopen(req, timeout=180))
    pt = r["usage"]["prompt_tokens"]
    words = len(t.split())
    TPW[0] = pt / words
    print(
        json.dumps(
            {
                "step": "calibrate",
                "prompt_tokens": pt,
                "words": words,
                "tok_per_word": round(TPW[0], 3),
            }
        ),
        flush=True,
    )


def build_msg(bot: str, total: int, shared: int, seed: int) -> list[dict[str, str]]:
    sh = gen(seed, shared) if shared else ""
    own = f"BOT-{bot} unique notes: " + gen(abs(hash(bot)) % 100000 + seed, max(64, total - shared))
    sys_txt = (sh + "\n\n" + own) if shared else own
    return [
        {"role": "system", "content": sys_txt},
        {"role": "user", "content": "Reply with exactly: PONG"},
    ]


def call(messages: list[dict[str, str]], *, max_tokens: int = 8, out: list | None = None, tag: str = "") -> dict:
    body = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    t0 = time.time()
    ttft = None
    usage = None
    text = ""
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        json.dumps(body).encode(),
        {"content-type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        for line in resp:
            s = line.decode("utf-8").strip()
            if not s.startswith("data:") or s.endswith("[DONE]"):
                continue
            d = json.loads(s[5:])
            if d.get("usage"):
                usage = d["usage"]
            for c in d.get("choices", []):
                dl = c.get("delta", {})
                piece = (dl.get("content") or "") + (dl.get("reasoning_content") or "")
                if piece:
                    if ttft is None:
                        ttft = time.time() - t0
                    text += piece
    tot = time.time() - t0
    ct = (usage or {}).get("completion_tokens") or 0
    dec_dt = max(0.01, tot - (ttft or tot))
    r = {
        "tag": tag,
        "ttft_s": round(ttft or tot, 2),
        "total_s": round(tot, 2),
        "tok_s": round(ct / dec_dt, 1) if ct > 1 else None,
        "text": text[:60],
        "prompt_tokens": (usage or {}).get("prompt_tokens"),
        "completion_tokens": ct,
        "cached_tokens": ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens"),
        "t0": t0,
    }
    if out is not None:
        out.append(r)
    return r


def run_group(name: str, jobs: list[tuple[str, list[dict[str, str]]]], *, max_tokens: int = 8) -> list[dict]:
    out: list[dict] = []
    ths = [
        threading.Thread(target=call, args=(m,), kwargs={"max_tokens": max_tokens, "out": out, "tag": t})
        for t, m in jobs
    ]
    g0 = time.time()
    for t in ths:
        t.start()
        time.sleep(0.05)
    for t in ths:
        t.join()
    wall = round(time.time() - g0, 2)
    agg_toks = sum(r["completion_tokens"] or 0 for r in out)
    # Aggregate decode tok/s across group from earliest first-token to group completion
    min_ttft = min(r["ttft_s"] for r in out)
    agg_dec_s = max(0.01, wall - min_ttft)
    agg_tok_s = round(agg_toks / agg_dec_s, 1) if max_tokens > 16 else None
    for r in sorted(out, key=lambda x: x["tag"]):
        r["start_delay_s"] = round(r.pop("t0") - g0, 2)
        print(
            json.dumps(dict(step=name, wall_s=wall, agg_tok_s=agg_tok_s, **r)),
            flush=True,
        )
    return out


def fetch_cache_stats(label: str) -> None:
    try:
        d = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/cache/stats", timeout=10))
        print(json.dumps({"step": f"stats_{label}", **d}), flush=True)
    except Exception:
        pass


def flush_ram_cache() -> None:
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/cache/flush_ram", b"{}", method="POST")
    d = json.load(urllib.request.urlopen(req, timeout=60))
    print(json.dumps({"step": "flush_ram_to_ssd", **d}), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=18000)
    ap.add_argument("--shared", type=int, default=15000)
    ap.add_argument("--decode-tokens", type=int, default=128)
    ap.add_argument("--salt", type=int, default=10)
    ap.add_argument(
        "--steps",
        default="D1,D2,D4,B2_SHARED,B2_UNIQ,B4_SHARED,B4_UNIQ,S7,SSD",
    )
    args = ap.parse_args()
    steps = set(args.steps.split(","))
    N, SH, salt = args.tokens, args.shared, args.salt * 1000
    calibrate()

    def story(topic: str) -> list[dict[str, str]]:
        return [{"role": "user", "content": f"Write a detailed story about {topic}. Keep writing."}]

    def code_edit_prompt() -> list[dict[str, str]]:
        src_code = (
            "from dataclasses import dataclass\n"
            "from typing import Optional\n\n"
            "@dataclass\n"
            "class CacheMetrics:\n"
            "    ram_block_hits: int = 0\n"
            "    ssd_block_hits: int = 0\n"
            "    ram_checkpoint_hits: int = 0\n"
            "    ssd_checkpoint_hits: int = 0\n"
            "    decode_steps: int = 0\n"
            "    prefill_chunks: int = 0\n\n"
            "class MetricsAggregator:\n"
            "    def __init__(self) -> None:\n"
            "        self.records: list[CacheMetrics] = []\n\n"
            "    def add_record(self, rec: CacheMetrics) -> None:\n"
            "        self.records.append(rec)\n\n"
            "    def summarize(self) -> dict[str, int]:\n"
            "        total_ram_block_hits = sum(r.ram_block_hits for r in self.records)\n"
            "        total_ssd_block_hits = sum(r.ssd_block_hits for r in self.records)\n"
            "        total_ram_checkpoint_hits = sum(r.ram_checkpoint_hits for r in self.records)\n"
            "        total_ssd_checkpoint_hits = sum(r.ssd_checkpoint_hits for r in self.records)\n"
            "        total_decode_steps = sum(r.decode_steps for r in self.records)\n"
            "        total_prefill_chunks = sum(r.prefill_chunks for r in self.records)\n"
            "        return {\n"
            "            'ram_block_hits': total_ram_block_hits,\n"
            "            'ssd_block_hits': total_ssd_block_hits,\n"
            "            'ram_checkpoint_hits': total_ram_checkpoint_hits,\n"
            "            'ssd_checkpoint_hits': total_ssd_checkpoint_hits,\n"
            "            'decode_steps': total_decode_steps,\n"
            "            'prefill_chunks': total_prefill_chunks,\n"
            "        }\n"
        )
        return [
            {
                "role": "user",
                "content": (
                    "Update the following Python module by adding `evictions_to_ssd: int = 0` "
                    "and `ssd_evictions: int = 0` to `CacheMetrics` and `MetricsAggregator.summarize()`, "
                    "and return the complete updated code cleanly:\n\n```python\n"
                    + src_code
                    + "```"
                ),
            }
        ]

    # Continuous batched decode throughput: solo (short + code edit), 2-bot, 4-bot
    if "D1" in steps:
        run_group("D1_decode_solo", [("A", story("a lighthouse keeper"))], max_tokens=args.decode_tokens)
    if "D1_CODE" in steps:
        run_group("D1_decode_solo_code", [("CODE", code_edit_prompt())], max_tokens=args.decode_tokens)
    if "D2" in steps:
        run_group(
            "D2_decode_2bot",
            [("A", story("a lighthouse keeper")), ("B", story("a desert train"))],
            max_tokens=args.decode_tokens,
        )
    if "D4" in steps:
        run_group(
            "D4_decode_4bot",
            [
                ("A", story("a lighthouse keeper")),
                ("B", story("a desert train")),
                ("C", story("an arctic observatory")),
                ("D", story("a mountain observatory")),
            ],
            max_tokens=args.decode_tokens,
        )

    # 2-bot shared prefix (cold + warm)
    if "B2_SHARED" in steps:
        m1 = build_msg(f"S2A_{salt}", N, SH, salt + 10)
        m2 = build_msg(f"S2B_{salt}", N, SH, salt + 10)
        run_group("B2_shared_cold", [("A", m1), ("B", m2)])
        run_group("B2_shared_warm", [("A", m1), ("B", m2)])

    # 2-bot unique prefix (cold + warm)
    if "B2_UNIQ" in steps:
        u1 = build_msg(f"U2A_{salt}", N, 0, salt + 20)
        u2 = build_msg(f"U2B_{salt}", N, 0, salt + 21)
        run_group("B2_unique_cold", [("A", u1), ("B", u2)])
        run_group("B2_unique_warm", [("A", u1), ("B", u2)])

    # 4-bot shared prefix (cold + warm)
    if "B4_SHARED" in steps:
        bots = [(f"B{i}", build_msg(f"S4_{i}_{salt}", N, SH, salt + 30)) for i in range(4)]
        run_group("B4_shared_cold", bots)
        run_group("B4_shared_warm", bots)

    # 4-bot unique prefix (cold + warm, 6k tokens each to stay crisp in short window)
    if "B4_UNIQ" in steps:
        u_toks = min(N, 6000)
        bots = [(f"U{i}", build_msg(f"U4_{i}_{salt}", u_toks, 0, salt + 40 + i)) for i in range(4)]
        run_group("B4_unique_cold", bots)
        run_group("B4_unique_warm", bots)

    # S7: short foreground turn arriving during another bot's cold 18k prefill
    if "S7" in steps:
        long_bg = build_msg(f"BG_{salt}", N, 0, salt + 99)
        short_fg = [{"role": "user", "content": "Reply with exactly: PONG"}]
        out: list[dict] = []
        th = threading.Thread(target=call, args=(long_bg,), kwargs={"out": out, "tag": "long_bg"})
        g0 = time.time()
        th.start()
        time.sleep(2.0)
        fg_r = call(short_fg, tag="short_fg")
        th.join()
        out.append(fg_r)
        wall = round(time.time() - g0, 2)
        for r in sorted(out, key=lambda x: x["tag"]):
            r["start_delay_s"] = round(r.pop("t0") - g0, 2)
            print(json.dumps(dict(step="S7_short_during_cold_prefill", wall_s=wall, **r)), flush=True)

    # SSD tier test: flush RAM to SSD, then repeat warm 18k prompt from SSD!
    if "SSD" in steps:
        ssd_msg = build_msg(f"SSD_{salt}", N, SH, salt + 10)
        run_group("SSD_populate", [("S", ssd_msg)])
        flush_ram_cache()
        run_group("SSD_warm_reload", [("S", ssd_msg)])

    fetch_cache_stats("final")


if __name__ == "__main__":
    main()
