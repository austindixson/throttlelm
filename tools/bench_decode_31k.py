#!/usr/bin/env python3
"""Supplemental: 128-token greedy story decode with a unique ~31K-token prompt.

The main bench used 'Reply with exactly: PONG' so completion_tokens was 2 and
decode tok/s was not meaningful. This uses the same D1 story user prompt as
engine_bench.py, max_tokens=128, temperature=0, unique uncached system text.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
# Import helpers from the main runner
import bench_live as rf
import engine_bench as eb

STORY = [{"role": "user", "content": "Write a detailed story about a lighthouse keeper. Keep writing."}]


def one(port: str, rep: int, seed: int) -> None:
    rf.set_port(port)
    if not rf.wait_idle(f"DECODE_31K port={port} rep={rep}"):
        rf.rec({"step": "DECODE_31K", "port": port, "rep": rep, "error": "not_idle", "seed": seed})
        return
    text = eb.gen(seed, 31000)
    messages = [{"role": "system", "content": text}] + STORY
    r = eb.call(messages, max_tokens=128, tag=f"DECODE_31K_r{rep}")
    pt = r.get("prompt_tokens") or 0
    cached = r.get("cached_tokens") or 0
    ttft = r.get("ttft_s") or 0
    uncached = max(0, pt - cached)
    row = dict(
        step="DECODE_31K",
        port=port,
        rep=rep,
        seed=seed,
        target_tokens=31000,
        prefill_tok_s_uncached=round(uncached / ttft, 1) if ttft and uncached else None,
        uncached_tokens=uncached,
        **{k: v for k, v in r.items() if k != "t0"},
    )
    rf.rec(row)


def main() -> None:
    rf.log("START supplemental 31K story decode (128 tokens)")
    rf.set_port("11234")
    if rf.wait_idle("calibrate 31k decode"):
        eb.calibrate()
    rf.rec({"step": "calibrate_tpw_31k", "tok_per_word": eb.TPW[0]})
    base = int(time.time())
    for port, off in (("11234", 0), ("11235", 1000)):
        for rep in (1, 2, 3):
            try:
                one(port, rep, base + off + rep)
            except Exception as exc:
                rf.rec({"step": "DECODE_31K", "port": port, "rep": rep, "error": str(exc)})
    rf.snapshot_mem("after_31k_decode")
    rf.log("DONE supplemental 31K story decode")
    rf.rec({"step": "done_31k_decode"})


if __name__ == "__main__":
    main()
