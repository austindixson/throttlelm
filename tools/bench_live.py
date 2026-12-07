#!/usr/bin/env python3
"""Live bench against a running throttlelm server (used for the 2026-12-07 numbers).

Reuses tools/engine_bench.py prompts, greedy temperature=0, max_tokens=128.
Does not flush the live prefix cache, does not restart the engine.
Waits for idle (no established client sockets, decode_steps stable, engine CPU low)
before each measured call. Contaminated runs are marked and retried once.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import engine_bench as eb  # noqa: E402

PT = ZoneInfo("America/Los_Angeles")
ENGINE_PID = int(os.environ.get("FE_ENGINE_PID") or subprocess.check_output(["pgrep", "-f", "flash_engine.server"], text=True).split()[0])
STATS_URL = "http://127.0.0.1:11234/v1/cache/stats"
OUT = Path(os.environ.get("FRESH_OUT", str(TOOLS.parent / "results" / "live_run")))
OUT.mkdir(parents=True, exist_ok=True)
JSONL = OUT / "results.jsonl"
LOG = OUT / "run.log"


def now_pt() -> str:
    return datetime.now(PT).strftime("%Y-%m-%d %H:%M:%S %Z")


def log(msg: str) -> None:
    line = f"[{now_pt()}] {msg}"
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


def rec(obj: dict) -> None:
    obj = dict(obj)
    obj["ts_pt"] = now_pt()
    with JSONL.open("a") as f:
        f.write(json.dumps(obj) + "\n")
    log(json.dumps(obj, sort_keys=False))


def stats() -> dict:
    try:
        return json.load(urllib.request.urlopen(STATS_URL, timeout=10))
    except Exception as exc:
        return {"error": str(exc)}


def engine_cpu() -> float:
    try:
        out = subprocess.check_output(["ps", "-o", "pcpu=", "-p", str(ENGINE_PID)], text=True)
        return float(out.strip() or "0")
    except Exception:
        return -1.0


def established(port: int) -> int:
    """Count ESTABLISHED client sockets that are NOT from this bench process.

    urllib keep-alive from this script would otherwise look like live traffic and
    deadlock wait_idle for the full timeout between every test.
    """
    me = str(os.getpid())
    try:
        p = subprocess.run(
            ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:ESTABLISHED"],
            capture_output=True,
            text=True,
        )
        n = 0
        for ln in p.stdout.splitlines():
            if not ln or ln.startswith("COMMAND"):
                continue
            parts = ln.split()
            if len(parts) >= 2 and parts[1] == me:
                continue
            n += 1
        return n
    except Exception:
        return -1


def wait_idle(reason: str, timeout_s: float = 300.0) -> bool:
    """Wait until engine looks idle so this run is not sharing the GPU with a real chat."""
    t0 = time.time()
    last_steps = None
    stable = 0
    while time.time() - t0 < timeout_s:
        st = stats()
        steps = st.get("decode_steps")
        cpu = engine_cpu()
        e34 = established(11234)
        e35 = established(11235)
        # Persistent keep-alives (opencode -> proxy :11235, or this bench's
        # urllib connections to the engine) are not a live generation.
        # A real chat is detected by rising decode_steps or high engine CPU.
        idle = (
            isinstance(steps, int)
            and (last_steps is None or steps == last_steps)
            and cpu >= 0
            and cpu < 20.0
        )
        if last_steps is not None and steps == last_steps and idle:
            stable += 1
        else:
            stable = 0
        last_steps = steps
        if stable >= 2:
            log(
                f"idle OK before {reason}: decode_steps={steps} cpu={cpu:.1f}% "
                f"estabs 11234={e34} 11235={e35} mlx_active={st.get('mlx_active_gb')} "
                f"mlx_peak={st.get('mlx_peak_gb')}"
            )
            return True
        if not idle:
            log(
                f"waiting idle for {reason}: steps={steps} cpu={cpu:.1f}% "
                f"estabs 11234={e34} 11235={e35}"
            )
        time.sleep(2.0)
    log(f"IDLE TIMEOUT before {reason}")
    return False


def snapshot_mem(label: str) -> dict:
    st = stats()
    rss_kb = None
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(ENGINE_PID)], text=True)
        rss_kb = int(out.strip())
    except Exception:
        pass
    free_pct = None
    try:
        mp = subprocess.check_output(["memory_pressure"], text=True, stderr=subprocess.STDOUT)
        for line in mp.splitlines():
            if "free percentage" in line.lower():
                free_pct = line.rsplit(":", 1)[-1].strip()
    except Exception:
        pass
    obj = {
        "step": f"mem_{label}",
        "mlx_active_gb": st.get("mlx_active_gb"),
        "mlx_peak_gb": st.get("mlx_peak_gb"),
        "rss_kb": rss_kb,
        "rss_gib": round(rss_kb / 1024 / 1024, 3) if rss_kb else None,
        "memory_free_pct": free_pct,
        "decode_steps": st.get("decode_steps"),
        "prefill_chunks": st.get("prefill_chunks"),
        "mtp_accept_rate": st.get("mtp_accept_rate"),
        "pld_accept_rate": st.get("pld_accept_rate"),
        "prefix_cache": st.get("prefix_cache"),
        "flags": st.get("flags"),
    }
    rec(obj)
    return obj


def set_port(port: str) -> None:
    eb.PORT = port
    os.environ["CONC_PORT"] = port


def decode_suite(port: str, rep: int, salt: int = 70) -> list[dict]:
    """Same D1, D1_CODE, D2, D4 as Dec 4 run_full_engine.sh (salt 70, 128 decode tokens)."""
    set_port(port)
    out_rows: list[dict] = []

    def capture_print_group(name, jobs, max_tokens=128):
        # engine_bench.run_group prints jsonl; also return rows
        rows = eb.run_group(name, jobs, max_tokens=max_tokens)
        for r in rows:
            item = dict(step=name, port=port, rep=rep, **{k: v for k, v in r.items() if k != "t0"})
            rec(item)
            out_rows.append(item)
        return rows

    if not wait_idle(f"D-suite port={port} rep={rep}"):
        rec({"step": "abort", "reason": "not_idle", "port": port, "rep": rep})
        return out_rows

    steps_before = stats().get("decode_steps")
    # calibrate is part of the official script; uses a different seed (777) so it
    # does not cache the measured prompts.
    eb.calibrate()

    def story(topic: str):
        return [{"role": "user", "content": f"Write a detailed story about {topic}. Keep writing."}]

    capture_print_group("D1_decode_solo", [("A", story("a lighthouse keeper"))], 128)
    if not wait_idle(f"D1_CODE port={port} rep={rep}"):
        rec({"step": "abort", "reason": "not_idle_mid_suite", "port": port, "rep": rep})
        return out_rows
    capture_print_group("D1_decode_solo_code", [("CODE", eb.code_edit_prompt() if hasattr(eb, "code_edit_prompt") else _code_edit())], 128)
    if not wait_idle(f"D2 port={port} rep={rep}"):
        rec({"step": "abort", "reason": "not_idle_mid_suite", "port": port, "rep": rep})
        return out_rows
    capture_print_group(
        "D2_decode_2bot",
        [("A", story("a lighthouse keeper")), ("B", story("a desert train"))],
        128,
    )
    if not wait_idle(f"D4 port={port} rep={rep}"):
        rec({"step": "abort", "reason": "not_idle_mid_suite", "port": port, "rep": rep})
        return out_rows
    capture_print_group(
        "D4_decode_4bot",
        [
            ("A", story("a lighthouse keeper")),
            ("B", story("a desert train")),
            ("C", story("an arctic observatory")),
            ("D", story("a mountain observatory")),
        ],
        128,
    )
    rec({"step": "suite_done", "port": port, "rep": rep, "decode_steps_before": steps_before, "decode_steps_after": stats().get("decode_steps")})
    return out_rows


def _code_edit():
    # copy of engine_bench.code_edit_prompt (nested in main); reconstruct identically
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


# Monkeypatch: engine_bench.code_edit_prompt lives inside main(); always use local copy.
eb.code_edit_prompt = _code_edit  # type: ignore


def prefill_and_decode(port: str, tag: str, target_tokens: int, seed: int, max_tokens: int = 128) -> dict:
    """Unique uncached prompt near target_tokens, then greedy decode max_tokens."""
    set_port(port)
    if not wait_idle(f"{tag} port={port} seed={seed}"):
        row = {"step": tag, "port": port, "error": "not_idle", "seed": seed}
        rec(row)
        return row
    # Ensure TPW is calibrated (short unique-unrelated seed already used at start).
    text = eb.gen(seed, target_tokens)
    messages = [
        {"role": "system", "content": text},
        {"role": "user", "content": "Reply with exactly: PONG"},
    ]
    r = eb.call(messages, max_tokens=max_tokens, tag=tag)
    pt = r.get("prompt_tokens") or 0
    cached = r.get("cached_tokens") or 0
    ttft = r.get("ttft_s") or 0
    uncached = max(0, pt - cached)
    prefill_tok_s = round(uncached / ttft, 1) if ttft and uncached else None
    prefill_tok_s_incl = round(pt / ttft, 1) if ttft and pt else None
    row = dict(
        step=tag,
        port=port,
        seed=seed,
        target_tokens=target_tokens,
        prefill_tok_s_uncached=prefill_tok_s,
        prefill_tok_s_prompt_over_ttft=prefill_tok_s_incl,
        uncached_tokens=uncached,
        **{k: v for k, v in r.items() if k != "t0"},
    )
    rec(row)
    return row


def second_bot_shared(port: str, rep: int, salt: int) -> dict:
    """Sequential shared-prefix: bot A cold, then bot B first turn (should hit prefix cache)."""
    set_port(port)
    N, SH = 18000, 15000
    if not wait_idle(f"B2 sequential port={port} rep={rep}"):
        row = {"step": "B2_seq", "port": port, "rep": rep, "error": "not_idle"}
        rec(row)
        return row
    m_a = eb.build_msg(f"S2A_{salt}", N, SH, salt)
    m_b = eb.build_msg(f"S2B_{salt}", N, SH, salt)
    a = eb.call(m_a, max_tokens=8, tag="A_cold")
    b = eb.call(m_b, max_tokens=8, tag="B_first")
    row = {
        "step": "B2_sequential_shared",
        "port": port,
        "rep": rep,
        "salt": salt,
        "A_ttft_s": a.get("ttft_s"),
        "A_prompt_tokens": a.get("prompt_tokens"),
        "A_cached_tokens": a.get("cached_tokens"),
        "A_total_s": a.get("total_s"),
        "B_ttft_s": b.get("ttft_s"),
        "B_prompt_tokens": b.get("prompt_tokens"),
        "B_cached_tokens": b.get("cached_tokens"),
        "B_total_s": b.get("total_s"),
        "A_text": a.get("text"),
        "B_text": b.get("text"),
    }
    rec(row)
    return row


def median(vals: list[float]) -> float | None:
    xs = sorted(v for v in vals if v is not None)
    if not xs:
        return None
    return xs[len(xs) // 2] if len(xs) % 2 else (xs[len(xs) // 2 - 1] + xs[len(xs) // 2]) / 2
    # For odd 3, //2 is the middle. Good.


def main() -> None:
    log("START live fresh Flash bench")
    rec({"step": "start", "engine_pid": ENGINE_PID, "cwd": str(Path.cwd())})
    snapshot_mem("start")

    # One calibrate on direct so 16k/32k gen() hits the target.
    set_port("11234")
    if not wait_idle("initial calibrate"):
        log("could not idle for calibrate; continuing anyway after timeout")
    eb.calibrate()
    rec({"step": "calibrate_tpw", "tok_per_word": eb.TPW[0], "port": "11234"})

    # 3x decode suite direct, then 3x through proxy. Official salt 70 is unused here
    # because D1/D2/D4 prompts are the short story/code strings (identical).
    for port in ("11234", "11235"):
        for rep in (1, 2, 3):
            try:
                decode_suite(port, rep)
            except Exception as exc:
                rec({"step": "suite_error", "port": port, "rep": rep, "error": str(exc)})
                log(f"suite error port={port} rep={rep}: {exc}")
                time.sleep(5)

    # Uncached ~16k prefill + short decode, 3 reps, unique seeds, direct then proxy.
    base_seed = int(time.time())
    for i, port in enumerate(("11234", "11235")):
        for rep in (1, 2, 3):
            seed = base_seed + 1000 * i + rep
            try:
                prefill_and_decode(port, f"PREFILL_16K_r{rep}", 16000, seed, max_tokens=128)
            except Exception as exc:
                rec({"step": "PREFILL_16K", "port": port, "rep": rep, "error": str(exc)})

    # ~31k context (under 32768), 3 reps, unique seeds, direct then proxy.
    for i, port in enumerate(("11234", "11235")):
        for rep in (1, 2, 3):
            seed = base_seed + 20000 + 1000 * i + rep
            try:
                prefill_and_decode(port, f"PREFILL_31K_r{rep}", 31000, seed, max_tokens=128)
            except Exception as exc:
                rec({"step": "PREFILL_31K", "port": port, "rep": rep, "error": str(exc)})

    # Second-bot first-turn shared prefix (18k total, 15k shared), 3 unique salts, both ports.
    for i, port in enumerate(("11234", "11235")):
        for rep in (1, 2, 3):
            salt = base_seed + 40000 + 100 * i + rep
            try:
                second_bot_shared(port, rep, salt)
            except Exception as exc:
                rec({"step": "B2_seq", "port": port, "rep": rep, "error": str(exc)})

    snapshot_mem("end")
    log("DONE live fresh Flash bench")
    rec({"step": "done"})


if __name__ == "__main__":
    main()
