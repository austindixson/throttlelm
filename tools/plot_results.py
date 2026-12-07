#!/usr/bin/env python3
"""Plot the 2026-12-07 benchmark figure from results.jsonl (medians of 3, individual runs as dots)."""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent.parent
res = root / "results" / "2026-12-07-m3max-128gb" / "results.jsonl"
out = root / "docs" / "img" / "benchmark-2026-12-07.png"
rows = [json.loads(l) for l in res.read_text().splitlines() if l.strip()]

def med(xs):
    xs = sorted(xs); return xs[len(xs) // 2]

def decode(step, port):
    vals = {}
    for r in rows:
        if r.get("step") == step and r.get("port") == port and r.get("rep") is not None:
            # single stream: that request's own decode tok/s; multi-stream: group total tok/s
            vals[r["rep"]] = r["tok_s"] if step.startswith("D1") else r["group_agg_tok_s"]
    return [vals[k] for k in sorted(vals)]

tests = [("D1_decode_solo", "1 stream"), ("D1_decode_solo_code", "1 stream, code"),
         ("D2_decode_2bot", "2 streams (total)"), ("D4_decode_4bot", "4 streams (total)")]
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.5, 1]})
w = 0.38
for i, (port, label, color) in enumerate((("11234", "direct", "#2a6f97"), ("11235", "via proxy", "#e9a03b"))):
    xs, ms = [], []
    for j, (step, _) in enumerate(tests):
        v = decode(step, port)
        x = j + (i - 0.5) * w
        a.bar(x, med(v), w, color=color, label=label if j == 0 else None)
        a.scatter([x] * len(v), v, color="black", s=10, zorder=3)
        a.text(x, med(v) + 1.5, f"{med(v):.1f}", ha="center", fontsize=8)
a.set_xticks(range(len(tests))); a.set_xticklabels([t[1] for t in tests], fontsize=9)
a.set_ylabel("decode tok/s (128 tokens, greedy)"); a.set_title("Short prompts: median of 3 (dots = runs)")
a.legend(frameon=False); a.set_ylim(0, 100)

pf, dc = [], []
labels = ["direct", "via proxy"]
for port in ("11234", "11235"):
    rs = [r for r in rows if r.get("step") == "DECODE_31K" and r.get("port") == port]
    pf.append(med([r["prefill_tok_s_uncached"] for r in rs])); dc.append(med([r["tok_s"] for r in rs]))
    ttft = med([r["ttft_s"] for r in rs]); pt = med([r["prompt_tokens"] for r in rs])
    print(port, "prompt", pt, "ttft", ttft)
x = [0, 1]
b.bar([i - 0.19 for i in x], pf, 0.38, color="#6a994e", label="prefill tok/s")
b.bar([i + 0.19 for i in x], dc, 0.38, color="#bc4749", label="decode tok/s")
for i in x:
    b.text(i - 0.19, pf[i] + 8, f"{pf[i]:.0f}", ha="center", fontsize=9)
    b.text(i + 0.19, dc[i] + 8, f"{dc[i]:.1f}", ha="center", fontsize=9)
b.set_xticks(x); b.set_xticklabels(labels); b.set_ylim(0, 620)
b.set_title("~30.6K-token prompt, nothing cached\n(median of 3)"); b.legend(frameon=False)
fig.suptitle("throttlelm on Flash-V31-map, M3 Max 128 GB, 2026-12-07 (6:34-7:03 AM PT)", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(out, dpi=150)
print("wrote", out)
