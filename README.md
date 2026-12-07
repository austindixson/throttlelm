# throttlelm

throttlelm is an OpenAI-compatible inference server for Qwen3.8-Flash-Next (`model_type: qwen4_exp`, the Flash-V31-map pack) on Apple Silicon, written on top of MLX. It exists because the model is a 512-expert mixture-of-experts with a hybrid recurrent and sparse-attention design, and I wanted one server that could keep several agent sessions busy on a single Mac without re-reading the same long prompt each time.

The weights are published separately: [austindixson/Qwen3.8-Flash-Next-Unsloth-V3.1-MLX](https://huggingface.co/austindixson/Qwen3.8-Flash-Next-Unsloth-V3.1-MLX). This repository holds the engine only. The Python package is called `flash_engine`.

![Benchmark, 2026-12-07](docs/img/benchmark-2026-12-07.png)

## What it does

- Continuous batching. Up to 8 requests share one decode step. Requests join and leave between steps.
- Chunked prefill. Prompts are read in 2048-token chunks. A short request (512 tokens or fewer left to read) can run between the chunks of a long cold prompt.
- Two-tier prefix cache. KV blocks of 256 tokens are hash-chained and kept in RAM (4 GB) and on SSD (16 GB), together with the recurrent state at every 2048 tokens, so a second session with the same system prompt skips most of the prefill.
- Speculative decoding. The model's own multi-token-prediction head drafts up to 4 tokens, and prompt-lookup decoding (PLD) drafts up to 5 more from the context. A gate turns drafting off when acceptance is low.
- Q8 KV cache, group size 64.
- Vision input through OpenAI-style image parts.
- OpenAI API: `/v1/chat/completions` with SSE streaming, `stream_options.include_usage` and `cached_tokens`, tool calls, `response_format` (`json_object` and `json_schema`), reasoning split into `reasoning_content`, `/v1/models`, `/health`, and `/v1/cache/stats`.

Design notes are in [docs/DESIGN.md](docs/DESIGN.md).

## Requirements

- An Apple Silicon Mac. Everything below was measured on an M3 Max with 128 GB.
- Python 3.11 or newer, MLX 0.32.5 or newer.
- The Flash-V31-map weights on local disk. The 4-bit pack is about 147 billion parameters (147,462,750,099 counted by the Hugging Face safetensors metadata). During the runs below, MLX reported 85.3 GB active, so this does not fit on a small machine.

## Install and run

```sh
git clone https://github.com/austindixson/throttlelm
cd throttlelm
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[test]"

hf download austindixson/Qwen3.8-Flash-Next-Unsloth-V3.1-MLX --local-dir ~/models/Flash-V31-map

export FE_MODEL_DIR=~/models/Flash-V31-map
FE_MTP=1 FE_PLD=1 python -m flash_engine.server \
  --model "$FE_MODEL_DIR" --model-id Flash-V31-map \
  --host 127.0.0.1 --port 11234 --context-length 32768
```

`tools/engine_service.sh` runs the same thing with the settings used for the numbers below (set `FE_MODEL_DIR` first). Then:

```sh
curl -s localhost:11234/v1/chat/completions -H 'content-type: application/json' -d '{
  "model": "Flash-V31-map",
  "messages": [{"role": "user", "content": "Say hello in five words."}],
  "max_tokens": 32, "temperature": 0}'
```

Tests that need the weights read `FE_MODEL_DIR` and skip when it is not set: `pytest -q`.

## Settings

All switches are environment variables. The values below are what the benchmark ran with.

| Variable | Value | Meaning |
|---|---|---|
| `FE_MAX_BATCH_SIZE` | 8 | requests per decode step |
| `FE_PREFILL_CHUNK` | 2048 | prefill chunk, in tokens |
| `FE_SHORT_PROMPT_THRESHOLD` | 512 | requests this short preempt a long prefill |
| `FE_BLOCK_SIZE`, `FE_CHECKPOINT_STRIDE` | 256, 2048 | cache block size, recurrent-state checkpoint spacing |
| `FE_RAM_CACHE_GB`, `FE_SSD_CACHE_GB` | 4, 16 | prefix cache budgets |
| `FE_SSD_CACHE_DIR` | `cache_live` | where the SSD tier writes |
| `FE_KV_BITS`, `FE_KV_GROUP_SIZE` | 8, 64 | KV quantization |
| `FE_MTP`, `FE_MTP_DEPTH` | 1, 4 | MTP drafting on, up to 4 draft tokens |
| `FE_PLD`, `FE_PLD_DRAFT_LEN`, `FE_PLD_KEY_LEN` | 1, 5, 3 | prompt-lookup drafting |
| `FE_SPEC_GATE` | 1 | stop drafting when acceptance is low |
| `FE_CONTEXT_LENGTH` | 32768 | context limit advertised by `/v1/models` |
| `FE_DEFAULT_THINKING` | 0 | thinking off unless the request asks |
| `FE_VISION` | 1 | load the vision tower |
| `FE_EXIT_ON_LOAD_FAIL` | 1 | exit if the model fails to load, so a supervisor can retry |

Every optimization has its own `FE_*` flag in `src/flash_engine/__init__.py`, so you can turn one off to compare.

## Benchmark

Run on 2026-12-07 between 6:34 and 7:03 AM PT. Machine: Apple M3 Max, 128 GB, macOS 26.7.3, MLX 0.32.5. Weights: Flash-V31-map, 4-bit affine. The server had been up for more than a day and had served real traffic. Before each request the script checked that the engine's decode counter was not moving and its CPU use was low, so no chat was running during a measurement. Two earlier attempts that aborted on a bad idle check are not included.

Method: greedy decoding (`temperature: 0`), `max_tokens: 128`, every test run 3 times, and the table reports the median (the middle of three) with the range of the three runs. "Direct" talks to the engine. "Via proxy" goes through a local request-rewriting proxy that my agent stack puts in front of it. Total tok/s for several streams is the sum of the completion tokens divided by (wall time minus the earliest first-token time). Single-stream tok/s is that request's completion tokens divided by (total time minus its time to first token).

Short prompts (the prompts are in `tools/engine_bench.py`):

| Test | Direct tok/s | Via proxy tok/s |
|---|---|---|
| 1 stream, story | 54.7 (54.6 to 54.7) | 54.5 (52.5 to 54.7) |
| 1 stream, code edit | 85.0 (84.9 to 85.2) | 84.9 (84.2 to 85.0) |
| 2 streams, total | 63.1 (56.1 to 63.2) | 63.4 (63.2 to 63.5) |
| 4 streams, total | 74.4 (73.7 to 83.9) | 83.7 (74.9 to 84.1) |

Worked example, 4 streams through the proxy, run 1: 4 × 128 = 512 tokens in 7.15 s of wall time with the first token at 1.03 s, so 512 / (7.15 − 1.03) = 83.7 tok/s. Four-stream totals landed near either 74 or 84 depending on the run. I have not found out why.

A ~30.6K-token prompt with nothing cached (a random-word system prompt, unique per run, plus a story request, 128 tokens out). The limit is 32,768 tokens:

| Path | Prompt tokens | Time to first token | Prefill tok/s | Decode tok/s |
|---|---|---|---|---|
| Direct | 30,526 / 30,679 / 30,582 | 58.9 s (58.15 to 59.1) | 519.1 (518.3 to 525.9) | 37.8 (37.2 to 39.7) |
| Via proxy | 30,667 / 30,647 / 30,573 | 69.07 s (61.91 to 70.89) | 443.7 (431.3 to 495.3) | 29.1 (28.7 to 32.5) |

Prefill is the prompt tokens divided by the time to first token: 30,526 / 58.9 = 518.3 tok/s for the first direct run. The same run wrote its 128 tokens in 62.28 − 58.9 = 3.38 s after the first token, which is about 38 tok/s (the script recorded 37.8). Decode at this length is 37.8 / 54.7 = 0.69 of the short-prompt rate. The proxy is slower here and the later proxy runs were the slowest. I have not looked into why.

A ~16K-token prompt with nothing cached (15,552 to 15,733 tokens, 3 runs each): direct median 424.1 tok/s prefill and 37.1 s to first token (325.2, 424.1, 458.2 tok/s, so the first run was the slow one); through the proxy 432.6 tok/s and 35.95 s.

Prefix-cache reuse: two requests that share about 15K tokens of a 17.6K-token prompt, sent one after the other. The second one's first token came after 7.06 s direct, against 36.74 s for the first request, which had to read everything: (36.74 − 7.06) / 36.74 = 80.8% less. The cache supplied 14,336 of 17,593 tokens (81.5%). Through the proxy: 36.30 s then 7.05 s.

Memory during the run: MLX reported 85.3 GB active and a 92.9 GB peak since the server started. The process resident size grew from 37.0 GiB to 44.0 GiB over the benchmark.

Speculation counters since server start, which include real chat traffic and not just this benchmark: MTP accepted 60.5% of drafted tokens and PLD accepted 62.9%. On 2026-12-04, greedy output with speculation on matched output with it off on 3 of 3 test prompts. `tools/parity_check.py` repeats that check against a running server.

Raw per-request rows are in `results/2026-12-07-m3max-128gb/results.jsonl`. Rebuild the figure with `python tools/plot_results.py` (needs matplotlib). The runners are `tools/bench_live.py` and `tools/bench_decode_31k.py`; set `FE_ENGINE_PID` if more than one `flash_engine.server` process is running. They expect the engine on port 11234 and, for the "via proxy" rows, a proxy on port 11235.

## Limits

- One model family. The code is written for the `qwen4_exp` architecture and will not load other models.
- Apple Silicon only, and the pack needs a machine with 100 GB or more of unified memory in practice.
- The context limit is 32,768 tokens as configured. Prefill is slow at the top of that range (about a minute).
- These are single-machine numbers from one morning, with a small sample of 3 per test.

## License

MIT, see `LICENSE`. Some kernels follow Apple's MIT-licensed MLX work (see `NOTICE`). The model weights have their own license (qwen-community-1.0) and are not in this repository.
