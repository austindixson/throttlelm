# DESIGN — `throttlelm`

Target model: `Flash-V31-map` (`model_type: "qwen4_exp"`, `Qwen4ExpForConditionalGeneration`, 48 layers, 512 experts top-10, HC4, PLE n-gram table, QSA sparse indexer, MTP head).

---

## 1. Goals & Design Principles

1. **Read-only zero-mutation loading**: Load `Flash-V31-map` directly from `$FE_MODEL_DIR` with `F_NOCACHE` direct reads for weights and `mmap` for `ngram_table.bin`. Never modify model files, write beside the model, or download weights.
2. **Continuous batching**: Single forward pass `[N, 1]` per decode step covering all active requests across GDN (batched recurrent + conv states), PLE (batched n-gram gather + dilated conv state), QSA full attention (per-slot paged/contiguous KV + sparse indexer), and MoE (single batched router + `gather_qmm` pass). Requests enter and exit between steps.
3. **Two-tier paged prefix cache (RAM + SSD)**: Fixed-size KV blocks (`BLOCK_SIZE = 256` tokens) with SHA-256 hash-chained block IDs (`H_i = sha256(H_{i-1} || tokens_i || cache_tag)`), paired with full hybrid recurrent state checkpoints (36 GDN conv+SSM states + Layer 1 PLE conv+ngram tail + 12 QSA indexer states + optional MTP cache state) at checkpoint boundaries (`CHECKPOINT_STRIDE = 2048` tokens, or configurable every `K` blocks). RAM tier (LRU, byte budget) + SSD tier (`cache_ssd/`, safetensors, `F_NOCACHE` I/O, CPU-stream loads, LRU byte budget).
4. **Chunked prefill + foreground priority scheduling**: Prefills execute in chunks (`FE_PREFILL_CHUNK`, default `2048` tokens, or `1024` for tighter preemption). Every scheduler tick runs a batched decode step for active decoding requests and advances at most one prefill chunk. Short/interactive requests (`remaining_tokens <= FE_SHORT_PROMPT_THRESHOLD`, default `512`) preempt cold long prefills at chunk boundaries without discarding already-prefilled state.
5. **Drop-in OpenAI API for `opencode`**: `/v1/chat/completions` (SSE streaming + `stream_options.include_usage` + `cached_tokens`, non-streaming), `/v1/models`, `/health`. Exact `chat_template.jinja` rendering, `<think>`/`</think>` reasoning split (matching `opened_by_template=true`), and Qwen3.8 Hermes XML `<tool_call>` parsing matching live `mlx-serve`.
6. **Every optimization behind an env flag**: Each subsystem can be toggled at runtime (`0`/`1`) for isolated ablation and correctness testing.

---

## 2. Package & Module Architecture

```
src/flash_engine/
├── __init__.py          # Feature flags (EnvConfig), version
├── config.py            # Qwen4ExpConfig parsed verbatim from config.json
├── kernels.py           # Metal kernels: packed gated_delta_kernel, fused HC/MoE/SDPA hooks
├── ple.py               # Zero-copy mmap ngram_table.bin (4-bit g32), splitmix64 hash, hoisted CPU gather
├── model.py             # Qwen4ExpModel: HC4, PLELayer, GatedDeltaNet, QSAIndexer, Attention, SparseMoeBlock, MTPHead
├── loader.py            # Read-only F_NOCACHE safetensors loader with per-tensor (bits, group_size) inference
├── kv_cache.py          # Paged KV block pool, QSA indexer history, GDN/PLE recurrent states, batched slot views
├── prefix_cache.py      # Hash-chained two-tier prefix cache (RAM LRU + SSD F_NOCACHE safetensors LRU)
├── scheduler.py         # Continuous batching + chunked prefill + foreground priority scheduler + MTP verify
├── tokenizer.py         # Fast HF `tokenizers` wrapper + Jinja2 `chat_template.jinja` renderer
├── parsers.py           # Reasoning (<think>) splitter + Qwen3.8 Hermes XML tool_call parser (streaming + final)
└── server.py            # OpenAI-compatible HTTP/SSE server (stdlib ThreadingHTTPServer / async bridge, zero heavy deps)
```

---

## 3. Exact `qwen4_exp` (`Flash-V31-map`) Model Contract

Verified directly against `config.json`, `model.safetensors.index.json`, `ngram_table.bin`, and read-only `mlx-serve` source (`src/plugins/qwen4_exp/`).

### 3.1 Dimensions & Layer Layout
- `num_hidden_layers = 48`: 36 `linear_attention` (GDN) + 12 `full_attention` (QSA) at 0-based indices `3, 7, 11, ..., 47`.
- `hidden_size = 2560`, `hc_count = 4`, `hc_lowrank = 320` -> residual stream `h: [B, S, 10240]` (initialized by repeating `embed_tokens(ids)` 4x along last dim).
- **PLE** at 1-indexed `ple_layer_ids = [2]` -> **0-based layer `1`**, executed *before* layer 1's `attn_hyper_connection`.
- **GDN**: `Hk=16, Hv=48` (3:1 repeat), `Dk=Dv=128`, `conv_kernel=4`, `key_dim=2048`, `value_dim=6144`, `conv_dim=10240`, `output_gate_type="sigmoid"`, `mamba_ssm_dtype="float32"`.
- **QSA Attention**: `Hq=24, Hkv=2` (12:1), `head_dim=256`, `partial_rotary_factor=0.25` (`rotary_dim=64`), `rope_theta=10_000_000`.
- **QSA Indexer**: `n_heads=4, kv_heads=1, head_dim=128`, `budget=2048`, `compress_ratio=4` (`block_topk=512`).
- **MoE**: `num_experts=512`, `num_experts_per_tok=10`, `moe_intermediate_size=640`, `shared_expert_intermediate_size=640`, `hidden_act="silu"`.
- **MTP Head**: 1 full QSA+MoE+HC4 layer operating on pre-mixer 4-stream `h [B, S, 10240]` + next token embeddings, flat `pre_fc_norm_hidden` over all `10240` dims, sharing `embed_tokens` and `lm_head`.

### 3.2 Checkpoint Loading Invariants (`Flash-V31-map`)
1. **Per-tensor mixed precision**: Infer `(bits, group_size)` per quantized module from `(weight.shape[-1], scales.shape[-1], in_dim)`:
   - `group_size = in_dim // scales.shape[-1]`
   - `bits = (weight.shape[-1] * 32) // in_dim`
   - Covers `embed_tokens` (4b g64), all trunk 2D projections including `mlp.gate` and `in_proj_a/b` and `lm_head` (8b g64), and per-layer mixed routed `switch_mlp` experts (4b g64, 5b g32, 5b g64, 8b g64).
   - Unquantized tensors (`block_inject_weight.weight`, `shared_expert_gate.weight`, 1D norms, `conv1d.weight`, `A_log`, `dt_bias`, PLE hash buffers) stay dense BF16/F32/I64.
2. **Pre-folded weights**:
   - `+1.0` RMSNorm shift is **already folded** into `Flash-V31-map` weights. Never add `+1` again.
   - `conv1d.weight` is **already MLX layout `[C, K, 1]`**. Never transpose again.
   - Norm weights kept in `bfloat16` (preventing accidental FP32 promotion through 48 layers).
3. **Hyper-Connections (HC4)**:
   - `normed = group_rms_norm(h, hc_norm.weight, group=2560)` (`[B, S, 10240]`)
   - `w_in = silu(input_mix_weight_down(normed) / hc_count)`
   - `w_up = sigmoid(input_mix_weight_up(w_in)).reshape(B, S, 4, 2560)`
   - `mixed = (w_up * normed.reshape(B, S, 4, 2560)).mean(axis=-2)`
   - If not final mixer: `inject = 2.0 * sigmoid(block_inject_weight(normed) / hc_count)` (`[B, S, 4]`), write `h = h + (block_out[..., None, :] * inject[..., None]).reshape(B, S, 10240)`.
4. **PLE (`ngram_table.bin`)**:
   - Standard safetensors container with `weight: [320001536, 20] U32`, `scales: [320001536, 5] BF16`, `biases: [320001536, 5] BF16` (4-bit g32, 100 bytes/row, 32.0 GB).
   - Mounted read-only via `np.memmap`. Hashing (`splitmix64` multipliers + EOS reset rule, `prev = [eos, eos]`) is hoisted to CPU *before* layer 0 so there is zero GPU->CPU sync inside the 48-layer loop.
   - Dilated causal conv1d (`dilation=ngram_size=3`, `kernel=4`) requires state length `(4 - 1) * 3 = 9` (`[B, 9, 10240]`).
5. **QSA Indexer**:
   - Raw `k_idx` appended to rolling buffer; every complete 4-token block applies `f32 mean -> bf16 -> k_layernorm -> partial RoPE (dims=64)` at block-start position `4 * b`.
   - Early exit to dense causal SDPA when `kv_len <= indexer_budget + compress_ratio - 1` (`2051`).
   - Past `2051`: `scores = sum_{h=0..3} relu(q_idx[h] @ pooled^T)` in `float32`, select top `512` complete blocks with `blk * 4 + 3 <= q_pos`, expand to 4 tokens each + always include query's own partial tail block `[ (q_pos // 4) * 4 .. q_pos ]`.
6. **GDN**:
   - Always call `model.eval()` after load so Metal packed `gated_delta_kernel` is active (`128`-dim packed 8-row-per-SIMDgroup kernel, bitwise identical to unpacked tree).
   - Output gate is `rms_norm(y, norm.weight) * sigmoid(z)` (NOT SiLU).

---

## 4. Continuous Batching Architecture

All active decode slots `N >= 1` execute in **one forward pass `[N, 1]`**:

| Component | Batching Strategy |
|---|---|
| `embed_tokens`, `lm_head` | Native batched `[N, 1]` lookup / quantized matmul |
| `GatedResidual` (HC4) | Native batched `[N, 1, 10240]` (single `quantized_matmul` reading weights once for all `N` slots!) |
| `PLELayer` | Hoisted batched CPU hash over `N` slots using each slot's `ple_prev[2]`; single gather `[N, 1, 2560]`; batched `conv1d` over stacked `[N, 9, 10240]` conv state |
| `GatedDeltaNet` (36 layers) | Single batched `in_proj_*` (`[N, 1, D]`) -> stacked conv state `[N, 3, 10240]` -> stacked fp32 SSM state `[N, 48, 128, 128]` -> single `gated_delta_kernel` dispatch over grid `(32, Dv//8, N * 48)` -> single batched `out_proj`. Persistent merged group buffer avoids redundant concat/split when active slot membership is unchanged between consecutive decode steps. |
| `Attention` + `QSAIndexer` (12 layers) | Single batched `q_proj`/`k_proj`/`v_proj`/`index_qk_proj` (`[N, 1, D]`), per-slot RoPE at `offsets[i]`. Each slot appends its `[1, Hkv, 1, D]` K/V into its own paged block table & updates its QSA indexer state. Attention runs: (a) if all slots are dense (`kv_len <= 2051`), pad/gather active blocks to `[N, Hkv, max_kv, D]` with validity mask in one SDPA dispatch (or per-slot SDPA if lengths diverge wildly >2x to avoid wasted padding), (b) if any slot is sparse (`kv_len > 2051`), each sparse slot gathers its top-2048 selected KV rows `[1, Hkv, <=2052, D]` and runs SDPA (tiny fixed width!), then stack outputs `[N, 1, 6144]` -> single batched `o_proj`. |
| `SparseMoeBlock` (48 layers) | Single batched router `[N, 1, 512]` -> top-10 expert IDs `[N, 1, 10]` -> single `mx.gather_qmm` across all `N * 10` expert invocations (weights shared across slots picking overlapping experts, sorted when `N * 10 >= 64`) + single batched `shared_expert` pass. |

**Slot Join / Leave**: Between steps, newly prefilled requests join the active decode set and finished requests (`eos_token_id` or `max_tokens`) commit their KV blocks & checkpoints to the prefix cache and release their slot.

---

## 5. Paged Prefix Cache & State Checkpoint Format

### 5.1 Paged KV Block Pool
- **Block size**: `B = 256` tokens (configurable via `FE_BLOCK_SIZE`).
- **Per-block KV payload** (across all 12 QSA full-attention layers):
  - `K, V`: `[12, Hkv=2, B=256, head_dim=256]`
  - In BF16 (`FE_KV_BITS=16`): `12 * 2 * 256 * 256 * 2 (K+V) * 2 bytes = 6,291,456 bytes = 6.0 MiB` per 256-token block (`24 KiB/token`).
  - In Q8 (`FE_KV_BITS=8`, g64): ~`3.19 MiB` per 256-token block (`12.75 KiB/token`).
  - In Q4 (`FE_KV_BITS=4`, g64): ~`1.69 MiB` per 256-token block (`6.75 KiB/token`).
- **Hash-chained block IDs (vLLM / oMLX style)**:
  - `H_0 = sha256(b"FE_V1|" + model_fp + quant_tag + struct.pack("<256I", *tokens[0:256]))`
  - `H_i = sha256(H_{i-1} + struct.pack("<256I", *tokens[i*256 : (i+1)*256]))`
  - Partial tail blocks (`< 256` tokens) live only in the active request slot and are never inserted into the shared block pool until filled.
- **Copy-on-Write / Immutable shared blocks**: Completed blocks in the pool are immutable (`refcount >= 0`); multiple concurrent bots with identical system prompts reference the exact same physical block tensors in RAM with zero duplication!

### 5.2 Hybrid State Checkpoints (at Block Boundaries)
Because 36 layers are GDN (non-trimmable recurrent state) + 1 PLE layer (dilated conv + 2-token history) + 12 QSA layers (indexer pooled keys + unpooled tail), a KV prefix match at position `P` is usable **only** if we also have a hybrid state checkpoint at `P`.

- **Checkpoint payload at block boundary `P` (keyed by block hash `H_{P/256 - 1}`)**:
  - `gdn_ssm`: 36 tensors `[1, 48, 128, 128]` float32 (`36 * 3.0 MiB = 108.0 MiB` -> wait: `48 * 128 * 128 * 4 = 3,145,728 bytes = 3.0 MiB` per layer! Total 36 layers = `108.0 MiB`!)
  - `gdn_conv`: 36 tensors `[1, 3, 10240]` bf16 (`36 * 60 KiB = 2.16 MiB`)
  - `ple_conv`: 1 tensor `[1, 9, 10240]` bf16 (`180 KiB`)
  - `ple_prev`: 2 int32 token IDs (`8 bytes`)
  - `qsa_idx_raw`: 12 tensors `[1, <=3, 128]` bf16 (unpooled tail keys, `< 10 KiB`)
  - `qsa_idx_pooled`: 12 tensors `[1, P // 4, 128]` bf16 (or reconstructed/stored per block: `256 / 4 = 64` pooled keys per block -> `12 * 64 * 128 * 2 = 192 KiB` per 256-tok block! Storing `qsa_idx_pooled` **inside each 256-token KV block** means checkpoints don't duplicate pooled keys and every block is self-contained!)
  - **Total per checkpoint**: **`110.35 MiB`**!
- **Checkpoint stride**:
  - Default `FE_CHECKPOINT_STRIDE = 2048` tokens (every 8 blocks of 256 tokens).
  - For an 18k-token prompt: 8 checkpoints (`2048, 4096, ..., 16384`) = `883 MiB` raw, OR with span-preserving thinning (keep `sys_end` + newest 4 checkpoints + evenly spaced interior), max ~4–8 checkpoints per conversation = `440–880 MiB`.
  - Also supports boundary-aligned cuts (e.g. end of system prompt block `block_idx = floor(sys_end / 256)`) so two bots sharing a 15,000-token system prompt get a checkpoint right at `14,848` (`58 * 256`) or `14,336` (`7 * 2048`), hitting 95%+ of the shared prefix!
  - **Strict `< L` rule** (learned from `flashstate-mlx`): On lookup for prompt `tokens` of length `M`, find the longest block-aligned prefix `L` where all blocks `0 .. k-1` exist (RAM or SSD) AND a checkpoint exists at boundary `P = k * B` with **`P < M`** (strictly less than `M`, so at least 1 token is fed through the model to produce fresh logits).
  - **Canonical chunk alignment**: Prefill advances in deterministic chunk boundaries matching checkpoint boundaries so cached restores are bitwise-identical to uncached chunked prefill.

### 5.3 Two-Tier Storage: RAM (LRU) + SSD (`cache_ssd/`, Safetensors, `F_NOCACHE`)
- **RAM Tier**:
  - Default budget: `FE_RAM_CACHE_GB = 4.0` GB on 128 GB Mac (safe beside 84.7 GB model + 32 GB mmap n-gram!).
  - Holds `kv_blocks[block_hash]` (refcounted; pinned blocks cannot be evicted) + `checkpoints[block_hash]`.
  - On RAM eviction of an unpinned block or checkpoint: if `FE_SSD_CACHE=1`, spill to SSD tier asynchronously/synchronously (or write-through on commit for completed blocks) before freeing RAM!
- **SSD Tier (`cache_ssd/`)**:
  - Default budget: `FE_SSD_CACHE_GB = 16.0` GB.
  - Layout:
    ```
    cache_ssd/<model_fp>/
      blocks/<hash>.safetensors        # KV + qsa_idx_pooled for 1 block (6.2 MiB BF16 / 3.4 MiB Q8)
      checkpoints/<hash>.safetensors   # 36 GDN SSM+conv + PLE conv + ple_prev + qsa_idx_raw (110.4 MiB)
      meta.json                        # LRU index + sizes (written via tmp + os.replace atomic rename)
    ```
  - **I/O Rules (Critical on 128 GB Mac)**:
    1. All safetensors reads/writes use `fcntl(fd, F_NOCACHE, 1)` so SSD cache traffic **never** pollutes macOS page cache or evicts the 32 GB mmapped `ngram_table.bin`.
    2. All safetensors loads run on `mx.cpu` / `np.frombuffer` (never MLX GPU load) and only move restored arrays to GPU once loaded.
    3. SSD hit advantage gate (`MIN_SSD_ADVANTAGE_BLOCKS = 1`, or `>= 256` tokens better than RAM hit) prevents needless disk reads when RAM already matches.

---

## 6. Chunked Prefill & Foreground Priority Scheduler

### 6.1 Fixing Head-of-Line Blocking (S7 Baseline: 30–53 s wait)
Baseline `mlx-serve` runs a full 18k-token prefill (~35 s) to completion before scheduling a newly arrived 18-token interactive request.

Our scheduler loop (single dedicated GPU engine thread consuming a thread-safe request queue) executes discrete **ticks**:
1. **Admit & Classify**: Pop newly arrived requests from the HTTP queue. Perform instant prefix-cache lookup (RAM first, then SSD if enabled). Classify each request:
   - `PRIORITY_FOREGROUND (0)`: remaining uncached prompt tokens `<= FE_SHORT_PROMPT_THRESHOLD` (default `512` — covers short turns AND warm turn-2/prefix-hit turns!).
   - `PRIORITY_BACKGROUND (1)`: remaining uncached prompt tokens `> FE_SHORT_PROMPT_THRESHOLD` (cold long prefills).
2. **Step 1 — Decode Batch**: If `active_decode` is non-empty and `FE_BATCH=1`, run **one batched decode step** (`[N, 1]`) for all active decode requests (up to `FE_MAX_BATCH_SIZE`, default `8`). Emit streamed tokens immediately to each request's asyncio/queue channel!
3. **Step 2 — Prefill Quantum**: If any request needs prefill (`waiting_prefill` non-empty):
   - If `FE_PRIORITY=1`: pick the highest-priority (`min priority, earliest arrival`) prefill request. Thus a foreground request (`priority=0`) **immediately preempts** a partially-prefilled background request (`priority=1`) at the very next chunk boundary!
   - Compute chunk length `C`:
     - If `FE_CHUNKED_PREFILL=1`: `C = min(remaining, FE_PREFILL_CHUNK)` aligned to the next checkpoint boundary so checkpoints land canonically!
     - If `FE_CHUNKED_PREFILL=0`: `C = remaining` (one-shot prefill).
   - Run 1 forward pass `[1, C]` for that request, updating its paged KV blocks, GDN/PLE/QSA states, and saving any completed blocks + checkpoints to the prefix cache.
   - If `remaining == 0`: sample first token, emit immediately (lowest TTFT!), and move request into `active_decode`.
   - If `remaining > 0`: request stays in `waiting_prefill` with its partial KV/SSM state intact, yielding the GPU for the next tick's decode batch and any foreground request!

**Expected S7 latency**: With `FE_PREFILL_CHUNK=2048` (~3.8 s/chunk) or `FE_PREFILL_CHUNK=1024` (~1.9 s/chunk), a short foreground turn arriving mid-cold-prefill waits at most **1 chunk** (~2–4 s) instead of 30–53 s — a **~10–15x TTFT reduction**!

---

## 7. Speculative Decoding (MTP, `FE_MTP`)

- `Qwen4MTPHead` loads `language_model.mtp.*` (only ~1.9 GB extra weights, already part of the 84.69 GB index).
- When `FE_MTP=1` and a request is decoding solo (or batched verify `N <= 2`):
  - Capture trunk pre-mixer 4-stream `h [1, 1, 10240]` + token `t1`.
  - Chain `K` (`FE_MTP_DEPTH`, default `3`) draft steps through `mtp_head` using its own 1-layer QSA KV+indexer cache.
  - Verify `[t1, d1, ..., dK]` in one `[1, K+1]` trunk forward with zero-weight-read GDN/PLE rollback (`verify_stash`) and QSA KV truncation.
  - Guarded by a sliding acceptance gate (`LiveAcceptGatePolicy` from an earlier Inkling kernel project) so low-acceptance prose automatically falls back to plain decode.
- When `FE_MTP=0`: MTP weights can optionally be skipped at load time (saving ~1.9 GB RAM) or bypassed cleanly.

---

## 8. Memory Budget Math (Apple M3 Max, 128 GB Unified Memory)

Target ceiling: **<= 105 GB** active + wired (leaving >= 23 GB headroom below 128 GB physical and 115.4 GB `max_recommended_working_set_size`, strictly avoiding the IOGPU swap-thrash wedge).

| Component | Exact Calculation | Footprint |
|---|---|---|
| Trunk + LM Head + MTP weights (`model-00001..00100.safetensors`) | `84,690,825,208` bytes (`82.71 GiB` / `84.69 GB` on disk; ~`80.8 GiB` if MTP skipped) | **80.8 – 82.7 GiB** |
| `ngram_table.bin` (PLE 51B 4-bit g32 table) | `32.0 GB` read-only `np.memmap` (file-backed, OS-reclaimable page cache, **0 GiB** GPU wired) | **0 GiB wired** (reclaimable) |
| Active KV cache (4 concurrent bots @ 18k tokens) | Unique case: `4 * 18,432 * 24 KiB` (BF16) = `1.73 GiB` (or `0.92 GiB` in Q8). Shared 15k prefix: `(15,360 + 4 * 3,072) * 24 KiB` = **`0.63 GiB`**! | **0.63 – 1.73 GiB** |
| Active GDN + PLE + QSA indexer states (4 concurrent bots) | `4 * (108.0 + 2.16 + 0.18 + 13.5) MiB` = `4 * 123.8 MiB` | **0.48 GiB** |
| RAM Prefix Cache (`FE_RAM_CACHE_GB=4.0`) | Shared blocks + checkpoints (e.g. 15k shared prefix = 60 blocks `360 MiB` + 8 checkpoints `883 MiB` = `1.21 GiB`; fits 3+ full bot contexts in RAM) | **<= 4.00 GiB** |
| Activation / Prefill workspace (`chunk=2048`) | Attention + MoE intermediates for `S=2048` (~1.2–1.8 GiB peak, freed per chunk via `mx.clear_cache()`) | **~1.5 GiB** |
| MLX allocator cache limit (`mx.set_cache_limit`) | Capped at `1 GiB` (`1073741824`) | **<= 1.0 GiB** |
| **Total Peak GPU/Active Footprint** | `82.7 + 1.7 + 0.5 + 4.0 + 1.5 + 1.0` | **~91.4 GiB (< 105 GiB ceiling)** |
| SSD Prefix Cache (`cache_ssd/`, `FE_SSD_CACHE_GB=16.0`) | On NVMe SSD with `F_NOCACHE` I/O | **0 GiB RAM** |

**Runtime Safety Guard**:
- Set `mx.set_cache_limit(1 << 30)` (1 GiB) and `mx.set_wired_limit(min(max_recommended, 102 << 30))`.
- Load shards with `F_NOCACHE` + `mx.eval()` + `mx.clear_cache()` per shard so load-time peak matches steady-state weight size.

---

## 9. Runtime Feature Flags

| Env Flag | Default | Effect |
|---|---|---|
| `FE_BATCH` | `1` | `1`: continuous batched decode `[N, 1]`; `0`: `max_batch_size=1` (serialized decode) |
| `FE_PREFIX_CACHE` | `1` | `1`: paged KV blocks + SSM/PLE/QSA state checkpoint reuse; `0`: always cold prefill |
| `FE_SSD_CACHE` | `1` | `1`: spill/restore blocks & checkpoints via `cache_ssd/` (`F_NOCACHE` safetensors); `0`: RAM only |
| `FE_CHUNKED_PREFILL` | `1` | `1`: prefill in `FE_PREFILL_CHUNK` chunks interleaved with decode; `0`: one-shot prefill |
| `FE_PRIORITY` | `1` | `1`: short/foreground turns preempt cold long prefills at chunk boundaries; `0`: strict FIFO |
| `FE_FUSED_KERNELS` | `1` | `1`: Metal packed `gated_delta_kernel` + `@mx.compile` HC4/MoE/norm-gate + row-fused decode projections; `0`: pure-MLX reference ops |
| `FE_MTP` | `0` | `1`: enable Qwen4 4-stream MTP speculative decoding (`FE_MTP_DEPTH=3`); `0`: standard decode |
| `FE_KV_BITS` | `16` | `16` (BF16), `8` (Q8 g64), or `4` (Q4 g64) for QSA full-attention KV blocks |
| `FE_PREFILL_CHUNK` | `2048` | Prefill token budget per chunk (must be multiple of `FE_BLOCK_SIZE=256`) |
| `FE_BLOCK_SIZE` | `256` | Fixed KV block size in tokens |
| `FE_CHECKPOINT_STRIDE` | `2048` | Tokens between automatic SSM/PLE checkpoints (multiple of `FE_BLOCK_SIZE`) |
| `FE_SHORT_PROMPT_THRESHOLD` | `512` | Uncached prompt tokens `<=` threshold get foreground priority |
| `FE_RAM_CACHE_GB` | `4.0` | RAM prefix cache LRU budget in GiB |
| `FE_SSD_CACHE_GB` | `16.0` | SSD prefix cache LRU budget in GiB |

---

## 10. Verification & Testing Plan

### Phase 2 — Tiny Synthetic `qwen4_exp` Unit & Numerical Suite (Zero Full-Model Loads)
Using a tiny random-weight `Qwen4ExpConfig` (4 layers = 3 GDN + 1 QSA, `hidden=128`, `hc_count=4`, `hc_lowrank=32`, `Hk=2, Hv=6, Dk=Dv=32`, `Hq=4, Hkv=2, head_dim=32`, `indexer_budget=16, ratio=4`, `num_experts=8, top_k=2`, PLE at layer 1 with in-memory 4-bit g32 n-gram table, 1-layer MTP head, quantized mixed-precision weights):
1. **Batched decode == per-request decode**: 3 requests with different prompt lengths (`13`, `29`, `41` — covering dense AND sparse QSA `> 19`!) decoded simultaneously vs solo; max logit diff `< 1e-2` (BF16) and identical greedy argmax tokens.
2. **Prefix-cache hit == full recompute**: Shared prefix + divergent suffixes across 2 requests; verify block sharing (`refcount > 1`), exact SSM/PLE/QSA checkpoint restore, and identical greedy outputs + max logit diff `< 1e-3`.
3. **Chunked prefill == one-shot prefill**: Prefill a 60-token prompt in chunks of 16 vs one-shot 60; verify identical final logits and states.
4. **SSD round-trip == RAM**: Evict RAM blocks/checkpoints to temporary `cache_ssd/` via `F_NOCACHE` safetensors, reload on CPU stream, verify bit-identical tensors and identical continuation logits.
5. **Scheduler & priority tests (fake model)**: Verify foreground short turn preempts mid-prefill background long request within 1 chunk; verify `FE_PRIORITY=0` vs `1`, `FE_BATCH=0` vs `1`, `FE_CHUNKED_PREFILL=0` vs `1`, dynamic join/leave mid-decode, and OpenAI SSE + tool-call/reasoning parsing parity.

### Phase 3 — Full-Model Validation (Gated by `tools/live_gate.py`)
1. Wait until `python3 tools/live_gate.py` prints `GATE_OK`.
2. Capture `parity_live.json` on `:11234` before downtime window (read-only).
3. Enter short downtime window via `tools/window_down.sh` (with `trap tools/window_up.sh EXIT`).
4. Start `throttlelm` on `:11300`:
   - Greedy 3-prompt parity (`tools/parity_check.py`) vs `mlx-serve`
   - `tools/engine_bench.py`-style multi-bot runs: 2-bot & 4-bot (shared-prefix & unique-prefix, cold & warm), decode solo vs 2-bot/4-bot, and S7 short foreground turn during cold 18k prefill, plus flag ablations (e.g. SSD hit after RAM flush) and peak memory (`vmmap` + `mx.get_peak_memory`).
5. Restore live `:11234` via `tools/window_up.sh` + confirm PONG.
