"""Prompt Lookup Decoding (PLD) n-gram drafter, O(1) incremental index, runtime spec-gate,
and EV-based adaptive MTP depth controller matching mlx-serve.

Mirrors `mlx-serve-src`:
- `src/sdk/spec/pld_index.zig` & `src/engines/mlx/spec/mtp_lookup.zig`:
  O(1) incremental n-gram hash table + exact reverse-scan fallback (`find_pld_match`).
- `src/engines/mlx/spec/gates.zig`:
  Prompt-time repetition density gate (`ngram_repeat_score`, threshold `0.01`),
  runtime PLD yield gate (`YIELD_GATE_WARMUP=8`, `YIELD_GATE_MIN_YIELD=0.25`),
  mid-request re-enable (`tail_match_fraction` every `32` tokens, threshold `0.25`).
- `src/engines/mlx/spec/mtp/ev_plan.zig`:
  Per-position acceptance EMA & expected `tokens / round_ms` adaptive depth selection.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

SPEC_GATE_THRESHOLD: float = 0.01
RUNTIME_GATE_WARMUP: int = 5
RUNTIME_GATE_MIN_PER_DRAFT_RATE: float = 0.50
YIELD_GATE_WARMUP: int = 8
YIELD_GATE_MIN_YIELD: float = 0.25
SPEC_REENABLE_INTERVAL: int = 32
SPEC_REENABLE_WINDOW: int = 32
SPEC_REENABLE_MIN_FRACTION: float = 0.25
SPEC_REENABLE_MIN_TOKENS: int = 16


def find_pld_match(
    committed: Sequence[int],
    *,
    key_len: int = 3,
    max_draft: int = 5,
) -> list[int] | None:
    """Find the most recent prior occurrence of `committed[-key_len:]` and return up to
    `max_draft` following tokens (matching `PldLookup.findMatch` in `pld_index.zig:31-52`)."""
    n = len(committed)
    if key_len <= 0 or max_draft <= 0 or n <= key_len:
        return None
    key = committed[n - key_len : n]
    last_start = n - key_len
    k0 = key[0]
    for i in range(last_start - 1, -1, -1):
        if committed[i] != k0:
            continue
        match = True
        for j in range(1, key_len):
            if committed[i + j] != key[j]:
                match = False
                break
        if match:
            draft_start = i + key_len
            if draft_start >= n:
                return None
            take = min(max_draft, n - draft_start)
            if take <= 0:
                return None
            return [int(committed[draft_start + t]) for t in range(take)]
    return None


class PldIndex:
    """O(1) incremental n-gram index over committed tokens (prompt + generated).

    Stores the latest start position of every `key_len`-gram so lookup is O(1) even on
    18k-token contexts, while matching `find_pld_match` semantics identically.
    """

    def __init__(self, initial_tokens: Sequence[int], *, key_len: int = 3):
        self.key_len = max(1, int(key_len))
        self.tokens: list[int] = [int(t) for t in initial_tokens]
        # Map ngram -> (latest_pos, prev_pos) so trailing key itself doesn't shadow its prior hit!
        self._pos: dict[tuple[int, ...], tuple[int, int]] = {}
        self._indexed_end = 0
        self._index_up_to(len(self.tokens))

    def _index_up_to(self, end_len: int) -> None:
        k = self.key_len
        start_i = max(0, self._indexed_end - k + 1)
        limit = end_len - k + 1
        toks = self.tokens
        pos_map = self._pos
        for i in range(start_i, limit):
            gram = tuple(toks[i : i + k])
            cur = pos_map.get(gram)
            if cur is None:
                pos_map[gram] = (i, -1)
            elif cur[0] != i:
                pos_map[gram] = (i, cur[0])
        self._indexed_end = end_len

    def extend(self, new_tokens: Sequence[int]) -> None:
        if not new_tokens:
            return
        self.tokens.extend(int(t) for t in new_tokens)
        self._index_up_to(len(self.tokens))

    def find_match(self, *, max_draft: int = 5) -> list[int] | None:
        n = len(self.tokens)
        k = self.key_len
        if max_draft <= 0 or n <= k:
            return None
        last_start = n - k
        key = tuple(self.tokens[last_start:n])
        entry = self._pos.get(key)
        if entry is None:
            return None
        prior = entry[1] if entry[0] == last_start else entry[0]
        if prior < 0 or prior >= last_start:
            return None
        draft_start = prior + k
        take = min(max_draft, n - draft_start)
        if take <= 0:
            return None
        return [self.tokens[draft_start + t] for t in range(take)]


def ngram_repeat_score(tokens: Sequence[int], ngram_len: int = 3) -> float:
    """Fraction of distinct `ngram_len`-grams that appear >= 2 times (`pld_index.zig:73-109`)."""
    n_tok = len(tokens)
    if ngram_len <= 0 or n_tok < ngram_len:
        return 0.0
    counts: dict[tuple[int, ...], int] = {}
    end = n_tok - ngram_len + 1
    for i in range(end):
        g = tuple(tokens[i : i + ngram_len])
        counts[g] = counts.get(g, 0) + 1
    distinct = len(counts)
    if distinct == 0:
        return 0.0
    repeated = sum(1 for v in counts.values() if v >= 2)
    return repeated / distinct


def tail_match_fraction(
    committed: Sequence[int],
    *,
    window: int = SPEC_REENABLE_WINDOW,
    key_len: int = 3,
) -> float:
    """Fraction of the last `window` committed positions whose preceding `key_len`-gram
    occurred strictly earlier (`pld_index.zig:119-146`)."""
    n = len(committed)
    if key_len <= 0 or n <= key_len or window <= 0:
        return 0.0
    first = max(key_len, n - window)
    if first >= n:
        return 0.0
    earliest: dict[tuple[int, ...], int] = {}
    for pos in range(n - key_len):
        g = tuple(committed[pos : pos + key_len])
        if g not in earliest:
            earliest[g] = pos
    matched = 0
    total = 0
    for i in range(first, n):
        key = tuple(committed[i - key_len : i])
        total += 1
        prev_idx = earliest.get(key)
        if prev_idx is not None and prev_idx < i - key_len:
            matched += 1
    return matched / total if total > 0 else 0.0


@dataclass
class AdaptiveMtpDepth:
    """EV-maximizing adaptive MTP depth controller (mirrors `spec/mtp/ev_plan.zig` & `round_cost.zig`).

    Tracks per-position acceptance probability EMAs and anchor-normalized round latencies
    to choose the depth `d in [1..max_depth]` maximizing expected `tokens / ms`.

    Anchor normalization (from mlx-serve `round_cost.zig:525-543`):
    - Unmeasured depths scale proportionally with the most-sampled reference depth
      (`scale = measured[ref_d] / prior[ref_d]`) so a slow/busy run NEVER makes an
      unmeasured smaller depth look artificially cheap and collapse to `depth=1`.
    - Spike filter rejects outlier rounds (> 2.5x scaled prior, e.g. JIT compile / GC).
    - 5% hysteresis prevents thrashing between adjacent depths.
    """

    max_depth: int = 4
    ema_alpha: float = 0.15
    pos_ema: list[float] = field(default_factory=list)
    prior_ms: list[float] = field(default_factory=list)
    cost_ms: list[float] = field(default_factory=list)
    samples: list[int] = field(default_factory=list)
    rounds: int = 0
    cur_depth: int = 0
    disabled: bool = False
    disabled_steps: int = 0

    def __post_init__(self) -> None:
        md = max(1, self.max_depth)
        if not self.pos_ema:
            # Conservative seeded per-position accept priors (decay by ~0.78 per step)
            priors = [0.72, 0.58, 0.46, 0.36, 0.28, 0.22]
            self.pos_ema = [priors[i] if i < len(priors) else 0.20 for i in range(md)]
        if not self.prior_ms:
            # Calibrated Q8 Flash-V31-map round cost priors (draft + verify + lm_head, ms)
            base = [23.5, 29.5, 35.5, 42.0, 48.0, 54.0, 60.0]
            self.prior_ms = [base[i] if i < len(base) else 23.5 + 6.0 * i for i in range(md + 1)]
        if not self.cost_ms:
            self.cost_ms = list(self.prior_ms)
        if not self.samples:
            self.samples = [0 for _ in range(len(self.cost_ms))]
        if self.cur_depth <= 0:
            self.cur_depth = md

    def _anchor_scale(self) -> float:
        """Compute proportional scaling factor from the most-sampled measured depth."""
        best_d = -1
        best_n = 2  # Require >= 3 warm samples before anchoring
        for d, n in enumerate(self.samples):
            if d >= 1 and n > best_n:
                best_n = n
                best_d = d
        if best_d < 0:
            return 1.0
        return max(0.6, min(2.0, self.cost_ms[best_d] / max(1.0, self.prior_ms[best_d])))

    def effective_cost_ms(self, depth: int) -> float:
        d = min(max(0, depth), len(self.cost_ms) - 1)
        if self.samples[d] >= 3:
            return max(1.0, self.cost_ms[d])
        return max(1.0, self.prior_ms[d] * self._anchor_scale())

    def expected_tokens(self, depth: int) -> float:
        ev = 1.0
        prod = 1.0
        for i in range(min(depth, len(self.pos_ema))):
            prod *= self.pos_ema[i]
            ev += prod
        return ev

    def expected_tok_per_ms(self, depth: int) -> float:
        return self.expected_tokens(depth) / self.effective_cost_ms(depth)

    def choose_depth(self, rem_budget: int, *, adaptive: bool = True) -> int:
        cap = min(self.max_depth, max(0, rem_budget - 1))
        if cap <= 0:
            return 0
        if not adaptive or self.rounds < 8:
            self.cur_depth = cap
            return cap
        # Periodically relax stale higher-depth costs & untested pos_ema so an early unlucky
        # streak never permanently locks depth to d=1!
        if self.rounds % 10 == 0:
            scale = self._anchor_scale()
            for d in range(2, len(self.cost_ms)):
                if d != self.cur_depth and self.samples[d] > 0:
                    target = self.prior_ms[d] * scale
                    self.cost_ms[d] = 0.75 * self.cost_ms[d] + 0.25 * target
            for i in range(max(1, self.cur_depth), len(self.pos_ema)):
                target_p = min(0.85, self.pos_ema[i - 1] * 0.85)
                if self.pos_ema[i] < target_p:
                    self.pos_ema[i] = 0.70 * self.pos_ema[i] + 0.30 * target_p
        cur = min(max(1, self.cur_depth), cap)
        cur_rate = self.expected_tok_per_ms(cur)
        best_d = cur
        best_rate = cur_rate
        for d in range(1, cap + 1):
            rate = self.expected_tok_per_ms(d)
            if rate > best_rate:
                best_rate = rate
                best_d = d
        # 5% hysteresis prevents thrashing; when pos_ema[0] >= 0.55 require 8% edge to drop to d=1
        thresh = 1.08 if (best_d == 1 and cur > 1 and self.pos_ema[0] >= 0.55) else 1.05
        if best_d != cur and best_rate > cur_rate * thresh:
            self.cur_depth = best_d
        else:
            self.cur_depth = cur
        return self.cur_depth

    def record_round(self, drafted: int, accepted: int, elapsed_ms: float) -> None:
        self.rounds += 1
        a = self.ema_alpha
        # Update per-position conditional acceptance EMAs for every position tested
        tested = min(drafted, accepted + 1, len(self.pos_ema))
        for i in range(tested):
            hit = 1.0 if i < accepted else 0.0
            self.pos_ema[i] = (1.0 - a) * self.pos_ema[i] + a * hit
        # On full acceptance of a shallower depth, nudge the next untested position upward
        # so strong acceptance streaks naturally promote d=1 -> d=2 -> d=3 -> d=4!
        if accepted >= drafted and 0 < drafted < len(self.pos_ema):
            target_p = min(0.85, self.pos_ema[drafted - 1] * 0.85)
            if self.pos_ema[drafted] < target_p:
                self.pos_ema[drafted] = 0.80 * self.pos_ema[drafted] + 0.20 * target_p
        # Ignore the first 2 cold-JIT warmup rounds + extreme outliers (> 1.75x scaled prior)
        # so Metal pipeline compilation never poisons cost_ms[4] and collapses depth to 1!
        if self.rounds > 2 and 0 <= drafted < len(self.cost_ms) and elapsed_ms > 0.5:
            scale = self._anchor_scale()
            ref_est = self.prior_ms[drafted] * scale
            if elapsed_ms <= 1.75 * ref_est:
                n = self.samples[drafted]
                if n == 0:
                    self.cost_ms[drafted] = elapsed_ms
                else:
                    self.cost_ms[drafted] = 0.75 * self.cost_ms[drafted] + 0.25 * elapsed_ms
                self.samples[drafted] = n + 1


@dataclass
class SpecGateState:
    """Per-request speculative decoding gate matching `mlx-serve` `spec/gates.zig`."""

    pld_enabled: bool = False
    pld_disabled_runtime: bool = False
    pld_steps: int = 0
    pld_attempts: int = 0
    pld_accepted: int = 0
    pld_steps_since_reenable: int = 0

    mtp_enabled: bool = False
    mtp_attempts: int = 0
    mtp_accepted: int = 0
    mtp_drafts: int = 0

    @classmethod
    def for_request(
        cls,
        prompt_tokens: Sequence[int],
        *,
        enable_pld: bool,
        enable_mtp: bool,
        use_spec_gate: bool = True,
        key_len: int = 3,
    ) -> "SpecGateState":
        pld_on = enable_pld
        if pld_on and use_spec_gate:
            score = ngram_repeat_score(prompt_tokens, ngram_len=key_len)
            if score < SPEC_GATE_THRESHOLD:
                return cls(pld_enabled=True, pld_disabled_runtime=True, mtp_enabled=enable_mtp)
        return cls(pld_enabled=pld_on, pld_disabled_runtime=False, mtp_enabled=enable_mtp)

    def should_try_pld(
        self, committed: Sequence[int], generated_len: int, *, key_len: int = 3
    ) -> bool:
        if not self.pld_enabled:
            return False
        if self.pld_disabled_runtime:
            self.pld_steps_since_reenable += 1
            if (
                generated_len >= SPEC_REENABLE_MIN_TOKENS
                and self.pld_steps_since_reenable >= SPEC_REENABLE_INTERVAL
            ):
                self.pld_steps_since_reenable = 0
                if (
                    tail_match_fraction(
                        committed, window=SPEC_REENABLE_WINDOW, key_len=key_len
                    )
                    >= SPEC_REENABLE_MIN_FRACTION
                ):
                    self.pld_disabled_runtime = False
                    self.pld_steps = 0
                    self.pld_accepted = 0
                    return True
            return False
        return True

    def record_pld_step(self, *, used_lookup: bool, accepted: int) -> None:
        self.pld_steps += 1
        if used_lookup:
            self.pld_attempts += 1
            self.pld_accepted += accepted
        if self.pld_steps >= YIELD_GATE_WARMUP:
            if (self.pld_accepted / self.pld_steps) < YIELD_GATE_MIN_YIELD:
                self.pld_disabled_runtime = True
                self.pld_steps_since_reenable = 0
