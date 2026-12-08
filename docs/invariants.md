# Formal Invariants

The SMT-LIB2 proofs in `tests/proofs/` verify the boundary and indexing invariants enforced across KV cache rotation, sampling filters, and Gemma3 attention masks. Each proof encodes the negated safety condition in `QF_LIA` and is checked with `z3 -T:15 -smt2` (expecting `unsat` for every query).

## KV Cache (`tests/proofs/kv_cache.smt2`)

- **Non-negative `left_padding` across rotation and `extend`**: `BatchRotatingKVCache._update_concat` and `BatchRotatingKVCache._update_in_place` clamp `left_padding` at zero (`mx.maximum(left_padding - delta, 0)`), and `BatchRotatingKVCache.extend` clamps `c.left_padding` before adding `left = max_idx - c.position`. Consequently, `left_padding >= 0` holds after arbitrary rotations, and every zero-padded column `[0, left)` prepended during `extend` remains strictly below `left_padding` (`r < lp_ext`) and masked `False`.
- **Bounded `trim(n)`**: `RotatingKVCache.trim` and `BatchRotatingKVCache.trim` return `0` whenever `not self.is_trimmable()` or `n <= 0`, and otherwise clamp `n` by `min(offset, position, n)` so neither `offset` nor `position` can ever become negative.

## Sampling Bounds (`tests/proofs/sampling_bounds.smt2`)

- **`apply_top_p` index safety**: `num_dropped` sums `vocab_size` boolean comparisons and therefore lies in `[0, vocab_size]`. Clamping `num_dropped` with `mx.minimum(num_dropped, vocab_size - 1)` keeps `take_along_axis` strictly within `[0, vocab_size)` even when `top_p == 0.0` or `total_mass == 0.0`, and preserves at least the maximum-logit token when input logits are finite.
- **`apply_min_p` safety**: `min_p == 0.0` returns `logprobs` directly without evaluating `math.log(0.0)`, and `min_tokens_to_keep` is clamped to `vocab_size` so `argpartition(..., kth=-k_eff)` always indexes within `[-vocab_size, -1]`.

## Attention Keys (`tests/proofs/attention_keys.smt2`)

- **Negative-key isolation in `cached_attention_mask`**: When `key_length > query_offset + query_length`, key coordinates `k = (end - key_length) + k_rel` start negative. Clamping `prompt_keys` and `prompt_queries` to `[0, prompt_length - 1]` prevents negative indices from aliasing the tail of `prompt_mask` or `image_blocks`, while `keys >= 0` forces every slot with `k < 0` to `False`.
- **Sliding-window distance bound**: Causal keys surviving `k > q - window_size` satisfy `0 <= q - k < window_size`.
