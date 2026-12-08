; Safety invariants for apply_top_p and apply_min_p bounds (QF_LIA).
(set-logic QF_LIA)

; 1. apply_top_p: clamping num_dropped in [0, vocab_size] to vocab_size - 1
;    always yields a valid index in [0, vocab_size) even when top_p == 0 or
;    total_mass == 0, and keeps the maximum sorted entry alive.
(push)
(declare-const vocab_size Int)
(declare-const num_dropped Int)
(declare-const v_idx Int)
(declare-const v_max Int)

(assert (>= vocab_size 1))
(assert (<= 0 num_dropped))
(assert (<= num_dropped vocab_size))

(define-fun idx () Int
  (ite (<= num_dropped (- vocab_size 1)) num_dropped (- vocab_size 1)))

; Sorted non-decreasing values: v_idx <= v_max whenever idx <= vocab_size - 1.
(assert (=> (<= idx (- vocab_size 1)) (<= v_idx v_max)))

; Negation of: 0 <= idx < vocab_size and maximum entry satisfies !(v_max < v_idx).
(assert (not (and (<= 0 idx)
                  (< idx vocab_size)
                  (not (< v_max v_idx)))))
(check-sat)
(pop)

; 2. apply_min_p: clamping min_tokens_to_keep >= 1 to vocab_size >= 1 keeps
;    kth = -k_eff inside [-vocab_size, -1] for mx.argpartition.
(push)
(declare-const vocab_size Int)
(declare-const min_tokens Int)

(assert (>= vocab_size 1))
(assert (>= min_tokens 1))

(define-fun k_eff () Int
  (ite (<= min_tokens vocab_size) min_tokens vocab_size))
(define-fun kth () Int (- k_eff))

(assert (not (and (<= 1 k_eff)
                  (<= k_eff vocab_size)
                  (<= (- 0 vocab_size) kth)
                  (<= kth (- 1)))))
(check-sat)
(pop)
