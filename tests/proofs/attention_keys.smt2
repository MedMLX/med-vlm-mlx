; Safety invariants for cached_attention_mask key/query indexing (QF_LIA).
(set-logic QF_LIA)

; 1. Clamping prompt_keys and prompt_queries to [0, prompt_length - 1] and
;    gating key validity by keys >= 0 prevents negative-key tail aliasing when
;    key_length > query_offset + query_length.
(push)
(declare-const prompt_length Int)
(declare-const query_offset Int)
(declare-const query_length Int)
(declare-const key_length Int)
(declare-const q_rel Int)
(declare-const k_rel Int)
(declare-const raw_allowed Bool)

(assert (>= prompt_length 1))
(assert (>= query_offset 0))
(assert (>= query_length 1))
(assert (>= key_length 1))
(assert (<= 0 q_rel))
(assert (< q_rel query_length))
(assert (<= 0 k_rel))
(assert (< k_rel key_length))

(define-fun end_pos () Int (+ query_offset query_length))
(define-fun q () Int (+ query_offset q_rel))
(define-fun k () Int (+ (- end_pos key_length) k_rel))

(define-fun clamp_idx ((x Int) (hi Int)) Int
  (ite (< x 0) 0 (ite (> x hi) hi x)))

(define-fun pq () Int (clamp_idx q (- prompt_length 1)))
(define-fun pk () Int (clamp_idx k (- prompt_length 1)))
(define-fun nonneg () Bool (>= k 0))
(define-fun mask_bit () Bool (and nonneg raw_allowed))

(assert (not (and (<= 0 pq)
                  (< pq prompt_length)
                  (<= 0 pk)
                  (< pk prompt_length)
                  (=> (< k 0) (not mask_bit)))))
(check-sat)
(pop)

; 2. Sliding-window causal constraint bounds query-to-key distance in [0, window_size).
(push)
(declare-const q Int)
(declare-const k Int)
(declare-const window_size Int)

(assert (>= window_size 1))
(assert (>= q k))
(assert (> k (- q window_size)))

(assert (not (and (>= (- q k) 0) (< (- q k) window_size))))
(check-sat)
(pop)
