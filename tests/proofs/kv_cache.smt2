; Safety invariants for BatchRotatingKVCache and RotatingKVCache (QF_LIA).
(set-logic QF_LIA)

; 1. Clamped left_padding remains non-negative across multiple rotations and
;    masks every zero-padded slot prepended during BatchRotatingKVCache.extend.
(push)
(declare-const lp0 Int)
(declare-const s1 Int)
(declare-const s2 Int)
(declare-const ext_left Int)
(declare-const r Int)

(assert (>= lp0 0))
(assert (>= s1 1))
(assert (>= s2 1))
(assert (>= ext_left 0))
(assert (<= 0 r))
(assert (< r ext_left))

(define-fun clamp_sub ((lp Int) (s Int)) Int
  (ite (>= (- lp s) 0) (- lp s) 0))

(define-fun lp1 () Int (clamp_sub lp0 s1))
(define-fun lp2 () Int (clamp_sub lp1 s2))
(define-fun lp_ext () Int (+ lp2 ext_left))

; Negation of: lp1 >= 0, lp2 >= 0, lp_ext >= ext_left, and prepended slot r < lp_ext.
(assert (not (and (>= lp1 0)
                  (>= lp2 0)
                  (>= lp_ext ext_left)
                  (< r lp_ext))))
(check-sat)
(pop)

; 2. RotatingKVCache.trim / BatchRotatingKVCache.trim preserves non-negative
;    offset and position and stays a no-op when not trimmable or n <= 0.
(push)
(declare-const max_size Int)
(declare-const offset Int)
(declare-const position Int)
(declare-const n Int)
(declare-const rotated Bool)

(assert (>= max_size 1))
(assert (>= offset 0))
(assert (>= position 0))

(define-fun is_trimmable () Bool (and (not rotated) (< offset max_size)))
(define-fun min2 ((a Int) (b Int)) Int (ite (<= a b) a b))
(define-fun n_eff () Int
  (ite (and is_trimmable (> n 0))
       (min2 offset (min2 position n))
       0))
(define-fun offset_next () Int (- offset n_eff))
(define-fun pos_next () Int (- position n_eff))

(assert (not (and (>= n_eff 0)
                  (>= offset_next 0)
                  (>= pos_next 0)
                  (=> (not is_trimmable) (and (= n_eff 0) (= offset_next offset) (= pos_next position))))))
(check-sat)
(pop)
