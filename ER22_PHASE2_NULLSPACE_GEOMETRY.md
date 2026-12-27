# ER-22 Phase 2: full-nullspace completion geometry and differentiable factor bridge

**Date:** 27 December 2026  
**Branch target:** ngmd-v4-foundation  
**Status:** dimension-safe completion module, Torch factor bridge, and regression suite committed; CI status tracked separately.

## 1. Exact completion geometry

For fixed first and second factors, the third-factor completion equations are

\[
ZQ=0,\qquad PQ=I_9,\qquad Q=W^T.
\]

If \(N\) spans the complete kernel of \(Z\), a completion exists exactly when

\[
\operatorname{rank}(PN)=9.
\]

For 22 terms, nullity at least nine is equivalent to rank(Z) at most 13. Tail-13 collapse is necessary but not sufficient: the restricted map P|ker(Z) must also be onto.

The prior V3 objective selected only the last nine right-singular vectors. This represents the whole kernel only when nullity is exactly nine. When nullity is larger, an arbitrary nine-dimensional slice can miss directions needed for surjectivity.

## 2. Per-term gauge balancing

Each term permits an independent nonzero shared rescaling of its Z and P columns, with the inverse scaling absorbed into the corresponding row of Q. The module normalizes each joint column [Z[:,s];P[:,s]] to unit norm (leaving an exactly zero joint column unchanged). Under arbitrary nonzero term rescaling, the balanced columns change at most by signs, so the geometry and smooth surrogate do not depend on this redundant gauge.

The minimum-norm right inverse is computed in balanced coordinates and then mapped back. The mapped result is a valid completion in original coordinates; it is not necessarily the minimum-norm completion in the original unbalanced coordinates.

## 3. Smooth surrogate

The differentiable whole-kernel filter is

\[
K_\epsilon=\epsilon(Z_b^TZ_b+\epsilon I)^{-1},
\qquad \epsilon=\rho\,\sigma_{\max}(Z_b)^2.
\]

As \(\rho\to0^+\) for fixed rank, this approaches the orthogonal projector onto the full kernel. The surrogate combines a normalized singular-value tail energy (target rank 13) with a scale-free output-surjectivity ratio. The ridge leaks through nonzero singular directions, so this is a training signal, not an exact rank certificate. Exact candidates must pass the 729-entry verifier.

## 4. Differentiable U,V to Z,P bridge

The new Torch builder creates the same 72-by-r Z matrix and 9-by-r P matrix as the exact integer builder, using the same row ordering and path contrasts. The operations remain differentiable with respect to trainable U and V.

The factor-level API now consists of:
- build_ZP_torch(U,V): construct Z and P from real 9-by-r factors;
- factor_completion_objective(U,V): return Z, P, the rank-tail loss, and whole-kernel surjectivity loss;
- full_nullspace_geometry(Z,P): compute the complete numerical kernel and explicit W completion when feasible.

This recreates the differentiable factor-to-(Z,P) path missing from the public V3 source. It is a tested bridge, not yet connected to the main solve_real_tensor LM loop.

## 5. Regression suite and controls

**14 local tests pass.** They cover:
- exact rank-13/nullity-9 and rank-12/nullity-10 synthetic completions;
- a constructed example where an arbitrary nine-dimensional slice fails but the full kernel succeeds;
- insufficient nullity and deficient output map rank;
- finite gradients and common-scale invariance;
- independent signed per-term gauge invariance;
- exact agreement between Torch and integer Z/P builders;
- gradients from factor-level loss back to U and V;
- a full 729-entry numerical reconstruction using W completed from Laderman's exact rank-23 U,V factors.

The Laderman control is not a rank-22 candidate. It shows that the new path reproduces the exact integer Z/P construction and can numerically recover a valid third factor for a known rank-23 decomposition.

## 6. Limitations and next step

- Numerical SVD ranks depend on tolerances and conditioning; they are not exact rank proofs.
- The factor-level surrogate constrains necessary completion geometry but does not directly minimize the full 729-entry reconstruction residual.
- The public repository did not contain the original integrated V3 search objective. The new bridge is therefore not yet wired into NGMD's solve_real_tensor LM loop.
- Next: make a dedicated NGMD search driver using this factor-level objective, first test recovery on planted decompositions, and only then launch a fresh unrestricted real 22-term search.
- No Rank-22 candidate has been found.
