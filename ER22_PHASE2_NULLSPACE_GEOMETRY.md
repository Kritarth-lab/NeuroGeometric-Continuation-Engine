# ER-22 Phase 2: full-nullspace completion geometry

**Date:** 27 December 2026  
**Branch target:** ngmd-v4-foundation  
**Status:** dimension-safe replacement component and regression suite committed; GitHub Actions status tracked separately.

## 1. Why Phase 2 was necessary

For fixed first and second factors, the third-factor completion system is

\[
ZQ=0,\qquad PQ=I_9,\qquad Q=W^T.
\]

If the columns of \(N\) span the complete kernel of \(Z\), every column of \(Q\) must lie in that kernel. A completion exists exactly when

\[
\operatorname{rank}(PN)=9.
\]

The previous V3 training objective selected only the last nine right-singular vectors. This represents the whole kernel only when \(\dim\ker Z=9\), i.e. \(\operatorname{rank}Z=13\) for 22 columns. If \(\operatorname{rank}Z<13\), the kernel has more than nine dimensions, and an arbitrary nine-dimensional slice can miss directions required for surjectivity.

## 2. Basis-independent completion and solution

Let \(N\in\mathbb R^{22\times k}\) have orthonormal columns spanning the complete kernel and set

\[
A=PN\in\mathbb R^{9\times k}.
\]

A completion exists iff \(k\ge9\) and \(A\) has full row rank. Equivalently,

\[
G=AA^T=P\Pi_{\ker Z}P^T\succ0,\qquad \Pi_{\ker Z}=NN^T.
\]

When this holds, a minimum-norm right inverse in the selected coordinate gauge gives

\[
Q=NA^+,
\]

so \(ZQ=0\) and \(PQ=AA^+=I_9\). The implementation uses an SVD-based pseudoinverse.

For 22 columns, \(k\ge9\) implies \(\operatorname{rank}Z\le13\). Tail-13 collapse is necessary, but not sufficient: output surjectivity is also required.

## 3. Per-term gauge normalization

Each term admits an independent nonzero rescaling of its shared \(Z\)- and \(P\)-columns, with the matching inverse rescaling absorbed into the corresponding row of \(Q\).

The module forms joint column norms

\[
\eta_s=\left\|\begin{bmatrix}Z_{:,s}\\P_{:,s}\end{bmatrix}\right\|_2
\]

and analyzes balanced matrices

\[
Z_b=ZD,\qquad P_b=PD,\qquad D=\operatorname{diag}(\eta_s^{-1}),
\]

leaving an exactly zero joint column unchanged. Under arbitrary nonzero per-term rescaling, the balanced columns change at most by signs. Thus the nullspace-surjectivity geometry and smooth objective are invariant to this redundant term gauge. If \(Q_b\) is a completion in balanced coordinates, the original-coordinate completion is \(Q=DQ_b\).

The minimum-norm claim applies to the balanced coordinates; after mapping back, the result is a valid completion in the original coordinates, not necessarily the minimum-norm completion there.

## 4. Smooth training surrogate

The module uses

\[
K_\epsilon=\epsilon(Z_b^TZ_b+\epsilon I)^{-1},
\qquad \epsilon=\rho\,\sigma_{\max}(Z_b)^2.
\]

For fixed rank and as \(\rho\to0^+\), this approaches the orthogonal projector onto \(\ker Z_b\). It acts on the whole column space rather than selecting a fixed number of singular vectors.

The module reports normalized tail energy after the target rank and a scale-free output-surjectivity ratio

\[
\mu=\frac{\lambda_{\min}(P_bK_\epsilon P_b^T)}
{\operatorname{tr}(P_bK_\epsilon P_b^T)/9}.
\]

Both are invariant under independent nonzero shared column scalings of \((Z,P)\). An equal-weight sum is provided only for experimentation, not as a calibrated production loss. The ridge leaks softly through nonzero singular directions; low surrogate loss is not an exact rank or surjectivity certificate.

## 5. Implementation and tests

rank22_nullspace_completion.py provides complete-nullspace analysis, explicit third-factor completion, and a differentiable rank-tail/whole-kernel surrogate. It rejects complex and non-finite inputs, validates dimensions, reports numerical rank tolerances, and maps balanced-coordinate completions back to the original term gauge.

The 11 tests cover rank-13/nullity-9 completion, rank-12/nullity-10 completion, a counterexample to arbitrary nine-dimensional slicing, nullity below nine, deficient restricted-map rank, gradient propagation, common-scale invariance, independent signed per-term gauge invariance, completion after independent per-term scaling, invalid inputs, and compatibility with the exact Laderman 23-term positive control.

**Local result:** 11 unit tests passed. The Laderman test checks the exact integer Z/P/W identities and independently constructs a numerical completion from its U,V factors. This remains a rank-23 positive control, not a Rank-22 candidate.

## 6. Limitations and next integration step

- Synthetic (Z,P) tests validate completion geometry but do not constitute a new matrix-multiplication algorithm.
- The Laderman test is a known rank-23 control, not a Rank-22 discovery.
- Numerical SVD rank depends on tolerance and conditioning; it is not an exact rank proof.
- The integrated V3 notebook/objective source was not found in the public branch. This committed module is a tested replacement component, not yet wired into that unavailable V3 training loop.
- Next, restore the V3 source or recreate the differentiable factor-to-(Z,P) path, integrate this objective, and run a controlled planted-decomposition recovery test before a fresh Rank-22 search.
- No Rank-22 candidate has been found.
