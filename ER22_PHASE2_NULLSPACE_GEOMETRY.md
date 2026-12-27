# ER-22 Phase 2: full-nullspace completion geometry

**Date:** 27 December 2026  
**Branch target:** \`ngmd-v4-foundation\`  
**Status:** numerical completion module and regression tests implemented locally; not yet run in GitHub Actions at the time of this document.

## 1. Why Phase 2 was necessary

For fixed first and second factors, the third-factor completion system is

\[
ZQ=0,\qquad PQ=I_9,\qquad Q=W^T.
\]

If \(N\) is a basis matrix for \(\ker Z\), all columns of \(Q\) must lie in that kernel. Thus the completion condition is

\[
\operatorname{rank}(PN)=9.
\]

The previous V3 training objective selected only the last nine right-singular vectors. That is valid only when \(\dim\ker Z=9\), i.e. when \(\operatorname{rank}Z=13\) for 22 columns. If \(\operatorname{rank}Z<13\), the kernel has more than nine dimensions, and an arbitrary nine-dimensional slice can miss directions needed to make \(P|_{\ker Z}\) surjective.

## 2. Basis-independent exact condition

Let \(N\in\mathbb R^{22\times k}\) have orthonormal columns spanning the complete kernel, where \(k=22-\operatorname{rank}Z\). Set

\[
A=PN\in\mathbb R^{9\times k}.
\]

A completion exists exactly when \(k\ge9\) and \(A\) has full row rank. Equivalently,

\[
G=AA^T=P\Pi_{\ker Z}P^T\succ0,
\qquad \Pi_{\ker Z}=NN^T.
\]

When this holds, a minimum-norm right inverse gives

\[
Q=NA^+,
\]

so \(ZQ=ZN A^+=0\) and \(PQ=PN A^+=AA^+=I_9\). The code computes the full right nullspace with a full SVD and uses the SVD-based pseudoinverse of \(A\), avoiding a normal-equation solve that would square the condition number.

For \(r=22\), \(k\ge9\) implies \(\operatorname{rank}Z\le13\). Tail-13 collapse is therefore necessary, but not sufficient: output surjectivity is also required.

## 3. Smooth training surrogate

Hard numerical-rank decisions are not suitable as the only differentiable training signal. The new module supplies

\[
K_\epsilon=\epsilon(Z^TZ+\epsilon I)^{-1},
\qquad
\epsilon=\rho\,\sigma_{\max}(Z)^2.
\]

For fixed rank and as \(\rho\to0^+\), this approaches the orthogonal projector onto \(\ker Z\). It acts on the whole column space and is invariant under right-nullspace basis rotations. Relative ridge scaling makes it invariant under common nonzero scaling of \(Z\).

The module reports two separate quantities:

- Rank-tail energy:
  \[
  E_{\rm tail}=\frac{\sum_{i=14}^{22}\sigma_i(Z)^2}{\sum_{i=1}^{22}\sigma_i(Z)^2}.
  \]
- Scale-free output-surjectivity ratio:
  \[
  \mu=\frac{\lambda_{\min}(P K_\epsilon P^T)}{\operatorname{tr}(P K_\epsilon P^T)/9}.
  \]

The equal-weight sum returned by the module is only a convenience for experimentation, not a calibrated production loss. The ridge leaks softly through nonzero singular directions, so the tail penalty and exact full-nullspace audit must remain separate. Low surrogate loss is not a rank certificate.

## 4. Implementation

\`rank22_nullspace_completion.py\` provides:

- \`full_nullspace_geometry\`: complete SVD kernel basis, basis-independent restriction rank, and completion diagnostics;
- \`complete_third_factor\`: convenience wrapper returning \(Q=W^T\) and \(W\) when completion is numerically feasible;
- \`smooth_completion_objective\`: differentiable rank-tail and whole-kernel surjectivity metrics for Torch training.

The implementation rejects non-finite and complex inputs, validates dimensions, and labels rank decisions as numerical estimates. Candidate factors must still pass the exact verifier in \`rank22_exact_benchmark.py\`.

## 5. Regression tests

The tests cover:

1. rank(Z)=13 / nullity 9 and successful completion;
2. rank(Z)=12 / nullity 10 and successful completion using all kernel directions;
3. a constructed example where an arbitrary nine-dimensional slice has restricted rank 8 although the full-kernel restriction has rank 9;
4. rank(Z)=14 / nullity 8 and failure to complete nine outputs;
5. nullity at least nine but deficient \(P|_{\ker Z}\);
6. finite gradient propagation through the smooth surrogate;
7. scale invariance of normalized metrics;
8. invalid dimensions and non-finite inputs.

**Local result:** 8 unit tests passed under the installed PyTorch runtime.

## 6. Limitations and next integration step

- Tests use synthetic \((Z,P)\) pairs. They validate the linear completion geometry and implementation, not a new matrix-multiplication decomposition.
- Numerical SVD rank depends on tolerance and conditioning; it is not an exact rank proof.
- The integrated V3 notebook/objective source was not found in the public branch during Phase 2. This is a tested replacement component, not yet wired into the unavailable V3 training loop.
- Next, restore the actual V3 source or recreate its differentiable factor-to-\((Z,P)\) path, call this objective inside NGMD, and run positive-control recovery experiments before a fresh 22-term search.
- No Rank-22 candidate has been found.
