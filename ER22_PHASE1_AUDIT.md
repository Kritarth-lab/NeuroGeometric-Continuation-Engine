# ER-22 Phase 1: exact target benchmark and negative-space derivation

**Date:** 27 December 2026  
**Branch:** ngmd-v4-foundation

## 1. Exact problem definition

Use row-major coordinates for two 3x3 matrices. Define the structure tensor

\[
T_{(i,j),(k,\ell),(m,n)}=\delta_{i,m}\delta_{j,k}\delta_{\ell,n}.
\]

It has shape 9 x 9 x 9: 729 coefficients, exactly 27 equal to one and the rest zero. A rank-r decomposition is

\[
T_{abc}=\sum_{s=1}^r U_{as}V_{bs}W_{cs}.
\]

The Rank-22 objective is r=22 with unrestricted real factors.

## 2. Exact 23-term positive control

\`rank22_exact_benchmark.py\` encodes Laderman's 23-product algorithm as integer factor matrices U,V,W of shape 9 x 23. It contracts every one of the 729 tensor coefficients with exact Python integer arithmetic. The exact verifier rejects floating-point factor inputs; the separate numerical residual function is exploratory only.

The test suite also checks the negative-space equations on the same control and checks that corrupted factors are rejected.

**Local result:** 729/729 coefficients checked, 27 target nonzeros, zero mismatches, maximum absolute error zero. The negative-space check also passes exactly: 648 entries of ZW^T and 81 entries of PW^T-I_9, all zero. The repository CI workflow runs this benchmark and its unit tests.

This validates indexing, factor orientation and both verifier pathways. It is not a Rank-22 candidate and does not prove a lower bound of 22.

## 3. Exact derivation of the ER-22 negative-space condition

For fixed first and second factor matrices U,V in R^(9 x r), let the row vector for an elementary product be

\[
p_{i,j,k,\ell}=U_{(i,j),:}\odot V_{(k,\ell),:}\in\mathbb R^r.
\]

Let Q=W^T in R^(r x 9). The full tensor identity is equivalent to

\[
p_{i,j,k,\ell}Q =
\begin{cases}
0 & j\ne k,\\
e_{i,\ell}^T & j=k.
\end{cases}
\]

There are 54 forbidden middle-index paths (j != k). For each output (i,ell), there are three legal paths, with middle index j=k=1,2,3. The three legal path vectors must all map to the same output basis vector.

Construct Z by stacking:
1. the 54 forbidden path vectors; and
2. for each (i,ell), two independent differences between the three legal paths.

Construct P with one of the three legal path vectors per output. This produces Z in R^(72 x r) and P in R^(9 x r). Then

\[
\boxed{T=\sum_s u_s\otimes v_s\otimes w_s
\quad\Longleftrightarrow\quad ZQ=0,\;PQ=I_9.}
\]

The code uses the integer contrast basis p_1-p_2 and p_1-p_3. The integrated V3 notebook uses orthonormal contrasts and an average. These are invertible row changes within the same contrast and legal-path row spaces, so they express the same equations without introducing irrational constants.

### Necessary and sufficient condition for completing W

A Q satisfying ZQ=0 and PQ=I_9 exists if and only if P maps ker(Z) onto R^9. If N is any matrix whose columns form a basis of ker(Z), this is

\[
\operatorname{rank}(PN)=9.
\]

Because Q has nine independent columns, dim ker(Z) >= 9. Therefore

\[
\boxed{\operatorname{rank}(Z)\le r-9.}
\]

For r=22, rank(Z)<=13 is necessary. Together with rank(PN)=9, it is sufficient to recover W once U,V are fixed.

**This establishes that the V2 tail-13 collapse target is mathematically necessary, not an arbitrary heuristic.** But approximate tail energy is only an optimization loss. A small tail is not exact rank, and it is not enough without the output-surjectivity condition rank(PN)=9.

## 4. V3 implementation audit

The V3 notebook constructs the correct 54 forbidden rows, 18 contrast rows and 9 average rows. Its joint column scaling of [Z;P] preserves the exact conditions whenever every scale is nonzero. Its gauge undoing is also consistent: if Z_g=ZD and P_g=PD, then Q_original=D Q_g recovers the original-gauge equations.

One important limitation was found in \`er22_training_objective\`: it always uses only the bottom nine right-singular vectors of Z. This is appropriate when rank(Z)=13 exactly, so dim ker(Z)=9. If rank(Z)<13, the kernel has more than nine dimensions; an arbitrary nine-dimensional slice can make P look poorly conditioned even when P restricted to the full kernel has rank 9. The V3 diagnostic function attempts to handle this larger-kernel case by estimating the full nullspace and selecting an output-preserving subspace, but the training objective does not implement the same general treatment.

Numerical rank tolerance, finite gauge epsilon, and floating-point SVD remain diagnostics, not exact rank proofs.

## 5. V1/V2 forensic status

The available summary logs report:
- V1: asymmetric Stiefel/nullspace search; estimated effective rank 22/22; reported 729-Brent error around 5.81-6.00.
- V2: tail-9 singular-value collapse targeting rank(Z)<=13; estimated effective rank remained 22/22; reported 729-Brent error around 6.47-6.62.

The complete standalone V1/V2 training scripts, candidate factor snapshots and seed-level run records were not recovered in the Library or public research branch during this audit. The integrated notebook provides the V3 mathematical construction, but not enough provenance to reproduce every V1/V2 metric. The reported residuals are therefore recorded as author-supplied experiment summaries, not independently recomputed values.

The new derivation does validate the mathematical reason for rank(Z)<=13. It does not retrospectively prove that the V1/V2 code optimized the intended arrays or that every reported Brent residual used the correct tensor index convention.

## 6. Phase-1 result

- Exact 729-entry target: implemented.
- Exact Laderman 23-term control: implemented and verified locally.
- Exact negative-space equations: implemented and verified on Laderman control.
- Rank(Z)<=r-9 and rank(P|ker Z)=9: derived as necessary and sufficient for completing W after U,V are fixed.
- V3 objective limitation for nullity greater than nine: identified.
- V1/V2 code-level reproduction: still blocked by missing source and run artifacts.
- Rank-22 candidate: not found in this phase.

## References

- J. D. Laderman, “A noncommutative algorithm for multiplying 3 x 3 matrices using 23 multiplications,” *Bulletin of the American Mathematical Society* 82 (1976), 126-128.
- Laderman's scheme transcription and checked implementation: https://algorithm.tamnd.com/laderman-algorithm/
