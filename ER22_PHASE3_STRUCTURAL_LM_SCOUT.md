# ER-22 Phase 3: structure-first damped-least-squares scout

**Date:** 27 December 2026  
**Branch:** `ngmd-v4-foundation`  
**Status:** driver and tests prepared; local pilot completed; CI smoke step added in the corresponding branch commit.

## 1. Purpose

Phase 2 supplied a differentiable map from the first two factor matrices to the ER-22 constraint matrices. Phase 3 turns that into a dedicated search driver which uses NGMD's existing SVD-based damped-least-squares step, Jacobian differentiation and backtracking line search.

This is a structural scout over the first two factors, not a full 729-entry CP fit. It targets the necessary completion constraints for rank 22:

- `rank(Z) <= 13`;
- the restriction of `P` to the complete kernel of `Z` is onto the nine output coordinates.

For fixed U,V, these conditions are also sufficient to construct W in exact arithmetic. The numerical implementation is tolerance-dependent and cannot certify exact rank.

## 2. Parameterization and residual

The driver optimizes two real matrices `U,V` of shape 9-by-22. Each column is normalized to unit Euclidean norm; this is a valid gauge choice for nonzero rank-one terms because the remaining scale can be absorbed into W.

The residual vector has ten components:

1. the nine singular values `sigma_14,...,sigma_22` of Z, normalized by the Frobenius norm of the singular-value vector;
2. a one-sided barrier that penalizes the smooth output-surjectivity ratio when it falls below a small target threshold.

The smooth kernel filter uses the Phase 2 relative-ridge projector. A three-stage ridge continuation schedule is used to progressively reduce leakage through nonzero singular directions. Each Gauss-Newton proposal is computed using `neuro_geometric_engine.damped_least_squares`, with `torch.func.jacrev` and backtracking.

The loss is a heuristic residualization of the necessary geometry. It is not equivalent to the full tensor reconstruction loss, and low surrogate residual alone does not imply rank 22.

## 3. Controlled pilot: all 23 Laderman deletions

We generated 23 separate 22-column starts by deleting each possible single product from the exact 23-product Laderman decomposition. Each start received one LM step at each of three ridge levels:

`1e-2 -> 1e-3 -> 1e-4`.

Local PyTorch CPU results:

- 23 starts tested;
- all 23 accepted all three steps;
- all 23 reduced the structural surrogate residual;
- initial surrogate residual range: approximately 0.0680 to 1.0163;
- final surrogate residual range: approximately 0.0343 to 0.3492;
- estimated `rank(Z)` remained 22 for every start;
- estimated nullity remained zero for every start;
- no numerical W completion was available;
- no Rank-22 candidate was found.

Best short-run start was `laderman_drop_23`, with residual decreasing from approximately 0.068008 to 0.034329. This is movement in the surrogate only. It did not approach the required exact nullity of at least nine. Three steps per ridge are a smoke pilot, not a serious convergence run.

The full per-start results are recorded in `rank22_laderman_deletion_sweep_summary.json`. The script's full output additionally contains U and V arrays for reproducibility.

## 4. Files

- `rank22_structural_search.py`: multi-start structural LM scout and CLI.
- `tests/test_rank22_structural_search.py`: parameter-gauge, differentiability, initialization and one-step driver tests.
- `rank22_nullspace_completion.py`: Phase 2 full-nullspace and factor-to-ZP bridge.
- `ER22_PHASE2_NULLSPACE_GEOMETRY.md`: completion derivation and Phase 2 limitations.

## 5. Interpretation and next action

This pilot shows that the new LM residual and line-search path executes and reduces its own surrogate on controlled starts. It does **not** show a near-solution: every candidate still has full numerical rank 22 for Z, whereas a valid 22-term completion requires rank at most 13.

The next research step should not simply increase steps on the same deletion starts. We need either stronger structural restrictions that reduce the dimension of the search, or additional initialization families informed by matrix-rank profiles of the 3-by-3 factor matrices. We should then use longer continuation runs and retain only starts that improve actual nullity/surjectivity diagnostics. Any candidate must ultimately reconstruct all 729 tensor coefficients and pass exact or rigorous algebraic verification.

No Rank-22 decomposition has been found.