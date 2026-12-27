# ER-22 Phase 3: structure-first damped-least-squares scout

**Date:** 27 December 2026  
**Branch:** ngmd-v4-foundation

## Method

The driver searches over real 9-by-22 first and second factor matrices. It normalizes each factor column to fix two per-term scale gauges, builds the ER-22 matrices Z and P, and minimizes a ten-component residual: the nine normalized tail singular values of Z after the 13th, plus a one-sided penalty when the smooth whole-kernel output-surjectivity ratio is below a small threshold.

Gauss-Newton steps use NGMD's existing SVD-based damped-least-squares routine, torch.func.jacrev, backtracking, and a three-stage relative-ridge continuation schedule. This is a structural scout over U,V, not a full 729-entry CP reconstruction objective. A small surrogate loss is not a decomposition certificate.

## Controlled pilot: all 23 Laderman deletions

We formed 23 separate 22-column initializations by deleting each possible single term from the exact Laderman rank-23 decomposition. Each start received one LM step at each ridge level: 1e-2, 1e-3, and 1e-4.

Local CPU results:

- 23 starts tested; all 23 accepted all three steps.
- All 23 decreased the structural surrogate residual.
- Initial residual range: 0.0680 to 1.0163.
- Final residual range: 0.0343 to 0.3492.
- Every final Z still had estimated numerical rank 22 and nullity zero.
- No numerical third-factor completion was available.
- No Rank-22 candidate was found.

The best short-run start was laderman_drop_23, decreasing from approximately 0.068008 to 0.034329. This is surrogate movement only; it did not approach the required nullity of at least nine. Three steps across the ridge schedule are a smoke pilot, not a serious convergence run.

## Files and limitations

- rank22_structural_search.py: standalone multi-start structural LM scout.
- tests/test_rank22_structural_search.py: five parameterization, gradient, initialization, and driver tests.
- The original V3 notebook objective is not wired into NGMD's solve_real_tensor loop. This driver reuses the engine's damped-least-squares kernel; the learned navigator policy is not used.
- SVD rank is tolerance-dependent; completion tests are numerical. Any candidate must reconstruct all 729 entries and pass exact or rigorous algebraic verification.

No Rank-22 decomposition has been found.
