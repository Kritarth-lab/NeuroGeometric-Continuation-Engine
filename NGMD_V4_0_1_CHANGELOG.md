# NGMD v4.0.1 — Foundation branch

This document describes the first compatibility and numerical-stability pass on the separate
`ngmd-v4-foundation` branch. The default `main` branch and all existing checkpoint files
remain unchanged.

## Changes

- Moved `NeuroGeometricEngine` to module scope so it can be imported normally.
- Added a checkpoint adapter for the notebook's 34-input `SmartContinuationNavigator`.
- Added explicit, deterministic neutral controls when a navigator checkpoint is missing or
  incompatible; strict loading can be requested with `strict_navigator=True`.
- Added damped least-squares backends using SVD and augmented QR, while retaining a
  normal-equations backend for comparison.
- Added residual-decreasing backtracking to avoid accepting non-finite or worsening steps.
- Preserved the original default tuple return signatures. Optional diagnostics are available
  through `return_diagnostics=True`.
- Added `bound=None` to disable the coefficient `tanh` bound when a problem requires
  unrestricted coefficients.
- Added a reproducible explicit CP initial-vector API that does not mutate PyTorch's global RNG state.
- Added residual/Jacobian evaluation counters to real-solver diagnostics.
- Added `benchmark_fair.py`: Strassen and 3×3 permanent runs use identical initial parameter vectors across NGMD, a no-navigator ablation, plain LM without ghosts/restarts, fixed LM, Adam and L-BFGS. Baselines receive an evaluation-call budget calibrated from the full NGMD run; each row reports evaluation counts and wall time.
- Added input validation and finite-value diagnostics.
- Made row normalization safe inside `torch.func.jacrev` transforms; finite targets are checked at solver boundaries.
- Prevented import-time changes to PyTorch's global default dtype; policy models explicitly use float64.
- Replaced global RNG resets with local per-solver generators so seeded searches do not perturb the caller's random stream.
- Added complex-solver residual/Jacobian evaluation counters and an order-2 complex smoke test.
- Added a deflation-active-step counter and peak ghost count. The main 25-seed benchmark reports whether ghost repulsion actually ran.
- Tightened real-solver restarts: a large residual alone no longer forces a restart; repeated rejected line-search steps are also required.
- Added deterministic Gaussian symmetric-matrix sampling to the hyperbolic quartic search, alongside the bounded-integer family.
- Added `NGMD_V4_BENCHMARK_REPORT.md` and `RANK8_RESEARCH_STRATEGY.md` to preserve the baseline evidence and mathematical direction.
- Added `NGMD-no-deflation` (restarts retained, ghost repulsion disabled) as a separate ablation from `NGMD-plain-LM` (both restarts and deflation disabled).
- Added a short-horizon, five-seed stress benchmark to trigger restarts and exercise ghost repulsion on the real Strassen/permanent objectives.
- Added `hyperbolic_quartic_sweep.py`, a deterministic 20,000-sample exploratory search over symmetric 4x4 determinantal quartics for a (5,1) middle-catalecticant signature.
- Added `waring_ternary_quartic.py`: symmetry-preserving real Waring parameterization, 15-coefficient expansion, independent scalar verifier, normalized scale gauge, damped SVD/QR LM search, and middle-catalecticant signature diagnostics.
- Added `quartic_rank7_pilot.py`, a reproducible search against the literature's real rank-7 quartic example. It saves both a JSON report and the candidate factors as an artifact.
- Audited navigator provenance: the tracked checkpoint matches the 8-feature actor/critic class in the current core, while the original notebook's same-named training cell defines a 34-feature model. The training provenance for the stored 8-feature weights is not present in the repository. See `NAVIGATOR_PROVENANCE.md`.
- Added a literature hyperbolic quartic with a proved real-rank lower bound of at least 7, an exact rational seven-term identity for xyz(x+y+z), and exact rank-3 Fermat quartic tests.
- Expanded the matched-start tensor benchmark pilot to 25 seeds and 150 steps per task.
- Clarified in code documentation that the legacy repulsion-scaled step is a heuristic; it is
  not claimed to be an exact Gauss–Newton step for a globally deflated residual map.

## Follow-up hardening on the foundation branch

The subsequent spectral-state audit and corrected benchmark produced these additional changes:

- Corrected the real solver's policy input: the navigator now receives the actual residual-Jacobian
  singular values rather than the CP component weights.
- Reuse the Jacobian's SVD factors for the default SVD-based LM direction, and log the minimum
  and maximum singular values in the policy trace.
- Added a regression test that independently computes the Jacobian spectrum and checks the
  navigator's eight input features.
- Changed the public solver and object-oriented wrapper defaults to deterministic neutral
  controls. The stored learned checkpoint remains an explicit opt-in because the corrected
  25-seed matched-start benchmark achieved the same 50/50 success count as neutral control
  while using about 20.8% more residual evaluations (9,518 versus 7,882).
- Added a forced-stagnation regression test which exercises the conservative restart and
  ghost-deflation activation path, in addition to the predicate-only test.
- Corrected the hyperbolic sweep's documentation and JSON family label so Gaussian matrix
  samples are not inaccurately described as integer matrices.

The corrected benchmark artifacts belong to workflow
[51993156169](https://github.com/Kritarth-lab/NeuroGeometric-Continuation-Engine/actions/runs/51993156169).
The 25-seed benchmark itself explicitly supplies the historical checkpoint to the learned-policy
arm; changing the public solver default did not disable that controlled comparison.

## Exact projective-cycle quartic scout

- Added `projective_cycle_rank7_scout.py`, an independent exact-`Fraction` candidate generator
  implementing the rational-real subcase of De Paris (2026), Remarks 1–3 and Proposition 1.
- The scout accepts a ternary quartic's 15 exact coefficients and an invertible rational
  3×3 coordinate-frame matrix D (t = D x). The differential operators are the dual basis
  d/dt_i, so a caller starting from original-coordinate differential direction rows E supplies
  D = E^{-T}. It peels a fourth power, constructs the three projective maps and their cycle,
  tests rational fixed points and rational real roots, then reconstructs six additional powers.
- Every successful seven-term candidate is independently expanded coefficient-by-coefficient
  inside the module and has exact zero residual. Regression tests also pass the returned terms
  to the existing exact rational verifier, including a non-identity rational coordinate frame.
- Added deterministic enumeration of bounded small-integer direction frames and a bounded
  search convenience function.
- Added `PROJECTIVE_CYCLE_RANK7_SCOUT.md` with the formulas, API and evidence boundary.

## Important limitations

- The navigator adapter is a compatibility layer, not evidence that the learned policy
  generalizes to unseen tensor families. The corrected matched-start results do not show
  a success-rate advantage for the stored checkpoint; neutral control is now the API default.
- The SVD/QR solvers improve the linear subproblem's numerical treatment; they do not guarantee
  convergence of the nonconvex tensor-factorization problem.
- The projective-cycle scout is rational-only and covers a strict subcase of the paper's
  algebraically closed-field construction. A successful result certifies rank at most seven
  for the supplied quartic only; a failed scout is not a lower-bound certificate.
- The current deflation strategy is retained as a heuristic and needs a separate derivation,
  gradient audit and controlled ablation before stronger claims are made.
- A small reconstruction residual establishes numerical evidence for an upper bound only.
  It does not prove minimal tensor rank.
- The regression suite exercises API import, both navigator architectures and the published
  checkpoint, linear-solver agreement, deterministic initialization, exact real rank-one
  and quartic rank-three reconstructions, complex-solver smoke behavior, structured Waring
  gauge invariance, catalecticant signature diagnostics and benchmark orchestration.
- CI runs a small smoke benchmark on the real Strassen and 3x3 permanent tensors. This is not
  a statistical reproduction of the historical 25-seed benchmark claims.
- A one-seed, two-step CI smoke run showed fixed LM reaching residuals around 1e-15 on both
  benchmark targets, while the NGMD full path did not converge in that tiny budget. This is
  diagnostic evidence that warrants controlled multi-seed ablations; it is not a conclusion
  about performance at larger budgets.

See [`RESEARCH_VALIDATION_PROTOCOL.md`](RESEARCH_VALIDATION_PROTOCOL.md) for the claim-level and benchmark standards.

## Run tests

```bash
python -m unittest discover -s tests -v
```

## Run controlled benchmarks

Start with a small smoke-scale run:

```bash
python benchmark_fair.py --seeds 2 --steps 50 --output benchmark_smoke.json
```

For a broader comparison:

```bash
python benchmark_fair.py --seeds 25 --steps 150 --output benchmark_25_seeds.json
```

The benchmark fixes the initial CP parameter vector per problem/seed, then runs every
method from that same vector. It reports residual-function calls, Jacobian calls and wall
time. These are transparent cost indicators, not a claim that one residual call equals
the same number of floating-point operations across methods. A reconstruction below
(10^{-12}) is a numerical upper-bound witness, not a proof of minimal rank.

## Branch policy

Review and test this branch before merging. Do not merge into `main` merely because the
smoke tests pass. Preserve V3 source and all research checkpoints.
