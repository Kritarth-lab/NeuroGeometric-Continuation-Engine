# Neuro-Geometric Continuation Engine — NGMD v4.0.1 development branch

**Author:** Kritarth  
**License:** MIT  
(DOI|10.5281/zenodo.25133169)
A numerical research framework for real and complex tensor decomposition, damped least-squares optimization, continuation experiments and reproducible rank searches. Machine-precision reconstruction is reported as numerical evidence, not automatically as a proof of minimum rank.

## Historical benchmark claims (not yet controlled-reproduced on v4)

| Optimizer (historical report) | 2x2 Strassen MatMul (Rank 7) | 3x3 Permanent Tensor (Rank 4) | Reported Exact Convergence (`< 10^-12`) |
| :--- | :---: | :---: | :---: |
| Standard PyTorch `Adam` | 0 / 25 (0%) | 0 / 25 (0%) | **0.0%** |
| Standard PyTorch `L-BFGS` | 0 / 25 (0%) | 0 / 25 (0%) | **0.0%** |
| **Neuro-Geometric Engine (historical)** | **23 / 25 (92%)** | **25 / 25 (100%)** | **96.0%** |

> These are historical, author-reported measurements. The original benchmark does not enforce
> identical initial parameter vectors and equivalent evaluation budgets across methods. Do not
> interpret the table as a controlled superiority result. Use `benchmark_fair.py` for the
> matched-initialization comparison; publish its JSON output alongside hardware, software
> versions, command line and all seed-level results.
## v2.0.0 Complex Quantum Hypergraph Discovery (`~10⁻¹⁶` Exactness)

Using complex Riemannian spheres (`complex128`) and singularity deflation, the engine produced an explicit numerical rank-10 product decomposition for the 7-qubit projective Fano-plane (`PG(2,2)`) 3-uniform hypergraph state:

* **7-Qubit Fano-Plane Hypergraph State $|H_{\text{Fano7}}\rangle$ (128 amplitudes, 7 overlapping `CCZ` gates):** Compressed **12.8×** to a **rank-10 reconstruction** (`Worst Entrywise Error = 2.513e-16` across all 128 computational basis states; saved in `fano7_rank10_exact.pt`). The reported rank-9 search residual (`0.2553`) is a numerical optimization result, not a proof of a rank-10 lower bound.
* **6-Qubit Cyclic 3-Uniform Hypergraph State (64 amplitudes, 6 overlapping `CCZ` gates):** Compressed **8×** down to **complex rank-8 reconstruction** (`9.011e-16` residual).
* **Asymmetric 5-Qubit & 6-Qubit Coupled `CCZ+CZ` Hypergraph States:** Reconstructed at **complex rank 5** (`1.951e-16` max error) and **complex rank 6** (`1.287e-16` max error). These numerical reconstructions alone do not prove minimality.
What's New in v3.0.0 (DOI: 10.5281/zenodo.25133169)
Patched Core Solver (neuro_geometric_engine.py): Exact IEEE-754 unit-sphere projection (clamp_min(1e-300)), directional deflation-repulsion heuristic (not an exact Gauss–Newton step for the fully deflated residual), best-iterate tracking across restarts, and integrated complex128 tensor decomposition; historical benchmark figures are documented above and await controlled reproduction.
8 Verified ~10⁻¹⁶ Checkpoints + 1-Command Verifier (verify_v3_catalog.py):
Six 128-amplitude 7-qubit non-Clifford & 3-uniform hypergraph decompositions (h7_a_rank8.pt through h7_e_rank10.pt, plus nonclifford7_rank12_exact.pt), including compressing the 7-line projective Fano-plane PG(2,2) state to Complex Rank 10 (7.800e-16 residual, all 168 = |PSL(2,7)| automorphisms verified).
Symmetric Ternary Quartic Waring rank-5 reconstruction (quartic_waring_rank5_exact.pt, 7.271e-16 residual).
Complex 4×4×4 Quaternion Multiplication rank-7 reconstruction (quaternion_rank7_complex.pt, 2.624e-15 residual).
4-Page Preprint PDF: NeuroGeometric_Continuation_Engine_v3.pdf.
## Quick Start
```bash
pip install -r requirements.txt
python run_benchmarks.py --seeds 5 --steps 100
```

## Controlled benchmark (development branch)

```bash
python benchmark_fair.py --seeds 5 --steps 100 --output benchmark_fair_results.json
```

The v4 harness compares NGMD, an NGMD no-navigator ablation, an NGMD plain-LM ablation (no ghosts/restarts), fixed LM, Adam and L-BFGS.
For each problem and seed, all methods start from the same parameter vector. Baselines are
given a residual-call budget calibrated from the full NGMD run. The report includes
per-seed residual error, residual/Jacobian/gradient calls, wall time, restart counts and
ghost-deflation activity. A deterministic forced-stagnation regression test exercises the
restart and ghost path; natural short-horizon runs are separately reported and do not always
activate it. Residual-call budgets are transparent resource controls, not a strict
FLOP-equivalence claim.

## Navigator checkpoint provenance

The tracked `navigator_v1.pt` loads as the 8-feature actor/critic model used by the current
core engine. The published notebook training cell with the same checkpoint filename defines
a different 34-feature legacy policy. The repository does not yet explain this version history
or provide reproducible training provenance for the 8-feature weights. Loading compatibility is not behavioral validation. The current v4 public solver APIs default to
neutral controls; pass `nav_path="navigator_v1.pt"` (or
`navigator_path="navigator_v1.pt"` on the object wrapper) to opt in to the historical checkpoint.
The corrected matched-start comparison found equal success counts but about 20.8% more residual
calls for the learned checkpoint than neutral control. See [NAVIGATOR_PROVENANCE.md](NAVIGATOR_PROVENANCE.md)
and [NGMD_V4_BENCHMARK_REPORT.md](NGMD_V4_BENCHMARK_REPORT.md).

## Real ternary quartic tools

The development branch adds `waring_ternary_quartic.py` for real symmetric Waring experiments:
15-monomial coefficient packing, a structured real LM search, an independent coefficient
verifier, exact-rational verification, scale-gauge normalization and a numerical
middle-catalecticant signature diagnostic. It includes the Fermat rank-3 control, an exact
rational seven-term identity for the literature rank-7 quartic \(xyz(x+y+z)\), and a hyperbolic BBO quartic for which the literature proves a real-rank lower bound of at least 7; the numeric seven-term fit is not an exact upper-bound certificate. The numerical search still does not prove minimality
or certify a new rank-8 example.

## Exact projective-cycle rank-seven scout

The separate `projective_cycle_rank7_scout.py` implements an exact-rational version of the
projective-cycle construction in De Paris (Geometry 2026), Remarks 1–3 and Proposition 1.
It peels one fourth power, builds the three projective maps, searches rational fixed points,
recovers six additional powers, and verifies the full seven-term identity with exact
`Fraction` arithmetic. It accepts explicit 15-coefficient quartics and rational coordinate frames \(t=Dx\), with
a bounded deterministic small-integer coordinate-frame search helper. The paper's
differential operators are the dual basis \(\partial/\partial t_i\); if starting from
differential directions in the original coordinates, use \(D=E^{-T}\) where the rows of
\(E\) are those directions.

This is a **rational-real candidate generator**, not a general real Waring-rank solver. The
paper states its result over an algebraically closed field; this implementation imposes the
stricter requirements of rational fixed points and rational real roots. A successful result
proves real Waring rank at most 7 for that quartic only. It proves neither exact rank 7 nor
any lower bound. Failed searches do not imply rank 8. See
[PROJECTIVE_CYCLE_RANK7_SCOUT.md](PROJECTIVE_CYCLE_RANK7_SCOUT.md) for the precise scope,
API, exact verification protocol and limitations.

## Hyperbolic rank-8 lower-bound search

`hyperbolic_quartic_sweep.py` samples
\(f(x,y,z)=\det(xI+yA+zB)\) with real symmetric 4×4 matrices (A,B). These quartics are
hyperbolic by construction. The script records middle-catalecticant signatures and saves
any numerical ((5,1)) candidates. The BBO theorem says a hyperbolic quartic with signature
((5,1)) has real Waring rank at least 8. A finite search with no hit is not a proof that
such quartics do not exist.

## Research validation protocol

See [`RESEARCH_VALIDATION_PROTOCOL.md`](RESEARCH_VALIDATION_PROTOCOL.md) for evidence levels and claim rules; [`NGMD_V4_BENCHMARK_REPORT.md`](NGMD_V4_BENCHMARK_REPORT.md) for measured results; and [`RANK8_RESEARCH_STRATEGY.md`](RANK8_RESEARCH_STRATEGY.md) for the next mathematical search plan.

## Verification language

A reconstruction with residual near machine precision demonstrates a numerical **upper
bound** on the relevant rank. A failed lower-rank optimization run is not a lower-bound
proof. Claims of exact or minimal rank require an independent mathematical lower-bound
certificate (or a separately validated proof) in addition to reconstruction verification.
The included tensor reconstruction verifier checks the supplied factors against the target;
it does not establish minimality.

## Acknowledgments
Code implementation and boilerplate structuring were assisted by AI tooling; all architectural synthesis, experimental design, benchmark runs, and mathematical verification were conducted by the author.

### Exact ternary-quartic real-geometry audit

The research branch now includes an exact-rational audit of BBO Example 4.6, including a seven-term rational real Waring decomposition, exact catalecticant inertia, and exact Sturm root counts for the coordinate-line restrictions. See [the audit report](RANK8_RESEARCH_AUDIT_2026-12-27.md) and [the executable audit](quartic_real_geometry_audit.py). This certifies a known rank-seven control; it is not a rank-eight discovery.


### Signed catalecticant completion and rank-eight filter

\`signed_catalecticant_completion.py\` provides exact rational anti-polar calculations, signed PSD completions, and restrictions to \(L\cdot R_1\). For inertia \((5,1)\), a rank-seven decomposition must pass a one-negative anti-polar test or a two-negative line-restriction test. The resulting global nonnegativity/all-lines criterion is sufficient for a rank-eight lower bound, but no quartic satisfying it has been found. See [the updated research strategy](RANK8_RESEARCH_STRATEGY.md).


The module also computes the sextic \(D_f(L)=\det(M(f)|_{L\cdot R_1})\), where \(L\) is a real projective line. For catalecticant inertia \((5,1)\), \(D_f(L)>0\) exactly when the restriction is positive definite. An exact SOS checker can verify proposed Gram certificates for the anti-polar quartic \(q_f\) and the sextic \(-D_f\). These provide a sufficient, globally checkable route to rank at least eight; no target satisfying the full conditions has yet been found.


## Exact 3x3 matrix-multiplication tensor benchmark (ER-22 foundation)

The research branch now includes `rank22_exact_benchmark.py`, an exact 729-coefficient verifier with Laderman's 23-term integer decomposition as a positive control. It also implements the exact negative-space equations `Z W^T = 0` and `P W^T = I_9`. The accompanying derivation in [ER22_PHASE1_AUDIT.md](ER22_PHASE1_AUDIT.md) proves that, for fixed first and second factor matrices, completing the third factor is possible exactly when `rank(P restricted to ker(Z)) = 9`; in particular, any 22-term decomposition must satisfy `rank(Z) <= 13`.

Run the focused tests with:

```bash
python -m unittest tests.test_rank22_exact_benchmark -v
python rank22_exact_benchmark.py
```

This is a verified 23-term control and structural criterion, **not a Rank-22 candidate or a proof that Rank 22 exists**. The ER-22 V1/V2 source-level reproduction remains incomplete until their original scripts and saved factor snapshots are recovered.
