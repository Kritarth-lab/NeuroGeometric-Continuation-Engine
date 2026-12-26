# NGMD research validation protocol

This document defines the evidence standards used for new numerical experiments. It is
intended to prevent a small residual, a failed optimizer run, and a mathematical proof from
being reported as interchangeable results.

## 1. Claim levels

Use these labels consistently:

1. **Numerical candidate:** floating-point factors have been found and the residual is reported.
2. **Reconstruction-verified decomposition:** an independent verifier rebuilds the target from
   the saved factors and confirms the declared tolerance, dimensions, field and conventions.
3. **Rank upper bound:** a verified decomposition with (R) summands proves rank is at most (R).
4. **Rank certificate:** a separately validated mathematical argument proves rank is at least
   (R) (or proves a matching lower bound by another accepted method).
5. **Exact rank (R):** both the upper-bound witness and lower-bound certificate are available.

A failed numerical search at rank (R-1), even across many seeds, is not a lower-bound proof.
A residual near machine precision is not a certificate of minimality.

## 2. Tensor CP rank experiments

For a real three-way tensor, state explicitly:
- target shape and entry/index convention;
- field (ℝ or ℂ);
- requested number of rank-one terms;
- coefficient/factor normalization and any coefficient bounds;
- residual norm and both absolute and relative errors;
- arithmetic precision, device, software versions, seed and initial parameter vector.

For an (I\times J\times K) target, the reconstruction is
(T_{ijk}\approx\sum_{r=1}^{R}\lambda_r u_{ri}v_{rj}w_{rk}).
Save the factors, weights, target-generation code and verifier together. The verifier must be
independent of the optimizer's residual function.

For matrix multiplication, publish the precise bilinear map and the flattening/order used
to encode it as a tensor. Do not infer an exact rank from a near-zero residual without an
independent reconstruction check and, for minimality, a lower-bound proof.

## 3. Real symmetric Waring rank experiments

Use the rational control identity
\[
12xyz(x+y+z)=x^4+y^4+z^4-(x+y)^4-(x+z)^4-(y+z)^4+(x+y+z)^4
\]
as an exact seven-term benchmark. It is independently checked with Fraction arithmetic.
Michałek, Moon, Sturmfels and Ventura, *Real rank geometry of ternary forms* (2017),
Example 4.4, identify this form as having real Waring rank 7:
https://arxiv.org/abs/1601.06654

A second, hyperbolic benchmark is
\(x^4+y^4+z^4-3x^2y^2-3x^2z^2+y^2z^2\), Example 4.10 of Bernardi,
Blekherman and Ottaviani, *On real typical ranks* (2018). They give a lower-bound
argument using hyperbolicity and middle-catalecticant signature \((4,2)\).
A numerical seven-term fit is an upper-bound candidate; it should be combined with
the theorem's lower-bound argument rather than treated as a proof by itself:
https://arxiv.org/abs/1512.01853


A ternary quartic is a homogeneous polynomial of degree four in three variables:
(f(x,y,z)=\sum_{a+b+c=4} c_{abc}x^ay^bz^c).
A real Waring decomposition with (R) terms is
(f=\sum_{r=1}^{R}\lambda_r( a_rx+b_ry+c_rz)^4),
with all parameters real. Keep the scalar coefficients λ separate; for degree four,
negative coefficients cannot in general be absorbed into a real fourth power.

The optimizer must preserve symmetry by parameterizing linear forms, not by fitting an
unconstrained 3-way CP tensor and symmetrizing afterwards. Fix a scale convention for each
linear form (for example, unit Euclidean norm plus a separate scalar λ), and record the
permutation/sign/scale gauges. The independent verifier should expand the 15 quartic
monomials and compare every coefficient.

The literature establishes real typical ranks 6 and 7 for ternary quartics and leaves open
whether rank 8 is actually attained; a 2025 survey states this explicitly as an open question.
This is a real-field symmetric Waring question, not the same as complex Waring rank or
ordinary nonsymmetric tensor rank. See:
- Bernardi, Blekherman and Ottaviani, *On real typical ranks* (2015):
  https://arxiv.org/abs/1512.01853
- *Ranks of tensors: geometry and applications* (2025), Question 7:
  https://link.springer.com/article/10.1007/s40574-025-00472-9

The older theorem that the maximum rank for ternary quartics is seven concerns the
algebraically closed-field rank setting and must not be used to dismiss the distinct real
typical-rank question. See De Paris (2015):
https://lematematiche.dmi.unict.it/index.php/lematematiche/article/view/1144

## 4. Fair numerical benchmarking

For every problem and seed:
- create one initial parameter vector and pass the exact same vector to each method;
- use identical target, field, dtype, coefficient convention and rank;
- set an explicit maximum residual-evaluation budget and report actual residual, Jacobian
  and gradient evaluations separately;
- report wall time, absolute/relative residual, accepted/rejected steps, restarts and
  coefficient saturation where relevant;
- publish all seed-level rows, not only success percentages or a best run;
- state stopping criteria and whether polishing is included in the reported budget.

A residual-function call is not a unit of equal floating-point work across methods.
Treat evaluation counts, Jacobian/gradient counts and wall time as separate resource measures.
Add ablations to isolate the learned navigator, deflation, restarts and polishing. The
benchmark exposes a no-deflation path that retains restarts and a plain-LM path that disables
both deflation and restarts. A short-horizon stress run is necessary to force restart events;
the standard long-horizon tasks may converge before any ghost is created.

## 5. Rank-22 matrix multiplication search record

Keep candidate search and proof status separate. For each candidate, preserve:
- all factor matrices and term weights in double precision;
- full 729-coordinate residual vector for the 3x3 multiplication tensor;
- maximum absolute residual and relative Frobenius residual;
- rank/singular spectrum of the Jacobian and nullspace diagnostics;
- a fresh independent reconstruction from the saved factors;
- exact zero coordinates and the corresponding multiplication map entry;
- every seed, branch/restart event and source commit.

An approximate 22-term fit is a search lead only. A Rank-22 claim requires exact reconstruction
(or a mathematically justified exactification) plus a lower-bound argument establishing that
22 is minimal. Do not overwrite historical checkpoints; store every new candidate under a
unique name with a metadata sidecar.

## 6. Reproducibility bundle

Each public experiment should include:
- source commit SHA and Python/PyTorch/SymPy versions;
- command line and hardware/device information;
- target-generation source and exact field/index conventions;
- complete seed-level JSON/CSV results;
- checkpoint plus independent verifier;
- a short note separating measured output, inferred conclusions and unresolved questions.
