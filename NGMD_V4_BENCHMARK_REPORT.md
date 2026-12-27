# NGMD v4 numerical benchmark report

**Purpose:** record reproducible numerical evidence without conflating optimizer performance,
reconstruction accuracy and a mathematical minimum-rank proof.

## 1. Current matched-start benchmark after the navigator-spectrum correction

Source workflow: [run 51993156169](https://github.com/Kritarth-lab/NeuroGeometric-Continuation-Engine/actions/runs/51993156169)  
Benchmark source commit: `ab30e9cbe7844660bdc7c27a190da53da998e6c0`  
Configuration: CPU, float64, 25 seeds per problem, 150 solver steps, tolerance `1e-12`.

Every method received the same initial real-CP parameter vector for each problem/seed. The
baseline methods received a residual-function-call budget calibrated from the full NGMD run.
This is matched initialization and a transparent call budget, **not FLOP-equivalent work**.

The benchmark run uses the learned checkpoint explicitly for `NGMD-full`. The `NGMD-no-navigator`
row uses the deterministic neutral policy. The default API was subsequently changed to neutral
controls because this measured checkpoint did not improve the controlled comparison.

### Aggregate results

| Problem | Method | Successes | Median residual | Median residual calls | Median Jacobian calls |
|---|---|---:|---:|---:|---:|
| 2×2 Strassen, rank 7 | NGMD full (learned policy) | 25/25 | `1.12e-15` | 261 | 45 |
| 2×2 Strassen, rank 7 | NGMD no navigator | 25/25 | `1.02e-15` | 250 | 44 |
| 2×2 Strassen, rank 7 | NGMD no deflation | 25/25 | `1.02e-15` | 250 | 44 |
| 2×2 Strassen, rank 7 | NGMD plain LM | 25/25 | `1.02e-15` | 250 | 44 |
| 2×2 Strassen, rank 7 | Fixed LM | 19/25 | `6.94e-15` | 131 | 36 |
| 2×2 Strassen, rank 7 | Adam | 0/25 | `1.17e-1` | 261 | 0 |
| 2×2 Strassen, rank 7 | L-BFGS | 0/25 | `4.74e-3` | 261 | 0 |
| 3×3 permanent, rank 4 | NGMD full (learned policy) | 25/25 | `7.53e-16` | 84 | 26 |
| 3×3 permanent, rank 4 | NGMD no navigator | 25/25 | `5.84e-16` | 84 | 27 |
| 3×3 permanent, rank 4 | NGMD no deflation | 25/25 | `5.84e-16` | 84 | 27 |
| 3×3 permanent, rank 4 | NGMD plain LM | 25/25 | `5.84e-16` | 84 | 27 |
| 3×3 permanent, rank 4 | Fixed LM | 20/25 | `5.46e-15` | 82 | 27 |
| 3×3 permanent, rank 4 | Adam | 0/25 | `1.32` | 84 | 0 |
| 3×3 permanent, rank 4 | L-BFGS | 0/25 | `1.54` | 84 | 0 |

### What the learned-policy comparison actually says

Both the learned-policy and neutral-policy runs converged in all 50 long-horizon benchmark cases.
The learned navigator therefore showed **no success-rate advantage**.

Across the 25 paired permanent runs, the learned policy used 3,333 residual calls versus 2,225
for neutral controls. Its median paired difference was +2 calls and its median wall-time
difference was +0.0078 seconds. Neutral control used fewer calls in 13 seeds; the learned
policy used fewer in 7; 5 were tied.

Across the 25 paired Strassen runs, the learned policy used 6,185 calls versus 5,657 for
neutral controls. Its median paired difference was +36 calls and its median wall-time
difference was +0.0043 seconds. Neutral control used fewer calls in 14 seeds; the learned
policy used fewer in 11.

Combined, the learned policy used **9,518 residual calls**, compared with **7,882** for neutral
control, approximately **20.8% more**. It did not increase the 50/50 success count. These
results do not support using the currently tracked checkpoint as the default controller.

This benchmark uses the corrected state wiring: the navigator receives the singular values of
the current residual Jacobian, not the CP component weights. In the default SVD mode the same
SVD factors are reused for the damped least-squares direction. The solver logs the minimum and
maximum Jacobian singular values in its policy trace. A targeted regression test independently
computes the Jacobian spectrum and checks the navigator's state.

The stored checkpoint's training provenance is still unresolved; see
[`NAVIGATOR_PROVENANCE.md`](NAVIGATOR_PROVENANCE.md). The public solver default is now the
deterministic neutral controller. To test the historical learned policy, pass its checkpoint
explicitly as `nav_path="navigator_v1.pt"` or `navigator_path="navigator_v1.pt"`.
A new policy should not become the default until its training recipe is reproducible and it wins
a predeclared, multi-seed validation against neutral controls.

### Deflation/restart activity

All 50 runs in the 25-seed benchmark had zero restarts and zero ghost-active steps. The benchmark
therefore tests the policy's damping choices, but does **not** measure ghost repulsion.

## 2. Conservative-restart stress configuration

Source workflow: [run 51993156169](https://github.com/Kritarth-lab/NeuroGeometric-Continuation-Engine/actions/runs/51993156169)  
Configuration: CPU, float64, five seeds per task (9100–9104), 30 steps, restart interval 10.

| Problem | Method | Successes | Median residual | Median residual calls | Total restarts | Ghost-active steps |
|---|---|---:|---:|---:|---:|---:|
| Permanent | NGMD full (learned policy) | 4/5 | `7.38e-16` | 90 | 0 | 0 |
| Permanent | NGMD no navigator | 5/5 | `7.11e-16` | 86 | 0 | 0 |
| Permanent | NGMD no deflation | 5/5 | `7.11e-16` | 86 | 0 | 0 |
| Permanent | NGMD plain LM | 5/5 | `7.11e-16` | 84 | 0 | 0 |
| Strassen | NGMD full (learned policy) | 5/5 | `1.26e-15` | 244 | 0 | 0 |
| Strassen | NGMD no navigator | 5/5 | `8.13e-16` | 136 | 0 | 0 |
| Strassen | NGMD no deflation | 5/5 | `8.13e-16` | 136 | 0 | 0 |
| Strassen | NGMD plain LM | 5/5 | `8.13e-16` | 134 | 0 | 0 |

This five-seed, 30-step run did not meet the conservative restart trigger in any case. It
validates that the solver did not restart merely because the residual remained large while it
was progressing; it does **not** establish that ghost deflation is beneficial. In the permanent
case, the full learned-policy path also missed one of five successes while neutral variants
solved all five. These short-horizon observations support keeping the unvalidated policy
opt-in.

The original restart trigger was too eager: an earlier stress run scheduled restarts while
the residual was still decreasing, and restart variants performed worse than the no-restart
path on Strassen. The current trigger requires both a material residual (greater than
`1e-3`) and at least `max(5, restart_every // 2)` consecutive rejected line-search steps.

A separate forced-stagnation regression test now drives the solver into this branch and checks
that one restart is recorded, a ghost is stored, and ghost-active steps follow. Its CI result is
reported by the latest workflow on the branch; the natural 30-step benchmark above remains a
separate observation.

## 3. Real ternary quartic controls

The structured Waring module passes the exact rank-3 Fermat control and the exact rational
seven-term identity
[
12xyz(x+y+z)=x^4+y^4+z^4-(x+y)^4-(x+z)^4-(y+z)^4+(x+y+z)^4.
]
The Fraction verifier reports seven terms and exactly zero residual for this identity.

The numerical BBO hyperbolic quartic pilot found a seven-term floating-point reconstruction:
- residual norm: `3.53e-15`;
- independently checked maximum coefficient error: `2.44e-15`;
- middle-catalecticant signature: `(4,2)`.

The literature criterion supplies a separate real-rank lower bound of at least seven for that
hyperbolic signature. The numerical fit is **not** an exact rational upper-bound certificate,
and it does not establish a new rank result. The pilot stopped after the second of six requested
trials because its stopping tolerance had been reached.

## 4. Hyperbolic route toward a real-rank-eight lower bound

For a hyperbolic ternary quartic, Bernardi–Blekherman–Ottaviani show that middle-catalecticant
signature `(5,1)` implies real Waring rank at least eight. The current CI sampled two
determinantal families, each with 20,000 cases:

| Distribution for symmetric 4×4 matrices A,B | Seed | Samples | (3,3,0) | (4,2,0) | (2,4,0) | (5,1,0) |
|---|---:|---:|---:|---:|---:|---:|
| Bounded integers, entries in [-3,3] | 20261226 | 20,000 | 15,344 | 3,998 | 658 | 0 |
| Gaussian, scale 1.0 | 20261227 | 20,000 | 15,405 | 3,773 | 822 | 0 |

The smallest absolute middle-catalecticant eigenvalue seen was approximately
`7.14e-4` in the integer sweep and `5.19e-5` in the Gaussian sweep. Neither finite sample
found the target signature. This is exploratory evidence about one determinantal family only;
it is not a proof that a (5,1) hyperbolic quartic does not exist. Floating-point eigenvalue
signs would also need exact rational or rigorous interval inertia certification before
applying the lower-bound theorem to a candidate.

## 5. Interpretation and evidence boundary

What is established by this workflow:
- the current source passes its regression suite, including the corrected spectral-state test;
- the numerical CP engine reconstructs these two known benchmark tensors at the stated tolerance
  on all 50 long-horizon seeds;
- the exact rational rank-7 control is independently certified;
- the current restart predicate is safe on the sampled progressing runs, and a forced-stall
  regression checks that its restart/ghost path can activate;
- the sampled hyperbolic determinantal quartics produced no (5,1) numerical signature.

What is **not** established:
- that the learned navigator improves optimization or generalizes;
- that ghost repulsion improves difficult searches;
- a real ternary quartic of Waring rank exactly eight;
- a real-coefficient rank-22 decomposition of 3×3 matrix multiplication.

A floating-point residual below tolerance is evidence for a numerical upper-bound candidate only.
An exact real-rank claim needs an exact or rigorously certified real decomposition and an
independent lower-bound certificate for the same polynomial. These quartic experiments are
separate from the Rank-22 matrix-multiplication project.
