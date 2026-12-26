# NGMD v4 numerical benchmark report

**Purpose:** record the controlled baseline and stress-test evidence without conflating
numerical reconstruction, optimizer success and minimum-rank proof.

## 1. Controlled matched-start benchmark

Source workflow: [run 51989735790](https://github.com/Kritarth-lab/NeuroGeometric-Continuation-Engine/actions/runs/51989735790)  
Source branch commit: `582955982f480f64e85ab2443fcbe30ebc0451b9`  
Configuration: CPU, float64, 25 seeds per problem, 150 solver steps, tolerance (10^{-12}).
Every method received the exact same initial CP parameter vector for a given problem and seed.
Baselines were allocated a residual-function-call budget calibrated from the full NGMD run.
This is matched initialization and a transparent call budget, not FLOP-equivalent work.

### Aggregate results

| Problem | Method | Successes | Median residual | Median residual calls |
|---|---|---:|---:|---:|
| 2x2 Strassen, rank 7 | NGMD full | 25/25 | (9.82\times10^{-16}) | 165 |
| 2x2 Strassen, rank 7 | NGMD no navigator | 25/25 | (1.02\times10^{-15}) | 250 |
| 2x2 Strassen, rank 7 | NGMD plain LM (no ghosts/restarts) | 25/25 | (1.02\times10^{-15}) | 250 |
| 2x2 Strassen, rank 7 | Fixed LM | 20/25 | (6.99\times10^{-15}) | 131 |
| 2x2 Strassen, rank 7 | Adam | 0/25 | (1.24\times10^{-1}) | 165 |
| 2x2 Strassen, rank 7 | L-BFGS | 0/25 | (3.30\times10^{-2}) | 165 |
| 3x3 permanent, rank 4 | NGMD full | 25/25 | (7.04\times10^{-16}) | 84 |
| 3x3 permanent, rank 4 | NGMD no navigator | 25/25 | (5.84\times10^{-16}) | 84 |
| 3x3 permanent, rank 4 | NGMD plain LM (no ghosts/restarts) | 25/25 | (5.84\times10^{-16}) | 84 |
| 3x3 permanent, rank 4 | Fixed LM | 19/25 | (7.70\times10^{-15}) | 82 |
| 3x3 permanent, rank 4 | Adam | 0/25 | (1.30) | 84 |
| 3x3 permanent, rank 4 | L-BFGS | 0/25 | (1.61) | 84 |

### Learned navigator interpretation

Both NGMD full and NGMD no-navigator succeeded on all 50 runs. The learned policy therefore
showed **no success-rate advantage** on these two benchmark tasks.

On Strassen, the full policy used 5,005 total residual calls versus 5,657 for the neutral
policy (13/25 seeds fewer calls, 12/25 more). On the permanent task, the full policy used
2,657 calls versus 2,225 (7/25 seeds fewer, 13/25 more, 5 ties). Across both tasks the total
was 7,662 versus 7,882, about 2.8% fewer calls overall. The effect is task-dependent, small
in aggregate and not proof of general policy value. The median wall time was slightly better
on Strassen but worse on the permanent task.

Crucially, the long-horizon benchmark produced **zero restarts and zero ghost points** across
all 50 NGMD runs. It tested adaptive damping but did not exercise ghost repulsion. That is why
a separate restart stress test was added.

## 2. Short-horizon restart/deflation stress test

Source workflow: [run 51991153720](https://github.com/Kritarth-lab/NeuroGeometric-Continuation-Engine/actions/runs/51991153720)  
Source branch commit: `e499ef92be287a7997dce3de40f666da34cb5bcc`  
Configuration: CPU, float64, five seeds per task (9100–9104), 30 steps, restart interval 10.

| Problem | Method | Successes | Median residual | Median residual calls | Total restarts | Ghost-active steps |
|---|---|---:|---:|---:|---:|---:|
| Permanent | NGMD full | 5/5 | (7.58\times10^{-16}) | 107 | 10 | 100 |
| Permanent | NGMD no deflation (restarts retained) | 5/5 | (6.86\times10^{-16}) | 109 | 10 | 0 |
| Permanent | NGMD no navigator | 5/5 | (6.86\times10^{-16}) | 116 | 10 | 100 |
| Permanent | NGMD plain LM (no restarts) | 5/5 | (7.11\times10^{-16}) | 84 | 0 | 0 |
| Strassen | NGMD full | 4/5 | (1.06\times10^{-15}) | 272 | 10 | 100 |
| Strassen | NGMD no deflation (restarts retained) | 4/5 | (1.00\times10^{-15}) | 349 | 10 | 0 |
| Strassen | NGMD no navigator | 4/5 | (9.85\times10^{-16}) | 195 | 10 | 100 |
| Strassen | NGMD plain LM (no restarts) | 5/5 | (8.13\times10^{-16}) | 134 | 0 | 0 |

This stress configuration is small and seed-limited, so it does not settle the general usefulness
of deflation. It does expose a concrete problem in the old restart trigger: the solver restarted
at a scheduled checkpoint whenever the residual was still large, **even if it was still making
progress**. In this experiment the no-restart path solved all five Strassen seeds, while restart
variants solved four of five and consumed more calls.

## 3. Engineering response

The real solver's restart rule has been tightened on the current development branch:
- A large residual alone no longer triggers a restart.
- The solver must also record a configured number of consecutive rejected line-search steps.
- Ghost-deflation and restart counters remain visible in diagnostics.
- Deflation remains an optional heuristic, not a theorem-backed guarantee.

The current rule is unit-tested directly. Re-run the workflow after changes before treating
the conservative restart rule as empirically validated. In particular, the historical stress
results above are from the prior trigger and must not be described as outcomes of the new rule.

## 4. Real ternary quartic controls

The structured Waring module passed the exact rank-3 Fermat control and the exact rational
seven-term identity
[
12xyz(x+y+z)=x^4+y^4+z^4-(x+y)^4-(x+z)^4-(y+z)^4+(x+y+z)^4.
]
The exact rational verifier reports seven terms and zero Fraction residual for this identity.
The numerical BBO hyperbolic quartic search found a seven-term floating-point fit with residual
(3.53\times10^{-15}) and independently checked coefficient residual (2.44\times10^{-15}).
That is a numerical reconstruction candidate, not an exact upper-bound certificate; its
separate literature lower bound is real rank at least seven.

## 5. Hyperbolic rank-8 lower-bound route

The BBO criterion says a hyperbolic ternary quartic with middle-catalecticant signature
((5,1)) has real Waring rank at least eight. A deterministic sweep of 20,000 quartics
(det(xI+yA+zB)), with real symmetric integer (4\times4) matrices (A,B), found:
- signature ((4,2)): 3,998;
- signature ((3,3)): 15,344;
- signature ((2,4)): 658;
- signature ((5,1)): zero.

This is a finite sweep of one determinantal family, not a proof of nonexistence. A second
continuous-Gaussian sweep has been added to broaden sampling of the same family. The
research strategy and the distinction between real typical rank and complex maximum rank
are recorded in `RANK8_RESEARCH_STRATEGY.md`.

## 6. Evidence boundary

A floating-point residual below tolerance is evidence that the candidate reconstructs the
target to that tolerance. For an exact real-rank claim, the work still needs:
1. an exact or rigorously interval-certified upper-bound decomposition;
2. an independent mathematical lower-bound certificate;
3. matching field and rank conventions.

These experiments do not establish a rank-8 quartic, nor do they affect the separate Rank-22
matrix-multiplication search.
