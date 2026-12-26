# Research plan: real ternary quartic Waring rank 8

## The precise question

For a homogeneous quartic (f(x,y,z)\in\mathbb R[x,y,z]_4), the real symmetric Waring rank is the smallest (r) such that
[
f=\sum_{i=1}^{r}\lambda_i(a_i x+b_i y+c_i z)^4,
\qquad
\lambda_i,a_i,b_i,c_i\in\mathbb R.
]
The question is whether a real ternary quartic of real Waring rank exactly eight exists.

This is an open question about **maximum typical real rank**, not the maximum rank over an
algebraically closed field and not ordinary nonsymmetric tensor rank. The 2025 survey
*Ranks of tensors: geometry and applications*, Question 7, explicitly asks whether a real
ternary quartic of real Waring rank 8 exists:
https://link.springer.com/article/10.1007/s40574-025-00472-9

Bernardi, Blekherman and Ottaviani prove that the typical real ranks of ternary quartics
include 6 and 7 and that all typical ranks lie between 6 and 8:
https://arxiv.org/abs/1512.01853

## A rigorous lower-bound route worth testing

For a hyperbolic ternary quartic, Bernardi–Blekherman–Ottaviani show:

- middle-catalecticant signature ((4,2)) implies real Waring rank at least 7;
- signature ((5,1)) implies real Waring rank at least 8.

The second implication is the most direct certificate route currently implemented in this
project. The same paper reports that the authors had not found a hyperbolic quartic with
signature ((5,1)), and they conjecture that none exists. They also show that a certain
product-of-two-conics family cannot have that signature. See Corollary 4.8 and Example 4.11:
https://arxiv.org/abs/1512.01853

This means the hyperbolic-signature route is mathematically strong if a candidate appears,
but likely difficult. A failure to find one is not evidence that the open rank-8 question has
a negative answer.

## What has already been implemented

1. `waring_ternary_quartic.py` preserves symmetry by fitting real linear forms and signed
   weights, with an independent 15-coefficient verifier.
2. Its exact rational verifier checks identities with `Fraction` arithmetic and rejects
   binary floating-point inputs.
3. The seven-term identity for (xyz(x+y+z)) is checked with exactly zero rational residual.
   Michałek, Moon, Sturmfels and Ventura identify this quartic as real rank 7:
   https://link.springer.com/article/10.1007/s10231-016-0606-3
4. The BBO hyperbolic rank-7 control has a numerical seven-term fit with residual around
   (3.5\times10^{-15}). It is independently reconstruction-verified as a floating-point
   candidate, not exactified and not a new rank proof.
5. `hyperbolic_quartic_sweep.py` samples (det(xI+yA+zB)) with (A,B) real symmetric
   (4\times4) matrices and records middle-catalecticant signatures.
6. The first 20,000-sample integer sweep found no ((5,1)) signature. A continuous Gaussian
   matrix-pencil sweep is now included to probe a broader part of the same determinantal
   family. Neither finite sweep can prove nonexistence.

## Next experiments

### Track A — expand the hyperbolic signature search

Run the integer and Gaussian matrix-pencil sweeps with multiple seeds and coefficient scales.
For any candidate close to signature ((5,1)):

- preserve (A,B), the expanded quartic coefficients and the source seed;
- compute the middle catalecticant using exact rational arithmetic when (A,B) are rational;
- certify its inertia with an exact (LDL^T) decomposition over rationals or a rigorous
  interval method, rather than trusting rounded eigenvalues;
- independently verify hyperbolicity (for the determinantal construction, real symmetry
  gives hyperbolicity in the distinguished (x) direction);
- only then apply the BBO lower-bound theorem.

Do not use a near-zero floating-point eigenvalue to assign an exact signature.

### Track B — explore beyond the symmetric determinantal family

The initial pencil family is a structured search space, not a proof that every relevant
quartic will be found by random sampling. Search other rational coefficient families and
parameterized hyperbolic forms, and investigate exact criteria for hyperbolicity and
catalecticant inertia. Keep every candidate in an immutable, uniquely named record.

### Track C — exact rank-eight upper-bound witnesses

For any promising target, run the symmetric rank-8 solver with multiple independent
initializations. Save all eight real linear forms and signed weights. Then:

- use the independent coefficient-by-coefficient verifier;
- rationally reconstruct the parameters where possible;
- attempt exact symbolic reconstruction with SymPy or rational interval certification;
- publish the exact target and all factors, not only a decimal residual.

A verified eight-term decomposition proves only real rank at most eight. It does not prove
that the rank is exactly eight.

### Track D — lower bounds outside the hyperbolic route

If the hyperbolic ((5,1)) route continues to fail, study real apolarity and other
problem-specific lower-bound certificates for non-hyperbolic quartics. The ordinary
catalecticant rank alone is not expected to settle rank eight; the proof must match the
real symmetric Waring problem, including the possibility of both positive and negative
coefficients.

The literature's open question concerns real Waring rank. Do not substitute complex Waring
rank, tensor CP rank, border rank or a numerical failed rank-7 optimization for that claim.

## Decision rule for a breakthrough claim

Use one of these statuses in reports and public material:

- **Candidate:** numerical factors found.
- **Reconstruction verified:** an independent verifier matches all 15 quartic coefficients.
- **Exact upper bound 8:** an exact or rigorously certified eight-term real identity.
- **Lower bound 8:** an independently checked mathematical certificate for the same target.
- **Exact real Waring rank 8:** both upper and lower bounds hold for the identical quartic.

Until both final certificates exist, the project should describe its outcome as a numerical
search result, not as a solution of the open problem.
