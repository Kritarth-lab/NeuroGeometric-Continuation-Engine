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

## Literature update: a 2026 geometric route for length-seven decompositions

Alessandro De Paris, *Structures of the Length Seven Power Sum Decompositions of Ternary
Quartics*, Geometry 2026, 3(4), 20 (published 20 October 2026),
https://doi.org/10.3390/geometry3040020, develops a projective-geometric procedure for
constructing length-seven power-sum decompositions of ternary quartics.

Its central construction is worth investigating computationally:

1. Choose three independent differential operators \(x^0,x^1,x^2\) and peel off a
   fourth-power term using the third derivative
   \(v=\partial_{x^0x^1x^2}f\), when the required non-vanishing conditions hold.
   The remaining quartic \(g\) satisfies
   \(\partial_{x^0x^1x^2}g=0\).
2. Form the quadratic derivatives \(q_i\), associated projective spaces and induced
   projective maps \(\theta_i\).
3. Under the proposition's hypotheses (including that the \(q_i\) are not squares, a
   fixed point of the cyclic composition \(\theta_2\circ\theta_1\circ\theta_0\),
   and distinct-root conditions), the remaining quartic \(g\) has a six-term
   decomposition. Reattaching the peeled fourth power gives a seven-term decomposition.

The paper states its algebraic setup over an algebraically closed field of characteristic zero.
It is therefore **not** a result about maximum typical real rank, and it does not resolve the
real rank-eight question. It is nevertheless a promising new structural tool for a separate
rank-seven decomposition-candidate generator.

### Proposed NGMD research experiment: projective-cycle rank-seven scout

Build this as a separate diagnostic module, not as a replacement for the general Waring solver:

- Parameterize rational triples of independent differential directions for rational quartics.
- Compute the third derivative, the peeled fourth-power term and the residual quartic exactly
  with rational coefficients.
- Test the non-square and non-vanishing hypotheses exactly.
- Construct the three induced projective maps, compute fixed points of their composition,
  and test the required distinct-root conditions.
- For every successful real branch, reconstruct all seven linear forms and coefficients,
  then pass them through the existing exact-rational verifier (or a rigorous real-algebraic
  certificate when coefficients are not rational).

This is a **candidate-generation and rank-seven diagnostic route only**. Failure of this
particular sufficient construction does not prove that a quartic has rank at least eight:
other length-seven decompositions may exist, and the paper's hypotheses are not a complete
characterization of every rank-seven form. The article's computational observation about the
number of fixed points is also not a theorem that can be used as a rank certificate.

The new geometric scout complements, rather than replaces, the strongest current rank-eight
route: find a hyperbolic quartic with exact middle-catalecticant signature \((5,1)\), certify
that inertia rigorously, and then apply the Bernardi–Blekherman–Ottaviani lower-bound theorem.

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
6. The first 20,000-sample integer sweep found no ((5,1)) signature. The Gaussian sweep
   also found zero (5,1) cases among 20,000 samples. Neither finite sweep can prove
   nonexistence.
7. The learned navigator now receives the Jacobian singular spectrum rather than component
   weights. A 25-seed matched-start comparison after this correction found equal success
   counts (50/50) for learned and neutral policies, but the learned checkpoint used 9,518
   residual calls versus 7,882 for neutral control. Public solver defaults are therefore
   neutral; the historical checkpoint remains opt-in pending reproducible training and
   evidence of benefit.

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

## Exact real-geometry audit (27 December 2026)

The new \`quartic_real_geometry_audit.py\` adds exact rational inertia and Sturm checks and an explicit rational seven-term identity for BBO Example 4.6. The exact identity, together with BBO's lower-bound argument, certifies that this specific quartic has real Waring rank exactly seven.

The audit also checks two earlier candidate assumptions:

- The Scorza quartic \(x^4+y^4+z^4-5(x^2y^2+x^2z^2+y^2z^2)\) has exact middle-catalecticant signature \((2,4)\), not \((5,1)\). Its lack of a real polar center for the rank-three cubic projection method does not prove rank at least eight.
- In the printed coordinates of BBO Example 4.6, exact substitution gives two real projective intersections for \(y=0\), whereas \(z=0\) gives four. The printed line label appears to be a typo; \(z=0\) supplies the line required for the published lower-bound argument.

See [RANK8_RESEARCH_AUDIT_2026-12-27.md](RANK8_RESEARCH_AUDIT_2026-12-27.md) for the exact decomposition, exact arithmetic details and revised search direction. The next route is non-hyperbolic signature-\((5,1)\) quartics and real apolarity, rather than further blind sampling of the same hyperbolic determinantal family.


## Signed-catalecticant completion route (27 December 2026)

A new exact utility, \`signed_catalecticant_completion.py\`, makes the sign structure of a real decomposition explicit. Write
\[
f=\sum_{i=1}^{p} a_i\ell_i^4-\sum_{j=1}^{k} b_jm_j^4,
\qquad a_i,b_j>0,
\]
and let \(v(\ell)=(a^2,b^2,c^2,ab,ac,bc)\). Then
\[
M(f)+\sum_{j=1}^{k}b_jv(m_j)v(m_j)^T
=\sum_{i=1}^{p}a_iv(\ell_i)v(\ell_i)^T\succeq0.
\]
By Reznick's theorem, any exact PSD completion \(P\) gives the upper bound
\(\operatorname{rk}_{\mathbb R}(f)\leq\operatorname{rank}(P)+k\).

For a nonsingular quartic with middle-catalecticant inertia \((5,1)\), define its anti-polar quartic
\[
q_f(\ell)=v(\ell)^TM(f)^{-1}v(\ell).
\]
A one-negative-term PSD completion requires \(q_f(\ell)<0\). For two independent negative terms at real projective points \(P_1,P_2\), let \(L\) be the line through those points. A length-seven decomposition would force \(M(f)\) to be positive definite on the three-dimensional subspace \(L\cdot R_1\) of quadrics divisible by \(L\).

Consequently, the following is a **sufficient lower-bound certificate route**:
- exact inertia \((5,1)\);
- an exact proof that \(q_f\geq0\) on all real linear forms;
- an exact proof that \(M(f)|_{L\cdot R_1}\) is not positive definite for every real projective line \(L\).

Together these conditions exclude zero, one, or two negative summands, while the inertia forces at least five positive summands. Hence the real rank is at least eight. This is a derived search criterion, **not** evidence that a quartic satisfying it has been found. The global positivity and all-lines conditions must be certified; bounded rational sampling alone is insufficient.

The BBO Example 4.6 control illustrates the method exactly: its anti-polar is nonnegative, and the line \(z=0\) has positive-definite restriction \(\operatorname{diag}(1/3,1/3,1)\), consistent with its rank-seven decomposition using negative terms \(x^4,y^4\).

## Scorza target withdrawn

The quartic \(x^4+y^4+z^4-5(x^2y^2+x^2z^2+y^2z^2)\) is not a rank-eight candidate. The audit now verifies the exact rational identity
\[
\begin{aligned}
s={}&\frac{11}{6}(x^4+y^4+z^4)\\
&-\frac5{24}\bigl[(x+y+z)^4+(x+y-z)^4\\
&\qquad +(x-y+z)^4+(-x+y+z)^4\bigr].
\end{aligned}
\]
It is \(-\frac56 f_{-6/5}\) in the BBO symmetric-even family \(f_a=a(x^4+y^4+z^4)+6(x^2y^2+x^2z^2+y^2z^2)\). BBO Theorem 5.3 proves that family member has real Waring rank seven. The exact witness has zero rational residual. We retain it as a rank-seven stress test and remove it from the rank-eight candidate list.


## Determinant form of the all-lines obstruction and exact SOS checking

For a line \(L=rx+sy+tz\), let \(R(L)\) be the \(6\times3\) coefficient matrix whose columns represent \(xL,yL,zL\) in the quadratic basis \((x^2,y^2,z^2,xy,xz,yz)\). Define the homogeneous ternary sextic
\[
D_f(r,s,t)=\det(R(L)^T M(f)R(L)).
\]
When \(M(f)\) has inertia \((5,1)\), every restriction to a subspace has at most one negative eigenvalue. Hence \(D_f(L)>0\) if and only if the restriction to \(L\cdot R_1\) is positive definite. The all-lines obstruction is therefore the global inequality
\[
D_f(r,s,t)\leq0\quad\text{for all real }(r,s,t).
\]

The signed-catalecticant module now computes \(D_f\) exactly and provides an exact rational SOS-Gram verifier. A proposed full lower-bound certificate consists of:
- \(M(f)\) has exact inertia \((5,1)\);
- an SOS identity proving \(q_f\geq0\);
- an SOS identity proving \(-D_f\geq0\).

For the degree-four anti-polar, Hilbert's theorem says nonnegative ternary quartics are SOS, so an SOS certificate is available in principle. For the ternary sextic \(-D_f\), SOS is sufficient but not necessary; if it is not SOS, a stronger real-algebraic positivity certificate is required. The Gram routine verifies supplied certificates; it does not solve the semidefinite search problem. A finite grid of real or rational lines is not a proof of the global inequality.
