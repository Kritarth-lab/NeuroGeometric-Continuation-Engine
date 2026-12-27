# Exact real-geometry audit: rank-seven controls and the rank-eight search

**Audit date:** 27 December 2026  
**Branch:** \`ngmd-v4-foundation\`

## Executive result

This audit adds an exact-rational real-geometry check to the NGMD research branch. It makes one known BBO rank-seven quartic independently reproducible with an explicit seven-term rational decomposition and an exact lower-bound certificate.

It does **not** solve the open rank-eight problem. It also corrects two search-selection errors: the Scorza quartic below has middle-catalecticant signature \((2,4)\), not \((5,1)\), and therefore is not an immediate input to the published \((5,1)\) lower-bound route.

## 1. Exact certificate for BBO Example 4.6

Bernardi, Blekherman and Ottaviani, *On Real Typical Ranks*, Example 4.6, consider
\[
p(x,y,z)=z^4+2(x^2y^2+x^2z^2+y^2z^2)-\frac{x^4}{10}-\frac{y^4}{10}.
\]

The branch now contains the following exact identity:
\[
\begin{aligned}
p={}&\frac1{12}\bigl[(x+y+z)^4+(x+y-z)^4\\
&\qquad +(x-y+z)^4+(x-y-z)^4\bigr]\\
&+\frac23z^4-\frac{13}{30}x^4-\frac{13}{30}y^4.
\end{aligned}
\]

All seven coefficients and linear forms are rational. The existing independent verifier expands all 15 quartic coefficients using \`Fraction\` and reports a maximum residual of exactly zero. This proves
\[
\operatorname{rank}_{\mathbb R}(p)\leq 7.
\]

For the lower bound, the exact middle catalecticant has inertia \((5,1)\). Any real decomposition therefore needs at least five positive summands. The real-line restriction used below has four distinct real projective roots; Proposition 4.4 of BBO forces at least two negative summands. Hence
\[
\operatorname{rank}_{\mathbb R}(p)\geq 5+2=7.
\]
Together the two certificates give
\[
\boxed{\operatorname{rank}_{\mathbb R}(p)=7.}
\]

The exact inertia routine uses rational symmetric Schur complements and Sylvester's law of inertia. The line-root calculation uses an exact rational Sturm chain, not floating-point root estimates.

## 2. A line-label discrepancy in the printed Example 4.6

The paper's displayed coordinates state that the line \(y=0\) intersects the real quartic in four distinct real points. Direct exact substitution into the displayed polynomial gives
\[
p(x,0,z)=z^4+2x^2z^2-\frac{x^4}{10},
\]
which has **two**, not four, distinct real projective roots.

By contrast,
\[
p(x,y,0)=2x^2y^2-\frac{x^4+y^4}{10}
\]
has four distinct real projective roots. The exact Sturm calculations in \`quartic_real_geometry_audit.py\` give root counts \(2\) for \(y=0\) and \(4\) for \(z=0\).

Thus the printed line label appears to be a typographical error: \(z=0\) is a line that satisfies the hypothesis needed for the lower-bound argument. This observation does not undermine the rank-seven conclusion; the corrected line supplies the required four-real-intersection condition.

## 3. Why the Scorza quartic is not a rank-eight certificate by itself

BBO Example 4.3 discusses
\[
s(x,y,z)=x^4+y^4+z^4-5(x^2y^2+x^2z^2+y^2z^2),
\]
whose real plane curve has three ovals. The paper explains that the usual polar-cubic projection argument cannot be applied at any real center for this quartic.

The exact audit computes its middle-catalecticant inertia as
\[
(2,4,0),
\]
not \((5,1,0)\). Its full-rank catalecticant gives a lower bound of six; a coordinate-line restriction has four distinct real intersections but does not improve that bound to eight. Consequently this is a valuable difficult control for real apolar geometry, but it is **not** a rank-eight lower-bound witness from the signature method.

The absence of a real polar center with a rank-three cubic polar is a failure of one decomposition strategy; it is not a proof that every seven-term real decomposition is impossible.

## 4. Another control: BBO Example 4.10

The quartic
\[
x^4+y^4+z^4-3x^2y^2-3x^2z^2+y^2z^2
\]
has exact catalecticant inertia \((4,2,0)\). BBO identify it as hyperbolic and use Corollary 4.8 to obtain real rank at least seven. It is a second useful rank-seven lower-bound control, not a rank-eight example.

## 5. What this changes in our rank-eight strategy

The first two random sweeps of symmetric determinantal pencils found no \((5,1)\) signatures. This agrees with the warning in BBO: they had not found a hyperbolic quartic with \((5,1)\) signature and conjectured that such hyperbolic examples might not exist. More random sampling of the same family is therefore not our best next step.

The next research direction should be:

1. Work in **non-hyperbolic** quartics with exact catalecticant signature \((5,1)\), rather than assuming the hyperbolic route will produce a candidate.
2. Compute and study the real apolar schemes / real points of the relevant varieties of sums of powers.
3. Look for a certificate excluding every reduced seven-point real apolar scheme, or another rigorous obstruction to seven real fourth powers.
4. Use NGMD rank-7 and rank-8 optimization only to generate candidates; a failed rank-7 run is never a lower-bound proof.
5. For any candidate, produce an exact or certified eight-term identity and a separate lower-bound-eight certificate for the same polynomial.

The key open obstacle remains the lower bound. An eight-term numerical reconstruction alone would only prove an approximate upper-bound candidate.

## Files and reproducibility

- \`quartic_real_geometry_audit.py\`: exact catalecticant, inertia, line restriction, Sturm-chain and witness code.
- \`tests/test_quartic_real_geometry_audit.py\`: exact regression tests, including the printed-line check.
- CI runs the audit and archives the JSON report.

Run locally with:
\`\`\`bash
python quartic_real_geometry_audit.py --output quartic_real_geometry_audit.json
python -m unittest discover -s tests -v
\`\`\`

## References

- A. Bernardi, G. Blekherman, G. Ottaviani, [*On Real Typical Ranks*](https://arxiv.org/abs/1512.01853), especially Proposition 4.4, Corollary 4.5, Examples 4.6 and 4.10, and Proposition 4.14.
- [*Ranks of tensors: geometry and applications*](https://link.springer.com/article/10.1007/s40574-025-00472-9), Question 7, asking whether a real ternary quartic of Waring rank eight exists.
- A. De Paris, [*Structures of the Length Seven Power Sum Decompositions of Ternary Quartics*](https://doi.org/10.3390/geometry3040020), Geometry 2026, 3(4), 20.


## Scorza quartic: exact rank seven, not an open candidate

The polynomial
\[
s=x^4+y^4+z^4-5(x^2y^2+x^2z^2+y^2z^2)
\]
has exact catalecticant signature \((2,4)\). More importantly, the audit now checks the rational identity
\[
\begin{aligned}
s={}&\frac{11}{6}(x^4+y^4+z^4)\\
&-\frac5{24}\bigl[(x+y+z)^4+(x+y-z)^4\\
&\qquad +(x-y+z)^4+(-x+y+z)^4\bigr].
\end{aligned}
\]
The maximum coefficient residual is exactly zero. This gives rank at most seven. The polynomial is \(-\frac56f_{-6/5}\) in the BBO family \(f_a=a(x^4+y^4+z^4)+6(x^2y^2+x^2z^2+y^2z^2)\); BBO Theorem 5.3 proves rank seven for \(-3\leq a\leq0\). Thus this proposed target is a known exact-rank-seven control, not a rank-eight candidate.

## A signed-catalecticant criterion for the rank-eight search

The new \`signed_catalecticant_completion.py\` module implements the exact matrix identity
\[
M(f)+\sum_j b_jv(m_j)v(m_j)^T
=\sum_i a_iv(\ell_i)v(\ell_i)^T\succeq0
\]
for signed real decompositions. It computes the anti-polar quartic \(q_f(\ell)=v(\ell)^TM(f)^{-1}v(\ell)\), exact PSD completions, and the restriction of \(M(f)\) to \(L\cdot R_1\).

For a nonsingular catalecticant of inertia \((5,1)\), a length-seven decomposition has at least five positive terms and at most two negative terms. One negative term would force \(q_f(\ell)<0\). Two independent negative terms at points \(P_1,P_2\) force \(M(f)\) to be positive definite on \(L(P_1,P_2)\cdot R_1\). Therefore, a quartic with exact inertia \((5,1)\), globally nonnegative anti-polar, and no real line \(L\) for which this restriction is positive definite has real Waring rank at least eight.

This is a **sufficient certificate strategy**, not a discovered example. The universal nonnegativity and all-lines conditions are difficult global real-algebraic tasks and cannot be replaced by a finite numerical scan.

For BBO Example 4.6, the audit obtains the exact anti-polar
\[
q_f(a,b,c)=\frac3{13}\left(190a^4+413a^2b^2-247a^2c^2+
190b^4-247b^2c^2+91c^4\right).
\]
Putting \(u=a^2,v=b^2,w=c^2\), the bracket equals
\[
190(u+v)^2-247w(u+v)+91w^2+33uv.
\]
The binary quadratic in \(u+v,w\) has discriminant \(-8151\) and is positive definite, so this anti-polar is strictly positive away from the origin. The line \(z=0\) through the two negative summands \(x,y\) has restriction \(\operatorname{diag}(1/3,1/3,1)\), positive definite. This explains why the rank-eight criterion correctly does not reject the known rank-seven control.


## Rank-eight lower-bound test reduced to a homogeneous sextic

For \(L=rx+sy+tz\), let \(R(L)\) have columns \(xL,yL,zL\) in the quadratic monomial basis, and define
\[
D_f(r,s,t)=\det(R(L)^T M(f)R(L)).
\]
For inertia \((5,1)\), the restriction has at most one negative eigenvalue, so positive determinant is equivalent to positive definiteness. The two-negative-term obstruction is thus the global statement \(D_f\leq0\) on \(\mathbb{RP}^2\).

The signed-catalecticant module now computes this sextic exactly and verifies exact SOS Gram certificates for \(q_f\) and \(-D_f\). For any target with inertia \((5,1)\), if both certificates are accepted, then rank is at least eight by the signed-decomposition argument. SOS is sufficient but not necessary for the sextic; absence of an SOS witness does not refute nonnegativity.
