# Exact-rational projective-cycle scout for ternary quartics

## What this module implements

projective_cycle_rank7_scout.py is a separate exact-arithmetic candidate generator based on
Alessandro De Paris, *Structures of the Length Seven Power Sum Decompositions of Ternary
Quartics*, Geometry 2026, 3(4), 20,
[https://doi.org/10.3390/geometry3040020](https://doi.org/10.3390/geometry3040020).

The relevant construction is in Remarks 1–3 and Proposition 1 of the paper:

- Remark 1 defines the projective correspondence \(\omega\) between the apolar plane of a
  binary quadratic and the projective line of its cubic antiderivatives.
- Remark 2 builds a projective map \(\theta\) from two such correspondences and the linear
  map \(\psi(F)=\lambda(F)c-F\).
- Proposition 1 states that, under its non-square, fixed-point and root-position hypotheses,
  the quartic with vanishing triple derivative decomposes into six fourth powers.
- Remark 3 adds one peeled fourth power to reduce a general quartic to that case, giving a
  length-seven construction when all conditions hold.

The paper states its algebraic setting over an **algebraically closed field of characteristic
zero**. This implementation deliberately handles a narrower, exact-real subcase: rational
coordinate frames, rational fixed points, and two distinct rational real roots for each of the
three binary cycle quadratics. Any successful output is therefore also a valid real
decomposition, because \(\mathbb Q\subset\mathbb R\). But many valid real or algebraic
instances are outside this rational-only search.

## Exact construction in the implementation

Given a quartic \(f\) and an invertible rational 3×3 matrix \(D\), the module defines the
coordinate change \(t=Dx\) and rewrites the quartic in the new variables. The paper's
differential operators are the dual coordinate basis \(\partial/\partial t_i\). In the
original \(x\)-coordinates, the coefficient vectors of these operators are the columns of
\(D^{-1}\). Equivalently, if \(E\) is a matrix whose rows are desired differential
directions in the original coordinates, supply \(D=E^{-T}\). It then:

1. Computes \(v=\partial_{t_0}\partial_{t_1}\partial_{t_2}f\). It requires all three
   coefficients \(\partial_{t_i}v\) to be nonzero and forms the exact antiderivative
   \(V=v^4/(24v_0v_1v_2)\).
2. Sets \(g=f-V\) and verifies exactly that
   \(\partial_{t_0}\partial_{t_1}\partial_{t_2}g=0\).
3. Computes the three binary quadratics
   \(q_i=\partial_{t_{i'}}\partial_{t_{i''}}g\), rejects zero or square quadratics, and
   constructs the three maps \(\theta_i\) with exact \(\mathbb Q\)-linear algebra.
4. Forms the cycle matrix \(\theta_2\theta_1\theta_0\) and finds its rational eigenlines.
5. Propagates each rational fixed point through the cycle, requires two distinct rational
   real roots for each of the three binary dual quadratics, and checks the exceptional
   pure-kernel-cubic condition in the chosen projective charts.
6. Expresses each \(q_i\) exactly as a linear combination of the squares of its two real
   roots, integrates those quadratics to two fourth powers, and appends the peeled term \(V\).
7. Expands all seven terms independently with Fraction arithmetic and compares all 15
   quartic coefficients exactly. Only an exact zero residual produces a successful result.

The returned linear forms and weights are rational strings. They can be passed directly to
verify_exact_rational_ternary_quartic for a second, separately implemented exact check.

## API

\`\`\`python
from projective_cycle_rank7_scout import (
    exact_projective_cycle_rank7_scout,
    scan_small_integer_coordinate_frames,
)

# coefficients: 15 entries in waring_ternary_quartic.TERNARY_QUARTIC_EXPONENTS order
# Entries must be int, Fraction, or rational strings, never floats.
result = exact_projective_cycle_rank7_scout(coefficients, coordinate_frame=[
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
])

# Or try a bounded deterministic stream of small integer GL(3,Q) frames.
result = scan_small_integer_coordinate_frames(
    coefficients, bound=1, max_frames=256
)
\`\`\`

The scout does not automatically infer the quartic from an existing CP checkpoint. Supply its
15 exact coefficients and an invertible rational coordinate-frame matrix explicitly. Its rows
define the new coordinate forms \(t=Dx\); the differential frame is their dual basis
\(\partial/\partial t_i\).

## Evidence levels and limitations

A result with status exact_rational_rank_at_most_7_witness means:

- seven rational real linear forms and rational weights were found;
- their fourth powers sum to the supplied quartic with **exactly zero rational coefficient
  residual**;
- therefore the real Waring rank is at most seven.

It does **not** prove that the target has rank exactly seven, and it does not give a rank lower
bound for any other quartic. It is not a solution to the open maximum-typical-real-rank-eight
question. The projective-cycle theorem is used as a sufficient construction, not a converse.

A failed search has even less force. In particular:

- no_rational_fixed_point means the cycle has no rational eigenline. It does not rule out
  real irrational or algebraic fixed points.
- fixed_points_fail_real_rational_root_conditions means the rational fixed points tested did
  not meet the rational real-root and open conditions required by this implementation.
- If the projective-cycle matrix is scalar, every projective point is fixed. The scout
  tries a finite deterministic set of rational representatives in that special case;
  failure of those representatives is not an exhaustive search of all rational fixed points.
- no_rational_candidate_found means only that the finite coordinate frames supplied to the
  search did not produce a rational witness.
- Floating-point input is rejected. Converting a decimal approximation to a Fraction would not
  certify the intended mathematical coefficients.

The provided regression quartic is deliberately constructed from three binary pairs and one
peeled fourth power. It is a **software control** used to check the projective maps and exact
reconstruction, not a new mathematical discovery or evidence that the scout has solved a
previously unknown rank problem.

## Tests

The foundation test suite checks:

1. an exact seven-term rational control in the identity frame;
2. the same construction after a nontrivial rational coordinate change;
3. independent reconstruction using the existing Fraction verifier;
4. deterministic frame enumeration and deliberate rejection of floating-point inputs.

Run with:

\`\`\`bash
python -m unittest discover -s tests -v
\`\`\`
