# Navigator checkpoint provenance note

## Observed repository facts

The public repository currently contains three distinct relevant artifacts:

1. `neuro_geometric_engine.py` on `main` defines `ContinuationNavigator(state_dim=8)`, an
   actor/critic model with an eight-feature input.
2. The tracked `navigator_v1.pt` checkpoint loads strictly into that eight-feature model.
   The v4 regression test checks this actual file and verifies its output shapes and finite values.
3. The training cell titled "TRAIN SMART RL POLICY (navigator_v1)" in
   `experiments_and_benchmarks.ipynb` instead defines `SmartContinuationNavigator(max_r=30)`:
   34 inputs (30 padded singular-value features plus four metadata values), a
   64-64-2 Tanh MLP, and no actor/critic heads. That cell saves a file named
   `navigator_v1.pt`.

The repository tree contains no separate, clearly identified training script or notebook cell
that explains how the tracked eight-feature actor/critic checkpoint was trained. Thus, the
checkpoint is structurally compatible with the current core engine, but its training provenance
and the notebook/checkpoint version history are not established by the published files.

## Engineering treatment in NGMD v4

- `load_navigator` supports both architectures explicitly: the eight-feature actor/critic model
  used by the current core engine, and the legacy 34-feature notebook model.
- The actual tracked checkpoint is tested as `continuation-policy-8`. A synthetic 34-feature
  state-dict tests the legacy adapter. This verifies loading compatibility, not policy quality.
- The benchmark reports a learned-policy run, a no-navigator ablation, and an LM-only ablation.
  The stored policy must not be assumed to improve optimization.
- Reproducible research claims should include checkpoint SHA-256, source commit, model
  architecture, training code, training data/seeds, reward definition, training budget and
  validation tasks.

## Spectral-state correction and current policy decision

A later source audit found that the real-tensor solver passed the CP component weights to
`_navigator_action`, even though that interface and the legacy notebook features expect the
Jacobian singular-value spectrum. The development branch now computes the current residual
Jacobian's singular values and passes those to the policy. In the default SVD path, the same
SVD factors are reused for the damped least-squares update; the solver also records the extreme
singular values in its policy trace. A regression test independently builds the Jacobian and
checks the exact eight-feature state received by the navigator.

The corrected 25-seed benchmark (workflow
[51993156169](https://github.com/Kritarth-lab/NeuroGeometric-Continuation-Engine/actions/runs/51993156169))
compared the tracked learned checkpoint against neutral controls on the same 50 initializations.
Both achieved 50/50 successes, but the checkpoint used 9,518 total residual calls versus 7,882
for neutral control (about 20.8% more). It therefore showed no measured success advantage and
was more expensive by this metric on these tasks.

**Policy decision:** public solver APIs now default to neutral controls. The historical learned
checkpoint remains available by explicitly passing `nav_path="navigator_v1.pt"` to
`solve_real_tensor` or `navigator_path="navigator_v1.pt"` to `NeuroGeometricEngine`.
This is a conservative engineering default, not a claim that learned navigation cannot help.
A new policy should be trained from a versioned, reproducible recipe and should beat neutral
controls on predeclared held-out tasks before it becomes a default.

## What remains unresolved

The source repository does not currently provide enough information to reproduce the training
of the eight-feature checkpoint from scratch or to establish that its actor outputs were trained
for the exact damping/deflation controls used in all later experiments. Do not describe this
checkpoint as independently reproduced or behaviorally validated until that provenance gap is
closed. A freshly trained policy should be versioned under a new filename rather than overwriting
the historical checkpoint.
