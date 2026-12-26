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

## What remains unresolved

The source repository does not currently provide enough information to reproduce the training
of the eight-feature checkpoint from scratch or to establish that its actor outputs were trained
for the exact damping/deflation controls used in all later experiments. Do not describe this
checkpoint as independently reproduced or behaviorally validated until that provenance gap is
closed. A freshly trained policy should be versioned under a new filename rather than overwriting
the historical checkpoint.
