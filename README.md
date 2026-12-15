# Neuro-Geometric Continuation Engine (v1.0)

**Author:** Kritarth  
**License:** MIT  
(DOI|10.5281/zenodo.25133169)
A hybrid numerical-AI solver framework for high-precision (`~10^-16`) exact tensor rank decomposition and nonlinear manifold continuation over real and complex fields.

## Empirical Benchmarks (25 Identical Random Seeds per Task)

| Optimizer | 2x2 Strassen MatMul (Rank 7) | 3x3 Permanent Tensor (Rank 4) | Overall Exact Convergence (`< 10^-12`) |
| :--- | :---: | :---: | :---: |
| Standard PyTorch `Adam` | 0 / 25 (0%) | 0 / 25 (0%) | **0.0%** |
| Standard PyTorch `L-BFGS` | 0 / 25 (0%) | 0 / 25 (0%) | **0.0%** |
| **Neuro-Geometric Engine (v1.0)** | **23 / 25 (92%)** | **25 / 25 (100%)** | **96.0%** |
## v2.0.0 Complex Quantum Hypergraph Discovery (`~10⁻¹⁶` Exactness)

Using complex Riemannian spheres (`complex128`) and singularity deflation, the engine discovered an explicit, machine-verified minimal-rank product decomposition for the 7-qubit projective Fano-plane (`PG(2,2)`) 3-uniform hypergraph state:

* **7-Qubit Fano-Plane Hypergraph State $|H_{\text{Fano7}}\rangle$ (128 amplitudes, 7 overlapping `CCZ` gates):** Compressed **12.8×** down to **Exact Complex Tensor Rank 10** (`Worst Entrywise Error = 2.513e-16` across all 128 computational basis states; saved in `fano7_rank10_exact.pt`), improving upon naive (128) and bipartitioned (16) product-rank bounds, with a sharp lower-bound cliff at Rank 9 (`0.2553`).
* **6-Qubit Cyclic 3-Uniform Hypergraph State (64 amplitudes, 6 overlapping `CCZ` gates):** Compressed **8×** down to **Exact Complex Tensor Rank 8** (`9.011e-16` residual).
* **Asymmetric 5-Qubit & 6-Qubit Coupled `CCZ+CZ` Hypergraph States:** Compressed to **Complex Rank 5** (`1.951e-16` max error) and **Complex Rank 6** (`1.287e-16` max error).
What's New in v3.0.0 (DOI: 10.5281/zenodo.25133169)
Patched Core Solver (neuro_geometric_engine.py): Exact IEEE-754 unit-sphere projection (clamp_min(1e-300)), true repulsive Gauss–Newton deflation scaling, best-iterate tracking across restarts, and integrated complex128 tensor decomposition (96.0% vs. 0.0% exact convergence against PyTorch Adam and L-BFGS).
8 Verified ~10⁻¹⁶ Checkpoints + 1-Command Verifier (verify_v3_catalog.py):
Six 128-amplitude 7-qubit non-Clifford & 3-uniform hypergraph decompositions (h7_a_rank8.pt through h7_e_rank10.pt, plus nonclifford7_rank12_exact.pt), including compressing the 7-line projective Fano-plane PG(2,2) state to Complex Rank 10 (7.800e-16 residual, all 168 = |PSL(2,7)| automorphisms verified).
Symmetric Ternary Quartic Waring Rank-5 decomposition (quartic_waring_rank5_exact.pt, 7.271e-16 residual).
Complex 4×4×4 Quaternion Multiplication Rank-7 decomposition (quaternion_rank7_complex.pt, 2.624e-15 residual).
4-Page Preprint PDF: NeuroGeometric_Continuation_Engine_v3.pdf.
## Quick Start
```bash
pip install -r requirements.txt
python run_benchmarks.py
```

## Acknowledgments
Code implementation and boilerplate structuring were assisted by AI tooling; all architectural synthesis, experimental design, benchmark runs, and mathematical verification were conducted by the author.
