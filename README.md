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

## Quick Start
```bash
pip install -r requirements.txt
python run_benchmarks.py
```

## Acknowledgments
Code implementation and boilerplate structuring were assisted by AI tooling; all architectural synthesis, experimental design, benchmark runs, and mathematical verification were conducted by the author.
