# Neuro-Geometric Continuation Engine (v1.0)

**Author:** Kritarth  
**License:** MIT  
DOI | 10.5281/zenodo.25133169 
A hybrid numerical-AI solver framework for high-precision (`~10^-16`) exact tensor rank decomposition and nonlinear manifold continuation over real and complex fields.

## Empirical Benchmarks (25 Identical Random Seeds per Task)

| Optimizer | 2x2 Strassen MatMul (Rank 7) | 3x3 Permanent Tensor (Rank 4) | Overall Exact Convergence (`< 10^-12`) |
| :--- | :---: | :---: | :---: |
| Standard PyTorch `Adam` | 0 / 25 (0%) | 0 / 25 (0%) | **0.0%** |
| Standard PyTorch `L-BFGS` | 0 / 25 (0%) | 0 / 25 (0%) | **0.0%** |
| **Neuro-Geometric Engine (v1.0)** | **23 / 25 (92%)** | **25 / 25 (100%)** | **96.0%** |

## Quick Start
```bash
pip install -r requirements.txt
python run_benchmarks.py
```

## Acknowledgments
Code implementation and boilerplate structuring were assisted by AI tooling; all architectural synthesis, experimental design, benchmark runs, and mathematical verification were conducted by the author.
