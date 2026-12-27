"""Backward-compatible entry point for the controlled NGMD benchmark.

The previous run_benchmarks.py compared optimizers with different starting
vectors and iteration budgets. This entry point now delegates to the matched-
initialisation, residual-call-budget harness in benchmark_fair.py.
"""
from benchmark_fair import (
    get_2x2_matmul_tensor,
    get_3x3_permanent_tensor,
    main,
)


if __name__ == "__main__":
    main()
