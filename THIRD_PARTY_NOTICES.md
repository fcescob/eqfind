# Third-party notices

EqFind includes code derived from the projects below. That code and the data retain their original terms. See [`licenses/`](licenses/) for the license texts. [EqFind’s license](LICENSE) applies to the rest.

| Project | Where | Licence |
|---|---|---|
| [SymPy](https://www.sympy.org) 1.14 | `crates/expr`: automatic evaluation, assumptions and printing of expressions | [BSD 3-Clause](licenses/sympy.txt) |
| [mpmath](https://mpmath.org) | `crates/mpmath`: number format and elementary functions | [BSD 3-Clause](licenses/mpmath.txt) |
| [NumPy](https://numpy.org) | `crates/linalg`, `crates/optimize`: array semantics and summation | [BSD 3-Clause](licenses/numpy.txt) |
| NumPy's random module | `crates/npyrand`: `Generator` over PCG64 | [NCSA or BSD 3-Clause](licenses/numpy-random.txt) |
| [SciPy](https://scipy.org) 1.18 | `crates/optimize`: least squares, root finding, quadrature and ODE solvers | [BSD 3-Clause](licenses/scipy.txt) |
| MINPACK | `crates/optimize/src/minpack.rs`, by way of SciPy | [MINPACK](licenses/minpack.txt) |
| Mersenne Twister | `crates/npyrand`: Python's `random.Random` | [BSD 3-Clause](licenses/mersenne-twister.txt) |
| [libc++](https://libcxx.llvm.org) | `crates/evolve/src/libcxx.rs`: random engine, shuffles and the order of ties | [Apache 2.0 with LLVM exceptions](licenses/llvm.txt) |

## Benchmark data

| Data | Source | Licence |
|---|---|---|
| `crates/core/tests/fixtures/livermore2-*` | [Deep Symbolic Optimization](https://github.com/dso-org/deep-symbolic-optimization) benchmarks, drawn by [SRBF](https://github.com/psaegert/srbf) | [BSD 3-Clause](licenses/deep-symbolic-optimization.txt), [MIT](licenses/srbf.txt) |
| `crates/core/tests/fixtures/phybench-*` | [ERBench](https://arxiv.org/abs/2606.09276) PHYBench, drawn by SRBF | MIT |
| `crates/core/tests/fixtures/feynman`, `crates/core/tests/fixtures/bonus` | Tables generated here from the formulas and ranges of the [Feynman Symbolic Regression Database](https://space.mit.edu/home/tegmark/aifeynman.html) (Udrescu and Tegmark, 2020). Its data files are not included. | Formulas cited as facts |
| `examples/recoil.csv` | Derived from the [SXS](https://data.black-holes.org/waveforms/) catalog of black-hole simulations | See the catalog |
| `examples/planets.csv` | Kepler, *Harmonices Mundi* (1619), book V, chapter 4 | Public domain |
| `examples/mercury.csv` | Le Verrier's equations as printed by [D. R. Constantin](https://arxiv.org/abs/1104.0548), section 2 | Numbers cited as facts |

The optional proposal network, [Flash-ANSR](https://huggingface.co/psaegert/flash-ansr-v25.0-T8-120M) (MIT), is not included. You download it separately.
