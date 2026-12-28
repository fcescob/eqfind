# Livermore 2

| Result | EqFind | PySR | Operon |
|---|---:|---:|---:|
| Matched | 150/150 | 38/150 | 15/150 |
| Median fit | 15.64 ms | 26.91 s | 9.81 s |
| Total | 9.03 s | 4,208.31 s | 1,401.24 s |
| Equations | [CSV](EqFind.csv) | [CSV](PySR.csv) | [CSV](Operon.csv) |
| Predictions | [NumPy](EqFind.npz) | [NumPy](PySR.npz) | [NumPy](Operon.npz) |

PySR’s median fit took 1,721 times as long as EqFind’s. Across all 150 fits, the ratio was 466. Both figures include misses.

Each solver got the same 512 training rows and 512 test rows per equation from the [Livermore 2 v2 draw](https://huggingface.co/datasets/psaegert/symbolic-data-assets/blob/275de09ab1e33b673c3f39cd736d1f50d978ec9f/draws/2026-12/livermore2/repeat-1.npz). A [numeric match](https://psaegert.github.io/srbf/metrics.html) leaves at most $2^{-23}$ of the test variance unexplained.

The runs used one machine, one CPU thread per fit and eight fits at a time. We timed fitting only, including noise estimation for Operon. EqFind used its default search, PySR had 100 iterations and a 60-second limit, and Operon had one million evaluations. This comparison uses an earlier EqFind build than the full SRBF run.

[Scores](scores.csv) · [Settings](settings.json) · [Python timings](python.csv)

## Run the comparison

The [driver](compare.py) downloads the official draw on first use. Run it from the repository root with [uv](https://docs.astral.sh/uv/):

```sh
cargo build --locked --release -p eqfind --bin eqfind-bench
uv run benchmarks/livermore2/compare.py --jobs 8 --out target/livermore2
```

On macOS, install the Operon dependencies with `brew install xxhash zstd` and add `--features accelerate` to the build command. Use a new output directory to time all three solvers.

To score the saved predictions without fitting again:

```sh
uv run benchmarks/livermore2/compare.py --regrade --out benchmarks/livermore2
```
