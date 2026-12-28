<div align="center">

<img src="docs/wordmark.png" alt="EqFind" width="300">

**Find an equation that fits your data.**

[Website](https://eqfind.pages.dev/) · [Get started](#get-started) · [Examples](#examples) · [Benchmarks](#benchmarks) · [How it works](#how-it-works) · [Video](https://eqfind.pages.dev/eqfind.mp4)

</div>

```sh
npx skills add fcescob/eqfind
```

Try the [agent skill](.agents/skills/eqfind/SKILL.md) with [force.csv](examples/force.csv):

> Find a formula for force from mass and acceleration. Test it on rows you held back.

EqFind is a symbolic regression solver for Python, C, Rust and the command line. It runs locally on your CPU.

On the full [Symbolic Regression Benchmark Framework (SRBF)](https://psaegert.github.io/srbf/), EqFind scored **98.72%** for numeric recovery. The median fit took **16.68 ms** on one CPU thread.

## Get started

### Python

Use Python 3.10 or later on macOS or Linux (glibc), on ARM64 or x86-64.

```sh
pip install eqfind -i https://eqfind.pages.dev/simple
```

Fit an equation to 49 points on a grid, then try a point outside the grid:

```python
from eqfind import EqFindRegressor

X = [[a, b] for a in range(-3, 4) for b in range(-3, 4)]
y = [a**2 + b**2 for a, b in X]

model = EqFindRegressor().fit(X, y)
print(model.equation_)
print(model.predict([[3, 4]]))  # [25.0]
```

EqFind returns $x_0^2+x_1^2$ and predicts 25 at $(3,4)$. [Python reference](docs/python.md)

### Command line

```sh
curl -fsSL https://eqfind.pages.dev/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
eqfind demo -o surface.json
eqfind predict surface.json --at '{"x":3,"y":4}'
```

### Fit a CSV

From the repository root, fit a formula for force and reserve 20% of the rows for testing:

```sh
eqfind fit examples/force.csv -x mass,acceleration -y force --holdout .2 --seed 0 -o law.json
eqfind predict law.json --at '{"mass":2,"acceleration":3}'
```

The prediction is 6. For your own CSV, leave at least 24 rows for training. [CLI reference](docs/cli.md)

### C and Rust

The [C API](docs/c.md) works without Python. For a source build, install stable Rust and Cargo:

```sh
git clone https://github.com/fcescob/eqfind.git
cd eqfind
cargo build --locked --profile ffi -p eqfind-capi
cargo install --locked --path crates/cli
```

From Rust, depend on `crates/eqfind` and call `eqfind::fit(&x, &y)`. On macOS, `--features accelerate` enables Apple’s Accelerate framework.

## Examples

Run these commands from the source directory with [uv](https://docs.astral.sh/uv/) and `eqfind` on your path.

### Predict the length of a year on Mercury

Kepler recorded a year of 87.97 Earth days for Mercury. Leave it out of his 1619 table and fit a power law to the other five planets. EqFind predicts **88.07 days**.

```sh
uv run examples/replay.py kepler
```

### Model the recoil of a black hole

When two black holes merge, the new black hole gets a kick. Given six candidate terms and 12 simulations, EqFind picked four terms to describe how the recoil settles. The curve beat a fitted exponential on all 91 other simulations.

```sh
uv run examples/replay.py mergers
```

### Recover a formula for the heavy-ball optimizer

How much does momentum change the first three steps? EqFind used 36 values of the momentum parameter $\beta$ to fit the effective step $S_3 = 3 + 2\beta + \beta^2$. The example checks the formula at 35 more values.

```sh
uv run examples/replay.py rates
```

### Fly a drone with two equations

A neural network with 17,666 weights flies a simulated drone. From the network’s commands, EqFind learns two equations: one for thrust and one for torque. Both controllers finish all 200 flights in still air and all 200 in a gust.

```sh
uv run examples/drone.py --out drone.json
```

[Drone equations](examples/drone.json) · [Python example](examples/fit.py) · [C example](examples/fit.c) · [Results](examples/results.json)

## Benchmarks

### SRBF

SRBF scores 6,660 equations across 29 catalogs. The 98.72% score weights the catalogs rather than counting each fit equally. EqFind had no misses in 24 catalogs, including all 100 Feynman equations on both runs.

[![SRBF numeric recovery scores: EqFind 98.72%, Flash-ANSR + PySR 80.16%, PySR 63.96%. The horizontal axis shows mean fit time on the SRBF timing set.](benchmarks/cards/benchmark.png)](benchmarks/cards/benchmark.svg)

[Scores](benchmarks/srbf-2026-09/scores.csv) · [Protocol and timings](benchmarks/srbf-2026-09/summary.json) · [Chart data](benchmarks/srbf-2026-09/frontier.json) · [SRBF scoring](https://psaegert.github.io/srbf/guide.html)

### Livermore 2

On Livermore 2, PySR’s median fit took 1,721 times as long as EqFind’s. This earlier comparison used one machine, one CPU thread per fit and different search budgets.

| Solver | Equations matched | Median fit time |
|---|---:|---:|
| EqFind | 150/150 | 15.64 ms |
| PySR | 38/150 | 26.91 s |
| Operon | 15/150 | 9.81 s |

[Livermore 2 results and settings](benchmarks/livermore2/)

## How it works

The sphere in the EqFind logo has 146 dots. Square each coordinate and dots that differ only in sign land on top of each other. That leaves 28 points on a triangle.

<img src="docs/triangle.webp" alt="The dots on the sphere fold onto a triangle with corners at (1,0,0), (0,1,0) and (0,0,1).">

Give EqFind $x^2$ and $y^2$ for 24 of those points and ask it to predict $z^2$. It finds the plane

$$z^2 = 1 - x^2 - y^2.$$

Run the [example](examples/triangle.py) with the Python package installed. It checks the equation on the four remaining points.

```sh
python examples/triangle.py
```

EqFind looks for changes of coordinates that simplify a relationship, then tests the equation on the original data. [See how six columns reveal a fraction](benchmarks/math.md).

## License

[MIT + NO CLAUDE (MITNC-1.0)](LICENSE). The license excludes Anthropic and related parties. [Third-party notices](THIRD_PARTY_NOTICES.md).
