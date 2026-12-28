# Command line

```sh
curl -fsSL https://eqfind.pages.dev/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
eqfind demo -o surface.json
eqfind predict surface.json --at '{"x":3,"y":4}'
```

The demo fits 39 rows, checks ten more and predicts 25. `eqfind demo --csv` prints all 49 rows. To repeat the experiment with your own split:

```sh
eqfind demo --csv > points.csv
eqfind fit points.csv -x x,y -y z --holdout .2 --seed 0 -o fit.json
eqfind show fit.json
eqfind predict fit.json --at '{"x":3,"y":4}' --json
```

## Data and validation

Use numeric columns with a header. `-y` selects the response (default `y`). Other columns become inputs unless you list them with `-x` or omit metadata with `--exclude id`. Use `-` for stdin. Keep units and input names consistent when predicting.

For independent measurements, `--holdout .2` reserves 20% before fitting. For correlated observations use `--test other.csv` to reserve a whole run. To evaluate an existing model, use `eqfind challenge fit.json labeled.csv`. Supply the target column too. To predict from inputs alone, use `eqfind predict fit.json new.csv --csv`.

`-o` saves the model. `--json` prints the report, including the fit method and scores. Use the saved model for predictions. Replacing an existing model requires `--force`.

## Search options

| Option | Use |
|---|---|
| `--method auto` | Search for a symbolic model. Requires 24 training rows after holdout and 1–128 inputs. |
| `--method robust` | Predict from noisy measurements. Requires at least six training rows. |
| `--method linear` or `--method sparse` | Fit supplied terms, optionally with `--weight COL` and `--no-intercept`. |
| `--fast` | Skip the longer search on unresolved tables. |
| `--proposer DIR` | Use a local Flash-ANSR v25 T8-120M checkpoint for harder fits. |

Set `RAYON_NUM_THREADS=1` to limit the CLI to one CPU thread when running multiple fits in parallel.

## Ask for measurements

An exact simulator can answer new queries during a fit:

```sh
eqfind fit readings.csv -y force --measure ./sensor --bounds '{"mass":[0,3],"speed":[0.1,20]}'
```

The program reads CSV inputs on stdin and prints one column headed `force`. It may print `nan` where undefined. The proposed equation must reproduce new readings to rounding or EqFind falls back to the original table. `--budget` limits readings including the initial rows (default 20,000).

To choose measurements that distinguish saved formulas:

```sh
eqfind experiment first.json second.json pool.csv --budget 4
```

Include `noise_sd` and optionally `cost` in the candidate pool. `--sequential` selects one measurement at a time. Pass completed readings as `--given readings.csv` with columns `row,reading` and one-based row numbers. The uncertainty calculation assumes independent Gaussian errors and that a candidate model is correct. See `eqfind experiment --help` for more options.
