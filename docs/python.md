# EqFind for Python

Install with Python 3.10 or later on macOS 11+ or Linux with glibc 2.17+ (ARM64 or x86-64):

```sh
python -m pip install --index-url https://eqfind.pages.dev/simple eqfind
```

The wheel includes the native solver. You can fit and predict with plain Python lists; neither NumPy nor scikit-learn is required.

To compile locally instead, run `python -m pip install .` from the source directory with stable Rust and Cargo installed.

## Fit an equation

Here the training points lie on a grid from −3 to 3. Keep the points outside that grid for testing.

```python
from eqfind import EqFindRegressor

X = [[a, b] for a in range(-3, 4) for b in range(-3, 4)]
y = [a * a + b * b for a, b in X]
model = EqFindRegressor().fit(X, y)

print(model.equation_)
print(model.predict([[3, 4]])[0])  # expect about 25
print(model.score([[3, 4], [-4, 2], [1, 5]], [25, 20, 26]))
```

The equation uses `x0` for the first column and `x1` for the second. Keep the same column order and units when you predict. Call `predict` to evaluate the fitted model, not the displayed text.

## EqFindRegressor(fast=False, threads=0)

- `fast=False` runs the standard search. Set `fast=True` for a shorter search that may miss an equation.
- `threads=0` lets EqFind choose. Use `threads=1` to fit sequentially or a larger integer to bound the number of worker threads for the fit.

### fit(X, y)

Returns the regressor. Pass a rectangular, two-dimensional `X` with at least 24 rows and 1–128 columns. Pass `y` as a one-dimensional sequence with one value per row. All values must be finite real numbers. For one feature, use `[[1], [2], ...]`, not `[1, 2, ...]`.

After fitting, `model.equation_` is the equation as a string and `model.n_features_in_` is the number of columns. A successful refit replaces the model. If fitting fails, you can still use the previous fit.

### predict(X)

Pass one or more rows with `model.n_features_in_` columns. The result is a list of predictions, one per row. With a NumPy array as `X`, the result is a one-dimensional `float64` array instead.

Both `fit` and `predict` accept strided NumPy arrays. Aligned, C-contiguous `float64` inputs pass directly to the native library; EqFind converts other real numeric arrays as needed. Do not modify the inputs while a call is running.

### score(X, y)

Returns R² on at least two rows. A perfect fit scores 1. A negative score means predicting the mean of the supplied `y` would do better. For constant `y`, the score is 1 for exact predictions and 0 otherwise.

### Errors

Invalid shapes, nonfinite values and predictions outside the equation's domain raise `ValueError`. Calling `predict` or `score` before a successful fit raises `RuntimeError`.

## Native files

`eqfind.get_include()` returns the absolute path of the directory containing `eqfind.h`. `eqfind.get_library()` returns the absolute path of the bundled shared library.
