"""Fit and evaluate symbolic regression equations in process."""

from array import array
import ctypes as ct
from functools import cache
from math import fsum, isfinite
from operator import index
from pathlib import Path
import sys
from weakref import finalize

__all__ = ["EqFindRegressor", "get_include", "get_library"]

_PACKAGE = Path(__file__).resolve().parent
_Doubles = ct.POINTER(ct.c_double)


def get_include() -> str:
    """Return the absolute path of the directory containing eqfind.h."""
    return str(_PACKAGE / "include")


def get_library() -> str:
    """Return the absolute path of the bundled shared library."""
    return str(_PACKAGE / ("libeqfind_c.dylib" if sys.platform == "darwin" else "libeqfind_c.so"))


@cache
def _library():
    lib = ct.CDLL(get_library())
    size, handle = ct.c_size_t, ct.c_void_p
    lib.eqfind_fit.argtypes = [_Doubles, _Doubles, size, size, ct.c_int, size, ct.POINTER(handle)]
    lib.eqfind_fit.restype = ct.c_int
    lib.eqfind_predict.argtypes = [handle, _Doubles, size, size, _Doubles]
    lib.eqfind_predict.restype = ct.c_int
    lib.eqfind_equation.argtypes = [handle]
    lib.eqfind_equation.restype = ct.c_char_p
    lib.eqfind_error_string.argtypes = [ct.c_int]
    lib.eqfind_error_string.restype = ct.c_char_p
    lib.eqfind_free.argtypes = [handle]
    lib.eqfind_free.restype = None
    return lib


def _check(status):
    if status:
        error = ValueError if 1 <= status <= 6 else RuntimeError
        raise error(_library().eqfind_error_string(status).decode("utf-8"))


def _numpy(values, name, ndim):
    import numpy as np

    data = np.asarray(values)
    if data.ndim != ndim or data.dtype.kind not in "biuf":
        raise ValueError(f"{name} must be a {ndim}D array of real numbers")
    data = np.require(data, dtype=np.float64, requirements=["C", "A"])
    if not np.isfinite(data).all():
        raise ValueError(f"{name} must contain only finite numbers")
    return data


def _extend(data, values, name):
    if isinstance(values, (str, bytes, bytearray)):
        raise ValueError(f"{name} must contain real numbers, not text or bytes")
    # array.extend only converts other type codes when given an iterator.
    if isinstance(values, array) and values.typecode != "d":
        values = iter(values)
    try:
        data.extend(values)
    except (TypeError, OverflowError) as exc:
        raise ValueError(f"{name} must be a sequence of real numbers") from exc


def _matrix(X, features=None):
    if hasattr(X, "__array__"):
        data = _numpy(X, "X", 2)
        rows, cols = data.shape
    else:
        data = array("d")
        rows = cols = 0
        try:
            iterator = iter(X)
        except TypeError as exc:
            raise ValueError("X must be a 2D sequence of rows") from exc
        for row in iterator:
            _extend(data, row, "Each row of X")
            if not rows:
                cols = len(data)
            rows += 1
            if len(data) != rows * cols:
                raise ValueError("All rows of X must have the same number of columns")
        if not all(map(isfinite, data)):
            raise ValueError("X must contain only finite numbers")
    if features is None:
        if rows < 24 or not 1 <= cols <= 128:
            raise ValueError("fit requires at least 24 rows and 1 to 128 columns in X")
    elif not rows or cols != features:
        raise ValueError(f"X must have at least one row and {features} columns")
    return data, rows, cols


def _target(y, rows):
    if hasattr(y, "__array__"):
        data = _numpy(y, "y", 1)
    else:
        data = array("d")
        _extend(data, y, "y")
        if not all(map(isfinite, data)):
            raise ValueError("y must contain only finite numbers")
    if len(data) != rows:
        raise ValueError("y must have one value per row of X")
    return data


def _pointer(data):
    if isinstance(data, array):
        return ct.byref(ct.c_double.from_buffer(data))
    return data.ctypes.data_as(_Doubles)


class _Model:
    # Each call keeps its model alive even if another thread replaces the fit.
    def __init__(self, x, y, rows, cols, fast, threads):
        lib = _library()
        self.handle = ct.c_void_p()
        _check(lib.eqfind_fit(_pointer(x), _pointer(y), rows, cols, fast, threads, ct.byref(self.handle)))
        finalize(self, lib.eqfind_free, self.handle)
        self.equation = lib.eqfind_equation(self.handle).decode("utf-8")
        self.cols = cols

    def predict(self, x, rows):
        if isinstance(x, array):
            out = array("d", [0.0]) * rows
        else:
            import numpy as np

            out = np.empty(rows, dtype=np.float64)
        _check(_library().eqfind_predict(self.handle, _pointer(x), rows, self.cols, _pointer(out)))
        return out


class EqFindRegressor:
    """Symbolic regressor. Set fast=True for a shorter search or threads=1 for serial fitting."""

    def __init__(self, *, fast: bool = False, threads: int = 0):
        self.fast = fast
        self.threads = threads

    def fit(self, X, y):
        """Fit a new equation to X and y, replacing any previous fit only on success."""
        fast = self.fast
        if not isinstance(fast, bool):
            raise TypeError("fast must be a bool")
        if isinstance(self.threads, bool):
            raise TypeError("threads must be an integer")
        threads = index(self.threads)
        if not 0 <= threads <= ct.c_size_t(-1).value:
            raise ValueError("threads must be a nonnegative integer that fits in size_t")
        x, rows, cols = _matrix(X)
        self._model = _Model(x, _target(y, rows), rows, cols, fast, threads)
        return self

    @property
    def equation_(self) -> str:
        """Fitted equation, with features named x0, x1, and so on."""
        return self._model.equation

    @property
    def n_features_in_(self) -> int:
        """Number of columns used for fitting."""
        return self._model.cols

    def _inputs(self, X):
        model = getattr(self, "_model", None)
        if model is None:
            raise RuntimeError("Call fit before predict or score")
        x, rows, _ = _matrix(X, model.cols)
        return model, x, rows

    def predict(self, X):
        """Return one prediction per row, as a list or a 1D NumPy array for array input."""
        model, x, rows = self._inputs(X)
        predictions = model.predict(x, rows)
        return predictions.tolist() if isinstance(predictions, array) else predictions

    def score(self, X, y) -> float:
        """Return the coefficient of determination (R²) on at least two rows."""
        model, x, rows = self._inputs(X)
        if rows < 2:
            raise ValueError("score requires at least two rows")
        target = _target(y, rows)
        predictions = model.predict(x, rows)
        if isinstance(target, array) and isinstance(predictions, array):
            if min(target) == max(target):
                return float(target == predictions)
            mean = fsum(target) / rows
            error = fsum((a - b) ** 2 for a, b in zip(target, predictions))
            total = fsum((a - mean) ** 2 for a in target)
        else:
            import numpy as np

            target = np.asarray(target)
            if target.min() == target.max():
                return float(np.array_equal(target, predictions))
            # Reuse the prediction buffer for both sums of squares.
            delta = np.asarray(predictions)
            np.subtract(target, delta, out=delta)
            error = float(delta @ delta)
            np.subtract(target, target.mean(), out=delta)
            total = float(delta @ delta)
        return 1.0 - error / total
