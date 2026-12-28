from array import array
import unittest

from eqfind import EqFindRegressor

try:
    import numpy as np
except ImportError:
    np = None


class ValidationTests(unittest.TestCase):
    def test_invalid_training_data(self):
        X = [[i] for i in range(24)]
        y = list(range(24))
        for features, target in (
            (X[:-1], y[:-1]),
            ([[]] * 24, y),
            ([[0] * 129] * 24, y),
            (y, y),
            (X[:-1] + [[2, 3]], y),
            (X[:-1] + [[float("nan")]], y),
            (X, y[:-1]),
            (X, X),
            (X, y[:-1] + [float("inf")]),
        ):
            with self.subTest(features=features, target=target), self.assertRaises(ValueError):
                EqFindRegressor().fit(features, target)

    def test_invalid_controls_do_not_wrap_or_coerce(self):
        for options in ({"threads": -1}, {"threads": 2**64}, {"threads": 1.5}, {"fast": "false"}):
            with self.subTest(options=options), self.assertRaises((ValueError, TypeError)):
                EqFindRegressor(**options).fit([[i] for i in range(24)], range(24))

    def test_unfitted_prediction(self):
        with self.assertRaises(RuntimeError):
            EqFindRegressor().predict([[1]])


class RegressorTests(unittest.TestCase):
    def test_rejected_refit_preserves_old_model_and_feature_count(self):
        X = [array("i", [a, b]) for a in range(-3, 4) for b in range(-3, 4)]
        model = EqFindRegressor(fast=True, threads=1).fit(X, [a * a + b * b for a, b in X])
        equation = model.equation_
        with self.assertRaises(ValueError):
            model.fit([[i] for i in range(24)], range(23))
        self.assertEqual(model.n_features_in_, 2)
        self.assertEqual(model.equation_, equation)
        with self.assertRaises(ValueError):
            model.predict([[1]])
        prediction = model.predict([[3, 4]])
        self.assertIsInstance(prediction, list)
        self.assertAlmostEqual(prediction[0], 25, places=6)
        self.assertAlmostEqual(model.score([[3, 4], [-4, 2]], [25, 20]), 1.0)
        self.assertAlmostEqual(model.score([[3, 4], [-4, 2]], [24, 22]), -1.5, places=5)

    def test_constant_score_targets(self):
        model = EqFindRegressor(fast=True, threads=1).fit([[i] for i in range(24)], range(24))
        X = [[2], [2], [2]]
        self.assertEqual(model.score(X, model.predict(X)), 1.0)
        self.assertEqual(model.score(X, [0.1] * 3), 0.0)
        with self.assertRaises(ValueError):
            model.score([[2]], [2])

    @unittest.skipIf(np is None, "NumPy is optional")
    def test_strided_integer_features_and_read_only_targets(self):
        grid = np.indices((7, 7), dtype=np.int16).reshape(2, -1).T
        X = grid[::-1, ::-1]
        y = (3 * grid[:, 1] + 2 * grid[:, 0]).astype(np.float32)[::-1]
        y.setflags(write=False)
        model = EqFindRegressor(fast=True, threads=1).fit(X, y)
        points = np.array([[1.0, 7.0], [8.0, 2.0]])
        points.setflags(write=False)
        result = model.predict(points)
        self.assertIsInstance(result, np.ndarray)
        np.testing.assert_allclose(result, [17, 28], atol=1e-6)
        self.assertAlmostEqual(model.score(X, y), 1.0)
        with self.assertRaises(ValueError):
            model.score(X, y[:, None])
        with self.assertRaises(ValueError):
            model.predict(points.astype(complex))
