"""Fit a surface and test it on points outside the training grid."""

from eqfind import EqFindRegressor

X = [[a, b] for a in range(-3, 4) for b in range(-3, 4)]
y = [a * a + b * b for a, b in X]
model = EqFindRegressor().fit(X, y)

print("Equation:", model.equation_)
print("Prediction at (3, 4):", model.predict([[3, 4]])[0])
print("Test R²:", model.score([[3, 4], [-4, 2], [1, 5]], [25, 20, 26]))
