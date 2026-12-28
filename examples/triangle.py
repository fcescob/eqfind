"""Fit the plane hidden in the 146 dots of the EqFind logo."""

from itertools import product
from math import copysign, sqrt

from eqfind import EqFindRegressor

# The logo divides each edge of an octahedron into six steps.
sphere = [
    tuple(copysign(sqrt(abs(k) / 6), k) for k in point)
    for point in product(range(-6, 7), repeat=3)
    if sum(map(abs, point)) == 6
]
triangle = sorted({(x*x, y*y, z*z) for x, y, z in sphere})
print(f"{len(sphere)} dots on a sphere, {len(triangle)} points on a triangle")

# Split after folding so that no test point appears in the training data.
X = [[x2, y2] for x2, y2, z2 in triangle]
y = [z2 for x2, y2, z2 in triangle]
model = EqFindRegressor().fit(X[:-4], y[:-4])
print("z² =", model.equation_.replace("x0", "x²").replace("x1", "y²"))

predictions = model.predict(X[-4:])
error = max(abs(a - b) for a, b in zip(predictions, y[-4:], strict=True))
print(f"Maximum error on the four held-out points: {error:.3g}")
