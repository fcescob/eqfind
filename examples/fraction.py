# /// script
# requires-python = "==3.12.*"
# dependencies = ["sympy==1.14.0"]
# ///

from random import Random
import sympy as sp


def observations(parameters):
    for u in parameters:
        r = u / 2
        p = 1 / (1 + r)
        yield 3 * (p**2 + (1-p)**2)


def columns(xs, ys):
    return sp.Matrix([[1, x, x**2, y, x*y, x**2*y] for x, y in zip(xs, ys, strict=True)])


def main():
    xs = [sp.Rational(i, 8) for i in range(1, 16)]
    ys = list(observations(xs))
    # Find weights that make the six columns add to zero on every row.
    relation, = columns(xs, ys).nullspace()
    weights = -relation
    a, b, c, d, e, f = weights
    u = sp.Symbol('u')
    formula = sp.factor(-(a + b*u + c*u**2) / (d + e*u + f*u**2))
    print('Columns: 1, u, u², y, uy, u²y')
    print('Weights:', list(weights))
    print('Recovered y =', formula)

    control = ys.copy()
    Random(753).shuffle(control)
    assert columns(xs, control).rank() == 6
    assert all(formula.subs(u, x) == y for x, y in zip(xs, ys, strict=True))
    assert sp.cancel(formula - 3*(u**2+4)/(u+2)**2) == 0
    test = [sp.Rational(2*i+1, 32) for i in range(32)]
    assert all(formula.subs(u, x) == y for x, y in zip(test, observations(test), strict=True))
    print('The formula matches all 32 new values. Shuffling y breaks the relation.')


if __name__ == '__main__':
    main()
