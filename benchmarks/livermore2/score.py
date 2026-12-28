"""Replay printed equations and measure unexplained variance on test rows."""

import ast
from fractions import Fraction

import numpy as np

THRESHOLD = 2.**-23

_BINARY = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply,
           ast.Div: np.divide, ast.Pow: np.power}
_UNARY = {ast.UAdd: np.positive, ast.USub: np.negative}
_REAL = dict(sin=np.sin, cos=np.cos, tan=np.tan, exp=np.exp, log=np.log,
             tanh=np.tanh, sinh=np.sinh, cosh=np.cosh, sqrt=np.sqrt,
             acos=np.arccos, asin=np.arcsin, atan=np.arctan, sign=np.sign,
             acosh=np.arccosh, asinh=np.arcsinh, atanh=np.arctanh, Abs=np.abs,
             floor=np.floor, ceiling=np.ceil)


def fvu(pred, truth):
    if not np.isrealobj(pred) or not np.isfinite(pred).all():
        return None
    if np.all(truth == truth[0]):
        return 0. if np.all(pred == truth) else None
    scale = np.max(abs(truth))
    y = truth/scale
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        value = np.mean(((pred-truth)/scale)**2)/np.mean((y-y.mean())**2)
    if THRESHOLD/10 <= value <= 10*THRESHOLD:
        t = [Fraction(float(v)) for v in truth]
        center = sum(t)/len(t)
        err = sum((Fraction(float(v))-u)**2 for v, u in zip(pred, t))
        return float(err/sum((u-center)**2 for u in t))
    return float(value) if np.isfinite(value) else None


def replay(text, X):
    if not isinstance(text, str) or not text or len(text) > 250_000:
        raise ValueError('invalid saved equation')
    try:
        tree = ast.parse(text, mode='eval')
    except (SyntaxError, RecursionError) as exc:
        raise ValueError('malformed scalar expression') from exc
    values = {f'x{i}': v for i, v in enumerate(X.T)}
    values.update(pi=np.float64(np.pi), E=np.float64(np.e))

    def visit(t):
        if isinstance(t, ast.Name) and t.id in values:
            return values[t.id]
        if isinstance(t, ast.Constant) and type(t.value) in (float, int):
            value = np.float64(t.value)
            if np.isfinite(value):
                return value
        if isinstance(t, ast.BinOp) and type(t.op) in _BINARY:
            return _BINARY[type(t.op)](visit(t.left), visit(t.right))
        if isinstance(t, ast.UnaryOp) and type(t.op) in _UNARY:
            return _UNARY[type(t.op)](visit(t.operand))
        if (isinstance(t, ast.Call) and isinstance(t.func, ast.Name) and not t.keywords
                and len(t.args) == 1 and t.func.id in _REAL):
            return _REAL[t.func.id](visit(t.args[0]))
        raise ValueError('unsupported operation or input in the saved equation')

    with np.errstate(all='ignore'):
        y = np.broadcast_to(visit(tree.body), (len(X),))
    if not np.isfinite(y).all():
        raise ValueError('prediction outside the finite real domain of this equation')
    return y
