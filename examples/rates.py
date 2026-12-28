# /// script
# requires-python = "==3.12.*"
# dependencies = ["numpy==2.5.5", "scipy==1.18.1", "cvxpy>=1.6,<2", "clarabel>=0.10,<1"]
# ///

import csv
from pathlib import Path

import cvxpy as cp
import numpy as np


def solve_hb_pep(N: int, gamma: float, beta: float) -> tuple[float, str]:
    dim = N + 2
    e = np.eye(dim)
    x = [e[0]]
    g = [e[1 + k] for k in range(N + 1)]
    for k in range(N):
        dx = -gamma * sum((beta ** (k - j)) * g[j] for j in range(k + 1))
        x.append(x[k] + dx)
    zero = np.zeros(dim)
    points = [*zip(x, g), (zero, zero)]
    matrices, flows = [], []
    for i, (xi, gi) in enumerate(points):
        for j, (xj, gj) in enumerate(points):
            if i != j:
                cross = np.outer(gj, xi - xj)
                matrices.append((cross + cross.T + np.outer(gi - gj, gi - gj)) / 2)
                flows.append(e[j, :-1] - e[i, :-1])
    bound = cp.Variable(nonneg=True)
    weights = cp.Variable(len(matrices), nonneg=True)
    slack = bound * np.outer(e[0], e[0]) + sum(a * b for a, b in zip(weights, matrices))
    prob = cp.Problem(cp.Minimize(bound), [slack >> 0, np.array(flows).T @ weights == e[N, :-1]])
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-11, tol_gap_rel=1e-11, tol_feas=1e-11)
    return optimum(prob)


def solve_eg_1step_c(h: float) -> tuple[float, str]:
    e = np.eye(4)
    x0, f0, ft, f1 = e[0], e[1], e[2], e[3]
    xt, x1 = x0 - h * f0, x0 - h * ft
    pts = [(np.zeros(4), np.zeros(4)), (x0, f0), (xt, ft), (x1, f1)]
    Ms = []
    for i in range(4):
        for j in range(i + 1, 4):
            dx, df = pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]
            Ms.append(0.5 * (np.outer(dx, df) + np.outer(df, dx)))
            Ms.append(np.outer(dx, dx) - np.outer(df, df))
    c = cp.Variable()
    lam = cp.Variable(len(Ms), nonneg=True)
    S = np.outer(x0, x0) - np.outer(x1, x1) - c * np.outer(f1, f1) - sum(lam[k] * Ms[k] for k in range(len(Ms)))
    prob = cp.Problem(cp.Maximize(c), [S >> 0])
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-13, tol_gap_rel=1e-13, tol_feas=1e-13)
    return optimum(prob)


def solve_ogda_lyap_c(h: float) -> tuple[float, str]:
    e = np.eye(5)
    xk, xkm1, fkm1, fk, fkp1 = e[0], e[1], e[2], e[3], e[4]
    xkp1 = xk - 2 * h * fk + h * fkm1
    z0, d0 = xk + h * fkm1, xk - xkm1
    z1, d1 = xkp1 + h * fk, xkp1 - xk
    pts = [(np.zeros(5), np.zeros(5)), (xkm1, fkm1), (xk, fk), (xkp1, fkp1)]
    Ms = []
    for i in range(4):
        for j in range(i + 1, 4):
            dx, df = pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]
            Ms.append(0.5 * (np.outer(dx, df) + np.outer(df, dx)))
            Ms.append(np.outer(dx, dx) - np.outer(df, df))
    Ms0 = []
    for i in range(3):
        for j in range(i + 1, 3):
            dx, df = pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]
            Ms0.append(0.5 * (np.outer(dx, df) + np.outer(df, dx)))
            Ms0.append(np.outer(dx, dx) - np.outer(df, df))
    P = cp.Variable((3, 3), symmetric=True)
    c = cp.Variable()
    lam = cp.Variable(len(Ms), nonneg=True)
    mu = cp.Variable(len(Ms0), nonneg=True)
    B0 = np.vstack([d0, fkm1, fk])
    B1 = np.vstack([d1, fk, fkp1])
    V0 = np.outer(z0, z0) + B0.T @ P @ B0
    V1 = np.outer(z1, z1) + B1.T @ P @ B1
    S_step = V0 - V1 - c * np.outer(fkp1, fkp1) - sum(lam[k] * Ms[k] for k in range(len(Ms)))
    S_pos = V0 - sum(mu[k] * Ms0[k] for k in range(len(Ms0)))
    prob = cp.Problem(cp.Maximize(c), [S_step >> 0, S_pos >> 0])
    prob.solve(solver=cp.CLARABEL, tol_gap_abs=1e-13, tol_gap_rel=1e-13, tol_feas=1e-13)
    return optimum(prob)


def optimum(problem):
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or not np.isfinite(problem.value):
        raise ValueError(f'no finite SDP solution: {problem.status}')
    return float(problem.value), problem.status


def effective_step(beta):
    gamma = 0.5 * (1-beta)**2 / (1+beta)
    objective, status = solve_hb_pep(3, gamma, beta)
    return (1/objective - 2) / (4*gamma), status


def main():
    rows = []
    for name, solve, support in (
        ('heavy-ball', effective_step, np.linspace(.05, .70, 36)),
        ('extragradient', solve_eg_1step_c, np.linspace(.08, .96, 40)),
        ('ogda', solve_ogda_lyap_c, np.linspace(.05, .57, 40)),
    ):
        unseen = (support[:-1] + support[1:]) / 2
        for split, grid in [('train', support), ('test', unseen)]:
            for x in grid:
                value, status = solve(float(x))
                rows.append([name, split, f'{x:.15g}', f'{value:.15g}', status])
    with Path(__file__).with_name('optimization.csv').open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['problem','split','parameter','value','sdp_status'])
        writer.writerows(rows)


if __name__ == '__main__':
    main()
