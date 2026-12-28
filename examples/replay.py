# /// script
# requires-python = "==3.12.*"
# dependencies = ["numpy==2.5.5", "scipy==1.18.1", "sympy==1.14.0"]
# ///

import argparse
import csv
import json
from math import cos, sqrt
from pathlib import Path
from random import Random
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import sympy as sp
from scipy.optimize import minimize_scalar

HERE = Path(__file__).resolve().parent


def command(executable, name, *args):
    output = subprocess.run([executable, *args, '--json'], text=True, capture_output=True)
    if output.returncode:
        raise RuntimeError(f'{name}: {output.stderr.strip()}')
    return json.loads(output.stdout)


def run(executable, folder, name, columns, train, test, flags=(), digits=17):
    paths = [folder / f'{name}-{part}.csv' for part in ('train', 'test')]
    for path, data in zip(paths, (train, test)):
        np.savetxt(path, data, header=columns, delimiter=',', comments='', fmt=f'%.{digits}g')
    model = folder / f'{name}.json'
    fit = command(executable, name, 'fit', paths[0], '-y', columns.split(',')[-1], *flags, '-o', model)
    observed = command(executable, name, 'challenge', model, paths[1])
    result = dict(case=name, train=len(train), equation=fit['title'], **observed['scores'])
    return result, fit, np.asarray(observed['predictions'])


def rates(exe, folder):
    h = sp.Symbol('h')
    benchmarks = {
        'heavy-ball': ('beta,S3', 3 + 2*h + h**2),
        'extragradient': ('h,c', h**2 * (1-h**2) / (1-h**2+h**4)),
        'ogda': ('h,c', h**2 * (1-3*h**2) / (1-2*h**2)),
    }
    with (HERE / 'optimization.csv').open() as source:
        rows = list(csv.DictReader(source))
    for name, (header, expected) in benchmarks.items():
        train, test = (np.array([(float(r['parameter']), float(r['value'])) for r in rows
                                 if r['problem'] == name and r['split'] == part]) for part in ('train', 'test'))
        if np.intersect1d(train[:, 0], test[:, 0]).size:
            raise ValueError(f'overlapping parameter grid for {name}')
        result, fit, _ = run(exe, folder, name, header, train, test, digits=15)
        expr = sp.sympify(fit['expression'], locals={'x0': h})
        result['rational_identity'] = bool(not expr.has(sp.Float) and sp.cancel(expr - expected) == 0)
        grid, values = np.vstack((train, test)).T
        result['max_sdp_error'] = float(np.max(np.abs(sp.lambdify(h, expected, 'numpy')(grid) - values)))
        result['reduced_precision_rows'] = sum(r['sdp_status'] == 'optimal_inaccurate' for r in rows if r['problem'] == name)
        yield result


def syracuse(exe, folder):
    def panel(n, seed):
        z = np.random.default_rng(seed).uniform(0.05, 1.95, n)
        r = z / 2
        odd = (1 - r) / (1 - r*r)
        even = r * odd
        return np.column_stack((z, 3 * (odd**2 + even**2)))
    result, fit, _ = run(exe, folder, 'syracuse', 'z,energy', panel(48, 720), panel(512, 721))
    z = sp.Symbol('z')
    answer = sp.sympify(fit['expression'], locals={'x0': z})
    result['rational_identity'] = bool(not answer.has(sp.Float) and sp.cancel(answer - 3*(z*z+4)/(z+2)**2) == 0)
    yield result


def sensor(exe, folder):
    def panel(n, seed, noise=0.):
        rng = Random(seed)
        xs = [rng.uniform(-1.5, 1.5) for _ in range(n)]
        ts = [rng.uniform(-1., 2.) for _ in range(n)]
        y = [(1.2 - .15*t)*cos(7.5*x + .8*x*t + .4) + .3*x for x, t in zip(xs, ts)]
        mean = sum(y) / n
        sd = sqrt(sum((v - mean)**2 for v in y) / n)
        if noise:
            y = [v + rng.gauss(0., noise * sd) for v in y]
        return np.column_stack((xs, ts, y))
    test = panel(400, 702)
    for seed, noise in [(701, 0.), (703, .01)]:
        result, _, _ = run(exe, folder, 'sensor-noisy' if noise else 'sensor-clean', 'x,T,y',
                           panel(120, seed, noise), test, digits=12)
        yield result


def volatility(exe, folder):
    def panel(n, seed):
        rng = Random(seed)
        rows = []
        for _ in range(n):
            a, r, v, t = (rng.uniform(lo, hi) for lo, hi in ((.1,.6),(-.8,.5),(.1,.8),(.1,5.)))
            iv = a * (1 + (.25*r*v*a + (2 - 3*r*r)*v*v/24)*t)
            rows.append([a, r, v, t, iv])
        return rows
    result, _, _ = run(exe, folder, 'volatility', 'alpha,rho,nu,T,iv', panel(120, 601), panel(300, 602), digits=12)
    yield result


def mergers(exe, folder):
    with (HERE / 'recoil.csv').open() as source:
        data = list(csv.DictReader(source))
    train = [r for r in data if r['set'] == 'train']
    test = [r for r in data if r['set'] != 'train']
    runs = {r['run'] for r in train}
    if len(runs) != 12 or runs.intersection(r['run'] for r in test):
        raise ValueError('bad merger split')

    def features(rows):
        x, u, y = np.array([[float(r[k]) for k in ('x', 'u', 'excess')] for r in rows]).T
        d = np.exp(-x)
        return np.column_stack((d, u*d, x*d, d*d, x*d*d, u*x*d, y))

    training = features(train)
    result, _, pred = run(exe, folder, 'mergers', 'd,ud,xd,d2,xd2,uxd,excess', training, features(test),
                          ('--method', 'sparse', '--no-intercept'))
    def decay(rows, k):
        x, u = np.array([[float(r['x']), float(r['u'])] for r in rows]).T
        d = np.exp(-k*x)
        return np.column_stack((d, u*d))
    truth = training[:, -1]
    def control(k):
        design = decay(train, k)
        coeff = np.linalg.lstsq(design, truth, rcond=None)[0]
        return np.linalg.norm(design @ coeff - truth), coeff
    rate = minimize_scalar(lambda k: control(k)[0], bounds=(0, 5), method='bounded').x
    baseline = decay(test, rate) @ control(rate)[1]
    scale, target = np.array([[float(r['pole']), float(r['excess'])] for r in test]).T
    errors = (scale[:, None] * (np.column_stack((baseline, pred)) - target[:, None]))**2
    for group in ('circular', 'eccentric', 'high-q'):
        systems = sorted({r['run'] for r in test if r['set'] == group})
        error = np.array([errors[[r['run'] == run_id and r['set'] == group for r in test]].mean(axis=0) for run_id in systems])
        single, fit = np.sqrt(error.mean(axis=0))
        result[group] = dict(runs=len(systems), wins=int(sum(error[:, 1] < error[:, 0])),
                             single_rmse=float(single), response_rmse=float(fit))
    yield result


def kepler(exe, folder):
    with (HERE / 'planets.csv').open() as source:
        logs = {r['planet']: (np.log(float(r['distance'])/1000), np.log(float(r['days'])+float(r['sixtieths'])/60))
                for r in csv.DictReader(source)}
    held = logs.pop('Mercury')
    result, fit, predicted = run(exe, folder, 'kepler', 'log_distance,log_days', np.array(list(logs.values())),
                                 np.array([held]), ('--method', 'linear'))
    slope = fit['linear']['terms'][0]
    result.update(exponent=slope['coefficient'], exponent_se=slope['se'], mercury_days=float(np.exp(predicted[0])),
                  observed_days=float(np.exp(held[1])))
    yield result


def mercury(exe, folder):
    fit = command(exe, 'mercury', 'fit', HERE / 'mercury.csv', '-y', 'residual_arcsec', '--method', 'linear',
                  '--weight', 'weight', '--no-intercept', '-o', folder / 'mercury.json')
    drift = next(t for t in fit['linear']['terms'] if t['input'] == 'perihelion_drift')
    gm, c, a, e, days = 1.32712440018e20, 299792458., .38709893*149597870700., .20563069, 87.9691
    relativity = 6*np.pi*gm/(c*c*a*(1-e*e)) * 36525/days * 648000/np.pi
    yield dict(case='mercury', train=fit['measurements'], equation=fit['title'], arcsec_per_century=100*drift['coefficient'],
               se=100*drift['se'], relativity=float(relativity))


CASES = {fn.__name__: fn for fn in (kepler, mercury, mergers, rates, syracuse, sensor, volatility)}


def describe(result):
    name = result['case']
    if name == 'kepler':
        check = f"Mercury: {result['mercury_days']:.2f} days predicted, {result['observed_days']:.2f} recorded"
    elif name == 'mergers':
        groups = [result[k] for k in ('circular', 'eccentric', 'high-q')]
        wins = sum(group['wins'] for group in groups)
        total = sum(group['runs'] for group in groups)
        check = f"Lower error than a fitted exponential on {wins}/{total} held-out simulations"
    elif name == 'mercury':
        check = f"Perihelion drift: {result['arcsec_per_century']:.2f} arcseconds per century"
    else:
        check = f"Test RMSE: {result['rmse']:.3g} on {result['rows']} rows"
    return f"{name}: {result['equation']}\n  {check}"


def main():
    parser = argparse.ArgumentParser(description='Fit the EqFind examples and check their predictions.')
    parser.add_argument('case', nargs='?', choices=['all', *CASES], default='all')
    parser.add_argument('--bin', default='eqfind')
    parser.add_argument('--json', action='store_true', help='print each full result as JSON')
    parser.add_argument('--out', type=Path, help='new directory for CSVs, saved models and the report')
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        if args.out:
            args.out.mkdir(parents=True)
        folder = args.out or Path(tmp)
        reports = []
        for name, replay in CASES.items():
            if args.case in ('all', name):
                for report in replay(args.bin, folder):
                    if args.out:
                        reports.append(report)
                    print(json.dumps(report, allow_nan=False) if args.json else describe(report), flush=True)
        if args.out:
            (folder/'results.json').write_text(json.dumps(reports, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
