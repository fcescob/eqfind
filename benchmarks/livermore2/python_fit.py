"""Time the installed EqFind Python API on the same tables as the PySR fit calls.

Run with NumPy and the EqFind wheel installed:
    python benchmarks/livermore2/python_fit.py --out target/python.csv
"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import os
from pathlib import Path
from statistics import median
from time import perf_counter

for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS', 'RAYON_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
from eqfind import EqFindRegressor

import score
from srbf_draws import SETTINGS, load


def warm():
    rng = np.random.default_rng(42)
    x = rng.uniform(.5, 2., (512, 2))
    EqFindRegressor(threads=1).fit(x, x[:, 0]*x[:, 1]+np.sin(x[:, 1])).predict(x)


def fit(table):
    name, x, y, xv, yv = table
    model = EqFindRegressor(threads=1)
    start = perf_counter()
    model.fit(x, y)
    elapsed = perf_counter() - start
    fvu = score.fvu(model.predict(xv), yv)
    return name, elapsed, int(fvu is not None and fvu <= score.THRESHOLD), fvu, model.equation_


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    tables = load()
    with Path(__file__).with_name('PySR.csv').open() as source:
        baseline = list(csv.DictReader(source))
    if [t[0] for t in tables] != [r['id'] for r in baseline]:
        raise ValueError('EqFind and PySR must see the same problems in the same order')
    order = np.random.default_rng(202612).permutation(len(baseline))
    with ProcessPoolExecutor(SETTINGS['jobs'], mp_context=get_context('spawn'), initializer=warm) as pool:
        measured = list(pool.map(fit, (tables[i] for i in order)))
    rows = [measured[i] for i in np.argsort(order)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', newline='') as destination:
        writer = csv.writer(destination, lineterminator='\n')
        writer.writerow(['id', 'fit_seconds', 'recovered', 'validation_fvu', 'equation'])
        writer.writerows(rows)
    seconds = median(row[1] for row in rows)
    reference = median(float(r['fit_seconds']) for r in baseline)
    print(f'EqFindRegressor.fit: {sum(row[2] for row in rows)}/{len(rows)} matches, {seconds*1000:.2f} ms median')
    print(f'Archived PySR fit median / EqFind Python fit median: {reference/seconds:.2f}')


if __name__ == '__main__':
    main()
