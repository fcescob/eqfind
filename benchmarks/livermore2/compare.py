# /// script
# requires-python = "==3.12.*"
# dependencies = ["srbf==0.22.0", "pyoperon==0.6.1", "pysr==2.7.3", "numpy==2.5.5", "scipy==1.18.1", "sympy==1.14.0", "scikit-learn==1.10.0"]
# ///

import argparse
import csv
import hashlib
from importlib.metadata import version
import json
from multiprocessing import get_context
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import platform
import subprocess
import time
from tempfile import TemporaryDirectory

for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS',
            'JULIA_NUM_THREADS', 'PYTHON_JULIACALL_THREADS', 'RAYON_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
from srbf.metrics.numeric import fvu, fvu_exact, is_perfect_fit
from srbf.worker.models import operon_worker as operon, pysr_worker as pysr

import score
from srbf_draws import SETTINGS, load

METHODS = SETTINGS['solver_order']
ITERATIONS = SETTINGS['PySR']['iterations']
TIMEOUT = SETTINGS['PySR']['timeout_seconds']
EVALUATIONS = SETTINGS['Operon']['evaluations']
N = SETTINGS['draw']['problems']


def fit_eqfind(binary, name, x, y):
    # Only training rows cross the process boundary.
    with TemporaryDirectory() as tmp:
        table = dict(id=name, d=x.shape[1], n=len(y), offset=0)
        (Path(tmp)/'fit.json').write_text(json.dumps({'problems': [table]}))
        with (Path(tmp)/'fit.bin').open('wb') as stream:
            np.asarray(x, dtype='<f8').tofile(stream)
            np.asarray(y, dtype='<f8').tofile(stream)
        proc = subprocess.run([binary, '--jobs', '1', 'fit'], check=True,
                              env=dict(os.environ, EQFIND_CORPUS=tmp), capture_output=True, text=True)
    row = json.loads(proc.stdout)
    if row['id'] != name or row.get('error'):
        raise ValueError(row)
    return row['seconds'], row['equation']


def fit_reference(method, x, y, names, seed, *, warmup=False):
    if method == 'Operon':
        start = time.perf_counter()
        noise = operon.noise_level(x, y, seed, n_jobs=1)
        model = operon.create_model(max_evaluations=10_000 if warmup else EVALUATIONS,
                                    uncertainty=noise, random_state=seed, threads=1)
        model.fit(x, y)
    else:
        model = pysr.create_model(niterations=1 if warmup else ITERATIONS, timeout_in_seconds=TIMEOUT)
        model.set_params(parallelism='serial', deterministic=True, random_state=seed, progress=False,
                         verbosity=0, input_stream='devnull')
        start = time.perf_counter()
        model.fit(x, y, variable_names=names)
    return model, time.perf_counter() - start


def warm(method):
    if method == 'EqFind':
        return
    x = np.random.default_rng(42).uniform(.5, 2., (512, 2))
    y = x[:, 0]*x[:, 1]+np.sin(x[:, 1])
    model, _ = fit_reference(method, x, y, ['x0', 'x1'], 42, warmup=True)
    model.predict(x)


def trial(job):
    method, binary, name, x, y, xv = job
    if method == 'EqFind':
        elapsed, text = fit_eqfind(binary, name, x, y)
        seed = ''
    else:
        names = [f'x{i}' for i in range(x.shape[1])]
        seed = int(operon.run_seed(x, y, seed=0))
        model, elapsed = fit_reference(method, x, y, names, seed)
        if method == 'Operon':
            text = operon.rootn_spelling(model.get_model_string(model.model_, 40, names))
        else:
            text = str(model.get_best()['equation'])
    with np.errstate(all='ignore'):
        values = score.replay(text, xv) if method == 'EqFind' else model.predict(xv)
        prediction = np.broadcast_to(np.asarray(values, dtype=float).ravel(), (len(xv),))
    return [name, method, x.shape[1], seed, elapsed, text], prediction


def measure(out, binary, jobs, tables):
    source = {key: SETTINGS[key] for key in ('benchmark', 'release', 'repeat', 'manifest', 'manifest_sha256', 'draw')}
    with binary.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    meta = dict(**source, jobs=jobs, threads_per_search=1,
                solver_order=METHODS, python=platform.python_version(), seed='srbf operon.run_seed(X, y, 0) per problem',
                packages={p:version(p) for p in ['srbf','pyoperon','pysr','numpy','scipy','sympy','scikit-learn']},
                EqFind={'sha256':digest, 'mode':'default, sequential'},
                Operon={'evaluations':EVALUATIONS, 'config':operon.AUTHOR_CONFIG, 'symbols':operon.ALLOWED_SYMBOLS},
                PySR={'iterations':ITERATIONS, 'timeout_seconds':TIMEOUT, 'selection':'best',
                      'unary':pysr.UNARY_OPERATORS, 'binary':pysr.BINARY_OPERATORS})
    meta_path = out/'settings.json'
    serialized = json.dumps(meta, indent=2)+'\n'
    if meta_path.exists() and meta_path.read_text() != serialized:
        raise ValueError('settings changed: choose a fresh output directory')
    if not meta_path.exists():
        meta_path.write_text(serialized)
    work = np.random.default_rng(202612).permutation(N)
    for method in METHODS:
        csv_path = out / f'{method}.csv'
        npz_path = out / f'{method}.npz'
        if csv_path.exists() and npz_path.exists():
            continue
        print('Running', method, flush=True)
        env_key = 'DYLD_LIBRARY_PATH'
        original = os.environ.get(env_key)
        if method == 'Operon' and platform.system() == 'Darwin':
            prefix = subprocess.check_output(['brew', '--prefix'], text=True).strip()
            os.environ[env_key] = f'{prefix}/lib:/usr/lib'
        try:
            with ProcessPoolExecutor(jobs, mp_context=get_context('spawn'), initializer=warm, initargs=(method,)) as pool:
                inputs = ((method, binary, *tables[i][:-1]) for i in work)
                ordered = [None] * N
                for i, result in zip(work, pool.map(trial, inputs), strict=True):
                    ordered[i] = result
        finally:
            if original is None:
                os.environ.pop(env_key, None)
            else:
                os.environ[env_key] = original
        with csv_path.open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['id','method','dimensions','seed','fit_seconds','equation'])
            writer.writerows(row for row, _ in ordered)
        np.savez_compressed(npz_path, prediction=np.array([p for _, p in ordered]))
        print('Finished', method, len(ordered), flush=True)


def grade(out, tables):
    labels = [table[0] for table in tables]
    rows = []
    results = {}
    for method in METHODS:
        with (out / f'{method}.csv').open() as f:
            trials = list(csv.DictReader(f))
        with np.load(out / f'{method}.npz', allow_pickle=False) as data:
            forecasts = data['prediction']
        if [t['id'] for t in trials] != labels or forecasts.shape != (N,512) or any(t['method'] != method for t in trials):
            raise ValueError(f'unmatched table order or size for {method}')
        times = []
        hits = high = nonfinite = 0
        for i, (r, prediction) in enumerate(zip(trials, forecasts, strict=True)):
            truth = tables[i][-1]
            loss = float(fvu(truth, prediction))
            hit = bool(is_perfect_fit(truth, prediction))
            if score.THRESHOLD/10 <= loss <= 10*score.THRESHOLD:
                loss = float(fvu_exact(truth, prediction))
                hit = loss <= score.THRESHOLD
            nonfinite += int(not np.isfinite(loss))
            high += int(loss <= .01)
            hits += hit
            times.append(float(r['fit_seconds'])*1000)
            rows.append([r['id'],method,int(hit),loss,times[-1]])
        if not np.all(np.isfinite(times)) or min(times) <= 0:
            raise ValueError(f'invalid timings: {method}')
        results[method] = dict(n=N, hits=hits, percent=100*hits/N, r2_ge_99=high,
                               median_ms=float(np.median(times)), p90_ms=float(np.percentile(times,90)),
                               total_fit_s=sum(times)/1000, invalid=nonfinite)
        print(method,results[method],flush=True)
    with (out/'scores.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['id','method','recovered','validation_fvu','fit_ms'])
        writer.writerows(rows)
    (out/'summary.json').write_text(json.dumps(results, indent=2, allow_nan=False)+'\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bin', type=Path, default=Path('target/release/eqfind-bench'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=SETTINGS['jobs'])
    parser.add_argument('--regrade', action='store_true')
    args = parser.parse_args()
    tables = load()
    if not args.regrade:
        args.out.mkdir(exist_ok=True, parents=True)
        measure(args.out, args.bin.resolve(), args.jobs, tables)
    grade(args.out, tables)


if __name__ == '__main__':
    main()
