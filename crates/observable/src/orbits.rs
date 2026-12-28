use std::cell::{Cell, RefCell};
use std::rc::Rc;

use eqfind_core::linalg::{argmax, dot, eigh, inv, lstsq_mat, norm, qr, std, svd};
use eqfind_core::{Columns, Expr, Mat};
use eqfind_npyrand::Generator;
use eqfind_optimize::{LsqError, LsqMethod, LsqOptions, TryLsqError, XScale, try_least_squares};

use crate::space_decode::{Abort, Atom, DecodedSpace, Problem, Res, basis};
use crate::support::{argsort_descending, col_max_abs, col_ptp, col_range, greater, max_nan, min_nan, project_out, triu_indices};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Kind {
    Phase,
    Exp,
    Lognorm,
    Norm,
    Atan,
    Tanh,
    Cauchy,
}

const FAMILIES: [Kind; 7] = [Kind::Phase, Kind::Exp, Kind::Lognorm, Kind::Norm, Kind::Atan, Kind::Tanh, Kind::Cauchy];

type Features = Vec<Vec<f64>>;

fn image(kind: Kind, t: &[f64]) -> Option<(Features, Features)> {
    let pair = |f: &dyn Fn(f64) -> (f64, f64)| -> (Vec<f64>, Vec<f64>) { t.iter().map(|&x| f(x)).unzip() };
    let (f, g) = match kind {
        Kind::Phase => {
            let (a, b) = pair(&|x| (x.sin(), x.cos()));
            let minus = a.iter().map(|v| -v).collect();
            return Some((vec![a.clone(), b.clone()], vec![b, minus]));
        }
        Kind::Exp => {
            if max_nan(t.iter().copied()) > 32. {
                return None;
            }
            pair(&|x| (x.exp(), x.exp()))
        }
        Kind::Lognorm => pair(&|x| ((x * x).ln_1p(), 2. * x / (1. + x * x))),
        Kind::Norm => pair(&|x| {
            let f = 1f64.hypot(x);
            (f, x / f)
        }),
        Kind::Cauchy => pair(&|x| {
            let f = 1. / (1. + x * x);
            (f, -2. * x * f * f)
        }),
        Kind::Tanh => pair(&|x| {
            let f = x.tanh();
            (f, 1. - f * f)
        }),
        Kind::Atan => pair(&|x| (x.atan(), 1. / (1. + x * x))),
    };
    Some((vec![f], vec![g]))
}

fn expression(kind: Kind, t: &Expr) -> Vec<Expr> {
    match kind {
        Kind::Phase => vec![t.sin(), t.cos()],
        Kind::Lognorm => vec![(1 + t * t).log()],
        Kind::Norm => vec![(1 + t * t).sqrt()],
        Kind::Cauchy => vec![(1 + t * t).recip()],
        Kind::Exp => vec![t.exp()],
        Kind::Atan => vec![t.atan()],
        Kind::Tanh => vec![t.tanh()],
    }
}

fn join<T: Clone>(a: &[T], b: &[T], product: impl Fn(&T, &T) -> T) -> Vec<T> {
    let mut out: Vec<T> = a.iter().chain(b).cloned().collect();
    for x in a {
        for y in b {
            out.push(product(x, y));
        }
    }
    out
}

fn times(x: &[f64], y: &[f64]) -> Vec<f64> {
    x.iter().zip(y).map(|(a, b)| a * b).collect()
}

struct Design {
    x: Mat,
    args: Vec<Expr>,
}

#[derive(Clone)]
struct Orbit {
    kind: Kind,
    design: Rc<Design>,
    start: Vec<f64>,
}

impl Orbit {
    fn symbols(&self, p: &[f64]) -> Vec<Expr> {
        let terms = p.iter().zip(&self.design.args).filter(|(r, _)| r.abs() > 1e-12);
        expression(self.kind, &Expr::sum(terms.map(|(r, x)| Expr::float(*r) * x)))
    }
}

struct Data {
    h: Mat,
    features: Vec<Features>,
    derivatives: Vec<Features>,
}

fn data(orbits: &[Orbit], p: &[f64]) -> Option<Data> {
    let (mut features, mut derivatives) = (Vec::new(), Vec::new());
    let mut at = 0;
    for orbit in orbits {
        let stop = at + orbit.start.len();
        let (f, g) = image(orbit.kind, &orbit.design.x.matvec(&p[at..stop]))?;
        features.push(f);
        derivatives.push(g);
        at = stop;
    }
    let h = if features.len() == 1 { Mat::from_cols(&features[0]) } else { Mat::from_cols(&join(&features[0], &features[1], |x, y| times(x, y))) };
    Some(Data { h, features, derivatives })
}

fn lsq_failure(error: TryLsqError<Abort>) -> Abort {
    match error {
        TryLsqError::Fun(abort) => abort,
        TryLsqError::Lsq(LsqError::SvdNotConverged) => Abort::LinAlg,
        TryLsqError::Lsq(_) => Abort::Invalid,
    }
}

fn fit(orbits: &[Orbit], base: &Mat, target: &[f64], start: &[f64], steps: usize) -> Res<Option<(f64, Vec<f64>)>> {
    let n = target.len();
    if n <= base.cols() + start.len() {
        return Ok(None);
    }
    let jac = RefCell::new(Mat::zeros(n, start.len()));
    let was_bad = Cell::new(false);
    let fun = |p: &[f64]| -> Res<Vec<f64>> {
        let bad = || {
            was_bad.set(true);
            Ok(vec![2.; n])
        };
        was_bad.set(false);
        let Some(Data { h, features, derivatives }) = data(orbits, p) else { return bad() };
        let a = project_out(&h, base);
        let scales = a.col_norms();
        if min_nan(scales.iter().copied()) < 1e-11 {
            return bad();
        }
        let width = a.cols();
        let (q, s) = qr(&Mat::from_fn(n, width, |i, j| a[(i, j)] / scales[j]));
        if min_nan((0..width).map(|c| s[(c, c)].abs())) < 1e-9 {
            return bad();
        }
        let mut inverse = inv(&s)?;
        for (row, scale) in inverse.as_mut_slice().chunks_exact_mut(width).zip(&scales) {
            row.iter_mut().for_each(|v| *v /= scale);
        }
        let beta = inverse.matvec(&q.tmatvec(target));
        let error: Vec<f64> = a.matvec(&beta).iter().zip(target).map(|(x, y)| x - y).collect();
        let mut pieces: Vec<Mat> = Vec::with_capacity(orbits.len());
        for (i, orbit) in orbits.iter().enumerate() {
            let delta: Features = if orbits.len() == 1 {
                derivatives[0].clone()
            } else {
                let (fa, fb) = (&features[0], &features[1]);
                let zeros = |count: usize| std::iter::repeat_n(vec![0.; n], count);
                if i == 0 {
                    let d0 = &derivatives[0];
                    let cross = d0.iter().flat_map(|x| fb.iter().map(move |y| times(x, y)));
                    d0.iter().cloned().chain(zeros(fb.len())).chain(cross).collect()
                } else {
                    let d1 = &derivatives[1];
                    let cross = fa.iter().flat_map(|x| d1.iter().map(move |y| times(x, y)));
                    zeros(fa.len()).chain(d1.iter().cloned()).chain(cross).collect()
                }
            };
            let j = Mat::from_cols(&delta);
            let moved = j.matvec(&beta);
            let design = &orbit.design.x;
            let params = design.cols();
            let motion = Mat::from_fn(n, params, |r, c| design[(r, c)] * moved[r]);
            let weighted = Mat::from_fn(n, width, |r, c| j[(r, c)] * error[r]);
            let change = weighted.t_matmul(design);
            let first = project_out(&project_out(&motion, base), &q);
            let second = q.matmul(&inverse.t_matmul(&change));
            pieces.push(Mat::from_fn(n, params, |r, c| first[(r, c)] - second[(r, c)]));
        }
        *jac.borrow_mut() = Mat::hstack(&pieces.iter().collect::<Vec<_>>());
        Ok(error)
    };
    fun(start)?;
    if was_bad.get() {
        return Ok(None);
    }
    let options = LsqOptions {
        jac: Some(Box::new(|_: &[f64]| jac.borrow().clone())),
        bounds: None,
        method: LsqMethod::Lm,
        ftol: Some(1e-13),
        xtol: Some(1e-13),
        gtol: Some(1e-13),
        x_scale: XScale::Jac,
        max_nfev: Some(steps),
    };
    let result = try_least_squares(fun, start, &options).map_err(lsq_failure)?;
    Ok(Some(((2. * result.cost).sqrt(), result.x)))
}

fn axes(x: &Mat, r: &Mat) -> Res<Mat> {
    let (n, d) = x.shape();
    let (i, j) = triu_indices(d);
    let a = Mat::from_fn(n, 1 + d + i.len(), |row, c| {
        if c == 0 {
            1.
        } else if c <= d {
            x[(row, c - 1)]
        } else {
            x[(row, i[c - 1 - d])] * x[(row, j[c - 1 - d])]
        }
    });
    let coefficients = lstsq_mat(&a, r, Some(1e-10))?.x;
    let mut rows: Vec<Vec<f64>> = (0..d).map(|c| (0..d).map(|l| if l == c { 1. } else { 0. }).collect()).collect();
    for column in 0..r.cols() {
        let mut h = Mat::zeros(d, d);
        for (c, (&u, &v)) in i.iter().zip(&j).enumerate() {
            h[(u, v)] += coefficients[(1 + d + c, column)];
            h[(v, u)] += coefficients[(1 + d + c, column)];
        }
        let vectors = eigh(&h)?.1;
        rows.extend((0..d).map(|c| vectors.col(c)));
    }
    let count = 192.min(10 * d * d);
    let directions = Generator::new(7452).standard_normal_vec(count * d);
    rows.extend(directions.chunks_exact(d).map(<[f64]>::to_vec));
    for row in &mut rows {
        let length = norm(row);
        row.iter_mut().for_each(|v| *v /= length);
    }
    Ok(Mat::from_rows(&rows))
}

struct Bank {
    plain: Rc<Design>,
    augmented: Rc<Design>,
    axis: Mat,
    seeds: Vec<(Kind, f64, f64, usize)>,
    slices: Vec<(usize, usize)>,
    raw: Mat,
    normed: Mat,
    scores: Mat,
}

impl Bank {
    fn new(x: &Mat, symbols: &[Expr], b: &Mat, r: &Mat) -> Res<Bank> {
        let n = x.rows();
        let axis = axes(x, r)?;
        let directions = axis.rows();
        let z = x.matmul(&axis.t());
        let mut seeds = Vec::new();
        let mut slices = Vec::new();
        let mut blocks: Vec<Mat> = Vec::new();
        for kind in FAMILIES {
            let first = seeds.len();
            let (rates, bias): (&[f64], &[f64]) = match kind {
                Kind::Exp => (&[0.65, -0.65, 1.65, -1.65], &[0.]),
                Kind::Phase => (&[0.75, 2., 4.], &[0.]),
                _ => (&[0.75, 2., 4.], &[0., 0.55, -0.55]),
            };
            for &k in rates {
                for &offset in bias {
                    let shifted: Vec<f64> = z.as_slice().iter().map(|v| k * v + offset).collect();
                    let members = image(kind, &shifted).ok_or(Abort::Invalid)?.0;
                    for member in members {
                        blocks.push(Mat::from_vec(n, directions, member));
                        seeds.extend((0..directions).map(|i| (kind, k, offset, i)));
                    }
                }
            }
            slices.push((first, seeds.len()));
        }
        let raw = Mat::hstack(&blocks.iter().collect::<Vec<_>>());
        let mut normed = project_out(&raw, b);
        let lengths: Vec<f64> = normed.col_norms().into_iter().map(|v| if v.is_nan() { v } else { v.max(1e-12) }).collect();
        for row in normed.as_mut_slice().chunks_exact_mut(lengths.len()) {
            row.iter_mut().zip(&lengths).for_each(|(v, l)| *v /= l);
        }
        let scores = r.t_matmul(&normed);
        let mut with_unit = symbols.to_vec();
        with_unit.push(Expr::one());
        Ok(Bank {
            plain: Rc::new(Design { x: x.clone(), args: symbols.to_vec() }),
            augmented: Rc::new(Design { x: Mat::from_fn(n, x.cols() + 1, |i, j| if j < x.cols() { x[(i, j)] } else { 1. }), args: with_unit }),
            axis,
            seeds,
            slices,
            raw,
            normed,
            scores,
        })
    }

    fn orbit(&self, i: usize) -> Orbit {
        let (kind, k, offset, direction) = self.seeds[i];
        let mut start: Vec<f64> = self.axis.row(direction).iter().map(|v| v * k).collect();
        if matches!(kind, Kind::Exp | Kind::Phase) {
            return Orbit { kind, design: self.plain.clone(), start };
        }
        start.push(offset);
        Orbit { kind, design: self.augmented.clone(), start }
    }

    fn best(&self, gain: &[f64], count: usize) -> Vec<usize> {
        let mut out = Vec::new();
        for &(first, last) in &self.slices {
            let mut selected: Vec<&[f64]> = Vec::new();
            for local in argsort_descending(&gain[first..last]).into_iter().take(80) {
                let i = local + first;
                let direction = self.axis.row(self.seeds[i].3);
                if selected.iter().any(|old| dot(direction, old).abs() > 0.969) {
                    continue;
                }
                selected.push(direction);
                out.push(i);
                if selected.len() >= count {
                    break;
                }
            }
        }
        out
    }
}

fn initial(orbits: &[Orbit], b: &Mat, r: &Mat) -> Res<Option<(f64, usize, Vec<f64>)>> {
    let start: Vec<f64> = orbits.iter().flat_map(|o| o.start.iter().copied()).collect();
    let h = data(orbits, &start).ok_or(Abort::Invalid)?.h;
    let frame = basis(&project_out(&h, b), 1e-10)?;
    if frame.cols() == 0 {
        return Ok(None);
    }
    let decomposition = svd(&frame.t_matmul(r))?;
    let leading: Vec<f64> = decomposition.vt.row(0).iter().map(|v| v.abs()).collect();
    Ok(Some((1. - decomposition.s[0] * decomposition.s[0], argmax(&leading), start)))
}

fn rivals(bank: &Bank, r: &Mat, first: &[usize]) -> Vec<Vec<Orbit>> {
    let mut out = Vec::new();
    for &i in first {
        let z = bank.normed.col(i);
        let mut t = r.matvec(&bank.scores.col(i));
        let along = dot(&z, &t);
        t.iter_mut().zip(&z).for_each(|(v, zi)| *v -= zi * along);
        let aligned = bank.normed.tmatvec(&t);
        let overlap = bank.normed.tmatvec(&z);
        let f = bank.raw.col(i);
        let weighted: Vec<f64> = t.iter().zip(&f).map(|(a, b)| a * b).collect();
        let modulated = bank.normed.tmatvec(&weighted);
        let spread = greater(0.1, std(&f));
        let gain: Vec<f64> = (0..aligned.len())
            .map(|c| {
                let floor = 1. - overlap[c] * overlap[c];
                let floor = if floor.is_nan() { floor } else { floor.max(1e-9) };
                let direct = aligned[c].abs() / floor.sqrt();
                let through = modulated[c].abs() / spread;
                if direct.is_nan() || through.is_nan() { f64::NAN } else { direct.max(through) }
            })
            .collect();
        for j in bank.best(&gain, 2) {
            if i != j {
                out.push(vec![bank.orbit(i), bank.orbit(j)]);
            }
        }
    }
    out
}

fn alternatives(bank: &Bank, v: &[f64]) -> Vec<Orbit> {
    let scaled = |factor: f64| -> Vec<f64> { v.iter().map(|x| factor * x).collect() };
    let mut out = Vec::new();
    for kind in FAMILIES {
        match kind {
            Kind::Exp => {
                for sign in [-1., 1.] {
                    out.push(Orbit { kind, design: bank.plain.clone(), start: scaled(sign) });
                }
            }
            Kind::Phase => out.push(Orbit { kind, design: bank.plain.clone(), start: scaled(2.) }),
            _ => {
                let mut start = scaled(2.);
                start.push(0.);
                out.push(Orbit { kind, design: bank.augmented.clone(), start });
            }
        }
    }
    out
}

struct Trial {
    loss: f64,
    pivot: usize,
    parameters: Vec<f64>,
    orbits: Vec<Orbit>,
}

struct Search<'a> {
    bank: &'a Bank,
    b: &'a Mat,
    r: &'a Mat,
    bases: Vec<Mat>,
    targets: Vec<Vec<f64>>,
    limit: f64,
}

fn symbols(orbits: &[Orbit], p: &[f64]) -> Vec<Expr> {
    let mut parts = Vec::with_capacity(orbits.len());
    let mut at = 0;
    for o in orbits {
        parts.push(o.symbols(&p[at..at + o.start.len()]));
        at += o.start.len();
    }
    if parts.len() == 1 { parts.remove(0) } else { join(&parts[0], &parts[1], |x, y| x * y) }
}

impl Search<'_> {
    fn attempt(&self, items: Vec<Vec<Orbit>>, cap: usize, per_type: usize, reassign: bool) -> Res<Option<Vec<Expr>>> {
        let mut order = Vec::new();
        for orbits in items {
            if let Some((angle, pivot, start)) = initial(&orbits, self.b, self.r)? {
                order.push((angle, pivot, start, orbits));
            }
        }
        order.sort_by(|x, y| x.0.total_cmp(&y.0));
        let mut counts: Vec<((Vec<Kind>, usize), usize)> = Vec::new();
        let mut trials: Vec<Trial> = Vec::new();
        for (_, pivot, start, orbits) in order {
            let mut kinds: Vec<Kind> = orbits.iter().map(|o| o.kind).collect();
            kinds.sort();
            let key = (kinds, pivot);
            let slot = match counts.iter().position(|(k, _)| *k == key) {
                Some(found) => found,
                None => {
                    counts.push((key, 0));
                    counts.len() - 1
                }
            };
            if counts[slot].1 >= per_type {
                continue;
            }
            counts[slot].1 += 1;
            if let Some((loss, parameters)) = fit(&orbits, &self.bases[pivot], &self.targets[pivot], &start, 32)? {
                trials.push(Trial { loss, pivot, parameters, orbits });
                if loss < self.limit {
                    break;
                }
            }
            if trials.len() >= cap {
                break;
            }
        }
        let mut ranked: Vec<&Trial> = trials.iter().collect();
        ranked.sort_by(|x, y| x.loss.total_cmp(&y.loss));
        for trial in ranked.iter().take(5) {
            let (mut loss, mut p) = (trial.loss, trial.parameters.clone());
            if loss >= self.limit {
                let base = &self.bases[trial.pivot];
                let Some(refit) = fit(&trial.orbits, base, &self.targets[trial.pivot], &p, 96)? else { continue };
                (loss, p) = refit;
            }
            if loss < self.limit {
                return Ok(Some(symbols(&trial.orbits, &p)));
            }
        }
        if reassign {
            return self.reassigned(&ranked);
        }
        Ok(None)
    }

    fn reassigned(&self, ranked: &[&Trial]) -> Res<Option<Vec<Expr>>> {
        let d = self.bank.plain.x.cols();
        let mut seen: Vec<[Vec<f64>; 2]> = Vec::new();
        for trial in ranked {
            let split = trial.orbits[0].start.len();
            let p = &trial.parameters;
            let mut planes = [p[..d].to_vec(), p[split..split + d].to_vec()];
            let lengths = [norm(&planes[0]), norm(&planes[1])];
            let shortest = if lengths[1] < lengths[0] { lengths[1] } else { lengths[0] };
            if shortest < 1e-10 {
                continue;
            }
            for (plane, length) in planes.iter_mut().zip(lengths) {
                plane.iter_mut().for_each(|v| *v /= length);
            }
            let repeated = seen.iter().any(|old| {
                let best = |o: &[f64]| max_nan(planes.iter().map(|v| dot(v, o).abs()));
                min_nan(old.iter().map(|o| best(o))) > 0.97
            });
            if repeated {
                continue;
            }
            let (left, right) = (alternatives(self.bank, &planes[0]), alternatives(self.bank, &planes[1]));
            seen.push(planes);
            for a in &left {
                for b in &right {
                    let pair = [a.clone(), b.clone()];
                    let start: Vec<f64> = a.start.iter().chain(&b.start).copied().collect();
                    let base = &self.bases[trial.pivot];
                    if let Some((loss, fitted)) = fit(&pair, base, &self.targets[trial.pivot], &start, 44)?
                        && loss < self.limit
                    {
                        return Ok(Some(symbols(&pair, &fitted)));
                    }
                }
            }
            if seen.len() >= 5 {
                break;
            }
        }
        Ok(None)
    }
}

fn find(tol: f64, x: &Mat, args: &[Expr], b: &Mat, r: &Mat) -> Res<Option<Vec<Expr>>> {
    let bank = Bank::new(x, args, b, r)?;
    let mut energy = vec![0.; bank.scores.cols()];
    for row in bank.scores.row_iter() {
        energy.iter_mut().zip(row).for_each(|(s, v)| *s += v * v);
    }
    let first = bank.best(&energy, 2);
    let width = r.cols();
    let bases: Vec<Mat> = (0..width)
        .map(|i| {
            let others: Vec<usize> = (0..width).filter(|&c| c != i).collect();
            Mat::hstack(&[b, &r.select_cols(&others)])
        })
        .collect();
    let search = Search { bank: &bank, b, r, bases, targets: (0..width).map(|i| r.col(i)).collect(), limit: (0.2 * tol).min(1e-9) };
    if let Some(found) = search.attempt(first.iter().map(|&i| vec![bank.orbit(i)]).collect(), 14, 2, false)? {
        return Ok(Some(found));
    }
    if let Some(pair) = search.attempt(rivals(&bank, r, &first), 64, 3, true)? {
        return Ok(Some(pair));
    }
    let (n, d) = x.shape();
    let (i, j) = triu_indices(d);
    let h = Mat::from_fn(n, d + i.len(), |row, c| if c < d { x[(row, c)] } else { x[(row, i[c - d])] * x[(row, j[c - d])] });
    let mut quadratic_args = args.to_vec();
    quadratic_args.extend(i.iter().zip(&j).map(|(&u, &v)| &args[u] * &args[v]));
    let sections = lstsq_mat(&project_out(&col_range(&h, d, h.cols()), b), r, Some(1e-9))?.x;
    let mut c = Mat::zeros(d + i.len(), width);
    for row in 0..i.len() {
        c.row_mut(d + row).copy_from_slice(sections.row(row));
    }
    let reach = col_max_abs(&h.matmul(&c));
    for row in c.as_mut_slice().chunks_exact_mut(width) {
        row.iter_mut().zip(&reach).for_each(|(v, m)| *v /= if m.is_nan() { *m } else { m.max(1e-9) });
    }
    let design = Rc::new(Design { x: h, args: quadratic_args });
    let mut items = Vec::new();
    for column in 0..width {
        let v = c.col(column);
        for kind in FAMILIES {
            for scale in [0.4, -0.4, 1.7] {
                items.push(vec![Orbit { kind, design: design.clone(), start: v.iter().map(|x| scale * x).collect() }]);
            }
        }
    }
    search.attempt(items, 24, 2, false)
}

pub(crate) fn intersect(problem: &Problem, linear: &[Atom]) -> Res<Option<DecodedSpace>> {
    let raw = problem.x.select_rows(&problem.fit);
    let (n, d) = raw.shape();
    if d > 5 || n < (4 * d + problem.k + 8).max(24) || col_ptp(&raw).contains(&0.) {
        return Ok(None);
    }
    let radius = col_max_abs(&raw);
    let x = Mat::from_fn(n, d, |i, j| raw[(i, j)] / radius[j]);
    let args: Vec<Expr> = problem.symbols.iter().zip(&radius).map(|(t, r)| Expr::float(1. / r) * t).collect();
    let columns = Columns::new(&raw);
    let mut support: Vec<Atom> = linear.to_vec();
    for _ in 0..problem.k {
        let mut f = Mat::from_fn(n, 1 + support.len(), |i, _| problem.one[(i, 0)]);
        for (c, atom) in support.iter().enumerate() {
            f.set_col(c + 1, &atom.value());
        }
        let lengths: Vec<f64> = f.col_norms().into_iter().map(|v| if v.is_nan() { v } else { v.max(1e-10) }).collect();
        let b = basis(&Mat::from_fn(n, f.cols(), |i, j| f[(i, j)] / lengths[j]), 1e-10)?;
        let r = basis(&project_out(&problem.q, &b), problem.tol * 0.25)?;
        if n < b.cols() + r.cols() + 12 {
            return Ok(None);
        }
        if r.cols() == 0 {
            break;
        }
        let Some(found) = find(problem.tol, &x, &args, &b, &r)? else { return Ok(None) };
        for expr in found {
            if expr.is_constant() {
                return Ok(None);
            }
            let values = columns.eval(&expr);
            if !values.iter().all(|v| v.is_finite()) {
                return Ok(None);
            }
            support.push(Atom::fixed(expr, values));
        }
    }
    problem.decode_support(&support)
}
