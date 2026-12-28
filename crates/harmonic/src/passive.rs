use std::f64::consts::PI;

use eqfind_core::linalg::{LinAlgError, argmax, argsort, ptp};
use eqfind_core::{Columns, Expr, Fun, Mat};
use eqfind_npyrand::Generator;

use crate::render::render;
use crate::support::{Cols, Qr, affine, axpy, deflate, dot, max_abs, muladd, projection, rank};

type Sink<'a> = dyn FnMut(Expr) -> bool + 'a;

type Weights = Vec<Vec<f64>>;

struct Bank {
    atoms: Cols,
    names: Vec<Expr>,
    seeds: Vec<Vec<(usize, f64)>>,
    cos: Cols,
    sin: Cols,
}

impl Bank {
    fn column(&self, j: usize) -> Vec<f64> {
        let mut out = vec![0.; self.names.len()];
        for &(atom, w) in &self.seeds[j] {
            out[atom] = w;
        }
        out
    }

    fn columns(&self, seeds: &[usize]) -> Weights {
        seeds.iter().map(|&j| self.column(j)).collect()
    }
}

fn characters(x: &Cols, symbols: &[Expr]) -> Bank {
    let (n, d) = (x.rows(), x.cols());
    let mut atoms = x.clone();
    let mut names = symbols.to_vec();
    let mut seeds: Vec<Vec<(usize, f64)>> = Vec::new();
    for i in 0..d {
        for w in [0.5, 1., 1.5, 2., 3., 4., 5., 6., PI] {
            seeds.push(vec![(i, w)]);
        }
        for j in 0..i {
            for a in [1., 2., 3.] {
                for b in [-3., -2., -1., 1., 2., 3.] {
                    seeds.push(vec![(i, a), (j, b)]);
                }
            }
            for k in 0..j {
                for a in [-1., 1.] {
                    for b in [-1., 1.] {
                        seeds.push(vec![(i, 1.), (j, a), (k, b)]);
                    }
                }
            }
        }
    }
    let mut values = vec![0.; n];
    let mut add = |values: &[f64], expr: Expr, atoms: &mut Cols| {
        if values.iter().all(|v| v.is_finite()) && ptp(values) > 1e-9 {
            let at = atoms.cols();
            seeds.push(vec![(at, 1.)]);
            seeds.push(vec![(at, 2.)]);
            atoms.push(values);
            names.push(expr);
        }
    };
    for (i, t) in symbols.iter().enumerate() {
        let u = x.col(i);
        let mut derived = |f: &dyn Fn(usize) -> f64, expr: Expr, atoms: &mut Cols| {
            for (r, v) in values.iter_mut().enumerate() {
                *v = f(r);
            }
            add(&values, expr, atoms);
        };
        for (j, other) in symbols.iter().enumerate().take(i + 1) {
            derived(&|r| u[r] * x.col(j)[r], t * other, &mut atoms);
        }
        derived(&|r| u[r].sin(), t.sin(), &mut atoms);
        derived(&|r| u[r].cos(), t.cos(), &mut atoms);
        let (low, high) = u.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| (lo.min(v), hi.max(v)));
        if low > 0. {
            derived(&|r| u[r].ln(), t.log(), &mut atoms);
            derived(&|r| u[r].sqrt(), t.sqrt(), &mut atoms);
        }
        if high < 20. {
            derived(&|r| u[r].exp(), t.exp(), &mut atoms);
        }
        if u.iter().all(|v| v.abs() > 1e-7) {
            derived(&|r| 1. / u[r], t.recip(), &mut atoms);
            for (j, other) in symbols.iter().enumerate().filter(|&(j, _)| j != i) {
                derived(&|r| x.col(j)[r] / u[r], other / t, &mut atoms);
            }
        }
    }
    let mut cos = Cols::with_capacity(n, seeds.len());
    let mut sin = Cols::with_capacity(n, seeds.len());
    let mut phase = vec![0.; n];
    let mut quadrature = vec![0.; n];
    for seed in &seeds {
        for (at, &(atom, w)) in seed.iter().enumerate() {
            let column = atoms.col(atom);
            if at == 0 {
                for (p, &v) in phase.iter_mut().zip(column) {
                    *p = w * v;
                }
            } else {
                axpy(w, column, &mut phase);
            }
        }
        for (p, q) in phase.iter_mut().zip(quadrature.iter_mut()) {
            (*q, *p) = p.sin_cos();
        }
        cos.push(&phase);
        sin.push(&quadrature);
    }
    Bank { atoms, names, seeds, cos, sin }
}

fn push_wave_block(out: &mut Cols, c: &[f64], s: &[f64], amp: &Cols) {
    for quadrature in [c, s] {
        for envelope in amp.iter() {
            out.push_iter(quadrature.iter().zip(envelope).map(|(q, e)| q * e));
        }
    }
}

fn top_four(values: &[f64]) -> Vec<usize> {
    let order = argsort(values);
    order[order.len().saturating_sub(4)..].to_vec()
}

const ENVELOPES: usize = 8;

struct Screen {
    cos: Cols,
    sin: Cols,
    removed: Option<usize>,
}

impl Screen {
    fn new() -> Screen {
        Screen { cos: Cols::ones(0), sin: Cols::ones(0), removed: None }
    }

    fn shortlist(&mut self, bank: &Bank, amp: &Cols, q: &Cols, householder: bool, residual: &[f64], selected: &[usize]) -> Vec<usize> {
        let n = amp.rows();
        let count = bank.cos.cols();
        let basis: Vec<&[f64]> = q.iter().collect();
        let fresh = match self.removed {
            Some(done) if householder && done <= basis.len() => done,
            _ => {
                self.cos = bank.cos.clone();
                self.sin = bank.sin.clone();
                0
            }
        };
        self.removed = householder.then_some(basis.len());
        let mut moments = vec![[0f64; ENVELOPES]; n];
        let mut inverse_scale = [0f64; ENVELOPES];
        for (e, envelope) in amp.iter().enumerate() {
            for ((row, &a), &v) in moments.iter_mut().zip(envelope).zip(residual) {
                row[e] = a * v;
            }
            inverse_scale[e] = 1. / dot(envelope, envelope);
        }
        let mut score = vec![0.; count];
        let mut envelope = vec![0.; count];
        let (chunks, tail) = residual.as_chunks::<4>();
        for k in 0..count {
            let (u, v) = (self.cos.col_mut(k), self.sin.col_mut(k));
            deflate(&basis[fresh..], u);
            deflate(&basis[fresh..], v);
            let ((uc, ut), (vc, vt)) = (u.as_chunks::<4>(), v.as_chunks::<4>());
            let mut sums = [[0f64; 4]; 5];
            for ((us, vs), rs) in uc.iter().zip(vc).zip(chunks) {
                for lane in 0..4 {
                    sums[0][lane] = muladd(us[lane], us[lane], sums[0][lane]);
                    sums[1][lane] = muladd(us[lane], vs[lane], sums[1][lane]);
                    sums[2][lane] = muladd(vs[lane], vs[lane], sums[2][lane]);
                    sums[3][lane] = muladd(us[lane], rs[lane], sums[3][lane]);
                    sums[4][lane] = muladd(vs[lane], rs[lane], sums[4][lane]);
                }
            }
            let mut total = sums.map(|lanes| (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]));
            for ((&p, &q), &r) in ut.iter().zip(vt).zip(tail) {
                total[0] += p * p;
                total[1] += p * q;
                total[2] += q * q;
                total[3] += p * r;
                total[4] += q * r;
            }
            let [uu, uv, vv, a, b] = total;
            let det = uu * vv - uv * uv;
            let floor = if det.is_nan() { f64::NAN } else { det.max(1e-18) };
            score[k] = (a * a * vv + b * b * uu - 2. * a * b * uv) / floor;
            let mut along = [[0f64; ENVELOPES]; 4];
            let ((rows, last), (cs, ct), (ss, st)) = (moments.as_chunks::<2>(), bank.cos.col(k).as_chunks::<2>(), bank.sin.col(k).as_chunks::<2>());
            for ((pair, c), s) in rows.iter().zip(cs).zip(ss) {
                for e in 0..ENVELOPES {
                    along[0][e] = muladd(c[0], pair[0][e], along[0][e]);
                    along[1][e] = muladd(s[0], pair[0][e], along[1][e]);
                    along[2][e] = muladd(c[1], pair[1][e], along[2][e]);
                    along[3][e] = muladd(s[1], pair[1][e], along[3][e]);
                }
            }
            for ((row, &c), &s) in last.iter().zip(ct).zip(st) {
                for e in 0..ENVELOPES {
                    along[0][e] = muladd(c, row[e], along[0][e]);
                    along[1][e] = muladd(s, row[e], along[1][e]);
                }
            }
            envelope[k] = (0..amp.cols())
                .map(|e| {
                    let (along_c, along_s) = (along[0][e] + along[2][e], along[1][e] + along[3][e]);
                    (along_c * along_c + along_s * along_s) * inverse_scale[e]
                })
                .sum();
        }
        for &j in selected {
            score[j] = f64::NEG_INFINITY;
            envelope[j] = f64::NEG_INFINITY;
        }
        let mut choices = top_four(&score);
        choices.extend(top_four(&envelope));
        choices.sort_unstable();
        choices.dedup();
        choices
    }
}

type Relation = (Vec<f64>, Vec<f64>);

fn fraction(b: &Cols, y: &[f64]) -> Result<Option<Relation>, LinAlgError> {
    let (n, k) = (y.len(), b.cols());
    if 2 * k + 5 >= n {
        return Ok(None);
    }
    let weights: Vec<f64> = y.iter().map(|&v| 1. / 1f64.hypot(v)).collect();
    let mut factor = Qr::new(n);
    for sign in [1., -1.] {
        for column in b.iter() {
            let scaled: Vec<f64> = if sign > 0. {
                column.iter().zip(&weights).map(|(e, w)| w * e).collect()
            } else {
                column.iter().zip(&weights).zip(y).map(|((e, w), v)| -(v * w) * e).collect()
            };
            factor.push(&scaled);
        }
    }
    if rank(&factor.singular_values()?, 2e-12) == 2 * k {
        return Ok(None);
    }
    let (s, vt) = factor.right_singular()?;
    let p = rank(&s, 2e-12);
    if p == 2 * k {
        return Ok(None);
    }
    let leverage: Vec<f64> = (0..k).map(|j| (p..2 * k).map(|i| vt[(i, k + j)] * vt[(i, k + j)]).sum()).collect();
    let peak = leverage[argmax(&leverage)];
    if peak < 1e-15 {
        return Ok(None);
    }
    let Some(i) = leverage.iter().position(|&l| l > 0.05 * peak) else { return Ok(None) };
    let mut relation = vec![0.; 2 * k];
    for row in p..2 * k {
        axpy(vt[(row, k + i)], vt.row(row), &mut relation);
    }
    relation.iter_mut().for_each(|v| *v /= leverage[i]);
    let (num, den) = relation.split_at(k);
    if relation.iter().filter(|v| v.abs() > 1e-8).count() > 10 {
        return Ok(None);
    }
    let d = b.matvec(den);
    let smallest = d.iter().fold(f64::INFINITY, |m, v| if m.is_nan() || v.is_nan() { f64::NAN } else { m.min(v.abs()) });
    let error: Vec<f64> = b.matvec(num).iter().zip(&d).zip(y).map(|((t, d), v)| t / d - v).collect();
    if smallest < 1e-11 || max_abs(&error) > 2e-10 * ptp(y) {
        return Ok(None);
    }
    Ok(Some((num.to_vec(), den.to_vec())))
}

struct WaveFit {
    coef: Vec<f64>,
    residual: Vec<f64>,
    cos: Cols,
    sin: Cols,
}

fn wave_fit(atoms: &Cols, w: &Weights, base: &Cols, factor: &mut Qr, amp: &Cols, y: &[f64]) -> Result<WaveFit, LinAlgError> {
    let n = atoms.rows();
    let mut cos = Cols::with_capacity(n, w.len());
    let mut sin = Cols::with_capacity(n, w.len());
    let mut design = Cols::with_capacity(n, base.cols() + 2 * amp.cols() * w.len());
    design.append(base);
    let mut phase = vec![0.; n];
    let mut quadrature = vec![0.; n];
    for column in w {
        phase.fill(0.);
        for (atom, &weight) in atoms.iter().zip(column) {
            if weight != 0. {
                axpy(weight, atom, &mut phase);
            }
        }
        for (p, q) in phase.iter_mut().zip(quadrature.iter_mut()) {
            (*q, *p) = p.sin_cos();
        }
        push_wave_block(&mut design, &phase, &quadrature, amp);
        cos.push(&phase);
        sin.push(&quadrature);
    }
    factor.truncate(base.cols());
    let fit = projection(&design, y, factor)?;
    Ok(WaveFit { coef: fit.coef, residual: fit.residual, cos, sin })
}

fn refine(atoms: &Cols, weights: &Weights, base: &Cols, amp: &Cols, y: &[f64], active: &[Vec<bool>]) -> Result<Option<(Weights, Vec<f64>)>, LinAlgError> {
    let (n, count, waves) = (atoms.rows(), atoms.cols(), weights.len());
    let free: Vec<(usize, usize)> = (0..count).flat_map(|row| (0..waves).map(move |col| (row, col))).filter(|&(row, col)| active[col][row]).collect();
    let mut weights = weights.clone();
    let k = amp.cols();
    let target = 2e-12 * ptp(y);
    let mut factor = Qr::new(n);
    factor.extend(base);
    let mut fit = wave_fit(atoms, &weights, base, &mut factor, amp, y)?;
    let mut column = vec![0.; n];
    let mut inside = vec![0.; n];
    for _ in 0..13 {
        let pairs = &fit.coef[base.cols()..];
        if max_abs(&fit.residual) < target {
            let magnitude: Vec<f64> = pairs.chunks_exact(2 * k).map(max_abs).collect();
            let peak = max_abs(&magnitude);
            let keep: Vec<bool> = magnitude.iter().map(|&m| m > 1e-6 * peak).collect();
            if keep.iter().any(|&f| f) && !keep.iter().all(|&f| f) {
                let kept: Weights = weights.iter().zip(&keep).filter(|(_, f)| **f).map(|(c, _)| c.clone()).collect();
                let fewer: Vec<Vec<bool>> = active.iter().zip(&keep).filter(|(_, f)| **f).map(|(c, _)| c.clone()).collect();
                if let Some(smaller) = refine(atoms, &kept, base, amp, y, &fewer)? {
                    return Ok(Some(smaller));
                }
            }
            return Ok(Some((weights, fit.coef)));
        }
        let mut quadrature = Cols::with_capacity(n, waves);
        for (w, pair) in pairs.chunks_exact(2 * k).enumerate() {
            let (along_cos, along_sin) = (amp.matvec(&pair[k..]), amp.matvec(&pair[..k]));
            let (c, s) = (fit.cos.col(w), fit.sin.col(w));
            quadrature.push_iter((0..n).map(|r| c[r] * along_cos[r] - s[r] * along_sin[r]));
        }
        let (space, _) = factor.space()?;
        let basis: Vec<&[f64]> = space.iter().collect();
        let mut tangent = Qr::new(n);
        for &(row, col) in &free {
            for ((p, a), q) in column.iter_mut().zip(atoms.col(row)).zip(quadrature.col(col)) {
                *p = a * q;
            }
            deflate(&basis, &mut column);
            tangent.push(&column);
        }
        let mut step = fit.residual.clone();
        tangent.apply_qt(&mut step);
        let step = tangent.truncated_solve(&step, 1e-9)?;
        let mut shift: Weights = vec![vec![0.; count]; waves];
        for (&(row, col), &s) in free.iter().zip(&step) {
            shift[col][row] = s;
        }
        let mut reach = 0f64;
        let mut undefined = false;
        for moved in &shift {
            inside.fill(0.);
            for (atom, &s) in atoms.iter().zip(moved) {
                if s != 0. {
                    axpy(s, atom, &mut inside);
                }
            }
            let peak = max_abs(&inside);
            undefined |= peak.is_nan();
            reach = reach.max(peak);
        }
        let limit = reach / 1.5;
        let divisor = if !undefined && limit > 1. { limit } else { 1. };
        shift.iter_mut().flatten().for_each(|v| *v /= divisor);
        let old = dot(&fit.residual, &fit.residual);
        let mut improved = false;
        for scale in [1., 0.5, 0.2] {
            let trial: Weights = weights.iter().zip(&shift).map(|(w, s)| w.iter().zip(s).map(|(w, s)| w + scale * s).collect()).collect();
            let attempt = wave_fit(atoms, &trial, base, &mut factor, amp, y)?;
            if dot(&attempt.residual, &attempt.residual) < old * (1. - 1e-9) {
                (weights, fit, improved) = (trial, attempt, true);
                break;
            }
        }
        if !improved {
            break;
        }
    }
    Ok(None)
}

fn by_loss(a: f64, b: f64) -> std::cmp::Ordering {
    a.partial_cmp(&b).unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
}

fn enveloped_phase(x: &Cols, y: &[f64], symbols: &[Expr], sink: &mut Sink) -> Result<bool, LinAlgError> {
    let (n, d) = (x.rows(), x.cols());
    if n < 6 * (d + 1) {
        return Ok(false);
    }
    let a = affine(x);
    let labels: Vec<Expr> = std::iter::once(Expr::one()).chain(symbols.iter().cloned()).collect();
    let mut prefix = Qr::new(n);
    let baseline = projection(&a, y, &mut prefix)?;
    let energy = dot(&baseline.residual, &baseline.residual);
    if energy == 0. {
        return Ok(false);
    }
    let mut atoms = x.clone();
    let mut names = symbols.to_vec();
    for i in 0..d {
        for j in 0..=i {
            atoms.push_iter(x.col(i).iter().zip(x.col(j)).map(|(p, q)| p * q));
            names.push(&symbols[i] * &symbols[j]);
        }
    }
    let count = names.len();
    let mut c = Cols::with_capacity(n, count);
    let mut s = Cols::with_capacity(n, count);
    for atom in atoms.iter() {
        c.push_iter(atom.iter().map(|v| v.cos()));
        s.push_iter(atom.iter().map(|v| v.sin()));
    }
    let unit = |j: usize, k: Option<(usize, f64)>| -> Weights {
        let mut w = vec![0.; count];
        w[j] = 1.;
        if let Some((k, sign)) = k {
            w[k] += sign;
        }
        vec![w]
    };
    let threshold = 2e-11 * ptp(y);
    let width = a.cols();
    let mut design = a.clone();
    let mut evaluate = |u: &[f64], v: &[f64]| -> Result<(f64, Vec<f64>, f64), LinAlgError> {
        push_wave_block(&mut design, u, v, &a);
        let fit = projection(&design, y, &mut prefix);
        design.truncate(width);
        prefix.truncate(width);
        let fit = fit?;
        Ok((dot(&fit.residual, &fit.residual), fit.coef, max_abs(&fit.residual)))
    };
    let mut seeds = Vec::with_capacity(count);
    for j in 0..count {
        let (loss, coef, error) = evaluate(c.col(j), s.col(j))?;
        if error < threshold && sink(render(&names, &labels, &labels, &unit(j, None), &coef)) {
            return Ok(true);
        }
        seeds.push((loss, j));
    }
    seeds.sort_by(|p, q| by_loss(p.0, q.0).then(p.1.cmp(&q.1)));
    if seeds[0].0 > 0.75 * energy {
        return Ok(false);
    }
    let leaders = &seeds[..seeds.len().min(3)];
    let mut starts: Vec<(f64, Weights)> = leaders.iter().map(|&(loss, j)| (loss, unit(j, None))).collect();
    let mut explored: Vec<usize> = Vec::new();
    let (mut u, mut v) = (vec![0.; n], vec![0.; n]);
    for &(_, j) in leaders {
        for k in 0..count {
            if k == j || explored.contains(&k) {
                continue;
            }
            for sign in [-1., 1.] {
                let (cj, sj, ck, sk) = (c.col(j), s.col(j), c.col(k), s.col(k));
                for r in 0..n {
                    u[r] = cj[r] * ck[r] - sign * sj[r] * sk[r];
                    v[r] = sj[r] * ck[r] + sign * cj[r] * sk[r];
                }
                let (loss, coef, error) = evaluate(&u, &v)?;
                let w = unit(j, Some((k, sign)));
                if error < threshold && sink(render(&names, &labels, &labels, &w, &coef)) {
                    return Ok(true);
                }
                starts.push((loss, w));
            }
        }
        explored.push(j);
    }
    starts.sort_by(|p, q| by_loss(p.0, q.0));
    if starts[0].0 > 0.4 * energy {
        return Ok(false);
    }
    for (_, w) in starts.iter().take(3) {
        let support: Vec<bool> = w[0].iter().map(|&v| v != 0.).collect();
        for active in [support, vec![true; count]] {
            if let Some((moved, coef)) = refine(&atoms, w, &a, &a, y, &[active])?
                && sink(render(&names, &labels, &labels, &moved, &coef))
            {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

struct Trial {
    loss: f64,
    seed: usize,
    residual: Vec<f64>,
}

fn pursue(x: &Cols, y: &[f64], symbols: &[Expr], bank: &Bank, sink: &mut Sink) -> Result<bool, LinAlgError> {
    let (n, d) = (x.rows(), x.cols());
    let (names, c, s) = (&bank.names, &bank.cos, &bank.sin);
    let amp = affine(x);
    let amp_names: Vec<Expr> = std::iter::once(Expr::one()).chain(symbols.iter().cloned()).collect();
    let mut extended = amp.clone();
    let mut base_names = amp_names.clone();
    if (d + 1) * (d + 2) / 2 < n / 6 {
        for i in 0..d {
            for j in 0..=i {
                extended.push_iter(x.col(i).iter().zip(x.col(j)).map(|(p, q)| p * q));
                base_names.push(&symbols[i] * &symbols[j]);
            }
        }
    }
    let threshold = 2e-11 * ptp(y);
    let mut extended_factor = Qr::new(n);
    if max_abs(&projection(&extended, y, &mut extended_factor)?.residual) < threshold {
        return Ok(false);
    }
    let unit = Cols::ones(n);
    let one = [Expr::one()];
    let mut selected: Vec<usize> = Vec::new();
    let mut design = unit.clone();
    let mut design_factor = Qr::new(n);
    let mut residual = projection(&design, y, &mut design_factor)?.residual;
    let (mut q, mut householder) = design_factor.space()?;
    let mut screen = Screen::new();
    let energy = dot(&residual, &residual);
    let cayley = {
        let (a, b): (Vec<f64>, Vec<f64>) = y.iter().map(|v| (2. * v.atan()).sin_cos()).map(|(sin, cos)| (cos, sin)).unzip();
        let pole: Vec<f64> = c
            .iter()
            .zip(s.iter())
            .map(|(c, s)| {
                let mut sums = [0f64; 4];
                for r in 0..n {
                    let (u, v) = (c[r] * c[r] - s[r] * s[r], 2. * c[r] * s[r]);
                    sums[0] += u * a[r];
                    sums[1] += u * b[r];
                    sums[2] += v * a[r];
                    sums[3] += v * b[r];
                }
                let [ua, ub, va, vb] = sums;
                ua * ua + ub * ub + va * va + vb * vb + 2. * (ua * vb - ub * va).abs()
            })
            .collect();
        argmax(&pole)
    };
    let mut block = Cols::with_capacity(n, 2 * amp.cols());
    for _ in 0..4 {
        let mut choices = screen.shortlist(bank, &amp, &q, householder, &residual, &selected);
        if selected.is_empty()
            && let Err(at) = choices.binary_search(&cayley)
        {
            choices.insert(at, cayley);
        }
        let mut best: Option<Trial> = None;
        let mut linear: Option<Trial> = None;
        let mut envelope: Option<(f64, usize)> = None;
        let width = design.cols();
        for &j in &choices {
            let (u, v) = (c.col(j), s.col(j));
            design.push(u);
            design.push(v);
            let fit = projection(&design, y, &mut design_factor)?;
            design_factor.truncate(width);
            let loss = dot(&fit.residual, &fit.residual);
            let exact = max_abs(&fit.residual) < threshold;
            let mut with = selected.clone();
            with.push(j);
            if exact && sink(render(names, &one, &one, &bank.columns(&with), &fit.coef)) {
                return Ok(true);
            }
            block.truncate(0);
            push_wave_block(&mut block, u, v, &amp);
            if extended.cols() + block.cols() < n / 2 {
                let covered = extended.cols();
                extended.append(&block);
                let wide = projection(&extended, y, &mut extended_factor);
                extended.truncate(covered);
                extended_factor.truncate(covered);
                let wide = wide?;
                let wide_loss = dot(&wide.residual, &wide.residual);
                if envelope.is_none_or(|(least, _)| wide_loss < least) {
                    envelope = Some((wide_loss, j));
                }
                if max_abs(&wide.residual) < threshold && sink(render(names, &base_names, &amp_names, &bank.columns(&with), &wide.coef)) {
                    return Ok(true);
                }
            }
            if selected.is_empty() {
                let mut enveloped = amp.clone();
                enveloped.append(&block);
                for (basis, labels) in [(&design, &one[..]), (&enveloped, &amp_names[..])] {
                    if let Some((num, den)) = fraction(basis, y)? {
                        let w = bank.columns(&[j]);
                        if sink(render(names, labels, labels, &w, &num) / render(names, labels, labels, &w, &den)) {
                            return Ok(true);
                        }
                    }
                }
                if let [(atom, weight)] = bank.seeds[j][..] {
                    let step = if [2., 3., 4., 5., 6.].contains(&weight) { 1. } else { weight };
                    let mut harmonics: Weights = Vec::with_capacity(4);
                    let mut closure = unit.clone();
                    for h in 1..=4 {
                        let rate = step * f64::from(h);
                        let (sines, cosines): (Vec<f64>, Vec<f64>) = bank.atoms.col(atom).iter().map(|p| (p * rate).sin_cos()).unzip();
                        closure.push(&cosines);
                        closure.push(&sines);
                        let mut column = vec![0.; names.len()];
                        column[atom] = rate;
                        harmonics.push(column);
                    }
                    let fit = projection(&closure, y, &mut Qr::new(n))?;
                    if max_abs(&fit.residual) < threshold && sink(render(names, &one, &one, &harmonics, &fit.coef)) {
                        return Ok(true);
                    }
                }
            }
            design.truncate(width);
            if bank.seeds[j].iter().all(|&(atom, _)| atom < d) && linear.as_ref().is_none_or(|t| loss < t.loss) {
                linear = Some(Trial { loss, seed: j, residual: fit.residual.clone() });
            }
            if best.as_ref().is_none_or(|t| loss < t.loss) {
                best = Some(Trial { loss, seed: j, residual: fit.residual });
            }
        }
        let Some(mut best) = best else { break };
        if let Some(linear) = linear
            && linear.loss < best.loss + 0.04 * dot(&residual, &residual)
        {
            best = linear;
        }
        let (loss, j) = (best.loss, best.seed);
        design.push(c.col(j));
        design.push(s.col(j));
        design_factor.extend(&design);
        residual = best.residual;
        (q, householder) = design_factor.space()?;
        if selected.is_empty()
            && let Some((wide_loss, other)) = envelope
            && other != j
            && wide_loss < 0.65 * loss
        {
            let w = bank.columns(&[other]);
            let mut active: Vec<bool> = w[0].iter().map(|&v| v != 0.).collect();
            active[..d].fill(true);
            if let Some((moved, coef)) = refine(&bank.atoms, &w, &unit, &unit, y, &[active])?
                && sink(render(names, &one, &one, &moved, &coef))
            {
                return Ok(true);
            }
        }
        if loss > 0.82 * energy {
            break;
        }
        selected.push(j);
        push_wave_block(&mut extended, c.col(j), s.col(j), &amp);
        let w = bank.columns(&selected);
        let mut active: Vec<Vec<bool>> = w.iter().map(|column| column.iter().map(|&v| v != 0.).collect()).collect();
        if selected.len() == 1 {
            active[0][..d].fill(true);
        }
        if let Some((moved, coef)) = refine(&bank.atoms, &w, &unit, &unit, y, &active)?
            && sink(render(names, &one, &one, &moved, &coef))
        {
            return Ok(true);
        }
    }
    enveloped_phase(x, y, symbols, sink)
}

pub fn propose(x: &Mat, y: &[f64]) -> Vec<Expr> {
    let (rows, d) = x.shape();
    if !(1..=7).contains(&d) || rows != y.len() || rows < 40 || !x.is_finite() || !y.iter().all(|v| v.is_finite()) || ptp(y) == 0. {
        return Vec::new();
    }
    let symbols = Expr::inputs(d);
    let mut idx = Generator::new(103).permutation(rows);
    idx.truncate(4 * rows / 5);
    let fit = Cols::from_mat(&x.select_rows(&idx));
    let target: Vec<f64> = idx.iter().map(|&i| y[i]).collect();
    if fit.iter().any(|column| ptp(column) == 0.) || ptp(&target) == 0. {
        return Vec::new();
    }
    let bank = characters(&fit, &symbols);
    let columns = Columns::new(x);
    let tolerance = 2e-10 * ptp(y);
    let mut responses = vec![(target.clone(), false)];
    if target.iter().all(|&v| v > 0.) {
        responses.push((target.iter().map(|v| v.ln()).collect(), true));
    }
    for (response, exponential) in &responses {
        let mut accepted = None;
        let mut sink = |expr: Expr| {
            if !(expr.has_fun(Fun::Sin) || expr.has_fun(Fun::Cos)) {
                return false;
            }
            let expr = if *exponential { expr.exp() } else { expr };
            if expr.has_special() {
                return false;
            }
            let error: Vec<f64> = columns.eval(&expr).iter().zip(y).map(|(p, v)| p - v).collect();
            if max_abs(&error) < tolerance {
                accepted = Some(expr);
            }
            accepted.is_some()
        };
        if let Ok(true) = pursue(&fit, response, &symbols, &bank, &mut sink)
            && let Some(expr) = accepted
        {
            return vec![expr];
        }
    }
    Vec::new()
}
