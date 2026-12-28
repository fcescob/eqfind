use eqfind_core::linalg::{all_finite, axpy, dot, mean, solve_pos};
use eqfind_core::{Expr, Fun, Mat, Node};
use eqfind_npyrand::Generator;

const MAIN: usize = 120;
const PAIRS: usize = 96;
const RIDGES: [f64; 8] = [3., 0.3, 0.03, 0.003, 0.0003, 0.00003, 1e-6, 1e-8];
const SPARSE: std::ops::Range<usize> = 1..6;

pub(super) fn cv_choices(d: usize) -> usize {
    1 + (2 + usize::from(d > 1)) * RIDGES.len() + SPARSE.len()
}

const TAIL: f64 = 1e-40;

#[derive(Clone, Copy)]
struct Scale {
    unit: f64,
    center: f64,
    sd: f64,
    lo: f64,
    hi: f64,
}

impl Scale {
    fn fit(v: &[f64]) -> Self {
        let lo = v.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let peak = lo.abs().max(hi.abs());
        let unit = f64::from_bits(peak.to_bits() & (0x7ff_u64 << 52)).max(f64::MIN_POSITIVE);
        let anchor = lo / unit;
        let center = (anchor + v.iter().map(|x| x / unit - anchor).sum::<f64>() / v.len() as f64).clamp(anchor, hi / unit);
        let sd = (v.iter().map(|x| (x / unit - center).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
        Self { unit, center, sd, lo, hi }
    }

    fn z(self, x: f64) -> f64 {
        (x / (self.unit + TAIL * x.abs()) - self.center) / self.sd
    }

    fn restore(self, z: f64) -> f64 {
        self.unit * (self.center + self.sd * z).clamp(self.lo / self.unit, self.hi / self.unit)
    }
}

#[derive(Clone, Copy)]
enum Shape {
    Linear,
    Bend { knot: f64, radius2: f64 },
    Level(f64),
    Product(usize, usize),
}

struct Feature {
    axis: usize,
    shape: Shape,
    offset: f64,
    scale: f64,
    values: Vec<f64>,
}

impl Feature {
    fn new(axis: usize, shape: Shape, mut values: Vec<f64>, n: usize, scale: f64) -> Self {
        let offset = mean(&values[..n]);
        for v in &mut values {
            *v = (*v - offset) * scale;
        }
        Self { axis, shape, offset, scale, values }
    }
}

struct Basis {
    axes: Vec<Scale>,
    features: Vec<Feature>,
    linear: usize,
    additive: usize,
}

fn relevance<'a>(groups: impl Iterator<Item = &'a [usize]>, v: &[f64], y: &[f64], spread: Option<f64>) -> f64 {
    let Some(spread) = spread else { return 1. };
    let slope = dot(y, v) / y.len() as f64;
    let mut first = 0.;
    let mut second = 0.;
    let mut count = 0;
    for group in groups {
        let mut a = 0.;
        let mut b = 0.;
        for &i in group {
            a += y[i] - slope * v[i];
            b += y[i] * y[i] - 1.;
        }
        first += a * a / group.len() as f64;
        second += b * b / group.len() as f64;
        count += 1;
    }
    let gain = first.max(second / spread.max(1e-8)) - (count - 1) as f64;
    1. + gain.max(0.)
}

impl Basis {
    fn build(x: &Mat, rows: &[usize], y: &[f64], family: Family) -> Self {
        let n = y.len();
        let mut basis = Self { axes: Vec::with_capacity(x.cols()), features: Vec::new(), linear: 0, additive: 0 };
        let mut candidates = Vec::new();
        let bins = ((n as f64).sqrt() as usize).next_power_of_two().clamp(4, 16);
        let screen = family != Family::Linear && x.cols() * (bins + 1) > MAIN;
        let spread = screen.then(|| y.iter().map(|t| (t * t - 1.).powi(2)).sum::<f64>() / n as f64);
        let mut order: Vec<_> = (0..n).collect();
        let mut raw = Vec::with_capacity(n);
        for j in 0..x.cols() {
            raw.clear();
            raw.extend(rows[..n].iter().map(|&r| x[(r, j)]));
            let axis = Scale::fit(&raw);
            basis.axes.push(axis);
            if axis.sd == 0. {
                continue;
            }
            let z: Vec<_> = rows.iter().map(|&r| axis.z(x[(r, j)])).collect();
            let column = basis.features.len();
            basis.features.push(Feature::new(j, Shape::Linear, z, n, 1.));
            if family == Family::Linear {
                continue;
            }
            order.sort_unstable_by(|&a, &b| raw[a].total_cmp(&raw[b]));
            let levels = order.chunk_by(|&a, &b| raw[a] == raw[b]);
            let count = levels.clone().take(bins + 1).count();
            if count == 2 {
                continue;
            }

            let v = &basis.features[column].values[..n];
            if count <= bins {
                let weight = relevance(levels.clone(), v, y, spread);
                for group in levels.filter(|g| g.len() >= 2) {
                    candidates.push((weight, column, Shape::Level(raw[group[0]])));
                }
            } else {
                let weight = relevance(order.chunks(n.div_ceil(bins)), v, y, spread);
                let quantile = |i| axis.z(raw[order[i * (n - 1) / bins]]);
                let mut previous = f64::NEG_INFINITY;
                for i in 1..bins {
                    let knot = quantile(i);
                    if knot != previous {
                        previous = knot;
                        let radius2 = ((quantile(i + 1) - quantile(i - 1)) * 0.5).powi(2);
                        let priority = weight * (1 << i.trailing_zeros()) as f64;
                        candidates.push((priority, column, Shape::Bend { knot, radius2 }));
                    }
                }
            }
        }
        basis.linear = basis.features.len();
        let room = MAIN.saturating_sub(basis.linear);
        if candidates.len() > room {
            candidates.select_nth_unstable_by(room, |a, b| b.0.total_cmp(&a.0));
            candidates.truncate(room);
        }
        for (_, col, shape) in candidates {
            let f = &basis.features[col];
            let (values, scale) = match shape {
                Shape::Level(v) => (rows.iter().map(|&r| f64::from(x[(r, f.axis)] == v)).collect(), 1.),
                Shape::Bend { knot, radius2 } => {
                    let values = f.values.iter().map(|v| ((v + f.offset - knot).powi(2) + radius2).sqrt()).collect();
                    (values, 1. / ((bins - 1) as f64).sqrt())
                }
                _ => unreachable!(),
            };
            basis.features.push(Feature::new(f.axis, shape, values, n, scale));
        }
        basis.additive = basis.features.len();
        basis
    }

    fn products(&mut self, residual: &[f64], main: &Mat, gram: &Mat) {
        let n = residual.len();
        let mut scores = Vec::new();
        let mut work = Mat::from_fn(n, self.additive, |i, j| residual[i] * main[(i, j)]);
        let corr = main.t_matmul(&work);
        for (out, v) in work.as_mut_slice().iter_mut().zip(main.as_slice()) {
            *out = v * v;
        }
        let squares = work.gram();
        for (i, a) in self.features.iter().enumerate() {
            for (j, b) in self.features[..i].iter().enumerate() {
                if a.axis == b.axis {
                    continue;
                }
                let energy = squares[(i, j)] - n as f64 * gram[(i, j)].powi(2);
                if energy > 1e-10 * n as f64 {
                    let gain = corr[(i, j)].powi(2) / (energy + 0.001 * n as f64);
                    scores.push((gain, i, j, energy));
                }
            }
        }
        if scores.len() > PAIRS {
            scores.select_nth_unstable_by(PAIRS, |a, b| b.0.total_cmp(&a.0));
            scores.truncate(PAIRS);
        }
        for (_, i, j, energy) in scores {
            let values = self.features[i].values.iter().zip(&self.features[j].values).map(|(a, b)| a * b).collect();
            let scale = 0.5 / (energy / n as f64).sqrt().max(1.);
            self.features.push(Feature::new(i, Shape::Product(i, j), values, n, scale));
        }
    }

    fn design(&self, n: usize, start: usize) -> Mat {
        Mat::from_fn(n, self.features.len() - start, |r, j| self.features[start + j].values[r])
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Family {
    Mean,
    Linear,
    Additive,
    Tensor,
    Sparse,
}

#[derive(Clone, Copy)]
struct Setting {
    family: Family,
    ridge: f64,
}

fn regress(gram: &mut Mat, diagonal: &[f64], rhs: &[f64], ridge: f64, sparse: bool) -> Option<Vec<f64>> {
    for (i, &v) in diagonal.iter().enumerate() {
        gram[(i, i)] = v + ridge;
    }
    let mut beta = solve_pos(gram, rhs).ok()?;
    if sparse {
        for _ in 0..3 {
            for (i, &w) in beta.iter().enumerate() {
                gram[(i, i)] = diagonal[i] + ridge / (ridge * ridge + w * w);
            }
            beta = solve_pos(gram, rhs).ok()?;
        }
        for w in &mut beta {
            if w.abs() < ridge {
                *w = 0.;
            }
        }
    }
    Some(beta)
}

fn train(x: &Mat, y: &[f64], rows: &[usize], n: usize, settings: &[Setting], mut emit: impl FnMut(usize, Scale, &Basis, &[f64])) -> Option<()> {
    let mut target: Vec<_> = rows[..n].iter().map(|&r| y[r]).collect();
    let scale = Scale::fit(&target);
    if scale.sd > 0. {
        for v in &mut target {
            *v = scale.z(*v);
        }
    }
    let last = settings.last()?.family;
    let mut basis = if scale.sd == 0. || last == Family::Mean {
        Basis { axes: Vec::new(), features: Vec::new(), linear: 0, additive: 0 }
    } else {
        Basis::build(x, rows, &target, last)
    };
    if basis.linear == 0 {
        for i in 0..settings.len() {
            emit(i, scale, &basis, &[]);
        }
        return Some(());
    }
    let rhs = |f: &Feature| dot(&target, &f.values[..n]) / n as f64;
    let mut corr: Vec<_> = basis.features.iter().map(rhs).collect();
    let main = basis.design(n, 0);
    let mut gram = main.gram();
    for v in gram.as_mut_slice() {
        *v /= n as f64;
    }
    let mut diagonal: Vec<_> = (0..gram.rows()).map(|i| gram[(i, i)]).collect();
    if matches!(last, Family::Tensor | Family::Sparse) && basis.linear > 1 {
        let pilot = regress(&mut gram, &diagonal, &corr, 0.01, false)?;
        let mut residual = target.clone();
        for (f, &w) in basis.features.iter().zip(&pilot) {
            axpy(-w, &f.values[..n], &mut residual);
        }
        basis.products(&residual, &main, &gram);
        corr.extend(basis.features[basis.additive..].iter().map(rhs));
        let extra = basis.design(n, basis.additive);
        let cross = main.t_matmul(&extra);
        let products = extra.gram();
        let m = basis.additive;
        let p = basis.features.len();
        gram = Mat::from_fn(p, p, |i, j| match (i < m, j < m) {
            (true, true) => gram[(i, j)],
            (false, true) => cross[(j, i - m)] / n as f64,
            (true, false) => cross[(i, j - m)] / n as f64,
            (false, false) => products[(i - m, j - m)] / n as f64,
        });
        diagonal.extend((m..p).map(|i| gram[(i, i)]));
    }
    let mut prefix = Mat::zeros(0, 0);
    for (i, &Setting { family, ridge }) in settings.iter().enumerate() {
        let p = match family {
            Family::Mean => {
                emit(i, scale, &basis, &[]);
                continue;
            }
            Family::Linear => basis.linear,
            Family::Additive => basis.additive,
            _ => basis.features.len(),
        };
        let design = if p == gram.rows() {
            &mut gram
        } else {
            if prefix.rows() != p {
                prefix = Mat::from_fn(p, p, |i, j| gram[(i, j)]);
            }
            &mut prefix
        };
        let beta = regress(design, &diagonal[..p], &corr[..p], ridge, family == Family::Sparse)?;
        emit(i, scale, &basis, &beta);
    }
    Some(())
}

fn add(a: Expr, b: Expr) -> Expr {
    Expr::raw(Node::Add([a, b].into()))
}

fn mul(a: Expr, b: Expr) -> Expr {
    Expr::raw(Node::Mul([a, b].into()))
}

fn abs(a: Expr) -> Expr {
    Expr::raw(Node::Fun(Fun::Abs, a))
}

fn expression(target: Scale, basis: &Basis, beta: &[f64]) -> Expr {
    let c = Expr::float;
    if beta.iter().all(|&b| b == 0.) {
        return c(target.restore(0.));
    }
    let coordinates: Vec<_> = basis
        .axes
        .iter()
        .enumerate()
        .map(|(j, a)| {
            if a.sd == 0. {
                return Expr::zero();
            }
            let x = Expr::sym(j);
            let divisor = add(c(a.unit), mul(c(TAIL), abs(x.clone())));
            let u = mul(x, Expr::raw(Node::Pow(divisor, Expr::int(-1))));
            mul(add(u, c(-a.center)), c(1. / a.sd))
        })
        .collect();
    let m = basis.additive.min(beta.len());
    let mut main = Vec::with_capacity(m);
    let mut weights = Vec::with_capacity(m);
    let mut pairs = vec![Vec::new(); m];
    let mut intercept = 0.;
    for (f, &w) in basis.features.iter().zip(beta).take(m) {
        let raw = match f.shape {
            Shape::Linear => coordinates[f.axis].clone(),
            Shape::Bend { knot, radius2 } => {
                let shifted = add(coordinates[f.axis].clone(), c(-knot));
                let sq = Expr::raw(Node::Pow(shifted, Expr::int(2)));
                Expr::raw(Node::Pow(add(sq, c(radius2)), Expr::half()))
            }
            Shape::Level(v) => {
                let different = abs(Expr::raw(Node::Fun(Fun::Sign, add(Expr::sym(f.axis), c(-v)))));
                add(Expr::one(), -different)
            }
            Shape::Product(..) => unreachable!(),
        };
        main.push(raw);
        weights.push(w * f.scale);
        intercept -= w * f.scale * f.offset;
    }
    for (f, &w) in basis.features.iter().zip(beta).skip(m) {
        if w == 0. {
            continue;
        }
        let Shape::Product(i, j) = f.shape else { unreachable!() };
        let (a, b) = (&basis.features[i], &basis.features[j]);
        let weight = w * f.scale * a.scale * b.scale;
        weights[i] -= weight * b.offset;
        weights[j] -= weight * a.offset;
        intercept += weight * a.offset * b.offset - w * f.scale * f.offset;
        pairs[i].push(mul(main[j].clone(), c(weight)));
    }
    let mut terms = vec![c(intercept)];
    for ((x, w), mut factors) in main.into_iter().zip(weights).zip(pairs) {
        if factors.is_empty() {
            if w != 0. {
                terms.push(mul(x, c(w)));
            }
        } else {
            factors.push(c(w));
            terms.push(mul(x, Expr::raw(Node::Add(factors.into_boxed_slice()))));
        }
    }
    let z = Expr::raw(Node::Add(terms.into_boxed_slice()));
    let lo = target.z(target.lo);
    let hi = target.z(target.hi);
    let t = mul(add(z, c(-0.5 * (hi + lo))), c(2. / (hi - lo)));
    let mag = abs(t.clone());
    let twice_max = add(add(c(1.), mag.clone()), abs(add(mag, c(-1.))));
    let clipped = mul(mul(t, Expr::raw(Node::Pow(twice_max, Expr::int(-1)))), c(2.));
    let mid = 0.5 * (target.lo / target.unit + target.hi / target.unit);
    let radius = 0.5 * (target.hi / target.unit - target.lo / target.unit);
    let radius = if target.unit >= f64::MAX / 2. { radius.min(f64::MAX / target.unit - mid.abs()) * (1. - 4. * f64::EPSILON) } else { radius };
    mul(add(c(mid), mul(clipped, c(radius))), c(target.unit))
}

pub(super) fn fit(x: &Mat, y: &[f64]) -> Option<(Expr, Vec<f64>)> {
    let (n, d) = x.shape();
    if n < 24 || n != y.len() || !(1..=crate::blackbox::MAX_INPUTS).contains(&d) || !x.is_finite() || !all_finite(y) {
        return None;
    }
    let target = Scale::fit(y);
    if target.sd == 0. {
        return Some((Expr::float(y[0]), y.to_vec()));
    }
    let mut settings = vec![Setting { family: Family::Mean, ridge: 0. }];
    for family in [Family::Linear, Family::Additive, Family::Tensor, Family::Sparse] {
        if family != Family::Tensor || d > 1 {
            let path = if family == Family::Sparse { &RIDGES[SPARSE] } else { &RIDGES[..] };
            settings.extend(path.iter().map(|&ridge| Setting { family, ridge }));
        }
    }
    let mut loss = vec![0.; settings.len()];
    let mut predictions = vec![vec![0.; n]; settings.len()];
    let mut rows = Generator::new(7823).permutation(n);
    let mut pred = vec![0.; n.div_ceil(4)];
    for fold in 0..4 {
        let held = n / 4 + usize::from(fold < n % 4);
        let m = n - held;
        train(x, y, &rows, m, &settings, |i, scale, basis, beta| {
            let pred = &mut pred[..held];
            pred.fill(0.);
            for (f, &w) in basis.features.iter().zip(beta) {
                if w != 0. {
                    axpy(w, &f.values[m..], pred);
                }
            }
            for (&z, &r) in pred.iter().zip(&rows[m..]) {
                let p = scale.restore(z);
                predictions[i][r] = p;
                loss[i] += (p / target.unit - y[r] / target.unit).powi(2);
            }
        })?;
        rows.rotate_right(held);
    }
    let mut best = 0;
    for i in 1..loss.len() {
        if loss[i] < loss[best] && loss[i] < loss[0] * (1. - 4. / n as f64) {
            best = i;
        }
    }
    let mut law = None;
    train(x, y, &rows, n, &settings[best..=best], |_, target, basis, beta| {
        law = Some(expression(target, basis, beta));
    })?;
    Some((law?, predictions.swap_remove(best)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::{check::fvu, values};

    fn rmse(out: &[f64], y: &[f64]) -> f64 {
        (out.iter().zip(y).map(|(p, y)| (p - y).powi(2)).sum::<f64>() / y.len() as f64).sqrt()
    }

    #[test]
    fn nonlinear_interaction_under_covariate_shift() {
        let mut rng = Generator::new(84);
        let cols: Vec<_> = (0..17).map(|_| rng.permutation(320).iter().map(|&i| i as f64 / 160. - 1.).collect::<Vec<_>>()).collect();
        let panel = Mat::from_cols(&cols);
        let x = panel.slice_rows(0, 240);
        let shifted = Mat::from_fn(80, 17, |i, j| 1.05 * panel[(i + 240, j)] + 0.03);
        let signal = |r: &[f64]| (4. * r[0]).sin() * (3. * r[16]).cos();
        let y: Vec<_> = x.row_iter().enumerate().map(|(i, r)| signal(r) + 0.05 * (i as f64).sin()).collect();
        let truth: Vec<_> = shifted.row_iter().map(signal).collect();
        let (e, out) = fit(&x, &y).unwrap();
        assert!(fvu(&values(&e, &shifted), &truth).unwrap() < 0.15);
        assert!((0.02..0.25).contains(&rmse(&out, &y)));
    }

    #[test]
    fn duplicate_levels_and_extreme_units() {
        let x = Mat::from_fn(96, 3, |i, j| if j == 2 { 1. } else { (i % 4) as f64 * 1e-310 });
        let y: Vec<_> = (0..96).map(|i| [0.5, -1., 1., 0.2][i % 4] * f64::MAX).collect();
        let (e, _) = fit(&x, &y).unwrap();
        for (&a, b) in y.iter().zip(values(&e, &x)) {
            assert!((a / f64::MAX - b / f64::MAX).abs() < 1e-5);
        }
        for t in [-f64::MAX, f64::MAX] {
            assert!(e.eval_at(&[t, -t, 1.]).is_finite());
        }
    }

    #[test]
    fn constant_inputs_report_excluded_outlier_risk() {
        let mut y = [0.; 24];
        y[0] = 24.;
        let (e, out) = fit(&Mat::zeros(24, 1), &y).unwrap();
        assert_eq!(e.eval_at(&[0.]), 1.);
        let expected = ((24_f64.powi(2) + 18. * (24_f64 / 18.).powi(2)) / 24.).sqrt();
        assert!((rmse(&out, &y) - expected).abs() < 1e-12);
    }
}
