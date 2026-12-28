use std::borrow::Cow;
use std::f64::consts::FRAC_PI_2;
use std::sync::LazyLock;

use eqfind_certify::replay;
use eqfind_core::check::{fvu, predict};
use eqfind_core::linalg::{axpy, dot, max_abs, mean, norm};
use eqfind_core::{Columns, Expr, Formula, Fun, Mat, Node};
use eqfind_npyrand::Generator;
use eqfind_npz::Npz;
use eqfind_recursive::factor::product_fit;
use eqfind_refine::refine_to_match;

use crate::imitation::matched;
use crate::{polish, symbolic};

const HIDDEN: usize = 48;
const DRAWS: usize = 128;
const TERMS: usize = 3;
const WIDTH: usize = 4;

pub(super) struct Network<const N: usize, const K: usize> {
    w: Vec<f64>,
    b: [f64; HIDDEN],
    v: Vec<f64>,
    c: [f64; K],
}

fn weights(npz: &Npz, key: &str, expected: &[usize]) -> Vec<f64> {
    let (shape, data) = npz.f64(key).expect("embedded block parameters");
    assert_eq!(shape, expected, "incompatible block parameter {key}");
    data
}

// Share one vectorizable row loop across policies instead of unrolling it for each input width.
#[inline(never)]
fn accumulate_hidden(x: &[f64], rows: &[[f64; HIDDEN]], h: &mut [f64; HIDDEN]) {
    for (&value, row) in x.iter().zip(rows) {
        axpy(value, row, h);
    }
}

impl<const N: usize, const K: usize> Network<N, K> {
    pub(super) fn load(npz: &Npz, name: &str) -> Self {
        let get = |suffix: &str, shape: &[usize]| weights(npz, &format!("{name}_{suffix}"), shape);
        Self { w: get("w", &[N, HIDDEN]), b: get("b", &[HIDDEN]).try_into().unwrap(), v: get("v", &[HIDDEN, K]), c: get("c", &[K]).try_into().unwrap() }
    }

    pub(super) fn probabilities(&self, x: &[f64; N]) -> [f64; K] {
        let mut h = self.b;
        accumulate_hidden(x, self.w.as_chunks::<HIDDEN>().0, &mut h);
        let mut logits = self.c;
        for (&value, row) in h.iter().zip(self.v.as_chunks::<K>().0) {
            if value > 0. {
                axpy(value, row, &mut logits);
            }
        }
        let top = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mass = logits.map(|v| (v - top).exp());
        let total: f64 = mass.iter().sum();
        mass.map(|p| p / total)
    }
}

struct Policy {
    axis: Network<54, 7>,
    pair: Network<33, 5>,
    rates: Vec<f64>,
    shifts: Vec<f64>,
    ratios: Vec<f64>,
}

static POLICY: LazyLock<Policy> = LazyLock::new(|| {
    let npz = Npz::from_bytes(include_bytes!("../blocks.npz")).expect("embedded block policy");
    Policy {
        axis: Network::load(&npz, "axis"),
        pair: Network::load(&npz, "pair"),
        rates: weights(&npz, "rates", &[8]),
        shifts: weights(&npz, "shifts", &[6]),
        ratios: weights(&npz, "ratios", &[10]),
    }
});

fn project(a: &mut [f64], basis: &[Vec<f64>]) -> bool {
    let center = mean(a);
    for t in a.iter_mut() {
        *t -= center;
    }
    for q in basis {
        axpy(-dot(q, a), q, a);
    }
    let length = norm(a);
    if !(length.is_finite() && length > 1e-12) {
        a.fill(0.);
        return false;
    }
    for t in a {
        *t /= length;
    }
    true
}

struct Axis {
    expr: Expr,
    peak: f64,
    center: f64,
    radius: f64,
    scaled: Vec<f64>,
}

impl Axis {
    fn new(expr: Expr, x: &[f64]) -> Option<Self> {
        let lo = x.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let peak = hi.abs().max(lo.abs());
        let radius = hi * 0.5 - lo * 0.5;
        if radius <= 1e-12 * peak || !radius.recip().is_finite() {
            return None;
        }
        Some(Self { expr, peak, center: hi * 0.5 + lo * 0.5, radius, scaled: x.iter().map(|t| t / peak).collect() })
    }

    fn probes(&self, x: &[f64], basis: &[Vec<f64>]) -> Mat {
        let mut bank = Mat::zeros(54, x.len());
        for (i, &v) in x.iter().enumerate() {
            let u = self.scaled[i];
            let t = (v - self.center) / self.radius;
            bank[(0, i)] = u * u;
            bank[(1, i)] = u * u * u;
            for k in 1..=16 {
                let (s, c) = (k as f64 * FRAC_PI_2 * t).sin_cos();
                bank[(2 * k, i)] = s;
                bank[(2 * k + 1, i)] = c;
            }
            for (j, &rate) in POLICY.rates.iter().enumerate() {
                bank[(34 + j, i)] = (rate * t).exp();
            }
            for (j, &shift) in POLICY.shifts.iter().enumerate() {
                let arg = (t + shift).abs();
                bank[(42 + j, i)] = arg.sqrt();
                bank[(48 + j, i)] = arg.ln();
            }
        }
        for k in 0..bank.rows() {
            project(bank.row_mut(k), basis);
        }
        bank
    }

    fn pair(&self, other: &Self, basis: &[Vec<f64>]) -> Mat {
        let mut bank = Mat::zeros(31, self.scaled.len());
        for (i, (&x, &z)) in self.scaled.iter().zip(&other.scaled).enumerate() {
            bank[(0, i)] = x * z;
            for (j, &c) in POLICY.ratios.iter().enumerate() {
                bank[(1 + j, i)] = (x * x + c * z).sqrt();
                bank[(11 + j, i)] = (x + c * z).sqrt();
                bank[(21 + j, i)] = (x * x + c * z * z).sqrt();
            }
        }
        for k in 0..bank.rows() {
            project(bank.row_mut(k), basis);
        }
        bank
    }

    fn term(&self, other: Option<&Self>, k: usize) -> Option<Expr> {
        let x = self.expr.clone();
        if let Some(other) = other {
            let z = other.expr.clone();
            if k == 0 {
                return Some(x * z);
            }
            let (a, u) = if (11..21).contains(&k) { (x, self.peak) } else { (x.powi(2), self.peak * self.peak) };
            let (b, v) = if k < 21 { (z, other.peak) } else { (z.powi(2), other.peak * other.peak) };
            let c = POLICY.ratios[(k - 1) % 10] * (u / v);
            return (c.is_finite() && c != 0.).then(|| (a + Expr::float(c) * b).sqrt());
        }
        match k {
            0 => Some(x.powi(2)),
            1 => Some(x.powi(3)),
            2..34 => {
                let rate = (k / 2) as f64 * FRAC_PI_2 / self.radius;
                let phase = -rate * self.center;
                let fun = if k.is_multiple_of(2) { Fun::Sin } else { Fun::Cos };
                phase.is_finite().then(|| Expr::raw(Node::Fun(fun, Expr::float(rate) * x + Expr::float(phase))))
            }
            34..42 => {
                let rate = POLICY.rates[k - 34] / self.radius;
                (rate.abs() * self.peak < 600.).then(|| Expr::raw(Node::Fun(Fun::Exp, Expr::float(rate) * x)))
            }
            _ => {
                let shift = POLICY.shifts[(k - 42) % 6];
                let offset = shift * self.radius - self.center;
                if !offset.is_finite() {
                    return None;
                }
                let arg = x + Expr::float(offset);
                let arg = if shift < 0. { -arg } else { arg };
                Some(if k < 48 { arg.sqrt() } else { arg.log() })
            }
        }
    }
}

fn composites(cols: &Columns, active: &[usize], residual: &[f64]) -> Vec<(Axis, Vec<f64>)> {
    let mut order: Vec<_> = (0..residual.len()).collect();
    let mut roughness = |v: &[f64]| {
        order.sort_unstable_by(|&a, &b| v[a].total_cmp(&v[b]).then(a.cmp(&b)));
        order.windows(2).map(|p| (residual[p[0]] - residual[p[1]]).powi(2)).sum::<f64>()
    };
    let baseline = active.iter().map(|&i| roughness(cols.col(i))).fold(1.6, f64::min);
    let mut values = vec![0.; residual.len()];
    let mut leaders = Vec::new();
    for (pos, &i) in active.iter().enumerate() {
        for &j in &active[pos + 1..] {
            for op in 0..5 {
                for ((v, &a), &b) in values.iter_mut().zip(cols.col(i)).zip(cols.col(j)) {
                    *v = match op {
                        0 => a + b,
                        1 => a - b,
                        2 => a * b,
                        3 => a / b,
                        _ => b / a,
                    };
                }
                if values.iter().any(|v| !v.is_finite()) {
                    continue;
                }
                let loss = roughness(&values);
                if loss >= baseline {
                    continue;
                }
                let at = leaders.partition_point(|(value, _)| *value <= loss);
                if at >= WIDTH {
                    continue;
                }
                let (x, z) = (Expr::sym(i), Expr::sym(j));
                let expr = match op {
                    0 => x + z,
                    1 => x - z,
                    2 => x * z,
                    3 => x / z,
                    _ => z / x,
                };
                if let Some(axis) = Axis::new(expr, &values) {
                    leaders.insert(at, (loss, (axis, values.clone())));
                    leaders.truncate(WIDTH);
                }
            }
        }
    }
    leaders.into_iter().map(|(_, pair)| pair).collect()
}

fn power_block(panel: &Mat, target: &[f64]) -> Option<Expr> {
    if panel.as_slice().contains(&0.) {
        return None;
    }
    let mut independent = Vec::new();
    let mut reduced = Cow::Borrowed(panel);
    for j in 0..panel.cols() {
        let mut logs: Vec<_> = panel.col_iter(j).map(|v| v.abs().ln()).collect();
        if project(&mut logs, &independent) {
            independent.push(logs);
        } else {
            for i in 0..panel.rows() {
                reduced.to_mut()[(i, j)] = 1.;
            }
        }
    }
    let mut indices = Vec::with_capacity(target.len());
    let mut transformed = Vec::with_capacity(target.len());
    for carrier in (0..panel.cols()).map(Some).chain([None]) {
        for link in [Fun::Exp, Fun::Log, Fun::Sin, Fun::Cos] {
            indices.clear();
            transformed.clear();
            for (i, &v) in target.iter().enumerate() {
                let ratio = carrier.map_or(v, |j| v / panel[(i, j)]);
                let value = match link {
                    Fun::Exp => ratio.ln(),
                    Fun::Log => ratio.exp(),
                    Fun::Sin => ratio.asin(),
                    Fun::Cos => ratio.acos(),
                    _ => unreachable!(),
                };
                if value.is_finite() && value.abs() > 1e-6 {
                    indices.push(i);
                    transformed.push(value);
                }
            }
            if indices.len() < 2 * panel.cols() + 4 {
                continue;
            }
            let sample;
            let inputs = if indices.len() == target.len() {
                reduced.as_ref()
            } else {
                sample = reduced.select_rows(&indices);
                &sample
            };
            let mut answer = None;
            product_fit(inputs, &transformed, &[], &mut |inner| {
                let term = Expr::raw(Node::Fun(link, inner));
                let model = if let Some(j) = carrier { Expr::sym(j) * term } else { term };
                if matched(&model, "blocks:product", panel, target).is_some() {
                    answer = Some(model);
                }
                answer.is_some()
            });
            if answer.is_some() {
                return answer;
            }
        }
    }
    None
}

struct Choice {
    score: f64,
    axis: usize,
    other: Option<usize>,
    probe: usize,
}

fn rank(axes: &[Axis], singles: &[Mat], pairs: &[(usize, usize, Mat)], residual: &[f64]) -> Vec<Choice> {
    let mut choices = Vec::new();
    let mut offer = |axis, other, profile: &[f64], edges: &[usize], probabilities: &[f64]| {
        for (range, &prob) in edges.windows(2).zip(&probabilities[1..]) {
            let probe = (range[0]..range[1]).max_by(|&a, &b| profile[a].total_cmp(&profile[b])).unwrap();
            let alignment = profile[probe];
            if alignment > 0.18 {
                choices.push(Choice { score: alignment * (0.25 + prob), axis, other, probe });
            }
        }
    };
    let mut squares = Vec::with_capacity(axes.len());
    for (i, bank) in singles.iter().enumerate() {
        let x = std::array::from_fn(|k| dot(bank.row(k), residual).abs());
        squares.push(x[0]);
        offer(i, None, &x, &[0, 1, 2, 34, 42, 48, 54], &POLICY.axis.probabilities(&x));
    }
    for &(i, j, ref bank) in pairs {
        let x = std::array::from_fn(|k| match k {
            31 => squares[i],
            32 => squares[j],
            _ => dot(bank.row(k), residual).abs(),
        });
        offer(i, Some(j), &x, &[0, 1, 11, 21, 31], &POLICY.pair.probabilities(&x));
    }
    choices.sort_by(|a, b| b.score.total_cmp(&a.score));
    choices
}

fn supported(expr: &Expr, cols: &Columns) -> bool {
    expr.add_args().iter().filter(|term| !term.is_constant()).all(|term| {
        let Some(mut v) = predict(term, cols) else { return false };
        let peak = max_abs(&v);
        if peak == 0. {
            return false;
        }
        let center = mean(&v) / peak;
        for t in &mut v {
            *t = *t / peak - center;
        }
        max_abs(&v).powi(2) < 0.99 * (1. - 1. / v.len() as f64) * dot(&v, &v)
    })
}

fn support(n: usize) -> Vec<usize> {
    Generator::new(9143).choice(n, DRAWS.min(n - n / 5), false)
}

pub(super) fn sample(x: &Mat, y: &[f64]) -> (Mat, Vec<f64>) {
    let train = support(y.len());
    let panel = x.select_rows(&train);
    let target: Vec<_> = train.iter().map(|&i| y[i]).collect();
    (panel, target)
}

pub(super) fn calibration_rows(n: usize) -> Vec<usize> {
    let mut ids = support(n);
    let limit = (n - n.div_ceil(5)).min(512).max(ids.len());
    let mut seen = vec![false; n];
    for &i in &ids {
        seen[i] = true;
    }
    ids.extend((0..n).filter(|&i| !seen[i]).take(limit - ids.len()));
    ids
}

pub(super) fn calibration(x: &Mat, y: &[f64]) -> (Mat, Vec<f64>) {
    let ids = calibration_rows(y.len());
    (x.select_rows(&ids), ids.iter().map(|&i| y[i]).collect())
}

pub(super) fn product(x: &Mat, y: &[f64], panel: &Mat, target: &[f64]) -> Option<Formula> {
    let expr = power_block(panel, target)?;
    matched(&expr, "blocks:product", x, y).filter(|_| replay(&expr, x, y, Some(24)) <= 1e-8)
}

pub(super) fn learned(x: &Mat, y: &[f64], panel: &Mat, target: &[f64]) -> Option<Formula> {
    if !crate::ordinary_unit(y) {
        return None;
    }
    let cols = Columns::new(panel);
    let mut basis = Vec::new();
    let mut axes = Vec::new();
    let mut active = Vec::new();
    for i in 0..x.cols() {
        if let Some(axis) = Axis::new(Expr::sym(i), cols.col(i)) {
            let mut q = axis.scaled.clone();
            if project(&mut q, &basis) {
                active.push(i);
                axes.push(axis);
                basis.push(q);
            }
        }
    }
    let unit = max_abs(target);
    let mut residual: Vec<_> = target.iter().map(|v| v / unit).collect();
    if axes.is_empty() || target.len() / 3 < axes.len() + 2 || !project(&mut residual, &basis) {
        return None;
    }
    let mut singles: Vec<_> = axes.iter().zip(&active).map(|(a, &i)| a.probes(cols.col(i), &basis)).collect();
    let mut pairs = Vec::new();
    for (i, a) in axes.iter().enumerate() {
        for (j, b) in axes.iter().enumerate() {
            if i != j {
                pairs.push((i, j, a.pair(b, &basis)));
            }
        }
    }
    let mut current = Expr::sum(axes.iter().map(|a| a.expr.clone()));
    for (axis, values) in composites(&cols, &active, &residual) {
        singles.push(axis.probes(&values, &basis));
        axes.push(axis);
    }
    let mut loss = 1.;
    for _ in 0..TERMS {
        let mut best = None;
        let mut tried = Vec::with_capacity(WIDTH);
        for choice in rank(&axes, &singles, &pairs, &residual) {
            let Some(term) = axes[choice.axis].term(choice.other.map(|j| &axes[j]), choice.probe) else { continue };
            if tried.contains(&term) {
                continue;
            }
            let candidate = &current + &term;
            tried.push(term);
            let fitted = refine_to_match(&candidate, panel, target, eqfind_refine::MAX_NFEV).unwrap_or(candidate);
            if let Some(pred) = predict(&fitted, &cols)
                && let Some(error) = fvu(&pred, target)
                && error < loss
            {
                if error <= 1e-22 && matched(&fitted, "blocks", panel, target).is_some() {
                    let compact = polish::prune(&fitted, panel, target);
                    let frozen = symbolic(&compact, "blocks", panel, target).map_or(compact, |model| model.expression);
                    if supported(&frozen, &cols) {
                        let model = matched(&frozen, "blocks", x, y)?;
                        return (fvu(&eqfind_core::values(&frozen, x), y)? <= 1e-22 && replay(&frozen, x, y, Some(24)) <= 1e-8).then_some(model);
                    }
                    return None;
                }
                loss = error;
                best = Some((fitted, pred));
            }
            if tried.len() == WIDTH {
                break;
            }
        }
        let (fitted, pred) = best?;
        current = fitted;
        for ((r, a), b) in residual.iter_mut().zip(target).zip(pred) {
            *r = (a - b) / unit;
        }
        if !project(&mut residual, &basis) {
            break;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;

    fn recover(x: &Mat, y: &[f64]) -> Option<Formula> {
        if x.rows() < 24 || x.rows() != y.len() || !(1..=10).contains(&x.cols()) || !x.is_finite() || !y.iter().all(|v| v.is_finite()) {
            return None;
        }
        let (panel, target) = sample(x, y);
        product(x, y, &panel, &target).or_else(|| learned(x, y, &panel, &target))
    }

    fn panel(seed: u64) -> Mat {
        let mut x = Mat::from_vec(120, 4, Generator::new(seed).uniform_vec(-2.5, 2.5, 480));
        for i in 0..x.rows() {
            x[(i, 1)] = x[(i, 1)].abs() + 0.1;
            x[(i, 3)] = 2. * x[(i, 2)];
        }
        x
    }

    #[test]
    fn inner_parameters_between_grid_points_with_an_aliased_input() {
        let x = panel(14);
        let train = Columns::new(&x);
        let test = Columns::new(&panel(57));
        for law in ["3*sin(2.74*x0)+5*x2", "1.3*exp(-0.83*x2)-2.4*x1+0.4", "2.3*sqrt(x0**2+1.81*x1)-0.25*x2", "1.8*sin(4.23*x0+0.37)-0.7*exp(1.17*x2)+x1"] {
            let truth = parse(law).unwrap();
            let model = recover(&x, &train.eval(&truth)).unwrap_or_else(|| panic!("no law: {law}"));
            let error = fvu(&test.eval(&model.expression), &test.eval(&truth)).unwrap();
            assert!(error < 1e-14, "{law}: {} gave {error}", model.expression);
        }
    }

    #[test]
    fn nonlinear_terms_can_act_on_composite_inputs() {
        let x = panel(24);
        let test = Columns::new(&panel(72));
        for law in ["2.1*sin(3.41*x0*x2+0.3)+x1", "x1*exp(-0.21*x0**2*x2**2/x1)"] {
            let truth = parse(law).unwrap();
            let model = recover(&x, &Columns::new(&x).eval(&truth)).unwrap_or_else(|| panic!("no law: {law}"));
            assert!(fvu(&test.eval(&model.expression), &test.eval(&truth)).unwrap() < 1e-14);
        }
    }

    #[test]
    fn normalization_preserves_the_carrier_of_a_small_exponential() {
        let truth = parse("x0*exp(-2.31*x1*x2)").unwrap();
        let draw = |seed| Mat::from_vec(80, 3, Generator::new(seed).uniform_vec(9., 11., 240));
        let x = draw(5);
        let y = Columns::new(&x).eval(&truth);
        let law = crate::fit(&x, &y).unwrap();
        let test = Columns::new(&draw(17));
        assert!(fvu(&test.eval(&law.expression), &test.eval(&truth)).unwrap() < 1e-16);
    }

    #[test]
    fn a_contradictory_observation_vetoes_an_otherwise_exact_wave() {
        let x = panel(67);
        let mut y = Columns::new(&x).eval(&parse("sin(3.2*x0)+2*x1").unwrap());
        assert!(recover(&x, &y).is_some());
        y[0] += 0.25;
        assert!(recover(&x, &y).is_none());
    }
}
