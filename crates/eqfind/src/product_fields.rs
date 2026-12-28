use std::f64::consts::{FRAC_PI_2, TAU};

use eqfind_core::check::{fvu, predict};
use eqfind_core::constants::constant;
use eqfind_core::linalg::{all_finite, allclose, dot, lstsq_gelsy, max_abs, mean, median};
use eqfind_core::{Columns, Expr, Mat};

fn number(x: f64, snap: bool) -> Expr {
    if snap { constant(x) } else { Expr::float(x) }
}

fn signed(cols: &Columns, y: &[f64], offset: f64, gain: f64, product: impl Fn(bool) -> Expr) -> Option<Expr> {
    let unit = median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>());
    for snap in [true, false] {
        let origin = if snap && offset.abs() < 1e-13 * unit { Expr::int(0) } else { number(offset, snap) };
        let law = origin + number(gain, snap) * product(snap);
        if let Some(pred) = predict(&law, cols)
            && allclose(&pred, y, 1e-10, 1e-12 * unit.min(1.))
            && fvu(&pred, y).is_some_and(|e| e <= 1e-22)
        {
            return Some(law);
        }
    }
    None
}

struct Field {
    axis: usize,
    values: Vec<f64>,
    op: fn(&Expr) -> Expr,
}

impl Field {
    fn expr(&self) -> Expr {
        (self.op)(&Expr::sym(self.axis))
    }
}

fn fields(cols: &Columns) -> Vec<Field> {
    type Op = (fn(f64) -> f64, fn(&Expr) -> Expr);
    let ops: [Op; 8] = [
        (|x| x, Expr::clone),
        (f64::sin, Expr::sin),
        (f64::cos, Expr::cos),
        (f64::tan, Expr::tan),
        (f64::tanh, Expr::tanh),
        (f64::exp, Expr::exp),
        (f64::ln, Expr::log),
        (f64::sqrt, Expr::sqrt),
    ];
    let mut out = Vec::new();
    for axis in 0..cols.dimension() {
        for (eval, op) in ops {
            let values: Vec<_> = cols.col(axis).iter().copied().map(eval).collect();
            if all_finite(&values) && values.iter().any(|&v| v != values[0]) {
                out.push(Field { axis, values, op });
            }
        }
    }
    out
}

#[derive(Clone, Copy)]
enum Op {
    Single,
    Product,
    Ratio,
    Sum,
    Difference,
}

#[derive(Clone, Copy)]
struct Term {
    left: u8,
    right: u8,
    op: Op,
    inverse: bool,
    mask: u8,
}

impl Term {
    fn value(self, fields: &[Field], i: usize) -> f64 {
        let a = fields[self.left as usize].values[i];
        let b = fields[self.right as usize].values[i];
        let t = match self.op {
            Op::Single => a,
            Op::Product => a * b,
            Op::Ratio => a / b,
            Op::Sum => a + b,
            Op::Difference => a - b,
        };
        if self.inverse { t.recip() } else { t }
    }

    fn expr(self, fields: &[Field]) -> Expr {
        let a = fields[self.left as usize].expr();
        let b = || fields[self.right as usize].expr();
        let t = match self.op {
            Op::Single => a,
            Op::Product => a * b(),
            Op::Ratio => a / b(),
            Op::Sum => a + b(),
            Op::Difference => a - b(),
        };
        if self.inverse { t.powi(-1) } else { t }
    }
}

fn terms(fields: &[Field]) -> Vec<Term> {
    let mut terms = Vec::with_capacity(2 * fields.len().pow(2));
    let mut push = |l: usize, r: usize, op| {
        let mask = (1 << fields[l].axis) | (1 << fields[r].axis);
        terms.push(Term { left: l as u8, right: r as u8, op, inverse: false, mask });
    };
    for l in 0..fields.len() {
        push(l, l, Op::Single);
        for r in 0..l {
            if fields[l].axis != fields[r].axis {
                for op in [Op::Product, Op::Ratio, Op::Sum, Op::Difference] {
                    push(l, r, op);
                }
            }
        }
    }
    terms
}

fn keys(fields: &[Field], terms: &[Term], i: usize, j: usize) -> Vec<(f64, Term)> {
    let mut keys = Vec::with_capacity(2 * terms.len());
    for &t in terms {
        let q = t.value(fields, i) / t.value(fields, j);
        if q.is_finite() && q.recip().is_finite() {
            keys.push((q, t));
            keys.push((q.recip(), Term { inverse: true, ..t }));
        }
    }
    keys.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    keys
}

fn affine(cols: &Columns, y: &[f64], order: &[usize], p: impl Fn(usize) -> f64, product: impl Fn(bool) -> Expr) -> Option<Expr> {
    let (lo, mid, hi) = (order[0], order[y.len() / 2], order[y.len() - 1]);
    let gain = (y[hi] - y[lo]) / (p(hi) - p(lo));
    let offset = y[mid] - gain * p(mid);
    if !(0..y.len()).all(|i| (gain * p(i) + offset - y[i]).abs() <= 1e-9 * (y[i].abs() + offset.abs())) {
        return None;
    }
    signed(cols, y, offset, gain, product)
}

fn join(cols: &Columns, fields: &[Field], terms: &[Term], y: &[f64], order: &[usize]) -> Option<Expr> {
    let n = y.len();
    let mid = order[n / 2];
    let mut closest = [(0.05, 0, 0); 2];
    for pair in order.windows(2) {
        let (mut i, mut j) = (pair[0], pair[1]);
        let side = usize::from(y[i] > y[mid]);
        if side == 1 {
            std::mem::swap(&mut i, &mut j);
        }
        let distance = (y[j] - y[mid]).abs();
        let gap = ((y[j] - y[i]).abs() + 1e-12 * y[i].abs().max(y[j].abs())) / distance;
        if y[i] != y[j] && gap < closest[side].0 {
            closest[side] = (gap, i, j);
        }
    }
    closest.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (gap, i, j) in closest {
        if i == j {
            continue;
        }
        let bank = keys(fields, terms, i, j);
        let mut budget = 32_768;
        'sweep: for (k, &(q, first)) in bank.iter().enumerate() {
            for &(r, second) in &bank[k + 1..] {
                if r - q > (gap + 1e-11) * q.abs() {
                    break;
                }
                if budget == 0 {
                    break 'sweep;
                }
                budget -= 1;
                if first.mask & second.mask != 0 {
                    continue;
                }
                let (l, r) = if q > 0. { (second, first) } else { (first, second) };
                let p = |row| l.value(fields, row) / r.value(fields, row);
                if let Some(law) = affine(cols, y, order, p, |_| l.expr(fields) / r.expr(fields)) {
                    return Some(law);
                }
            }
        }
    }
    None
}

fn weighted(cols: &Columns, fields: &[Field], terms: &[Term], y: &[f64], order: &[usize]) -> Option<Expr> {
    if cols.dimension() < 3 {
        return None;
    }
    let n = y.len();
    let rows = [order[0], order[n - 1], order[2], order[n - 3]];
    let mut chain = vec![(0., 0., u8::MAX); fields.len()];
    let mut budget = 4096;
    for &term in terms {
        if matches!(term.op, Op::Sum | Op::Difference) {
            continue;
        }
        for inverse in [false, true] {
            let p = Term { inverse, ..term };
            let clear = Term { inverse: !inverse, ..p };
            let mut anchors = rows.map(|r| (r, clear.value(fields, r)));
            for k in 1..4 {
                if anchors[k].1.abs() > anchors[0].1.abs() {
                    anchors.swap(0, k);
                }
            }
            let (lo, dl) = anchors[0];
            let contrast = |(r, d): (usize, f64)| d * (y[r] - y[lo]);
            for k in 2..4 {
                if contrast(anchors[k]).abs() > contrast(anchors[1]).abs() {
                    anchors.swap(1, k);
                }
            }
            let (hi, dh) = anchors[1];
            let weights = |(r, d)| {
                let w = contrast((r, d)) / contrast((hi, dh));
                (r, (d - w * dh) / dl, w)
            };
            let (i, a, b) = weights(anchors[2]);
            let (j, c, e) = weights(anchors[3]);
            let mut heads = [u8::MAX; 1281];
            for (k, f) in fields.iter().enumerate() {
                if p.mask & (1 << f.axis) != 0 {
                    continue;
                }
                let z = &f.values;
                let r = z[i] - (a * z[lo] + b * z[hi]);
                let s = z[j] - (c * z[lo] + e * z[hi]);
                let (slope, length) = if r.abs() > s.abs() { (s / r, r) } else { (3. + r / s, s) };
                if !slope.is_finite() {
                    continue;
                }
                let slot = (256.5 + 256. * slope) as usize;
                let mut prev = heads[slot];
                chain[k] = (slope, length, prev);
                heads[slot] = k as u8;
                while prev != u8::MAX {
                    let g = &fields[prev as usize];
                    let (other, scale, next) = chain[prev as usize];
                    prev = next;
                    if f.axis == g.axis || (slope - other).abs() > 1e-9 {
                        continue;
                    }
                    if budget == 0 {
                        return None;
                    }
                    budget -= 1;
                    let ratio = -length / scale;
                    let value = |row: usize| p.value(fields, row) * (z[row] + ratio * g.values[row]);
                    let expr = |snap| p.expr(fields) * (f.expr() + number(ratio, snap) * g.expr());
                    if let Some(law) = affine(cols, y, order, value, expr) {
                        return Some(law);
                    }
                }
            }
        }
    }
    None
}

#[derive(Clone, Copy)]
struct Wave {
    axis: usize,
    rate: f64,
    phase: f64,
    strength: f64,
}

impl Wave {
    fn expr(self, snap: bool) -> Expr {
        let quarter = (self.phase / FRAC_PI_2).round();
        let remainder = self.phase - quarter * FRAC_PI_2;
        let mut phase = number(self.rate, snap) * Expr::sym(self.axis);
        if !snap || remainder.abs() > 1e-12 {
            phase = phase + number(remainder, snap);
        }
        match (quarter as i64).rem_euclid(4) {
            0 => phase.cos(),
            1 => -phase.sin(),
            2 => -phase.cos(),
            _ => phase.sin(),
        }
    }
}

fn peaks(cols: &Columns, z: &[f64], skip: Option<usize>) -> Vec<Wave> {
    let n = z.len().min(128);
    let center = mean(&z[..n]);
    let z: Vec<_> = z[..n].iter().map(|t| t - center).collect();
    let energy = n as f64 * dot(&z, &z);
    let mut bins = vec![[0.; 2]; 12 * n];
    let mut out = Vec::new();
    for axis in 0..cols.dimension() {
        if Some(axis) == skip {
            continue;
        }
        let x = &cols.col(axis)[..n];
        let lo = x.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if hi == lo {
            continue;
        }
        let step = TAU / (3. * (hi - lo));
        let origin = (lo + hi) / 2.;
        bins.fill([0.; 2]);
        for (&v, &a) in x.iter().zip(&z) {
            let (s, c) = (step * (v - origin)).sin_cos();
            let (s2, c2) = (2. * s * c, c * c - s * s);
            let (s4, c4) = (2. * s2 * c2, c2 * c2 - s2 * s2);
            let mut re = [c, c2, c * c2 - s * s2, c4].map(|t| a * t);
            let mut im = [s, s2, c * s2 + s * c2, s4].map(|t| a * t);
            for block in bins.as_chunks_mut::<4>().0 {
                for k in 0..4 {
                    block[k][0] += re[k];
                    block[k][1] += im[k];
                    (re[k], im[k]) = (c4 * re[k] - s4 * im[k], s4 * re[k] + c4 * im[k]);
                }
            }
        }
        let mut best = 0.04 * energy;
        let mut peak = None;
        for (k, &[re, im]) in bins.iter().enumerate() {
            let score = re * re + im * im;
            if score > best {
                let rate = 0.5 * (k + 1) as f64 * step;
                let phase = -0.5 * im.atan2(re) - rate * origin;
                peak = Some(Wave { axis, rate, phase, strength: score / energy });
                best = score;
            }
        }
        out.extend(peak);
    }
    out.sort_by(|a, b| b.strength.total_cmp(&a.strength));
    out
}

fn refine(cols: &Columns, y: &[f64], bias: f64, d: &[f64], waves: &mut [Wave], carrier: impl Fn() -> Expr) -> Option<Expr> {
    let target: Vec<_> = y.iter().zip(d).map(|(v, w)| (v - bias) * w).collect();
    let energy = dot(&target, &target);
    let mut bound = 0.45 * energy;
    let mut design = Mat::zeros(y.len(), 2 + 2 * waves.len());
    for _ in 0..12 {
        for (i, &weight) in d.iter().enumerate() {
            let row = design.row_mut(i);
            row[0] = weight;
            let v = |w: Wave| {
                let x = cols.col(w.axis)[i];
                let (s, c) = (w.rate * x + w.phase).sin_cos();
                (x, -s, c)
            };
            let (x, df, f) = v(waves[0]);
            if waves.len() == 1 {
                row[1] = f * f;
                row[3] = 2. * df * f;
            } else {
                let (t, dg, g) = v(waves[1]);
                row[1] = f * g;
                row[3] = df * g;
                row[5] = f * dg;
                row[4] = t * row[5];
            }
            row[2] = x * row[3];
        }
        let fit = lstsq_gelsy(&design, &target, Some(1e-12)).ok()?;
        let (offset, gain) = (fit.x[0], fit.x[1]);
        let loss: f64 = design.row_iter().zip(&target).map(|(r, t)| (t - offset * r[0] - gain * r[1]).powi(2)).sum();
        if !(loss < bound) || fit.rank != design.cols() || gain == 0. {
            break;
        }
        if loss < 1e-23 * energy
            && let Some(law) = signed(cols, y, bias + offset, gain, |snap| {
                let f = waves[0].expr(snap);
                if waves.len() == 1 { f.powi(2) * carrier() } else { f * waves[1].expr(snap) }
            })
        {
            return Some(law);
        }
        bound = loss;
        for (wave, step) in waves.iter_mut().zip(fit.x[2..].as_chunks::<2>().0) {
            wave.rate += step[0] / gain;
            wave.phase += step[1] / gain;
        }
    }
    None
}

fn wave_pair(cols: &Columns, y: &[f64]) -> Option<Expr> {
    let center = mean(y);
    let energy: Vec<_> = y.iter().map(|v| (v - center).powi(2)).collect();
    if max_abs(&energy) > 12. * mean(&energy) {
        return None;
    }
    let rates = peaks(cols, &energy, None);
    if rates.len() < 2 {
        return None;
    }
    let d = vec![1.; y.len()];
    for (i, &f) in rates.iter().take(2).enumerate() {
        for &g in rates.iter().skip(i + 1).take(3) {
            if let Some(law) = refine(cols, y, center, &d, &mut [f, g], Expr::one) {
                return Some(law);
            }
        }
    }
    None
}

fn square(cols: &Columns, fields: &[Field], y: &[f64], order: &[usize]) -> Option<Expr> {
    let mut candidates = Vec::new();
    let mut z = vec![0.; y.len()];
    let clear = |v: f64, inverse: bool| if inverse { v } else { v.recip() };
    for field in fields {
        let sign = |i: usize| field.values[i].is_sign_negative();
        let start = sign(order[0]);
        let split = order.iter().position(|&i| sign(i) != start).unwrap_or(y.len());
        if order[split..].iter().any(|&i| sign(i) == start) {
            continue;
        }
        let mut biases = [y[order[0]], y[order[y.len() - 1]]];
        let mixed = split < order.len();
        if mixed {
            biases[0] = (y[order[split - 1]] + y[order[split]]) / 2.;
        }
        for &bias in &biases[..if mixed { 1 } else { 2 }] {
            for inverse in [false, true] {
                for ((t, &v), &x) in z.iter_mut().zip(y).zip(&field.values) {
                    *t = ((v - bias) * clear(x, inverse)).abs();
                }
                let m = mean(&z);
                let shape = (max_abs(&z) / m - 2.).abs() + (dot(&z, &z) / (m * m * y.len() as f64) - 1.5).abs();
                if shape < 0.8 {
                    candidates.push((if mixed { 0.5 * shape } else { shape }, field, inverse, bias));
                }
            }
        }
    }
    candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    for (_, field, inverse, bias) in candidates.into_iter().take(2) {
        let d: Vec<_> = field.values.iter().map(|&v| clear(v, inverse)).collect();
        for ((t, &v), &w) in z.iter_mut().zip(y).zip(&d) {
            *t = ((v - bias) * w).abs();
        }
        if let Some(&f) = peaks(cols, &z, Some(field.axis)).first()
            && f.strength > 0.15
            && let Some(law) = refine(cols, y, bias, &d, &mut [f], || if inverse { field.expr().powi(-1) } else { field.expr() })
        {
            return Some(law);
        }
    }
    None
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(2..=8).contains(&x.cols()) || y.len() != x.rows() || y.len() < 32 || !x.is_finite() || !all_finite(y) || y.iter().all(|&v| v == y[0]) {
        return None;
    }
    let mut order: Vec<_> = (0..y.len()).collect();
    order.sort_unstable_by(|&i, &j| y[i].total_cmp(&y[j]));
    let cols = Columns::new(x);
    let fields = fields(&cols);
    let terms = terms(&fields);
    join(&cols, &fields, &terms, y, &order)
        .or_else(|| wave_pair(&cols, y))
        .or_else(|| square(&cols, &fields, y, &order))
        .or_else(|| weighted(&cols, &fields, &terms, y, &order))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn transfer(law: &str, dims: usize, radius: f64, positive: Option<usize>) {
        let truth = parse(law).unwrap();
        let mut rng = Generator::new(319);
        let mut draw = |width: f64| {
            let axes: Vec<_> = (0..dims)
                .map(|j| {
                    let shift = j as f64 * 0.62 - 1.24;
                    let low = if positive == Some(j) { 0.13 } else { shift - width };
                    rng.uniform_vec(low, shift + width, 128)
                })
                .collect();
            Mat::from_fn(128, dims, |i, j| axes[j][i])
        };
        let x = draw(radius);
        let y = Columns::new(&x).eval(&truth);
        let test = draw(1.34 * radius);
        let target = Columns::new(&test).eval(&truth);
        let check = |x: &Mat, test: &Mat| {
            let found = propose(x, &y).unwrap_or_else(|| panic!("no law for {law}"));
            let pred = Columns::new(test).eval(&found);
            assert!(allclose(&pred, &target, 1e-10, 1e-12) && fvu(&pred, &target).is_some_and(|r| r < 1e-22), "{law}: {found}");
        };
        check(&x, &test);
        let reversed: Vec<_> = (0..dims).rev().collect();
        check(&x.select_cols(&reversed), &test.select_cols(&reversed));
    }

    #[test]
    fn products_ratios_and_signed_sums() {
        transfer("1.37-0.812*tan(x5)*log(x2)/(tanh(x1)*cos(x3))", 6, 23., Some(2));
        transfer("0.62+3.517*exp(-x4)*(cos(x0)+tan(x2))*tanh(x1)", 5, 37., None);
        transfer("-7.91+0.371*sin(x2)/(cos(x1)-tan(x0))", 3, 5., None);
        transfer("-0.524+tan(x5)*(0.613*log(x0)-3.841*cos(x2))/sin(x4)", 6, 17., Some(0));
        transfer("-31.92-0.382*exp(-x3)*(cos(x1)-0.427*tan(x4))*tanh(x0)", 5, 30., None);
    }

    #[test]
    fn independent_rates_and_phase_translations() {
        transfer("6.712+3.42*cos(7.135*x4+0.732)*sin(2.431*x2-0.48)", 6, 65., None);
        transfer("-0.431-0.67*cos(13.13*x1-1.6)*sin(0.253*x0+0.221)", 2, 17., None);
        transfer("0.412-0.93*cos(22.132*x2-0.512)**2/tan(x3)", 4, 11., None);
        transfer("-4.7+1.285*sin(15.234*x2-0.412)**2/sqrt(x1)", 4, 12., Some(1));
    }

    #[test]
    fn a_matching_energy_is_not_a_signed_law() {
        let mut rng = Generator::new(54);
        let data = rng.uniform_vec(-18., 18., 256);
        let x = Mat::from_fn(128, 2, |i, j| data[2 * i + j]);
        let mut y = Columns::new(&x).eval(&parse("cos(2.931*x0)*sin(4.127*x1)").unwrap());
        y[37] = -y[37];
        assert!(propose(&x, &y).is_none());
    }
}
