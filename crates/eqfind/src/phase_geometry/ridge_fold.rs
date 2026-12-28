use super::{Columns, Expr, Mat, PI, all_finite, finish, fit, max_abs, median};
use eqfind_core::Node;
use eqfind_linalg::inv;
use std::f64::consts::TAU;

fn envelope(y: &[f64]) -> Option<f64> {
    let peak = max_abs(y);
    if !peak.is_normal() {
        return None;
    }
    let mut tails = [0; 2];
    let mut center = 0;
    for &v in y {
        if v.abs() > 0.9 * peak {
            tails[usize::from(v > 0.)] += 1;
        } else if v.abs() < 0.25 * peak {
            center += 1;
        }
    }
    let n = y.len();
    (tails.iter().all(|&k| 16 * k > n && 3 * k < n) && 16 * center > n && 3 * center < n).then_some(peak)
}

#[derive(Clone, Copy)]
struct Projection {
    p: f64,
    q: f64,
    value: f64,
    angle: f64,
    angle_width: f64,
}

fn root(value: f64, gain: f64, degree: i32, k: usize) -> (f64, f64) {
    let z = if k.is_multiple_of(2) { value } else { -value } / gain;
    let a = PI * k as f64 + z.acos();
    let h = a.powf(1. / degree as f64);
    (h, h * z / (a * degree as f64 * gain * (1. - z * z).sqrt()))
}

struct Powered<'a> {
    x: &'a Mat,
    y: &'a [f64],
    axes: [usize; 3],
    degree: i32,
}

fn near(x: f64, n: i32) -> f64 {
    if n < 0 { (n..0).fold(x, |a, _| a.next_down()) } else { (0..n).fold(x, |a, _| a.next_up()) }
}

impl Powered<'_> {
    fn refine(&self, mut rate: f64, mut ratio: f64, gain: f64) -> Option<(f64, f64)> {
        let [u, v, w] = self.axes;
        let n = self.degree as f64;
        for _ in 0..4 {
            let (mut aa, mut ab, mut bb, mut ae, mut be) = (0., 0., 0., 0., 0.);
            let mut count = 0;
            for (r, &y) in self.x.row_iter().zip(self.y) {
                let t = ratio * r[v] + r[w];
                let phase = rate * r[u].powf(n) * t.powf(n);
                if !(1. ..1e11).contains(&phase.abs()) {
                    continue;
                }
                let (s, c) = phase.sin_cos();
                if s.abs() < 0.2 {
                    continue;
                }
                let e = (c - y * r[u] / gain) / (phase * s);
                if e.abs() > 1e-5 {
                    return None;
                }
                let b = n * r[v] / t;
                let weight = 1. / (1. + b * b);
                aa += weight;
                ab += weight * b;
                bb += weight * b * b;
                ae += weight * e;
                be += weight * b * e;
                count += 1;
            }
            let det = aa * bb - ab * ab;
            if count < 5 || det <= 1e-10 * aa * bb {
                return None;
            }
            rate += rate * ((ae * bb - be * ab) / det);
            ratio += (be * aa - ae * ab) / det;
        }
        Some((rate, ratio))
    }

    fn expression(&self, rate: f64, ratio: f64, gain: f64) -> Expr {
        let [u, v, w] = self.axes.map(Expr::sym);
        let mul = |left, right| Expr::raw(Node::Mul(Box::new([left, right])));
        let scale = |k, a| if k == 1. { a } else { mul(Expr::float(k), a) };
        let pow = |a| Expr::raw(Node::Pow(a, Expr::float(self.degree as f64)));
        let ridge = if ratio == -1. { w - v } else { w + scale(ratio, v) };
        let phase = mul(scale(rate, pow(u.clone())), pow(ridge));
        scale(gain, phase.cos()) / u
    }

    fn replay(&self, rate: f64, ratio: f64, gain: f64) -> Option<Expr> {
        let [u, v, w] = self.axes;
        let n = self.degree as f64;
        let formula = self.expression(rate, ratio, gain);
        let pred = Columns::new(self.x).eval(&formula);
        if !all_finite(&pred) {
            return None;
        }
        let mut mismatches = 0;
        for (r, (&p, &y)) in self.x.row_iter().zip(pred.iter().zip(self.y)) {
            let tol = 2e-12 * (y.abs() + (gain / r[u]).abs());
            if (p - y).abs() <= tol {
                continue;
            }
            mismatches += 1;
            let a = r[u].powf(n);
            let b = (r[w] + ratio * r[v]).powf(n);
            let fits = |x: f64, z: f64| (gain * (rate * x * z).cos() / r[u] - y).abs() <= tol;
            if mismatches * 50 > self.y.len() || !(fits(a.next_up(), b) || fits(a.next_down(), b) || fits(a, b.next_up()) || fits(a, b.next_down())) {
                return None;
            }
        }
        Some(formula)
    }

    fn identify(&self, a: f64, b: f64, gain: f64) -> Option<Expr> {
        let (rate, ratio) = self.refine(b.abs().powi(self.degree), a / b, gain)?;
        let [u, v, w] = self.axes;
        let n = self.degree as f64;
        let mut rows: Vec<_> = self.x.row_iter().zip(self.y).map(|(r, &y)| (r[u].powf(n), r[v], r[w], y * r[u])).collect();
        let size = |&(x, v, w, _): &(f64, f64, f64, f64)| (x * (ratio * v + w).powi(self.degree)).abs();
        rows.select_nth_unstable_by(24, |l, r| size(r).total_cmp(&size(l)));
        let mut best = f64::INFINITY;
        let mut params = (rate, ratio);
        for j in -12..=12 {
            let r = near(ratio, j);
            let basis: [_; 24] = std::array::from_fn(|i| {
                let (x, v, w, y) = rows[i];
                (x, (r * v + w).powf(n), y)
            });
            for k in -16..=16 {
                let g = near(rate, k);
                let mut loss = 0.;
                for &(x, z, y) in &basis {
                    let err = ((g * x * z).cos() - y / gain).abs();
                    loss += err.min(1e-6);
                    if loss >= best {
                        break;
                    }
                }
                if loss < best {
                    best = loss;
                    params = (g, r);
                }
            }
        }
        let (g, r) = params;
        let gains: Vec<_> = rows
            .iter()
            .filter_map(|&(x, v, w, y)| {
                let c = (g * x * (r * v + w).powf(n)).cos();
                (c.abs() > 0.5).then(|| y / c)
            })
            .collect();
        if gains.len() < rows.len() / 4 {
            return None;
        }
        let m = median(&gains);
        finish(self.x, self.y, max_abs(self.y), |number| {
            let [u, v, w] = self.axes.map(Expr::sym);
            let phase = number(g) * u.clone().powi(self.degree as i64) * (w + number(r) * v).powi(self.degree as i64);
            number(m) * phase.cos() / u
        })
        .or_else(|| self.replay(g, r, m))
    }
}

struct RootSheet<'a> {
    model: Powered<'a>,
    anchor: [f64; 2],
    inverse: [[f64; 2]; 2],
    checks: Vec<Projection>,
    width: f64,
    peak: f64,
}

impl RootSheet<'_> {
    fn solve(&self, indices: [usize; 2], sign: f64, row: Projection, branch: f64, turn: f64) -> Option<Expr> {
        let n = self.model.degree;
        let mut gain = 1.;
        let mut roots = [0.; 2];
        for _ in 0..6 {
            let (a, da) = root(self.anchor[0], gain, n, indices[0]);
            let (b, db) = root(self.anchor[1], gain, n, indices[1]);
            roots = [a, sign * b];
            let h = a * row.p + sign * b * row.q;
            let dh = da * row.p + sign * db * row.q;
            let phase = h.abs().powi(n);
            let z = row.value / gain;
            let step = (phase - TAU * turn - branch * z.acos()) / (n as f64 * phase / h * dh - branch * z / (gain * (1. - z * z).sqrt()));
            if step.abs() < 1e-14 {
                break;
            }
            gain -= step;
            if !(1. - 1e-10..=1. + 1.1 * self.width).contains(&gain) {
                return None;
            }
        }
        for c in &self.checks {
            let phase = (roots[0] * c.p + roots[1] * c.q).powi(n);
            if (gain * phase.cos() - c.value).abs() > 1e-7 + 2e-10 * phase.abs() {
                return None;
            }
        }
        let [mut a, mut b] = self.inverse.map(|[p, q]| roots[0] * p + roots[1] * q);
        let mut model = Powered { ..self.model };
        if a.abs() > b.abs() {
            std::mem::swap(&mut a, &mut b);
            model.axes.swap(1, 2);
        }
        model.identify(a, b, gain * self.peak).or_else(|| {
            model.axes.swap(1, 2);
            model.identify(b, a, gain * self.peak)
        })
    }

    fn search(&self, limit: usize, work: usize) -> Option<Expr> {
        let n = self.model.degree;
        let layers = self.anchor.map(|v| (0..limit).map(|k| root(v, 1., n, k)).collect::<Vec<_>>());
        for (i, &(a, da)) in layers[0].iter().enumerate() {
            for (j, &(b, db)) in layers[1].iter().take(work / (i + 1)).enumerate() {
                'signs: for sign in [1., -1.] {
                    let mut width = 0.5;
                    let mut best = None;
                    let mut supported = 0;
                    for &row in &self.checks {
                        let h = a * row.p + sign * b * row.q;
                        let dh = da * row.p + sign * db * row.q;
                        let u = h.abs();
                        let slope = u.powi(n - 1);
                        let phase = slope * u;
                        let uncertainty = self.width * n as f64 * slope * dh.abs() + row.angle_width + 1e-11 * (1. + phase);
                        if uncertainty > 0.5 {
                            continue;
                        }
                        let turn = (phase / TAU).round();
                        let offset = phase - TAU * turn;
                        let gap = (offset.abs() - row.angle).abs();
                        if gap > 1.5 * uncertainty {
                            continue 'signs;
                        }
                        supported += 1;
                        if uncertainty < width {
                            width = uncertainty;
                            best = Some((row, offset.signum(), turn));
                        }
                    }
                    if supported >= 2
                        && let Some((row, branch, turn)) = best
                        && let Some(law) = self.solve([i, j], sign, row, branch, turn)
                    {
                        return Some(law);
                    }
                }
            }
        }
        None
    }
}

fn unit(x: &Mat, j: usize) -> f64 {
    x.col_iter(j).map(f64::abs).fold(0., f64::max).recip()
}

fn products(x: &Mat, y: &[f64], axes: [usize; 3], values: &[f64], peak: f64) -> Option<Expr> {
    let [u, v, w] = axes;
    let point = |i| {
        let r = x.row(i);
        [r[u] * r[v], r[u] * r[w]]
    };
    let [sv, sw] = [v, w].map(|j| unit(x, j));
    let size = |[a, b]: [f64; 2]| (sv * a).powi(2) + (sw * b).powi(2);
    let mut order: Vec<_> = (0..y.len()).filter(|&i| values[i].abs() < 0.999 * peak).collect();
    order.sort_unstable_by(|&i, &j| size(point(i)).total_cmp(&size(point(j))));
    let i = *order.first()?;
    let [a, b] = point(i);
    let j = order.iter().copied().skip(1).find(|&j| {
        let [c, d] = point(j);
        ((a * d - b * c) * sv * sw).powi(2) > 0.01 * size([a, b]) * size([c, d])
    })?;
    let [c, d] = point(j);
    let det = a * d - b * c;
    let inverse = [[d / det, -b / det], [-c / det, a / det]];
    let width = (16. / (y.len() as f64).powi(2)).min(5e-4);
    for peak in [peak, -peak] {
        let anchor = [values[i] / peak, values[j] / peak];
        let checks = order
            .iter()
            .copied()
            .filter(|&k| k != i && k != j)
            .take(12)
            .map(|k| {
                let [s, t] = point(k);
                let value = values[k] / peak;
                Projection { p: (d * s - c * t) / det, q: (a * t - b * s) / det, value, angle: value.acos(), angle_width: width / (1. - value * value).sqrt() }
            })
            .collect();
        let mut sheet = RootSheet { model: Powered { x, y, axes, degree: 2 }, anchor, inverse, checks, width, peak };
        for (limit, work) in [(8, 24), (512, 8192)] {
            for n in 2..=6 {
                sheet.model.degree = n;
                if let Some(law) = sheet.search(limit, work) {
                    return Some(law);
                }
            }
        }
    }
    None
}

struct Square<'a> {
    x: &'a Mat,
    y: &'a [f64],
    axes: [usize; 3],
    units: [f64; 3],
    peak: f64,
    sin: f64,
    cos: f64,
}

impl Square<'_> {
    fn coordinates(&self, i: usize) -> [f64; 4] {
        let [u, v, w] = std::array::from_fn(|j| self.x.row(i)[self.axes[j]] * self.units[j]);
        [u, v, self.cos * v + self.sin * w, self.cos * w - self.sin * v]
    }

    fn polish(&self, order: &[usize], mut p: [f64; 5]) -> Option<Expr> {
        let residual = |i, [a, b, g, h, m]: [f64; 5]| {
            let [u, v, s, t] = self.coordinates(i);
            let z = s + h * t;
            let (sin, cos) = (a * u + b * v + g * z * z).sin_cos();
            let f = -m * sin;
            (self.y[i] - m * cos, [f * u, f * v, f * z * z, 2. * f * g * z * t, cos])
        };
        p = fit(16, 5, p, |j, p| residual(order[j], p))?;
        if order.iter().take(24).any(|&i| residual(i, p).0.abs() > self.peak * 1e-5) {
            return None;
        }
        let [a, b, g, h, m] = fit(self.y.len(), 5, p, residual)?;
        let [du, dv, dw] = self.units;
        let s = (self.cos - h * self.sin) * dv;
        let t = (self.sin + h * self.cos) * dw;
        let r = if s.abs() > t.abs() { s } else { t };
        finish(self.x, self.y, self.peak, |number| {
            let [u, v, w] = self.axes.map(Expr::sym);
            let ridge = number(s / r) * v.clone() + number(t / r) * w;
            number(m) * (number(a * du) * u + number(b * dv) * v + number(g * r * r) * ridge.powi(2)).cos()
        })
    }

    fn sector(&self, width: f64, linear: f64, curved: f64) -> Option<Expr> {
        let bounds = |i| {
            let [u, v, s, t] = self.coordinates(i);
            let l = linear * (u.abs() + v.abs());
            (-l, l + curved * (s.abs() + width * t.abs()).powi(2))
        };
        let mut order: Vec<_> = (0..self.y.len()).collect();
        let span = |i| {
            let (lo, hi) = bounds(i);
            if self.y[i].abs() > 0.97 * self.peak { f64::INFINITY } else { hi - lo }
        };
        order.select_nth_unstable_by(24, |&i, &j| span(i).total_cmp(&span(j)));
        order[..24].sort_unstable_by(|&i, &j| span(i).total_cmp(&span(j)));
        let mut basis = Mat::zeros(4, 4);
        let mut last = [0.; 4];
        for (i, &k) in order[..4].iter().enumerate() {
            let [u, v, s, t] = self.coordinates(k);
            basis.row_mut(i).copy_from_slice(&[u, v, s * s, 2. * s * t]);
            last[i] = t * t;
        }
        let inverse = inv(&basis).ok()?;
        let z: [_; 4] = std::array::from_fn(|j| (0..4).map(|i| inverse[(j, i)] * last[i]).sum::<f64>());
        let checks: [_; 4] = std::array::from_fn(|j| self.coordinates(order[j + 4]));
        let cap = curved * width * width;
        let allowed = [linear, linear, curved, curved * width];
        let limit: [_; 4] = std::array::from_fn(|j| allowed[j] + z[j].abs() * cap + 0.01);
        for m in [self.peak, -self.peak] {
            let mut lifts: [Vec<[f64; 4]>; 4] = std::array::from_fn(|_| Vec::new());
            let mut work = 1;
            for (j, list) in lifts.iter_mut().enumerate() {
                let i = order[j];
                let (lo, hi) = bounds(i);
                if hi - lo > 200. {
                    return None;
                }
                let angle = (self.y[i] / m).acos();
                for a in [angle, -angle] {
                    let mut l = a + TAU * ((lo - a) / TAU).ceil();
                    while l <= hi {
                        list.push(std::array::from_fn(|i| inverse[(i, j)] * l));
                        l += TAU;
                    }
                }
                work *= list.len();
            }
            if work > 350_000 {
                continue;
            }
            let add = |a: [f64; 4], b: [f64; 4]| std::array::from_fn(|i| a[i] + b[i]);
            let [l0, l1, l2, l3] = &lifts;
            let pairs = l0.iter().flat_map(|&p| l1.iter().map(move |&q| add(p, q)));
            let triples = pairs.flat_map(|p| l2.iter().map(move |&q| add(p, q)));
            for three in triples {
                for &fourth in l3 {
                    let [a, b, g, f] = add(three, fourth);
                    if f.abs() > limit[3] || a.abs() > limit[0] || b.abs() > limit[1] || g.abs() > limit[2] {
                        continue;
                    }
                    let c = f * z[2] - g * z[3];
                    let disc = g * g - 4. * f * c;
                    if disc < 0. {
                        continue;
                    }
                    let q = 0.5 * (g + disc.sqrt().copysign(g));
                    for h in [f / q, q / c] {
                        if !(h.abs() <= width + 0.001) {
                            continue;
                        }
                        let rate = g / (1. + z[2] * h * h);
                        let d = rate * h * h;
                        let a = a - z[0] * d;
                        let b = b - z[1] * d;
                        if !(0. ..=curved * 1.01).contains(&rate) || a.abs().max(b.abs()) > linear * 1.01 {
                            continue;
                        }
                        if checks.iter().enumerate().any(|(j, &[u, v, s, t])| {
                            let phase = a * u + b * v + rate * (s + h * t).powi(2);
                            (m * phase.cos() - self.y[order[j + 4]]).abs() > 0.02 * self.peak
                        }) {
                            continue;
                        }
                        if let Some(law) = self.polish(&order, [a, b, rate, h, m]) {
                            return Some(law);
                        }
                    }
                }
            }
        }
        None
    }
}

fn squares(x: &Mat, y: &[f64], peak: f64, support: [usize; 3]) -> Option<Expr> {
    let units = support.map(|j| unit(x, j));
    if !all_finite(&units) {
        return None;
    }
    let width = (PI / 16.).tan();
    for i in 0..3 {
        for k in 0..8 {
            let (sin, cos) = (k as f64 * PI / 8.).sin_cos();
            let j = (i + 1) % 3;
            let h = (i + 2) % 3;
            for axes in [[i, j, h], [i, h, j]] {
                let model = Square { x, y, axes: axes.map(|j| support[j]), units: axes.map(|j| units[j]), peak, sin, cos };
                if let Some(law) = model.sector(width, 9. * TAU, 180. * TAU) {
                    return Some(law);
                }
            }
        }
    }
    None
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(3..=5).contains(&x.cols()) || y.len() < 64 || !all_finite(y) || !all_finite(x.as_slice()) {
        return None;
    }
    let mut values = vec![0.; y.len()];
    for u in 0..x.cols() {
        for ((z, x), y) in values.iter_mut().zip(x.col_iter(u)).zip(y) {
            *z = x * y;
        }
        if let Some(peak) = envelope(&values) {
            for i in 1..x.cols() {
                for j in i + 1..x.cols() {
                    let axes = [u, (u + i) % x.cols(), (u + j) % x.cols()];
                    if let Some(law) = products(x, y, axes, &values, peak) {
                        return Some(law);
                    }
                }
            }
        }
    }
    let peak = envelope(y)?;
    for a in 0..x.cols() {
        for b in a + 1..x.cols() {
            for c in b + 1..x.cols() {
                if let Some(law) = squares(x, y, peak, [a, b, c]) {
                    return Some(law);
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::check::fvu;
    use eqfind_npyrand::Generator;

    fn transfer(widths: [f64; 3], law: impl Fn(&[f64]) -> f64) {
        let draw = |seed, scale: f64| {
            let mut rng = Generator::new(seed);
            let mut values = rng.uniform_vec(-scale, scale, 3 * 384);
            for (v, width) in values.iter_mut().zip(widths.into_iter().cycle()) {
                *v *= width;
            }
            Mat::from_vec(384, 3, values)
        };
        let x = draw(731, 1.);
        let mut y: Vec<_> = x.row_iter().map(&law).collect();
        let expr = propose(&x, &y).expect("no ridge found");
        let fresh = draw(293, 1.4);
        let truth: Vec<_> = fresh.row_iter().map(&law).collect();
        let error = fvu(&Columns::new(&fresh).eval(&expr), &truth).unwrap();
        assert!(error < 1e-18, "{expr}, FVU {error}");
        y[211] = -y[211];
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn unrelated_columns_leave_a_projective_ridge() {
        let draw = |seed| Mat::from_vec(400, 4, Generator::new(seed).uniform_vec(-5., 5., 1600));
        let law = |x: &[f64]| -0.91 * (0.7 * x[3] - 2.5 * x[1] + 1.4 * (x[2] + 0.38 * x[1]).powi(2)).cos();
        let x = draw(369);
        let fit = propose(&x, &x.row_iter().map(law).collect::<Vec<_>>()).unwrap();
        let test = draw(542);
        assert!(fvu(&Columns::new(&test).eval(&fit), &test.row_iter().map(law).collect::<Vec<_>>()).unwrap() < 1e-16);
    }

    #[test]
    fn tilted_negative_square_with_transposed_linear_roles() {
        transfer([8., 0.8, 80.], |x| -1.74 * (0.135 * x[2] - 2.7 * x[0] - 3.1 * (10. * x[1] - 0.8 * x[0]).powi(2)).cos());
    }

    #[test]
    fn signed_gain_and_many_windings() {
        transfer([6.; 3], |x| -2.37 * (8523.49 * x[1].powf(5.) * (x[0] - 0.42 * x[2]).powf(5.)).cos() / x[1]);
    }

    #[test]
    fn even_product_power_has_independent_root_signs() {
        transfer([3.5; 3], |x| 1.56 * (2.43 * x[2].powi(4) * (x[1] + 0.71 * x[0]).powi(4)).cos() / x[2]);
    }
}
