use super::{Expr, Mat, PI, finish, median, solve};

#[derive(Clone, Copy)]
struct Pair(usize, usize);

impl Pair {
    fn at(self, x: &[f64]) -> (f64, f64) {
        let get = |i| x.get(i).copied().unwrap_or(1.);
        (get(self.0), get(self.1))
    }

    fn expr(self, d: usize, a: f64, b: f64, num: fn(f64) -> Expr) -> Expr {
        let term = |i, c| if i == d { num(c) } else { num(c) * Expr::sym(i) };
        term(self.0, a) + term(self.1, b)
    }
}

const PROBES: usize = 16;
const MAX_MISSES: usize = 4;
const TOLERANCE: f64 = 0.18;

struct Probe<'a> {
    row: &'a [f64],
    target: f64,
    center: f64,
    radius: f64,
}

impl<'a> Probe<'a> {
    fn new(row: &'a [f64], target: f64, peak: f64) -> Self {
        let z = target / peak;
        let lo = (z - TOLERANCE).max(-1.).asin();
        let hi = (z + TOLERANCE).min(1.).asin();
        Self { row, target, center: (lo + hi) / 2., radius: (hi - lo) / 2. }
    }

    fn missed(&self, theta: f64, peak: f64) -> bool {
        // Fold to asin(sin(theta)) and compare against the precomputed interval.
        let t = theta + PI / 2.;
        let angle = (t - 2. * PI * (t / (2. * PI)).round()).abs() - PI / 2.;
        let margin = (angle - self.center).abs() - self.radius;
        // Reduction loses O(eps * |theta|); asin can amplify a one-ulp error to
        // O(sqrt(eps)) at the extrema. Keep the direct test throughout that band.
        let uncertainty = 16. * (theta.abs() * f64::EPSILON + f64::EPSILON.sqrt());
        if margin.abs() > uncertainty { margin > 0. } else { (peak * theta.sin() - self.target).abs() > TOLERANCE * peak }
    }
}

struct Sheets<'a> {
    x: &'a Mat,
    y: &'a [f64],
    peak: f64,
    scale: f64,
    probes: [Probe<'a>; PROBES],
}

#[derive(Clone, Copy)]
struct Phase {
    top: Pair,
    bottom: Pair,
    r: f64,
    a: f64,
    b: f64,
}

impl Phase {
    fn value(self, row: &[f64]) -> f64 {
        let (p, q) = self.top.at(row);
        let (s, t) = self.bottom.at(row);
        (p + self.r * q).powi(2) / (self.a * s + self.b * t)
    }
}

impl Sheets<'_> {
    fn recover(&self, mut phase: Phase) -> Option<Expr> {
        let n = self.y.len();
        // Even a rejected phase needs at least MAX_MISSES + 1 probes.
        let miss = |p: &Probe<'_>| p.missed(phase.value(p.row), self.peak);
        let (first, rest) = self.probes.split_at(MAX_MISSES + 1);
        let mut misses = first.iter().map(|p| miss(p) as usize).sum::<usize>();
        if misses > MAX_MISSES {
            return None;
        }
        for p in rest {
            if miss(p) {
                misses += 1;
                if misses > MAX_MISSES {
                    return None;
                }
            }
        }

        let mut err: Vec<_> = self.x.row_iter().map(|x| phase.value(x).abs()).collect();
        let typical = median(&err);
        if !typical.is_normal() {
            return None;
        }
        let mut jac = Mat::zeros(n, 4);
        let mut amp = self.peak;
        for _ in 0..7 {
            for (i, e) in err.iter_mut().enumerate() {
                let x = self.x.row(i);
                let (p, q) = phase.top.at(x);
                let (s, t) = phase.bottom.at(x);
                let z = p + phase.r * q;
                let den = phase.a * s + phase.b * t;
                let theta = z * z / den;
                let (sin, cos) = theta.sin_cos();
                let w = 1. / (1. + (theta / typical).powi(2));
                let g = w * amp * cos / den;
                *e = w * (self.y[i] - amp * sin);
                jac.row_mut(i).copy_from_slice(&[w * sin, 2. * g * z * q, -g * theta * s, -g * theta * t]);
            }
            let step = solve(&mut jac, &err)?;
            amp += step[0];
            phase.r += step[1];
            phase.a += step[2];
            phase.b += step[3];
            if err.iter().all(|e| e.abs() <= 1e-12 * self.peak) {
                break;
            }
        }
        let rr = phase.r * phase.r;
        if rr.is_normal() && [phase.a, phase.b].iter().any(|a| (a.abs() - rr).abs() <= 16. * f64::EPSILON * rr) {
            phase.top = Pair(phase.top.1, phase.top.0);
            phase.r = phase.r.recip();
            phase.a /= rr;
            phase.b /= rr;
        }
        let render = |gain: f64| {
            let root = gain.sqrt();
            finish(self.x, self.y, self.scale, |num| {
                let l = phase.top.expr(self.x.cols(), root, root * phase.r, num);
                let d = phase.bottom.expr(self.x.cols(), gain * phase.a, gain * phase.b, num);
                num(amp) * (l.powi(2) / d).sin()
            })
        };
        let gain = self.gauge(phase, amp);
        if let Some(law) = render(gain) {
            return Some(law);
        }
        [phase.a.abs(), phase.b.abs(), rr].into_iter().filter(|x| x.is_normal()).find_map(|x| render(x.recip()))
    }

    fn gauge(&self, phase: Phase, amp: f64) -> f64 {
        let worst = |gain: f64| {
            let root = gain.sqrt();
            let mut max = (0., 0);
            for (i, &y) in self.y.iter().enumerate() {
                let row = self.x.row(i);
                let (p, q) = phase.top.at(row);
                let (s, t) = phase.bottom.at(row);
                let theta = (root * p + (root * phase.r) * q).powi(2) / ((gain * phase.a) * s + (gain * phase.b) * t);
                let err = (amp * theta.sin() - y).abs();
                if err > max.0 {
                    max = (err, i);
                }
            }
            max
        };
        let (mut error, i) = worst(1.);
        let row = self.x.row(i);
        let (s, t) = phase.bottom.at(row);
        let (a, b) = (phase.a * s, phase.b * t);
        let theta = phase.value(row);
        let condition = (a.abs() + b.abs()) / (a + b).abs();
        if error <= 1e-11 * self.peak || error > 8. * f64::EPSILON * self.peak * theta.abs() * condition {
            return 1.;
        }
        let (sin, cos) = theta.sin_cos();
        let (p, q) = phase.top.at(row);
        let den = (p + phase.r * q).powi(2) / (theta + (self.y[i] / amp - sin) / cos);
        if !den.is_normal() {
            return 1.;
        }
        let mut best = 1.;
        for odd in (1..256).step_by(2) {
            let g = odd as f64 / den.abs();
            let g = g * 2f64.powi(-(g.log2().floor() as i32));
            let candidate = worst(g).0;
            if candidate < error {
                best = g;
                error = candidate;
            }
        }
        best
    }

    fn triple(&self, top: Pair, bottom: Pair, rows: [(usize, f64); 3]) -> Option<Expr> {
        let rhs = rows.map(|(i, phi)| {
            let (s, t) = bottom.at(self.x.row(i));
            (phi * s, phi * t)
        });
        let det = |i: usize, j: usize| rhs[i].0 * rhs[j].1 - rhs[i].1 * rhs[j].0;
        let h = [det(1, 2), det(2, 0), det(0, 1)];
        let mut pivot = 0;
        let mut aa = 0.;
        let mut ab = 0.;
        let mut bb = 0.;
        let lhs = rows.map(|(i, _)| top.at(self.x.row(i)));
        for (k, &(p, q)) in lhs.iter().enumerate() {
            if h[k].abs() > h[pivot].abs() {
                pivot = k;
            }
            aa += h[k] * p * p;
            ab += h[k] * p * q;
            bb += h[k] * q * q;
        }
        let disc = ab * ab - aa * bb;
        if disc < 0. || h[pivot] == 0. {
            return None;
        }
        let root = -ab - disc.sqrt().copysign(ab);
        let i = (pivot + 1) % 3;
        let j = (pivot + 2) % 3;
        for (u, v) in [(root, aa), (bb, root)] {
            if u == 0. && v == 0. {
                continue;
            }
            let swap = u.abs() < v.abs();
            let (top, r) = if swap { (Pair(top.1, top.0), u / v) } else { (top, v / u) };
            let square = |(p, q): (f64, f64)| if swap { (q + r * p).powi(2) } else { (p + r * q).powi(2) };
            let (f, g) = (square(lhs[i]), square(lhs[j]));
            let a = (f * rhs[j].1 - g * rhs[i].1) / h[pivot];
            let b = (g * rhs[i].0 - f * rhs[j].0) / h[pivot];
            if let Some(law) = self.recover(Phase { top, bottom, r, a, b }) {
                return Some(law);
            }
        }
        None
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if !(1..=8).contains(&x.cols()) || y.len() < 48 {
        return None;
    }
    let hi = y.iter().copied().fold(0., f64::max);
    let lo = -y.iter().copied().fold(0., f64::min);
    let peak = hi.max(lo);
    if !peak.is_normal() || hi.min(lo) < 0.9 * peak || y.iter().filter(|v| v.abs() > 0.95 * peak).count() * 12 < y.len() {
        return None;
    }
    let scale = median(&y.iter().map(|v| v.abs()).collect::<Vec<_>>());
    if !scale.is_normal() {
        return None;
    }
    let probes = std::array::from_fn(|k| {
        let i = k * y.len() / PROBES;
        Probe::new(x.row(i), y[i], peak)
    });
    let sheets = Sheets { x, y, peak, scale, probes };
    let principal: Vec<_> = y
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| {
            let phi = (v / peak).asin();
            (phi != 0. && phi.abs() < PI / 3.).then_some((i, phi))
        })
        .collect();
    let pairs = (0..x.cols()).flat_map(|i| (i + 1..=x.cols()).map(move |j| Pair(i, j)));
    let mut order = Vec::with_capacity(principal.len());
    for top in pairs.clone() {
        order.clear();
        for &(i, phi) in &principal {
            let (p, q) = top.at(x.row(i));
            if p != 0. || q != 0. {
                order.push((p / q, (i, phi)));
            }
        }
        if order.len() < 3 {
            continue;
        }
        order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let n = order.len();
        let mut seeds: Vec<_> = (0..n).collect();
        let key = |i: usize| order[i].1.1.abs().min(order[(i + 1) % n].1.1.abs());
        seeds.sort_unstable_by(|&a, &b| key(a).total_cmp(&key(b)));
        for gap in 1..=5.min(n - 2) {
            let count = if gap == 1 { n } else { n.min(48) };
            for &i in &seeds[..count] {
                for third in [(i + 1 + gap) % n, (i + n - gap) % n].into_iter().take(if gap == 1 { 1 } else { 2 }) {
                    let rows = [order[i].1, order[(i + 1) % n].1, order[third].1];
                    for bottom in pairs.clone() {
                        if let Some(law) = sheets.triple(top, bottom, rows) {
                            return Some(law);
                        }
                    }
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::phase_geometry::{Columns, fvu, predict};
    use eqfind_npyrand::Generator;

    fn transfer(d: usize, wave: fn(&[f64]) -> f64) {
        let draw = |seed, width: f64| Mat::from_vec(360, d, Generator::new(seed).uniform_vec(-width, width, d * 360));
        let x = draw(751, 6.9);
        let mut y: Vec<_> = x.row_iter().map(wave).collect();
        let law = propose(&x, &y).unwrap();
        let test = draw(5012, 11.4);
        let actual = predict(&law, &Columns::new(&test)).unwrap();
        let expected: Vec<_> = test.row_iter().map(wave).collect();
        assert!(fvu(&actual, &expected).unwrap() < 1e-17, "{law}");
        y[161] *= -1.;
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn disjoint_forms_with_many_turns_and_a_nuisance_axis() {
        transfer(5, |x| -2.37 * ((5.21 * x[4] + 1.83 * x[1]).powi(2) / (0.32 * x[3] - 0.83 * x[0])).sin());
    }

    #[test]
    fn translated_and_shared_coordinates() {
        transfer(3, |x| 0.61 * ((x[2] - 2.53 * x[0]).powi(2) / (0.54 - 0.82 * x[2])).sin());
        transfer(3, |x| -3.2 * ((0.81 - 1.72 * x[1]).powi(2) / (x[2] + 0.18 * x[1])).sin());
    }
}
