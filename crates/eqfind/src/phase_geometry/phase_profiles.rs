use super::{Atom, Expr, Mat, finish, max_abs, median, solve};
use std::f64::consts::{LN_2, TAU};

#[derive(Clone, Copy)]
enum Link {
    Odd,
    Log(f64),
}

struct Profile {
    link: Link,
    envelope: Option<usize>,
    peak: f64,
    slope: f64,
}

struct Point {
    index: usize,
    sign: f64,
    gap: f64,
    angle: f64,
    u: f64,
    v: f64,
}

fn profile(x: &Mat, y: &[f64], envelope: Option<usize>, link: Link, points: &mut Vec<Point>) -> Option<Profile> {
    points.clear();
    let mut peak = f64::NEG_INFINITY;
    for (index, &target) in y.iter().enumerate() {
        let weight = envelope.map_or(1., |i| x[(index, i)]);
        if weight == 0. && target == 0. {
            continue;
        }
        let z = target / weight;
        if !z.is_finite() {
            return None;
        }
        let (sign, value) = match link {
            Link::Odd if z == 0. => continue,
            Link::Odd => (z.signum(), z.abs().ln()),
            Link::Log(direction) => (1., direction * z),
        };
        peak = peak.max(value);
        points.push(Point { index, sign, gap: value, angle: 0., u: 0., v: 0. });
    }
    let n = points.len() as f64;
    if n < 80. {
        return None;
    }
    let slope = points.iter().map(|p| peak - p.gap).sum::<f64>() / (n * LN_2);
    if !slope.is_normal() {
        return None;
    }
    let span = match link {
        Link::Odd => 0.5,
        Link::Log(_) => 0.25,
    };
    let mut bins = [0; 32];
    for p in points {
        p.gap = peak - p.gap;
        p.angle = (p.sign * (-p.gap / slope).exp()).acos() / TAU;
        let bin = (p.angle * bins.len() as f64 / span) as usize;
        bins[bin.min(bins.len() - 1)] += 1;
    }
    let mut count = 0;
    for (i, &bin) in bins.iter().enumerate() {
        count += bin;
        if (count as f64 - n * (i + 1) as f64 / bins.len() as f64).abs() > 1.8 * n.sqrt() {
            return None;
        }
    }
    Some(Profile { link, envelope, peak, slope })
}

#[derive(Clone, Copy)]
struct Fit {
    sine: bool,
    a: f64,
    b: f64,
    gain: f64,
    slope: f64,
}

impl Fit {
    fn refine(mut self, points: &[Point]) -> Option<Self> {
        let mut jac = Mat::zeros(points.len(), 4);
        let mut rhs = vec![0.; points.len()];
        let mut best = f64::INFINITY;
        let mut fit = self;
        for _ in 0..12 {
            for (i, p) in points.iter().enumerate() {
                let (s, c) = (self.a * p.u + self.b * p.v).sin_cos();
                let (wave, dw) = if self.sine { (s, c) } else { (c, -s) };
                let gap = p.gap / self.slope;
                let z = p.sign * (-gap).exp();
                let d = self.gain * dw;
                rhs[i] = z - self.gain * wave;
                jac.row_mut(i).copy_from_slice(&[d * p.u, d * p.v, wave, -z * gap / self.slope]);
            }
            let err = max_abs(&rhs);
            if err >= best {
                break;
            }
            best = err;
            fit = self;
            if err < 2e-14 {
                break;
            }
            let step = solve(&mut jac, &rhs)?;
            self.a += step[0];
            self.b += step[1];
            self.gain += step[2];
            self.slope += step[3];
            if self.slope <= 0. {
                return None;
            }
        }
        (best < 1e-8).then_some(fit)
    }

    fn law(self, profile: &Profile, [u, v]: [Atom; 2], num: fn(f64) -> Expr) -> Expr {
        let phase = num(self.a) * u.expr() + num(self.b) * v.expr();
        let wave = if self.sine { phase.sin() } else { phase.cos() };
        let peak = profile.peak + self.slope * self.gain.abs().ln();
        let inner = match profile.link {
            Link::Odd => num(self.gain.signum() * peak.exp()) * wave.powi(self.slope.round() as i64),
            Link::Log(direction) => num(direction * peak) + num(direction * self.slope) * (num(self.gain.signum()) * wave).log(),
        };
        match profile.envelope {
            Some(i) => Expr::sym(i) * inner,
            None => inner,
        }
    }
}

const PATCH: usize = 12;
const WINDS: i32 = u128::BITS as i32 / 2;
const BINS: usize = 32;

fn fraction(t: f64) -> f64 {
    t - t.floor()
}

fn bucket(t: f64) -> usize {
    (fraction(t) * BINS as f64) as usize % BINS
}

struct Witness {
    alpha: f64,
    beta: f64,
    angle: f64,
    turns: [u128; BINS],
}

impl Witness {
    fn new(alpha: f64, beta: f64, angle: f64) -> Self {
        let mut turns = [0; BINS];
        for k in -WINDS..WINDS {
            let i = bucket(beta * k as f64);
            turns[i] |= 1 << (k + WINDS);
        }
        let turns = std::array::from_fn(|i| turns[(i + BINS - 1) % BINS] | turns[i] | turns[(i + 1) % BINS]);
        Self { alpha, beta, angle, turns }
    }

    fn compatible(&self, p: f64, q: f64, offset: f64) -> u128 {
        let center = offset - self.alpha * p - self.beta * q;
        self.turns[bucket(center + self.angle)] | self.turns[bucket(center - self.angle)]
    }
}

fn det(a: &Point, b: &Point) -> f64 {
    a.u * b.v - b.u * a.v
}

fn lift(points: &[Point], slope: f64, check: impl Fn(Fit) -> Option<Expr>) -> Option<Expr> {
    let mut area = 0_f64;
    let mut pivots = (0, 0);
    for (i, a) in points.iter().enumerate() {
        for (j, b) in points[..i].iter().enumerate() {
            let d = det(a, b);
            if d.abs() > area.abs() {
                area = d;
                pivots = (i, j);
            }
        }
    }
    if !area.is_normal() {
        return None;
    }
    let (i, j) = pivots;
    let (a, b) = (&points[i], &points[j]);
    let witnesses: Vec<_> =
        points.iter().enumerate().filter(|(k, _)| *k != i && *k != j).map(|(_, r)| Witness::new(det(r, b) / area, det(a, r) / area, r.angle)).collect();
    // Intersect the first masks without a branch per witness. The remaining
    // checks can still stop as soon as the intersection is empty.
    let (front, rest) = witnesses.split_at(witnesses.len() / 2);
    for (offset, sine, gain) in [(0., false, 1.), (0.25, true, 1.), (0.5, false, -1.), (0.75, true, -1.)] {
        for left in [a.angle, -a.angle] {
            for right in [b.angle, -b.angle] {
                let q = fraction(offset + right);
                for turn in 0..WINDS {
                    let p = fraction(offset + left) + turn as f64;
                    let mut mask = front.iter().fold(u128::MAX, |m, w| m & w.compatible(p, q, offset));
                    for w in rest {
                        if mask == 0 {
                            break;
                        }
                        mask &= w.compatible(p, q, offset);
                    }
                    while mask != 0 {
                        let r = q + (mask.trailing_zeros() as i32 - WINDS) as f64;
                        mask &= mask - 1;
                        let fit = Fit { sine, gain, slope, a: TAU * (p * b.v - r * a.v) / area, b: TAU * (r * a.u - p * b.u) / area };
                        if let Some(expr) = check(fit) {
                            return Some(expr);
                        }
                    }
                }
            }
        }
    }
    None
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if y.len() < 80 || !(1..=8).contains(&x.cols()) {
        return None;
    }
    let scale = median(&y.iter().map(|v| v.abs()).collect::<Vec<_>>());
    if !scale.is_normal() {
        return None;
    }
    let mut atoms = Vec::new();
    for i in 0..x.cols() {
        atoms.push(Atom::Axis(i));
        atoms.extend((0..=i).map(|j| Atom::Product(i, j)));
    }
    let mut points = Vec::with_capacity(y.len());
    for envelope in (0..x.cols()).map(Some).chain([None]) {
        for link in [Link::Odd, Link::Log(1.), Link::Log(-1.)] {
            let Some(profile) = profile(x, y, envelope, link, &mut points) else { continue };
            for (i, &u) in atoms.iter().enumerate() {
                for &v in &atoms[..i] {
                    let (mut su, mut sv) = (0_f64, 0_f64);
                    for p in &mut points {
                        let row = x.row(p.index);
                        p.u = u.value(row);
                        p.v = v.value(row);
                        su = su.max(p.u.abs());
                        sv = sv.max(p.v.abs());
                    }
                    if !su.is_normal() || !sv.is_normal() {
                        continue;
                    }
                    let radius = |p: &Point| (p.u / su).powi(2) + (p.v / sv).powi(2);
                    points.select_nth_unstable_by(PATCH, |a, b| radius(a).total_cmp(&radius(b)));
                    let patch = &points[..PATCH];
                    let law = lift(patch, profile.slope, |seed| {
                        let fit = seed.refine(patch)?.refine(&points)?;
                        if matches!(link, Link::Odd) && ((fit.slope - fit.slope.round()).abs() > 1e-8 || fit.slope.round() as i64 % 2 != 1) {
                            return None;
                        }
                        finish(x, y, scale, |num| fit.law(&profile, [u, v], num))
                    });
                    if law.is_some() {
                        return law;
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
    use eqfind_core::{Columns, check::fvu};
    use eqfind_npyrand::Generator;

    fn transfer(f: impl Fn(&[f64]) -> f64) {
        let draw = |seed, width: f64| {
            let mut rows = Vec::new();
            let mut values = Vec::new();
            for row in Generator::new(seed).uniform_vec(-width, width, 4096).as_chunks::<4>().0 {
                let y = f(row);
                if y.is_finite() {
                    rows.extend_from_slice(row);
                    values.push(y);
                }
                if values.len() == 360 {
                    break;
                }
            }
            (Mat::from_vec(values.len(), 4, rows), values)
        };
        let (x, mut y) = draw(731, 7.3);
        let law = propose(&x, &y).unwrap();
        let (test, truth) = draw(839, 12.7);
        let err = fvu(&Columns::new(&test).eval(&law), &truth).unwrap();
        assert!(err < 1e-17, "{law}, FVU {err}");
        y[137] = -y[137];
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn signed_roots_with_shared_or_disjoint_axes() {
        transfer(|x| -2.72 * x[2] * (4.28 * x[3] * x[3] - 1.619 * x[3] * x[2]).sin());
        transfer(|x| -17.31 * x[1] * (11.87 * x[2] * x[2] - 2.414 * x[0]).cos().powi(3));
        transfer(|x| 1.84 * (2.03 * x[1] * x[2] + 4.12 * x[0]).sin().powi(5));
    }

    #[test]
    fn unknown_log_slope_and_censored_half_wave() {
        transfer(|x| -1.32 * (4.68 * (3.77 * x[1] * x[1] + 8.19 * x[3] * x[0]).cos()).ln());
        transfer(|x| 3.04 * x[3] * (-0.68 * (7.21 * x[2] * x[2] - 1.29 * x[1]).sin()).ln());
    }
}
