use std::f64::consts::{FRAC_PI_2, PI, TAU};

use eqfind_core::check::{fvu, predict};
use eqfind_core::constants::constant;
use eqfind_core::linalg::lstsq;
use eqfind_core::{Columns, Expr, Mat};

const WIDTH: usize = 10;
const PROBES: usize = 10;
type Row = [f64; WIDTH];

#[derive(Clone, Copy)]
enum Carrier {
    Axis(usize),
    Diagonal(usize, usize, i64),
    Square(usize),
}

impl Carrier {
    fn value(self, x: &[f64]) -> f64 {
        match self {
            Self::Axis(i) => x[i],
            Self::Diagonal(i, j, s) => x[i] + s as f64 * x[j],
            Self::Square(i) => x[i] * x[i],
        }
    }

    fn expr(self) -> Expr {
        match self {
            Self::Axis(i) => Expr::sym(i),
            Self::Diagonal(i, j, s) => Expr::sym(i) + s * &Expr::sym(j),
            Self::Square(i) => Expr::sym(i).powi(2),
        }
    }
}

#[derive(Clone, Copy)]
struct Chart<'a> {
    carrier: Carrier,
    columns: &'a [usize],
}

impl Chart<'_> {
    fn features(self, x: &[f64]) -> Row {
        let u = self.carrier.value(x);
        let mut f = [0.; WIDTH];
        f[0] = u;
        for (v, &i) in f[1..].iter_mut().zip(self.columns) {
            *v = u * x[i];
        }
        f
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

struct Basis {
    p: usize,
    rows: [usize; WIDTH + 1],
    angle: [f64; WIDTH + 1],
    origin: Row,
    axes: [Row; WIDTH],
    lower: [Row; WIDTH],
}

impl Basis {
    fn new(x: &Mat, z: &[f64], chart: Chart<'_>) -> Option<Self> {
        let mut order: Vec<_> = (0..x.rows())
            .filter(|&i| z[i].abs() < 0.95)
            .map(|i| {
                let f = chart.features(x.row(i));
                (i, dot(&f, &f))
            })
            .collect();
        order.sort_unstable_by(|a, b| a.1.total_cmp(&b.1));
        let first = order.first()?.0;
        let mut basis = Self {
            p: chart.columns.len() + 1,
            rows: [first; WIDTH + 1],
            angle: [z[first].asin(); WIDTH + 1],
            origin: chart.features(x.row(first)),
            axes: [[0.; WIDTH]; WIDTH],
            lower: [[0.; WIDTH]; WIDTH],
        };
        let mut k = 0;
        for &(i, size) in &order[1..] {
            let mut r = basis.difference(chart.features(x.row(i)));
            for j in 0..k {
                let w = dot(&r, &basis.axes[j]);
                basis.lower[k][j] = w;
                for (v, a) in r.iter_mut().zip(basis.axes[j]) {
                    *v -= w * a;
                }
            }
            let norm = dot(&r, &r).sqrt();
            if norm <= 1e-9 * size.sqrt() {
                continue;
            }
            basis.lower[k][k] = norm;
            basis.axes[k] = r.map(|v| v / norm);
            k += 1;
            basis.rows[k] = i;
            basis.angle[k] = z[i].asin();
            if k == basis.p {
                return Some(basis);
            }
        }
        None
    }

    fn difference(&self, mut f: Row) -> Row {
        for (a, b) in f.iter_mut().zip(self.origin) {
            *a -= b;
        }
        f
    }

    fn probes(&self, x: &Mat, z: &[f64], chart: Chart<'_>) -> Vec<Probe> {
        let slope = self.angle.map(|t| t.tan().abs());
        let mut best: Vec<Probe> = Vec::with_capacity(PROBES);
        for (i, &target) in z.iter().enumerate() {
            if self.rows[..=self.p].contains(&i) {
                continue;
            }
            let r = self.difference(chart.features(x.row(i)));
            let mut coord = [0.; WIDTH];
            for (v, a) in coord.iter_mut().zip(&self.axes[..self.p]) {
                *v = dot(&r, a);
            }
            let mut tmp = coord;
            let (mut reference, mut gain) = (1., 1.);
            for j in (0..self.p).rev() {
                let w = tmp[j] / self.lower[j][j];
                for (v, l) in tmp[..j].iter_mut().zip(&self.lower[j]) {
                    *v -= w * l;
                }
                reference -= w;
                gain += w.abs() * slope[j + 1];
            }
            gain += reference.abs() * slope[0];
            if best.len() == PROBES {
                if gain >= best[PROBES - 1].gain {
                    continue;
                }
                best.pop();
            }
            let at = best.partition_point(|p| p.gain < gain);
            best.insert(at, Probe { i, coord, target, gain });
        }
        best
    }
}

struct Probe {
    i: usize,
    coord: Row,
    target: f64,
    gain: f64,
}

struct Search<'a> {
    x: &'a Mat,
    y: &'a [f64],
    z: &'a [f64],
    peak: f64,
    chart: Chart<'a>,
    slack: f64,
    basis: Basis,
    probes: Vec<Probe>,
    nodes: usize,
    fits: usize,
}

impl Search<'_> {
    fn solve(&mut self) -> Option<Expr> {
        let widest = (0..self.basis.p).map(|i| self.basis.lower[i][i]).fold(0., f64::max);
        let mut radius2 = (PI / widest).powi(2);
        let mut previous = -1.;
        let mut coord = [0.; WIDTH];
        while self.nodes > 0 && self.fits > 0 {
            if let Some(law) = self.visit(0, &mut coord, 0., previous, radius2) {
                return Some(law);
            }
            previous = radius2;
            radius2 *= 4.;
        }
        None
    }

    fn visit(&mut self, k: usize, coord: &mut Row, norm2: f64, previous: f64, radius2: f64) -> Option<Expr> {
        let b = &self.basis;
        let base = b.angle[0];
        if k == b.p {
            if norm2 <= previous {
                return None;
            }
            for t in &self.probes {
                if ((base + dot(coord, &t.coord)).sin() - t.target).abs() > (self.slack * t.gain).min(0.1) {
                    return None;
                }
            }
            self.fits -= 1;
            return self.refine(coord);
        }
        let center = base + dot(&coord[..k], &b.lower[k]);
        let diagonal = b.lower[k][k];
        let reach = diagonal * (radius2 - norm2).sqrt();
        let angle = b.angle[k + 1];
        let lo = ((center - reach) / PI).round() as i64;
        let hi = ((center + reach) / PI).round() as i64;
        for turn in lo..=hi {
            if self.nodes == 0 || self.fits == 0 {
                break;
            }
            self.nodes -= 1;
            let lift = turn as f64 * PI + if turn % 2 == 0 { angle } else { -angle };
            let v = (lift - center) / diagonal;
            let next = norm2 + v * v;
            if next <= radius2 {
                coord[k] = v;
                if let Some(law) = self.visit(k + 1, coord, next, previous, radius2) {
                    return Some(law);
                }
            }
        }
        None
    }

    fn refine(&self, coord: &Row) -> Option<Expr> {
        let b = &self.basis;
        let mut coeff = [0.; WIDTH];
        for (&v, axis) in coord.iter().zip(&b.axes[..b.p]) {
            for (c, a) in coeff.iter_mut().zip(axis) {
                *c += v * a;
            }
        }
        let mut phase = b.angle[0] - dot(&coeff, &b.origin);
        let mut amp = 1.;
        for local in [true, false] {
            let n = if local { b.p + 1 + self.probes.len() } else { self.x.rows() };
            let mut jac = Mat::zeros(n, b.p + 2);
            let mut err = vec![0.; n];
            for _ in 0..4 {
                for (j, e) in err.iter_mut().enumerate() {
                    let i = if !local {
                        j
                    } else if j <= b.p {
                        b.rows[j]
                    } else {
                        self.probes[j - b.p - 1].i
                    };
                    let f = self.chart.features(self.x.row(i));
                    let (s, c) = (phase + dot(&coeff, &f)).sin_cos();
                    *e = self.z[i] - amp * s;
                    if !(e.abs() < 0.25) {
                        return None;
                    }
                    let row = jac.row_mut(j);
                    for (g, a) in row[..b.p].iter_mut().zip(f) {
                        *g = amp * c * a;
                    }
                    row[b.p] = amp * c;
                    row[b.p + 1] = s;
                }
                let fit = lstsq(&jac, &err, Some(1e-13)).ok()?;
                if fit.rank != b.p + 2 {
                    return None;
                }
                for (v, delta) in coeff[..b.p].iter_mut().zip(&fit.x) {
                    *v += delta;
                }
                phase += fit.x[b.p];
                amp += fit.x[b.p + 1];
            }
        }
        phase -= TAU * (phase / TAU).round();
        if phase.abs() > FRAC_PI_2 {
            phase = phase.signum() * PI - phase;
            coeff = coeff.map(|v| -v);
        }
        let cols = Columns::new(self.x);
        let replay = |number: fn(f64) -> Expr| {
            let mut affine = number(coeff[0]);
            for (&i, &c) in self.chart.columns.iter().zip(&coeff[1..]) {
                affine = affine + number(c) * Expr::sym(i);
            }
            let law = number(amp * self.peak) * (number(phase) + self.chart.carrier.expr() * affine).sin();
            let pred = predict(&law, &cols)?;
            (pred.iter().zip(self.y).all(|(p, t)| (p - t).abs() <= 1e-10 * self.peak) && fvu(&pred, self.y)? < 1e-22).then_some(law)
        };
        replay(|v| if v.abs() < 1e-13 { Expr::zero() } else { constant(v) }).or_else(|| replay(Expr::float))
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let d = x.cols();
    if !(1..WIDTH).contains(&d) || x.rows() != y.len() || y.len() < d + 2 + PROBES {
        return None;
    }
    let hi = y.iter().copied().fold(0., f64::max);
    let lo = -y.iter().copied().fold(0., f64::min);
    let peak = hi.max(lo);
    if hi.min(lo) < 0.9 * peak || peak == 0. {
        return None;
    }
    let z: Vec<_> = y.iter().map(|t| t / peak).collect();
    if z.iter().filter(|v| v.abs() > 0.95).count() * 12 < z.len() || z.iter().filter(|v| v.abs() < 0.5).count() * 10 < z.len() {
        return None;
    }
    let slack = 32. / (z.len() as f64).powi(2);
    let run = |carrier, columns: &[usize], nodes| {
        let chart = Chart { carrier, columns };
        let basis = Basis::new(x, &z, chart)?;
        let probes = basis.probes(x, &z, chart);
        Search { x, y, z: &z, peak, chart, slack, basis, probes, nodes, fits: 2 }.solve()
    };
    const BUDGET: usize = 180_000;
    let columns: [usize; WIDTH] = std::array::from_fn(|i| i);
    let diagonals = (0..d).flat_map(|i| (0..i).flat_map(move |j| [Carrier::Diagonal(i, j, 1), Carrier::Diagonal(i, j, -1)]));
    let carriers = (0..d).map(Carrier::Axis).chain((0..d).map(Carrier::Square)).chain(diagonals);
    let nodes = (BUDGET / (d * (d + 1))).min(24_000);
    for carrier in carriers {
        if let Some(law) = run(carrier, &columns[..d], nodes) {
            return Some(law);
        }
    }
    if d > 3 {
        let nodes = (2 * BUDGET / (d * (d - 1) * (d - 2))).min(24_000);
        for i in 0..d {
            for j in 0..i {
                for k in 0..j {
                    for a in [i, j, k] {
                        if let Some(law) = run(Carrier::Axis(a), &[i, j, k], nodes) {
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
    use eqfind_core::expr::parse;
    use eqfind_npyrand::Generator;

    fn draw(seed: u64, d: usize, width: f64) -> Mat {
        Mat::from_vec(288, d, Generator::new(seed).uniform_vec(-width, width, 288 * d))
    }

    #[test]
    fn signed_chirps_extrapolate_without_winding_limits_on_the_test_points() {
        for (d, law) in [
            (4, "-1.81263*cos(0.72841+x3*(1.2417*x2-4.6182*x0+7.12843*x3))"),
            (3, "0.32913*sin((x0-x2)*(2.1771-1.49236*x1+0.92851*x0)+1.8726)"),
            (2, "3.71425*sin(x0**2*(1.3821*x1-0.41832*x0+0.7114))"),
        ] {
            let truth = parse(law).unwrap();
            let x = draw(413, d, 4.);
            let y = Columns::new(&x).eval(&truth);
            let got = propose(&x, &y).unwrap_or_else(|| panic!("no chirp: {law}"));
            let test = Columns::new(&draw(179, d, 12.));
            assert!(fvu(&test.eval(&got), &test.eval(&truth)).unwrap() < 1e-20, "{law} -> {got}");
        }
    }

    #[test]
    fn nuisance_axes_can_change_scale_independently() {
        let x = draw(586, 7, 6.);
        let truth = parse("sin(x4*(16.727*x6+12.283*x4-8.336*x1+5.661)+0.876)").unwrap();
        let y = Columns::new(&x).eval(&truth);
        let got = propose(&x, &y).unwrap();
        let mut shifted = draw(106, 7, 8.);
        for i in 0..shifted.rows() {
            for j in [0, 2, 3, 5] {
                shifted[(i, j)] *= 1e9;
            }
        }
        let test = Columns::new(&shifted);
        assert!(fvu(&test.eval(&got), &test.eval(&truth)).unwrap() < 1e-20, "{got}");
    }

    #[test]
    fn a_reversed_peak_outside_the_inverse_basis_vetoes_the_lift() {
        let x = draw(302, 2, 6.);
        let mut y = Columns::new(&x).eval(&parse("sin(x0*(0.53812*x1-1.3227))").unwrap());
        let i = (0..y.len()).max_by(|&i, &j| y[i].abs().total_cmp(&y[j].abs())).unwrap();
        y[i] = -y[i];
        assert!(propose(&x, &y).is_none());
    }
}
