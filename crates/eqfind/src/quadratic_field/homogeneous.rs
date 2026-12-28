use super::{Panel, Radius, simple};
use eqfind_core::linalg::{all_finite, argmax, argmin, lstsq, max_abs, median};
use eqfind_core::{Expr, Mat};

fn degree(panel: &Panel, a: usize, b: usize) -> Option<i32> {
    let mut points: Vec<_> = (0..panel.y.len())
        .map(|i| {
            let u = panel.log_x[(i, a)];
            (panel.log_x[(i, b)] - u, u, panel.log_y[i])
        })
        .collect();
    points.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut slopes = Vec::with_capacity(points.len());
    for w in points.windows(6) {
        let mut x = 0.;
        let mut y = 0.;
        let mut size = 0.;
        for (i, &(t, u, v)) in w.iter().enumerate() {
            let mut d = 1.;
            for (j, p) in w.iter().enumerate() {
                if j != i {
                    d *= t - p.0;
                }
            }
            x += (u - w[0].1) / d;
            y += (v - w[0].2) / d;
            size += 1. / d.abs();
        }
        if x.abs() > 1e-12 * size {
            let slope = 2. * y / x;
            if (slope - slope.round()).abs() * x.abs() < 5e-8 * size {
                slopes.push(slope);
            }
        }
    }
    if slopes.len() < panel.y.len() / 3 {
        return None;
    }
    let h = median(&slopes).round();
    if h.abs() > 12. {
        return None;
    }
    let good = slopes.iter().filter(|v| (**v - h).abs() < 2e-5).count();
    (2 * good >= slopes.len()).then_some(h as i32)
}

const ROWS: usize = 10;
const SIDE: usize = 11;
const TERMS: usize = 25;
type Signature = [f64; ROWS];

#[derive(Clone, Copy)]
struct Pivot {
    row: usize,
    col: Signature,
}

#[derive(Clone, Copy)]
struct Support {
    ids: [usize; 6],
    len: usize,
    err: f64,
}

fn scan(bank: &[Signature; TERMS], pivots: &mut [Pivot; 6], rhs: Signature, path: Support, out: &mut Vec<Support>) {
    let n = path.len;
    let start = if n == 0 { 1 } else { path.ids[n - 1] + 1 };
    for id in (if n >= 3 { start.max(SIDE) } else { start })..TERMS {
        let mut col = bank[id];
        for p in &pivots[..n] {
            let v = col[p.row];
            for (t, u) in col.iter_mut().zip(p.col) {
                *t -= v * u;
            }
        }
        let mut row = 0;
        for i in 1..ROWS {
            if col[i].abs() > col[row].abs() {
                row = i;
            }
        }
        let peak = col[row];
        if peak.abs() < 1e-12 {
            continue;
        }
        let gain = rhs[row] / peak;
        let mut next = path;
        next.ids[n] = id;
        next.len += 1;
        let more = next.len < 6 && (next.len < 3 || next.ids[next.len - 3] < SIDE);
        if !more && (rhs[0] - gain * col[0]).abs() > 2e-14 {
            continue;
        }
        let reduced: Signature = std::array::from_fn(|i| rhs[i] - gain * col[i]);
        if id >= SIDE && reduced.iter().all(|v| v.abs() < 2e-14) {
            next.err = max_abs(&reduced);
            out.push(next);
        } else if more {
            for v in &mut col {
                *v /= peak;
            }
            pivots[n] = Pivot { row, col };
            scan(bank, pivots, reduced, next, out);
        }
    }
}

struct Chart<'a> {
    radius: Radius,
    power: i32,
    degree: i32,
    ratio: &'a [f64],
    root: Vec<f64>,
    z: Vec<f64>,
}

fn letter(id: usize) -> (bool, i32) {
    match id {
        0..6 => (false, id as i32),
        6..SIDE => (true, (id - 6) as i32),
        SIDE..19 => (false, (id - SIDE) as i32),
        _ => (true, (id - 19) as i32),
    }
}

impl Chart<'_> {
    fn value(&self, i: usize, id: usize) -> f64 {
        let (radical, k) = letter(id);
        let t = self.ratio[i].powi(k);
        let v = if radical { t * self.root[i] } else { t };
        if id < SIDE { -v } else { v * self.z[i] }
    }

    fn reconstruct(&self, panel: &Panel, ids: &[usize]) -> Option<Expr> {
        let n = panel.y.len();
        let mut a = Mat::from_fn(n, ids.len(), |i, j| self.value(i, ids[j]));
        let scales = a.col_norms();
        for row in a.as_mut_slice().chunks_exact_mut(ids.len()) {
            for (v, s) in row.iter_mut().zip(&scales) {
                *v /= s;
            }
        }
        let fit = lstsq(&a, &vec![1.; n], Some(1e-11)).ok()?;
        if fit.residual_ss? > 1e-26 * n as f64 || fit.x.iter().any(|v| v.abs() < 1e-9) {
            return None;
        }
        let coeff: Vec<_> = fit.x.iter().zip(scales).map(|(c, s)| c / s).collect();
        let split = ids.partition_point(|&i| i < SIDE);
        let pivot = max_abs(&coeff[split..]);
        let base = Expr::sym(self.radius.a);
        let t = Expr::sym(self.radius.b) / &base;
        let s = self.radius.expr() / &base;
        let shape = |snap: bool| {
            let mut n = Expr::one();
            let mut d = Expr::zero();
            for (&id, &c) in ids.iter().zip(&coeff) {
                let c = if id < SIDE { c } else { c / pivot };
                let (radical, k) = letter(id);
                let gain = if snap { simple(c)? } else { Expr::float(c) };
                let term = gain * t.powi(k.into());
                let term = if radical { term * &s } else { term };
                if id < SIDE {
                    n = n + term;
                } else {
                    d = d + term;
                }
            }
            let shape = base.powi(self.degree.into()) * &s * n / d;
            let mut gains = eqfind_core::values(&shape, panel.x);
            for (g, y) in gains.iter_mut().zip(panel.y) {
                *g = y.powi(self.power) / *g;
            }
            if !all_finite(&gains) {
                return None;
            }
            panel.finish(Expr::float(median(&gains)) * shape, self.power)
        };
        shape(true).or_else(|| if *fit.sv.last()? >= 1e-6 { shape(false) } else { None })
    }

    fn solve(&self, panel: &Panel, sample: [usize; ROWS]) -> Option<Expr> {
        let mut bank = [[0.; ROWS]; TERMS];
        for (id, col) in bank.iter_mut().enumerate().skip(1) {
            *col = sample.map(|i| self.value(i, id));
            let size = max_abs(col);
            if !size.is_finite() || size == 0. {
                return None;
            }
            for v in col {
                *v /= size;
            }
        }
        let mut pivots = [Pivot { row: 0, col: [0.; ROWS] }; 6];
        let mut out = Vec::new();
        scan(&bank, &mut pivots, [1.; ROWS], Support { ids: [0; 6], len: 0, err: 0. }, &mut out);
        out.sort_unstable_by(|a, b| a.len.cmp(&b.len).then_with(|| a.err.total_cmp(&b.err)));
        out.iter().take(12).find_map(|s| self.reconstruct(panel, &s.ids[..s.len]))
    }
}

fn spaced(t: &[f64]) -> Option<[usize; ROWS]> {
    let mut sample = [0; ROWS];
    sample[0] = argmin(t);
    let mut distances = vec![f64::INFINITY; t.len()];
    for i in 1..ROWS {
        for (d, v) in distances.iter_mut().zip(t) {
            *d = d.min((v - t[sample[i - 1]]).abs());
        }
        sample[i] = argmax(&distances);
        if distances[sample[i]] < 1e-5 {
            return None;
        }
    }
    Some(sample)
}

pub(super) fn search(panel: &Panel) -> Option<Expr> {
    let x = panel.x;
    for i in 0..x.cols() {
        for j in i + 1..x.cols() {
            let (a, b) = if panel.log_x.col_iter(i).sum::<f64>() >= panel.log_x.col_iter(j).sum() { (i, j) } else { (j, i) };
            let Some(twice) = degree(panel, a, b) else { continue };
            let ratio: Vec<_> = x.row_iter().map(|x| x[b] / x[a]).collect();
            let Some(sample) = spaced(&ratio) else { continue };
            for power in 1..=panel.powers {
                if power * twice % 2 != 0 {
                    continue;
                }
                let degree = power * twice / 2;
                for plus in [false, true] {
                    let radius = Radius { a, b, plus };
                    let root: Vec<_> = x.row_iter().map(|x| radius.at(x) / x[a]).collect();
                    if !all_finite(&root) || root.contains(&0.) {
                        continue;
                    }
                    let z: Vec<_> = (0..x.rows()).map(|k| panel.y[k].powi(power) / (x[(k, a)].powi(degree) * root[k])).collect();
                    let chart = Chart { radius, power, degree, ratio: &ratio, root, z };
                    if let Some(e) = chart.solve(panel, sample) {
                        return Some(e);
                    }
                }
            }
        }
    }
    None
}
