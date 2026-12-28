use super::{Expr, Mat, all_finite, axpy, dot, max_abs, median, qr, solve};
use eqfind_core::linalg::{mean, std};

pub(super) mod harmonic;
mod paired;

fn reciprocal(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    let peak = max_abs(y);
    if y.contains(&0.) || y.iter().filter(|v| v.abs() * 100. < peak).count() < n / 2 {
        return None;
    }
    let mut lifted = vec![0.; n];
    for gate in 0..=d {
        for (i, t) in lifted.iter_mut().enumerate() {
            *t = y[i] * x.row(i).get(gate).copied().unwrap_or(1.);
        }
        let pivot = (0..n).max_by(|&a, &b| lifted[a].abs().total_cmp(&lifted[b].abs()))?;
        let size = lifted[pivot];
        if !size.is_normal() {
            continue;
        }
        for u in &mut lifted {
            *u /= size;
        }
        for j in 0..d {
            if j == gate {
                continue;
            }
            let center = x[(pivot, j)];
            let span = x.col_iter(j).map(|t| (t - center).abs()).fold(0., f64::max);
            if !span.is_normal() {
                continue;
            }
            let at = |i| (x[(i, j)] - center) / span;
            let design = |m: usize, k: usize| {
                let mut a = Mat::zeros(m, k + 1);
                for (i, &v0) in lifted[..m].iter().enumerate() {
                    let mut v = v0;
                    let u = at(i);
                    for p in a.row_mut(i) {
                        *p = v;
                        v *= u;
                    }
                }
                a
            };
            let mut probe = design(48, 8);
            let Some(beta) = solve(&mut probe, &[1.; 48]) else { continue };
            let defect = |i: usize, b: &[f64]| (lifted[i] * b.iter().rev().fold(0., |s, c| s * at(i) + c) - 1.).abs();
            if (0..n).any(|i| defect(i, &beta) > 0.001) {
                continue;
            }
            let weight: Vec<_> = lifted.iter().map(|u| u.abs().sqrt().sqrt()).collect();
            for k in 1..=8 {
                let mut a = design(n, k);
                for (line, w) in a.as_mut_slice().chunks_exact_mut(k + 1).zip(&weight) {
                    for t in line {
                        *t *= w;
                    }
                }
                let Some(b) = solve(&mut a, &weight) else { continue };
                if (0..n).any(|i| defect(i, &b) > 1e-7) {
                    continue;
                }
                let u = (Expr::sym(j) - Expr::float(center)) / Expr::float(span);
                let mut p = Expr::float(b[k]);
                for t in b[..k].iter().rev() {
                    p = Expr::float(*t) + &u * p;
                }
                if gate < d {
                    p = p * Expr::sym(gate);
                }
                return Some(Expr::float(size) / p);
            }
        }
    }
    None
}

#[derive(Clone, Copy)]
struct Seed {
    axis: [usize; 2],
    center: [f64; 2],
    count: usize,
    bend: Option<f64>,
    error: f64,
}

fn cross(d: usize, j: usize, k: usize) -> usize {
    1 + d + j * (j + 1) / 2 + k
}

fn nominate(x: &Mat, y: &[f64]) -> Option<Seed> {
    let (n, d) = x.shape();
    let p = cross(d, d, 0);
    let cubic = d <= 6 && 2 * (d + 1) * (d + 2) * (d + 3) / 6 <= n;
    let cols = p + if cubic { d * (d + 1) * (d + 2) / 6 } else { 0 };
    if n < cols + 24 {
        return None;
    }
    let mut a = Mat::filled(n, cols, 1.);
    let mut z = Mat::zeros(n, p);
    for (i, (&observation, coords)) in y.iter().zip(x.row_iter()).enumerate() {
        let row = a.row_mut(i);
        row[1..=d].copy_from_slice(coords);
        let mut t = p;
        for (j, &u) in coords.iter().enumerate() {
            for (k, &v) in coords[..=j].iter().enumerate() {
                row[cross(d, j, k)] = u * v;
                if cubic {
                    for w in &coords[..=k] {
                        row[t] = u * v * w;
                        t += 1;
                    }
                }
            }
        }
        for (p, q) in z.row_mut(i).iter_mut().zip(row) {
            *p = observation * *q;
        }
    }
    let q = qr(&a).0;
    let fit = q.matmul(&q.t_matmul(&z));
    axpy(-1., fit.as_slice(), z.as_mut_slice());
    let r = z.t();
    let f = r.row(0);
    let size = dot(f, f);
    if size < 1e-20 * dot(y, y) || !size.is_normal() {
        return None;
    }
    let mut winner = None;
    let mut threshold = 0.15;
    let mut slopes = Mat::zeros(d, n);
    let mut first = Vec::with_capacity(d);
    for i in 0..d {
        let u = r.row(i + 1);
        let h = dot(f, u) / size;
        first.push(h);
        let slope = slopes.row_mut(i);
        slope.copy_from_slice(u);
        axpy(-h, f, slope);
        let e = (dot(slope, slope) / size).sqrt();
        if e < threshold {
            threshold = e;
            winner = Some(Seed { axis: [i, 0], center: [h, 0.], count: 1, bend: None, error: e });
        }
    }
    for j in 0..d {
        let v = slopes.row(j);
        let vv = dot(v, v);
        for i in 0..j {
            let u = slopes.row(i);
            let uu = dot(u, u);
            let uv = dot(u, v);
            let det = uu * vv - uv * uv;
            if det <= 1e-10 * uu * vv {
                continue;
            }
            let w = r.row(cross(d, j, i));
            let uw = dot(u, w);
            let vw = dot(v, w);
            let a = (vw * uu - uw * uv) / det;
            let b = (uw * vv - vw * uv) / det;
            let gap = dot(w, f) / size - a * first[j] - b * first[i] + a * b;
            if gap.abs() > 0.05 {
                continue;
            }
            let err = w.iter().enumerate().map(|(t, k)| (k - a * r[(1 + j, t)] - b * r[(1 + i, t)] + a * b * f[t]).powi(2)).sum::<f64>();
            let e = 2. * (err / size).sqrt();
            if e < threshold {
                threshold = e;
                winner = Some(Seed { axis: [i, j], center: [a, b], count: 2, bend: None, error: e });
            }
        }
    }
    winner
}

#[derive(Clone, Copy)]
struct Term {
    mask: u8,
    i: usize,
    j: usize,
    k: usize,
    power: i32,
}

impl Term {
    fn basis(d: usize, seed: Seed, order: usize, faces: bool, high: Option<usize>) -> Vec<Self> {
        let mut terms = Vec::new();
        let count = (1 << seed.count) - 1;
        for mask in 0..=count {
            if !faces && mask != 0 && mask != count {
                continue;
            }
            let active = |j| seed.bend.is_some() || !(0..seed.count).any(|p| mask & (1 << p) != 0 && seed.axis[p] == j);
            terms.push(Self { mask, i: d, j: d, k: d, power: 1 });
            for i in (0..d).filter(|&j| active(j)) {
                terms.push(Self { mask, i, j: d, k: d, power: 1 });
                if order >= 2 {
                    for j in (0..=i).filter(|&j| active(j)) {
                        terms.push(Self { mask, i, j, k: d, power: 1 });
                        if order >= 3 {
                            for k in (0..=j).filter(|&k| active(k)) {
                                terms.push(Self { mask, i, j, k, power: 1 });
                            }
                        }
                    }
                }
                if mask == 0 && Some(i) == high {
                    for p in order + 1..=9 {
                        terms.push(Self { mask, i, j: d, k: d, power: p as i32 });
                    }
                }
            }
        }
        terms
    }

    fn eval(self, row: &[f64], poles: &[f64; 4]) -> f64 {
        let x = |j: usize| row.get(j).copied().unwrap_or(1.);
        let a = x(self.i);
        poles[self.mask as usize] * (if self.power == 1 { a } else { a.powi(self.power) }) * x(self.j) * x(self.k)
    }
}

struct Fit {
    seed: Seed,
    terms: Vec<Term>,
    coefficients: Vec<f64>,
    error: f64,
}

impl Fit {
    fn expression(&self, axes: &[Expr], center: f64, scale: f64) -> Expr {
        let x = |i: usize| axes.get(i).cloned().unwrap_or_else(Expr::one);
        let pole = |k| {
            let arg = x(self.seed.axis[k]) - Expr::float(self.seed.center[k]);
            if k == 0
                && let Some(w) = self.seed.bend
            {
                arg.powi(2) + Expr::float(w)
            } else {
                arg
            }
        };
        let faces = (0..1 << self.seed.count).map(|mask| {
            let num = Expr::sum(
                self.terms
                    .iter()
                    .zip(&self.coefficients)
                    .filter(|(t, _)| t.mask == mask)
                    .map(|(t, &c)| Expr::float(c) * x(t.i).powi(t.power.into()) * x(t.j) * x(t.k)),
            );
            let den = Expr::product((0..self.seed.count).filter(|j| mask & (1 << j) != 0).map(pole));
            num / den
        });
        Expr::float(center) + Expr::float(scale) * Expr::sum(faces)
    }
}

fn refine(x: &Mat, y: &[f64], mut seed: Seed, terms: Vec<Term>) -> Option<Fit> {
    let (n, p) = (y.len(), terms.len());
    let m = seed.count + usize::from(seed.bend.is_some());
    if 3 * (p + m) > n {
        return None;
    }
    let mut b = vec![0.; p];
    let mut residual = vec![0.; n];
    let mut best = None;
    let mut lowest = f64::INFINITY;
    let mut a = Mat::zeros(n, p + m);
    let mut linear = Mat::zeros(n, p);
    for step in 0..16 {
        for (i, row) in x.row_iter().enumerate() {
            let u = row[seed.axis[0]] - seed.center[0];
            let r = seed.bend.map_or(u, |b| u * u + b).recip();
            let s = if seed.count == 2 { (row[seed.axis[1]] - seed.center[1]).recip() } else { 0. };
            let poles = [1., r, s, r * s];
            let (values, deriv) = a.row_mut(i).split_at_mut(p);
            for (v, &t) in values.iter_mut().zip(&terms) {
                *v = t.eval(row, &poles);
            }
            deriv[0] = r;
            if seed.count == 2 {
                deriv[1] = s;
            }
            if seed.bend.is_some() {
                deriv[0] *= 2. * u;
                deriv[2] = -r;
            }
        }
        if !a.is_finite() {
            break;
        }
        if step == 0 || seed.bend.is_some() {
            for (i, row) in a.row_iter().enumerate() {
                linear.row_mut(i).copy_from_slice(&row[..p]);
            }
            let Some(beta) = solve(&mut linear, y) else { break };
            b = beta;
        }
        for (i, row) in a.as_mut_slice().chunks_exact_mut(p + m).enumerate() {
            let (values, deriv) = row.split_at_mut(p);
            let mut loading = [0., 0.];
            for ((v, t), c) in values.iter().zip(&terms).zip(&b) {
                if t.mask & 1 != 0 {
                    loading[0] += c * v;
                }
                if t.mask & 2 != 0 {
                    loading[1] += c * v;
                }
            }
            deriv[0] *= loading[0];
            if seed.count == 2 {
                deriv[1] *= loading[1];
            }
            if seed.bend.is_some() {
                deriv[2] *= loading[0];
            }
            residual[i] = y[i] - dot(values, &b);
        }
        if !all_finite(&residual) {
            break;
        }
        let loss = dot(&residual, &residual) / n as f64;
        if loss >= lowest * (1. - 1e-8) {
            break;
        }
        lowest = loss;
        best = Some((seed, b.clone()));
        if loss < 1e-27 || (step >= 4 && loss > 0.02) {
            break;
        }
        let Some(delta) = solve(&mut a, &residual) else { break };
        if seed.bend.is_none() {
            axpy(1., &delta[..p], &mut b);
        }
        axpy(1., &delta[p..p + seed.count], &mut seed.center[..seed.count]);
        if let Some(bend) = &mut seed.bend {
            *bend += delta[p + 2];
        }
    }
    let (seed, coefficients) = best?;
    Some(Fit { seed, terms, coefficients, error: lowest })
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    if n < 144 || !(2..=10).contains(&d) {
        return None;
    }
    if let Some(e) = reciprocal(x, y) {
        return Some(e);
    }
    let center = median(y);
    let scale = std(y);
    if !scale.is_normal() {
        return None;
    }
    let y: Vec<_> = y.iter().map(|t| (t - center) / scale).collect();
    let mut z = Mat::zeros(n, d);
    let mut units = Vec::new();
    for j in 0..d {
        let v = x.col(j);
        let m = mean(&v);
        let s = std(&v);
        if !s.is_normal() {
            return None;
        }
        for (i, t) in v.iter().enumerate() {
            z[(i, j)] = (t - m) / s;
        }
        units.push((m, s));
    }
    let seed = nominate(&z, &y)?;
    let mut best = None;
    let mut score = f64::INFINITY;
    let mut consider = |seed: Seed, order, faces, high| {
        let terms = Term::basis(d, seed, order, faces, high);
        if let Some(fit) = refine(&z, &y, seed, terms) {
            let criterion = fit.error * (n as f64 / (n - fit.terms.len()) as f64).powi(4);
            if criterion < score {
                score = criterion;
                best = Some(fit);
            }
        }
        score
    };
    consider(seed, 1, false, None);
    let mut current = consider(seed, 2, true, None);
    if seed.count == 2 && seed.error < 0.01 {
        for j in 0..d {
            current = consider(seed, 1, false, Some(j));
        }
        if d <= 4 && current < 1e-6 && current > 1e-18 {
            current = consider(seed, 3, true, None);
        }
    }
    if d <= 6
        && seed.error < 0.1
        && current > 1e-12
        && let Some(heavy) = paired::nominate(&z, &y, &seed.axis[..seed.count])
    {
        consider(heavy, 2, false, None);
    }
    let fit = best?;
    if fit.error > 5e-8 {
        return None;
    }
    let axes: Vec<_> = units.into_iter().enumerate().map(|(i, (m, s))| (Expr::sym(i) - Expr::float(m)) / Expr::float(s)).collect();
    Some(fit.expression(&axes, center, scale))
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::{Columns, check::fvu, expr::parse};
    use eqfind_npyrand::Generator;

    #[test]
    fn removes_unknown_trends_and_transfers_across_poles() {
        let draw = |seed, r: f64| Mat::from_vec(336, 4, Generator::new(seed).uniform_vec(-r, r, 336 * 4));
        let x = draw(881, 1.5);
        let test = Columns::new(&draw(882, 2.7));
        for text in ["1/(x2*(x1-0.31)**4)", "300*x3-17*x1+5+(x3+x0-0.1)/((x2-0.23)*(x1+0.12))", "x0*x2+4*x3+(x2-0.3*x0)/(((x1-0.3)**2+0.0007)*(3.1+x2))"] {
            let f = parse(text).unwrap();
            let y = Columns::new(&x).eval(&f);
            let q = propose(&x, &y).unwrap_or_else(|| panic!("no law for {f}"));
            let err = fvu(&test.eval(&q), &test.eval(&f)).unwrap();
            assert!(err < 1e-16, "{f} -> {q}: {err}");
        }
    }
}
