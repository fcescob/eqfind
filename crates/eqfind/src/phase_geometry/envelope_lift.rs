use super::{Expr, Mat, PI, all_finite, axpy, dot, finish, max_abs, solve, with_trend};

fn affine(r: &[f64], b: &[f64]) -> f64 {
    dot(r, &b[..r.len()]) + b[r.len()]
}

fn basis(out: &mut [f64], r: &[f64], weight: f64) {
    for (a, &x) in out.iter_mut().zip(r) {
        *a = weight * x;
    }
    out[r.len()] = weight;
}

fn quotient(p: &[f64], q: &[f64]) -> Option<Vec<f64>> {
    let entry = |i: usize, j: usize| i.max(j) * (i.max(j) + 1) / 2 + i.min(j);
    let k = (0..q.len()).max_by(|&i, &j| q[i].abs().total_cmp(&q[j].abs()))?;
    let h = p[entry(k, k)] / q[k];
    let l: Vec<_> = (0..q.len()).map(|i| if i == k { h } else { (p[entry(i, k)] - h * q[i]) / q[k] }).collect();
    let tol = 1e-12 * max_abs(p);
    for i in 0..q.len() {
        for j in 0..=i {
            let v = l[i] * q[j] + if i == j { 0. } else { l[j] * q[i] };
            if (v - p[entry(i, j)]).abs() > tol {
                return None;
            }
        }
    }
    Some(l)
}

fn two_sided(x: &Mat, y: &[f64], t: usize, mut g: Vec<f64>) -> Option<Expr> {
    let m = x.cols() + 1;
    let poly = m * (m + 1) / 2;
    let mut a = Mat::zeros(y.len(), poly + m);
    let mut rhs = vec![0.; y.len()];
    let mut beta = Vec::new();
    for iter in 0..18 {
        if iter == 1 {
            a = Mat::zeros(y.len(), poly + 2 * m);
        }
        let mut err = 0_f64;
        for (i, r) in x.row_iter().enumerate() {
            let z = r[t] * affine(r, &g);
            let (w, s) = if z >= 0. { ((-z).exp(), 1.) } else { (1., z.exp()) };
            rhs[i] = w * y[i];
            let (p, rest) = a.row_mut(i).split_at_mut(poly);
            let (q, jac) = rest.split_at_mut(m);
            let mut j = 0;
            for (k, u) in r.iter().copied().chain([1.]).enumerate() {
                for v in r.iter().copied().chain([1.]).take(k + 1) {
                    p[j] = w * u * v;
                    j += 1;
                }
            }
            basis(q, r, s);
            if iter > 0 {
                let height = dot(q, &beta[poly..poly + m]);
                basis(jac, r, height * r[t]);
                err = err.max((rhs[i] - height - dot(p, &beta[..poly])).abs());
            }
        }
        if iter > 0 && err <= 1e-12 * max_abs(&rhs) {
            let (p, q) = beta[..poly + m].split_at(poly);
            let shared = quotient(p, q);
            let size = max_abs(&rhs);
            return finish(x, y, size, |num| {
                let line = |b: &[f64]| with_trend(Expr::zero(), x, b, max_abs(b), num);
                let growth = (Expr::sym(t) * line(&g)).exp();
                if let Some(l) = &shared {
                    return line(q) * (growth + line(l));
                }
                let mut law = line(q) * growth;
                for i in 0..m {
                    let j = i * (i + 1) / 2;
                    let row = with_trend(Expr::zero(), x, &p[j..=j + i], size, num);
                    law = law + if i == x.cols() { row } else { Expr::sym(i) * row };
                }
                law
            });
        }
        beta = solve(&mut a, &rhs)?;
        if iter > 0 {
            axpy(1., &beta[poly + m..], &mut g);
        }
    }
    None
}

fn tails(x: &Mat, y: &[f64], log: &[f64]) -> Option<Expr> {
    let n = y.len() / 4;
    let mut order: Vec<_> = (0..y.len()).collect();
    order.select_nth_unstable_by(n, |&i, &j| log[j].total_cmp(&log[i]));
    let top = &order[..n];
    let z: Vec<_> = top.iter().map(|&i| log[i]).collect();
    let mean = z.iter().sum::<f64>() / n as f64;
    let spread = z.iter().map(|v| (v - mean).powi(2)).sum::<f64>();
    if !spread.is_finite() || spread < 16. * n as f64 {
        return None;
    }
    let m = x.cols() + 1;
    let mut a = Mat::zeros(n, m + 1);
    for t in 0..x.cols() {
        for (i, &j) in top.iter().enumerate() {
            let r = x.row(j);
            basis(a.row_mut(i), r, r[t]);
            a[(i, m)] = 1.;
        }
        let Some(mut g) = solve(&mut a, &z) else { continue };
        let bias = g.pop()?;
        let scatter = top
            .iter()
            .map(|&i| {
                let r = x.row(i);
                (log[i] - bias - r[t] * affine(r, &g)).powi(2)
            })
            .sum::<f64>();
        if scatter < (4. * n as f64).min(0.04 * spread)
            && let Some(law) = two_sided(x, y, t, g)
        {
            return Some(law);
        }
    }
    None
}

fn tube(x: &Mat, y: &[f64], u: usize, rate: f64) -> Option<(Vec<f64>, Vec<f64>)> {
    let m = x.cols() + 1;
    let mut b = vec![0.; m + 1];
    b[m] = rate;
    let mut a = Mat::zeros(y.len(), m + 1);
    let mut rhs = vec![0.; y.len()];
    for p in [2, 4, 8, 16, 32, 64, 128, 256] {
        for _ in 0..3 {
            for (i, r) in x.row_iter().enumerate() {
                let z = y[i] * (-b[m] * r[u]).exp();
                rhs[i] = z - affine(r, &b);
                a[(i, m)] = z * r[u];
            }
            let peak = max_abs(&rhs);
            if !peak.is_normal() {
                return None;
            }
            for (i, v) in rhs.iter_mut().enumerate() {
                let w = (*v / peak).powi((p - 2) / 2);
                basis(a.row_mut(i), x.row(i), w);
                a[(i, m)] *= w;
                *v *= w;
            }
            axpy(1. / (p - 1) as f64, &solve(&mut a, &rhs)?, &mut b);
        }
    }
    for (i, r) in x.row_iter().enumerate() {
        rhs[i] = y[i] * (-b[m] * r[u]).exp() - affine(r, &b);
    }
    let height = max_abs(&rhs);
    let mass = dot(&rhs, &rhs) / (height * height * y.len() as f64);
    if !(0.34..0.68).contains(&mass) {
        return None;
    }
    b.push(height);
    for v in &mut rhs {
        *v /= height;
    }
    Some((b, rhs))
}

#[derive(Clone, Copy)]
struct Clock {
    carrier: usize,
    i: usize,
    j: usize,
}

impl Clock {
    fn point(self, r: &[f64]) -> [f64; 2] {
        let v = r[self.carrier];
        [v * r[self.i], v * r.get(self.j).copied().unwrap_or(1.)]
    }

    fn polish(self, x: &Mat, y: &[f64], u: usize, tube: &[f64], phase: [f64; 3]) -> Option<Expr> {
        let m = x.cols() + 1;
        let mut b = Vec::with_capacity(m + 5);
        b.extend_from_slice(tube);
        b.extend(phase);
        let mut a = Mat::zeros(y.len(), b.len());
        let mut rhs = vec![0.; y.len()];
        for _ in 0..12 {
            let [k, h, p, q, shift] = b[m..] else { unreachable!() };
            for (i, r) in x.row_iter().enumerate() {
                let [v, w] = self.point(r);
                let (s, c) = (p * v + q * w + shift).sin_cos();
                let z = y[i] * (-k * r[u]).exp();
                rhs[i] = z - affine(r, &b) - h * s;
                let row = a.row_mut(i);
                basis(row, r, 1.);
                row[m..].copy_from_slice(&[z * r[u], s, h * c * v, h * c * w, h * c]);
            }
            let err = max_abs(&rhs);
            if err > 2. * h.abs() {
                break;
            }
            if err < 1e-12 * h.abs() {
                let quarter = (2. * shift / PI).round();
                let shift = shift - quarter * (PI / 2.);
                let turn = (quarter as i64).rem_euclid(4);
                return finish(x, y, h.abs(), |num| {
                    let right = if self.j == x.cols() { num(q) } else { num(q) * Expr::sym(self.j) };
                    let mut phase = Expr::sym(self.carrier) * (num(p) * Expr::sym(self.i) + right);
                    if shift.abs() > 1e-12 {
                        phase = phase + num(shift);
                    }
                    let wave = if turn % 2 == 0 { phase.sin() } else { phase.cos() };
                    let amp = num(if turn < 2 { h } else { -h });
                    (num(k) * Expr::sym(u)).exp() * with_trend(amp * wave, x, &b[..m], h.abs(), num)
                });
            }
            axpy(1., &solve(&mut a, &rhs)?, &mut b);
        }
        None
    }
}

const FLANKS: usize = 20;

fn angles(x: &Mat, y: &[f64], u: usize, rate: f64) -> Option<Expr> {
    let (b, z) = tube(x, y, u, rate)?;
    let mut flanks: Vec<_> = (0..y.len()).filter(|&i| z[i].abs() < 0.85).collect();
    if flanks.len() < FLANKS {
        return None;
    }
    let det = |[a, b]: [f64; 2], [c, d]: [f64; 2]| a * d - b * c;
    let lift = |a: f64, k: i32| k as f64 + if k % 2 == 0 { a } else { -a };
    let mut fits = 8;
    for carrier in 0..x.cols() {
        let near = |&i: &usize, &j: &usize| x[(i, carrier)].abs().total_cmp(&x[(j, carrier)].abs());
        flanks.select_nth_unstable_by(FLANKS - 1, near);
        flanks[..FLANKS].sort_unstable_by(near);
        let rows: [usize; FLANKS] = std::array::from_fn(|i| flanks[i]);
        let a = rows.map(|i| z[i].asin() / PI);
        for i in 0..x.cols() {
            for j in i + 1..=x.cols() {
                let clock = Clock { carrier, i, j };
                let origin = clock.point(x.row(rows[0]));
                let d = rows.map(|k| {
                    let p = clock.point(x.row(k));
                    [p[0] - origin[0], p[1] - origin[1]]
                });
                let (mut area, mut first, mut last) = (0_f64, 0, 0);
                for k in 2..FLANKS {
                    for l in 1..k {
                        let v = det(d[k], d[l]);
                        if v.abs() > area.abs() {
                            (area, first, last) = (v, k, l);
                        }
                    }
                }
                if !area.is_normal() {
                    continue;
                }
                let (v, w) = (d[first], d[last]);
                let mut probes = [[0.; 4]; FLANKS - 3];
                for (probe, k) in probes.iter_mut().zip((1..FLANKS).filter(|&k| k != first && k != last)) {
                    let l = det(d[k], w) / area;
                    let r = det(v, d[k]) / area;
                    *probe = [l, r, a[k], 0.02 * (1. + l.abs() + r.abs() + (1. - l - r).abs())];
                }
                for k in -32..=32 {
                    let dv = lift(a[first], k) - a[0];
                    for l in -32..=32 {
                        let dw = lift(a[last], l) - a[0];
                        if !probes.iter().all(|&[s, t, angle, tol]| {
                            let v = a[0] + s * dv + t * dw;
                            (v - lift(angle, v.round() as i32)).abs() <= tol
                        }) {
                            continue;
                        }
                        if fits == 0 {
                            return None;
                        }
                        fits -= 1;
                        let p = PI * (dv * w[1] - dw * v[1]) / area;
                        let q = PI * (dw * v[0] - dv * w[0]) / area;
                        let shift = PI * a[0] - p * origin[0] - q * origin[1];
                        if let Some(law) = clock.polish(x, y, u, &b, [p, q, shift]) {
                            return Some(law);
                        }
                    }
                }
            }
        }
    }
    None
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let n = y.len();
    if n < 128 || !(1..=8).contains(&x.cols()) || !all_finite(y) {
        return None;
    }
    let peak = max_abs(y);
    if y.iter().filter(|v| v.abs() < peak / 64.).count() < n / 3 {
        return None;
    }
    let log: Vec<_> = y.iter().map(|v| v.abs().ln()).collect();
    let known = log.iter().enumerate().filter(|(_, v)| v.is_finite());
    let count = known.clone().count();
    if count >= n / 2 {
        let mean = known.clone().map(|(_, v)| v).sum::<f64>() / count as f64;
        let spread = known.clone().map(|(_, v)| (v - mean).powi(2)).sum::<f64>();
        for u in 0..x.cols() {
            let mid = known.clone().map(|(i, _)| x[(i, u)]).sum::<f64>() / count as f64;
            let (mut cov, mut var) = (0., 0.);
            for (i, l) in known.clone() {
                let v = x[(i, u)] - mid;
                cov += v * (l - mean);
                var += v * v;
            }
            let rate = cov / var;
            if spread - cov * rate < (0.15 * spread).min(2.56 * count as f64)
                && let Some(law) = angles(x, y, u, rate)
            {
                return Some(law);
            }
        }
    }
    tails(x, y, &log)
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::{Columns, expr::parse};
    use eqfind_npyrand::Generator;

    fn transfer(d: usize, source: &str) {
        let draw = |seed, width: f64| Mat::from_vec(380, d, Generator::new(seed).uniform_vec(-width, width, d * 380));
        let mut train = draw(2401, 8.7);
        train.row_mut(0).fill(0.);
        let truth = parse(source).unwrap();
        let mut y = Columns::new(&train).eval(&truth);
        let law = propose(&train, &y).unwrap_or_else(|| panic!("lost {source}"));
        let test = Columns::new(&draw(6402, 11.6));
        for (p, v) in test.eval(&law).iter().zip(test.eval(&truth)) {
            assert!((p - v).abs() <= 2e-10 * (1e-9 + v.abs()), "{law}: {p} != {v}");
        }
        let i = (0..y.len()).filter(|&i| y[i] != 0.).min_by(|&i, &j| y[i].abs().total_cmp(&y[j].abs())).unwrap();
        y[i] = -y[i];
        assert!(propose(&train, &y).is_none());
    }

    #[test]
    fn unknown_tilt_and_signed_chirps() {
        transfer(7, "exp(-0.88*x3)*(0.12*x0-0.032*x4+0.21+1.26*sin(x1*(2.832*x5-3.675*x2)+0.41))");
        transfer(5, "exp(1.34*x2)*(2.37-0.02*x4+0.73*cos(x0*(0.468-5.2*x3)-1.1))");
        transfer(4, "exp(-1.11*x0)*(0.027*x2+0.92*sin(x3*(1.41*x1-0.64*x2)))");
    }

    #[test]
    fn shared_and_independent_quadratic_floors() {
        transfer(7, "(0.8*x4-0.36*x1-1.6)*exp(x0*(0.73*x3-0.55*x5+4.1))+0.29*x4*x2-0.08*x1*x1-0.71*x3+0.62");
        transfer(6, "(1.3*x5-0.41)*(0.76*x1+0.3*x3-1.2+exp(x4*(1.3*x0+0.67*x2-3.6)))");
    }
}
