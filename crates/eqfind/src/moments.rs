use eqfind_core::check::fvu;
use eqfind_core::constants::constant;
use eqfind_core::expr::limit_denominator;
use eqfind_core::linalg::{all_finite, axpy, dot, lstsq_gelsy, max_abs, mean, median, norm, qr};
use eqfind_core::{Expr, Mat, Node, Num, values};

fn accept(x: &Mat, y: &[f64], law: Expr) -> Option<Expr> {
    let p = values(&law, x);
    if fvu(&p, y)? > 1e-22 {
        return None;
    }
    let floor = 1e-12 * median(&y.iter().map(|t| t.abs()).collect::<Vec<_>>()).min(1.);
    p.iter().zip(y).all(|(&p, &t)| (!t.is_normal() || p.signum() == t.signum() && p != 0.) && (p - t).abs() <= 1e-10 * t.abs() + floor).then_some(law)
}

fn reject(q: &Mat, v: &mut [f64]) {
    for u in q.row_iter() {
        axpy(-dot(v, u), u, v);
    }
}

fn center(v: &mut [f64]) -> f64 {
    let a = mean(v);
    v.iter_mut().for_each(|t| *t -= a);
    a
}

fn solve(a: &mut Mat, y: &[f64]) -> Option<Vec<f64>> {
    if !a.is_finite() || !all_finite(y) {
        return None;
    }
    let scales: Vec<_> = (0..a.cols()).map(|j| a.col_iter(j).map(f64::abs).fold(0., f64::max)).collect();
    if scales.contains(&0.) {
        return None;
    }
    for i in 0..a.rows() {
        for (u, s) in a.row_mut(i).iter_mut().zip(&scales) {
            *u /= s;
        }
    }
    let fit = lstsq_gelsy(a, y, Some(1e-12)).ok()?;
    if fit.rank != a.cols() {
        return None;
    }
    let mut c = fit.x;
    for (v, s) in c.iter_mut().zip(scales) {
        *v /= s;
    }
    all_finite(&c).then_some(c)
}

fn grid(p: &[f64], tol: f64) -> Option<Vec<i32>> {
    p.iter()
        .map(|&v| {
            let t = (2. * v).round();
            (t.abs() <= 24. && (v - 0.5 * t).abs() <= tol).then_some(t as i32)
        })
        .collect()
}

fn product(p: &[i32]) -> Expr {
    p.iter().enumerate().filter(|&(_, &k)| k != 0).fold(Expr::one(), |a, (j, &k)| a * Expr::sym(j).powr(k.into(), 2))
}

fn monomial(row: &[f64], p: &[i32]) -> f64 {
    row.iter().zip(p).filter(|&(_, &k)| k != 0).map(|(&x, &k)| if k % 2 == 0 { x.powi(k / 2) } else { x.sqrt().powi(k) }).product()
}

fn log_product(row: &[f64], p: &[i32]) -> f64 {
    row.iter().zip(p).map(|(x, &k)| x * f64::from(k)).sum::<f64>() * 0.5
}

fn logs(x: &Mat) -> Mat {
    Mat::from_fn(x.rows(), x.cols() + 1, |i, j| if j == x.cols() { 1. } else { x[(i, j)].abs().ln() })
}

fn tail(x: &Mat, y: &[f64]) -> Option<Expr> {
    let ids: Vec<_> = (0..y.len()).filter(|&i| y[i].is_normal() && y[i].abs().ln().abs() > 2.).collect();
    if ids.len() < 3 * x.cols() + 8 {
        return None;
    }
    let l = Mat::from_fn(ids.len(), x.cols() + 1, |i, j| if j == x.cols() { 1. } else { x[(ids[i], j)].abs().ln() });
    let w: Vec<_> = ids.iter().map(|&i| y[i].abs().ln()).collect();
    let h: Vec<_> = w.iter().map(|t| t.abs().ln()).collect();
    let fit = lstsq_gelsy(&l, &h, Some(1e-12)).ok()?;
    let q = grid(&fit.x[..x.cols()], 0.17)?;
    if q.iter().all(|&k| k == 0) {
        return None;
    }
    let z: Vec<_> = ids.iter().map(|&i| monomial(x.row(i), &q)).collect();
    exponential(x, y, &l, &w, &q, z)
}

fn exponential(x: &Mat, y: &[f64], l: &Mat, w: &[f64], q: &[i32], z: Vec<f64>) -> Option<Expr> {
    let mut design = Mat::from_fn(l.rows(), l.cols() + 1, |i, j| if j == l.cols() { z[i] } else { l[(i, j)] });
    let fit = solve(&mut design, w)?;
    let p = grid(&fit[..x.cols()], 1e-6)?;
    let mut v: Vec<_> = l.row_iter().zip(w).map(|(row, t)| t - log_product(row, &p)).collect();
    let a = center(&mut v);
    let mut z = z;
    let z0 = center(&mut z);
    let rate = dot(&z, &v) / dot(&z, &z);
    let i = y.iter().position(|t| t.is_normal())?;
    let gain = y[i].signum() * monomial(x.row(i), &p).signum() * (a - rate * z0).exp();
    if !gain.is_normal() || !rate.is_normal() {
        return None;
    }
    let law = |number: fn(f64) -> Expr| number(gain) * product(&p) * (number(rate) * product(q)).exp();
    accept(x, y, law(constant)).or_else(|| accept(x, y, law(Expr::float)))
}

fn additive(x: &Mat, y: &[f64], l: &Mat, basis: &Mat) -> Option<Expr> {
    let (n, d) = x.shape();
    let mut residual = y.to_vec();
    reject(basis, &mut residual);
    let size = norm(&residual);
    if size < 1e-11 * norm(y) || !size.is_normal() {
        return None;
    }
    let mut h = vec![0.; n];
    let mut best = None;
    let mut alignment = 0.9;
    for j in 0..d {
        for k in 0..j {
            for s in [-1., 1.] {
                for (i, t) in h.iter_mut().enumerate() {
                    *t = (x[(i, j)] + s * x[(i, k)]).abs().ln();
                }
                reject(basis, &mut h);
                let a = dot(&residual, &h).abs() / (size * norm(&h));
                if a > alignment {
                    alignment = a;
                    best = Some((j, k, s));
                }
            }
        }
    }
    let (j, k, s) = best?;
    let pair = (Expr::sym(j) + constant(s) * Expr::sym(k)).abs().log();
    let v = values(&pair, x);
    if alignment > 1. - 1e-7
        && let Some(law) = weak_logs(x, y, l, &v, &pair)
    {
        return Some(law);
    }
    for (power, sign) in [(2, -1.), (2, 1.), (1, -1.), (1, 1.)] {
        let mut a = Mat::from_fn(n, 2 * d + 2, |i, r| match r {
            _ if r <= d => l[(i, r)],
            _ if r == d + 1 => v[i],
            _ => (1. + sign * x[(i, r - d - 2)].powi(power)).abs().ln(),
        });
        let Some(c) = solve(&mut a, y) else { continue };
        let scaled_error = |i: usize| {
            let mut u = c[d] + c[d + 1] * v[i];
            for j in 0..d {
                u += c[j] * l[(i, j)] + c[d + 2 + j] * (1. + sign * x[(i, j)].powi(power)).abs().ln();
            }
            (u - y[i]).abs()
        };
        if (0..n).take(8).any(|i| scaled_error(i) > 1e-10 * size) {
            continue;
        }
        let mut law = Expr::float(c[d + 1]) * &pair;
        if c[d].abs() > 1e-13 * max_abs(y) {
            law = law + Expr::float(c[d]);
        }
        for r in 0..d {
            let axis = Expr::sym(r);
            if c[r].abs() > 1e-12 * c[d + 1].abs() {
                law = law + Expr::float(c[r]) * axis.abs().log();
            }
            if c[d + 2 + r].abs() > 1e-12 * c[d + 1].abs() {
                law = law + Expr::float(c[d + 2 + r]) * (Expr::one() + constant(sign) * axis.powi(power.into())).abs().log();
            }
        }
        if let Some(law) = accept(x, y, law) {
            return Some(law);
        }
    }
    None
}

fn weak_logs(x: &Mat, y: &[f64], l: &Mat, v: &[f64], pair: &Expr) -> Option<Expr> {
    let (n, d) = x.shape();
    let mut design = Mat::from_fn(n, d + 2, |i, r| if r <= d { l[(i, r)] } else { v[i] });
    let c = solve(&mut design, y)?;
    let mut main = pair.clone();
    for (r, &t) in c[..d].iter().enumerate() {
        let v = t / c[d + 1];
        let ratio = limit_denominator(v, 12)?;
        if (ratio.to_f64() - v).abs() > 1e-5 {
            return None;
        }
        if !ratio.is_zero() {
            main = main + Expr::num(Num::Rat(ratio)) * Expr::sym(r).abs().log();
        }
    }
    let signal = values(&main, x);
    let mut target = y.to_vec();
    center(&mut target);
    let mut small = Mat::from_fn(n, d + 1, |i, r| {
        if r == d {
            return signal[i];
        }
        let t = x[(i, r)].powi(2);
        if t < 1. { (-t).ln_1p() } else { (t - 1.).ln() }
    });
    for r in 0..=d {
        let a = small.col_iter(r).sum::<f64>() / n as f64;
        for i in 0..n {
            small[(i, r)] -= a;
        }
    }
    let weights = solve(&mut small, &target)?;
    for (r, &t) in weights[..d].iter().enumerate() {
        let v = t / weights[d];
        let ratio = limit_denominator(v, 12)?;
        if (ratio.to_f64() - v).abs() > 0.003 {
            return None;
        }
        if !ratio.is_zero() {
            main = main + Expr::num(Num::Rat(ratio)) * (Expr::one() - Expr::sym(r).powi(2)).abs().log();
        }
    }
    let mut signal = values(&main, x);
    let mid = center(&mut signal);
    let gain = dot(&signal, &target) / dot(&signal, &signal);
    let shift = mean(y) - gain * mid;
    let mut law = constant(gain) * main;
    if shift.abs() > 1e-13 * max_abs(y) {
        law = law + constant(shift);
    }
    accept(x, y, law)
}

fn index(x: &Mat, basis: &Mat, residual: &[f64]) -> Option<Vec<i32>> {
    let (n, d) = x.shape();
    let mut q = vec![0; d];
    let mut best = q.clone();
    let mut z = vec![0.; n];
    let mut high = 0.;
    let size = norm(residual);
    let mut base = vec![1.; n];
    for round in 0..=5 {
        let before = high;
        let mut offer = |q: &[i32], z: &mut [f64]| {
            if q.iter().all(|&a| a == 0) {
                return;
            }
            reject(basis, z);
            let len = norm(z);
            let a = dot(residual, z) / len;
            if a.abs() > high {
                high = a.abs();
                best.copy_from_slice(q);
            }
        };
        if round == 0 {
            for j in 0..d {
                for k in 0..=j {
                    for (a, b) in [(2, 2), (-2, -2), (2, -2), (-2, 2)] {
                        if j == k && a != b {
                            continue;
                        }
                        q[j] += a;
                        q[k] += b;
                        for (i, t) in z.iter_mut().enumerate() {
                            let u = x[(i, j)];
                            let v = x[(i, k)];
                            *t = match (a, b) {
                                (2, 2) => u * v,
                                (-2, -2) => 1. / (u * v),
                                (2, -2) => u / v,
                                _ => v / u,
                            };
                        }
                        offer(&q, &mut z);
                        q[j] -= a;
                        q[k] -= b;
                    }
                }
            }
        } else {
            for (b, row) in base.iter_mut().zip(x.row_iter()) {
                *b = monomial(row, &q);
            }
        }
        for j in 0..d {
            for a in [-2, 2, -1, 1] {
                q[j] += a;
                for (i, t) in z.iter_mut().enumerate() {
                    let u = x[(i, j)];
                    *t = match a {
                        2 => base[i] * u,
                        -2 => base[i] / u,
                        1 => base[i] * u.sqrt(),
                        _ => base[i] / u.sqrt(),
                    };
                }
                offer(&q, &mut z);
                q[j] -= a;
            }
        }
        if high < 0.45 * size {
            return None;
        }
        q.copy_from_slice(&best);
        if high == before || high > 0.9998 * size {
            break;
        }
    }
    (high > 0.94 * size).then_some(q)
}

fn moment(m: usize, t: f64) -> (f64, f64) {
    let h = (m + 1) as f64;
    let e = t.exp();
    let f = if t.abs() >= h {
        let mut sum = (e - 1.) / t;
        for k in 1..=m {
            sum = (e - k as f64 * sum) / t;
        }
        sum
    } else {
        let mut term = if t < 0. { e / h } else { 1. / h };
        let mut sum = term;
        for k in 1..=64 {
            let j = k as f64;
            term *= if t < 0. { -t / (h + j) } else { t * (h + j - 1.) / (j * (h + j)) };
            sum += term;
            if term <= 1e-16 * sum {
                break;
            }
        }
        sum
    };
    (f, e / f - h)
}

struct Curve {
    order: usize,
    sign: f64,
    rate: f64,
    powers: Vec<i32>,
    loss: f64,
}

struct Panel<'a> {
    x: &'a Mat,
    y: &'a [f64],
    l: Mat,
    basis: Mat,
    w: Vec<f64>,
    q: Vec<i32>,
    z: Vec<f64>,
}

impl Panel<'_> {
    fn profile(&self, order: usize, sign: f64, mut rate: f64, v: &mut [f64], d: &mut [f64]) -> Option<Curve> {
        let mut powers = Vec::new();
        for it in 0..7 {
            for (i, &z) in self.z.iter().enumerate() {
                let t = rate * z;
                if !(t.abs() < 200.) {
                    return None;
                }
                let (f, delta) = moment(order, t);
                v[i] = sign * self.w[i] - f.ln();
                d[i] = delta;
            }
            if it < 4 {
                reject(&self.basis, v);
                reject(&self.basis, d);
            } else {
                if it == 4 {
                    let fit = lstsq_gelsy(&self.l, v, Some(1e-12)).ok()?;
                    powers = grid(&fit.x[..self.x.cols()], 0.21)?;
                }
                for (i, t) in v.iter_mut().enumerate() {
                    *t -= log_product(self.l.row(i), &powers);
                }
                center(v);
                center(d);
            }
            if it < 6 {
                rate *= 1. + dot(d, v) / dot(d, d);
            }
        }
        let loss = norm(v);
        (loss < 0.03 * (v.len() as f64).sqrt()).then_some(Curve { order, sign, rate, powers, loss })
    }

    fn second(&self, c: &Curve) -> Option<Vec<i32>> {
        let (n, d) = self.x.shape();
        let mut v = vec![0.; n];
        let mut inv = vec![0.; n];
        let mut t = vec![0.; n];
        for (i, &z) in self.z.iter().enumerate() {
            let (f, delta) = moment(c.order, c.rate * z);
            v[i] = c.sign * self.w[i] - log_product(self.l.row(i), &c.powers) - f.ln();
            inv[i] = f.recip();
            t[i] = delta;
        }
        center(&mut v);
        v.iter_mut().for_each(|r| *r = r.exp_m1());
        center(&mut t);
        let scale = norm(&t);
        t.iter_mut().for_each(|u| *u /= scale);
        let project = |r: &mut [f64]| {
            center(r);
            axpy(-dot(r, &t), &t, r);
        };
        project(&mut v);
        let size = norm(&v);
        let mut u = Mat::from_fn(n, d, |i, j| self.l[(i, j)]);
        for j in 0..d {
            let a = u.col_iter(j).sum::<f64>() / n as f64;
            for i in 0..n {
                u[(i, j)] -= a;
            }
        }
        let mut side = vec![0.; d];
        let mut jac = Mat::zeros(n, d + 3);
        let mut g = vec![0.; n];
        let mut candidate = vec![0.; n];
        for it in 0..8 {
            for (i, b) in g.iter_mut().enumerate() {
                *b = inv[i] * dot(u.row(i), &side).exp();
                let row = jac.row_mut(i);
                row[0] = 1.;
                row[1] = t[i];
                row[2] = *b;
                for j in 0..d {
                    row[j + 3] = *b * u[(i, j)];
                }
            }
            let step = solve(&mut jac, &v)?;
            let delta = &step[3..];
            let h = u.matvec(delta);
            let scale = step[2].abs().max(max_abs(&h) / 2.);
            let mut high = 0.;
            let mut alpha = 0.;
            for a in [1., -1., 0.5, -0.5, 2., -2., 4., -4.].into_iter().take(if it == 0 { 8 } else { 5 }) {
                let shift = a / scale;
                for i in 0..n {
                    candidate[i] = g[i] * (shift * h[i]).exp();
                }
                project(&mut candidate);
                let corr = dot(&v, &candidate).abs() / norm(&candidate);
                if corr > high {
                    high = corr;
                    alpha = shift;
                }
            }
            if high < 0.5 * size {
                return None;
            }
            axpy(alpha, delta, &mut side);
            if high > 0.999 * size
                && let Some(diff) = grid(&side, 0.07)
            {
                return Some(diff.iter().zip(&c.powers).map(|(a, b)| a + b).collect());
            }
        }
        None
    }

    fn reconstruct(&self, c: &Curve, side: Option<&[i32]>) -> Option<Expr> {
        let mut rate = c.rate;
        let mut design = Mat::zeros(self.w.len(), if side.is_some() { 3 } else { 2 });
        let mut weight = vec![0.; self.w.len()];
        let mut coeff = Vec::new();
        for _ in 0..6 {
            for (i, &z) in self.z.iter().enumerate() {
                let arg = rate * z;
                let (f, h) = moment(c.order, arg);
                weight[i] = (arg.abs() / (1. + arg.abs())).powi(c.order as i32 + 1);
                let scale = weight[i] * if c.sign > 0. { 1. / self.y[i] } else { self.y[i] };
                let a = scale * monomial(self.x.row(i), &c.powers) * f;
                let row = design.row_mut(i);
                row[0] = a;
                row[1] = a * h;
                if let Some(b) = side {
                    row[2] = scale * monomial(self.x.row(i), b);
                }
            }
            coeff = solve(&mut design, &weight)?;
            let step = coeff[1] / coeff[0];
            if !(step.abs() < 0.5) {
                return None;
            }
            rate *= 1. + step;
            if step.abs() < 2e-15 {
                break;
            }
        }
        if !rate.is_normal() {
            return None;
        }
        self.emit(c, side, rate, &coeff, true).or_else(|| self.emit(c, side, rate, &coeff, false))
    }

    fn emit(&self, c: &Curve, side: Option<&[i32]>, rate: f64, coeff: &[f64], snap: bool) -> Option<Expr> {
        let number = if snap { constant } else { Expr::float as fn(f64) -> Expr };
        let mut p = c.powers.clone();
        let mut q = self.q.clone();
        let mut upper = vec![0; q.len()];
        for j in 0..q.len() {
            let k = q[j] * (c.order as i32 + 1);
            if k.signum() == p[j].signum() && k.abs() <= p[j].abs() {
                upper[j] = q[j];
                p[j] -= k;
                q[j] = 0;
            }
        }
        let mut b = side.map(<[i32]>::to_vec).unwrap_or_default();
        let mut shared = vec![0; p.len()];
        for j in 0..p.len() {
            let e = p[j].min(b.get(j).copied().unwrap_or(p[j]));
            p[j] -= e;
            if !b.is_empty() {
                b[j] -= e;
            }
            shared[j] = e;
        }
        let u = product(&upper);
        let v = number(rate) * product(&q);
        let horner = u.is_one();
        let mut poly = if horner { Expr::one() } else { u.powi(c.order as i64) / &v };
        let mut k = 1i64;
        for i in 1..=c.order {
            k *= -(c.order as i64 - i as i64 + 1);
            if horner {
                poly = poly * &v + k * Expr::one();
                continue;
            }
            let term = k * u.powi((c.order - i) as i64) / v.powi(i as i64 + 1);
            poly = Expr::raw(Node::Add(vec![poly, term].into()));
        }
        let integral = if horner {
            (poly * v.exp() - k * Expr::one()) / v.powi(c.order as i64 + 1)
        } else {
            poly * (&u * &v).exp() - k * Expr::one() / v.powi(c.order as i64 + 1)
        };
        let mut sum = number(coeff[0]) * product(&p) * integral;
        if !b.is_empty() {
            let a = coeff[2];
            let secondary = if snap
                && let Some(r) = limit_denominator(a, 64)
                && (a - r.to_f64()).abs() < 1e-7 * a.abs()
            {
                Expr::num(Num::Rat(r))
            } else {
                number(a)
            };
            sum = sum + secondary * product(&b);
        }
        let law = product(&shared) * sum;
        accept(self.x, self.y, if c.sign > 0. { law } else { Expr::one() / law })
    }

    fn search(&self, residual: &[f64], size: f64) -> Option<Expr> {
        let mut z = self.z.clone();
        reject(&self.basis, &mut z);
        let length = norm(&z);
        let a = dot(residual, &z) / length;
        if !(a.abs() > 0.97 * size) {
            return None;
        }
        let slope = a / length;
        if a.abs() > (1. - 1e-12) * size
            && let Some(law) = exponential(self.x, self.y, &self.l, &self.w, &self.q, self.z.clone())
        {
            return Some(law);
        }
        let center = mean(&self.z);
        let mut curves = Vec::new();
        let mut d = vec![0.; self.w.len()];
        for order in 0..=6 {
            let r = slope * (order + 2) as f64 / (order + 1) as f64;
            let far = -(order as f64 + 2.) / center;
            for (sign, rate) in [(1., r), (-1., -r), (-slope.signum(), far)] {
                if let Some(c) = self.profile(order, sign, rate, &mut z, &mut d)
                    && c.loss < 0.25 * size
                {
                    curves.push(c);
                }
            }
        }
        curves.sort_by(|a, b| a.loss.total_cmp(&b.loss));
        curves.dedup_by(|a, b| a.order == b.order && a.sign == b.sign && a.powers == b.powers && (a.rate - b.rate).abs() < 1e-5 * a.rate.abs());
        for c in curves.iter().take(4) {
            if c.loss < 1e-7
                && let Some(law) = self.reconstruct(c, None)
            {
                return Some(law);
            }
            if let Some(side) = self.second(c)
                && let Some(law) = self.reconstruct(c, Some(&side))
            {
                return Some(law);
            }
        }
        None
    }

    fn interior(&self, residual: &[f64], size: f64) -> Option<Expr> {
        let n = self.z.len();
        if n < 64 {
            return None;
        }
        let mut z = self.z.clone();
        reject(&self.basis, &mut z);
        if !(dot(residual, &z).abs() > 0.97 * size * norm(&z)) {
            return None;
        }
        let mut ids: Vec<_> = (0..n).collect();
        ids.sort_unstable_by(|&i, &j| self.z[i].abs().total_cmp(&self.z[j].abs()));
        let keep = &ids[n.div_ceil(16)..];
        let x = self.x.select_rows(keep);
        let take = |v: &[f64]| keep.iter().map(|&i| v[i]).collect::<Vec<_>>();
        let y = take(self.y);
        let l = self.l.select_rows(keep);
        let basis = qr(&l).0.t();
        let mut r = take(&self.w);
        reject(&basis, &mut r);
        let inner = Panel { x: &x, y: &y, l, basis, w: take(&self.w), q: self.q.clone(), z: take(&self.z) };
        accept(self.x, self.y, inner.search(&r, norm(&r))?)
    }

    fn fit(&self, residual: &[f64], size: f64) -> Option<Expr> {
        self.search(residual, size).or_else(|| self.interior(residual, size))
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    if !(1..=12).contains(&d) || n < 3 * d + 16 || n != y.len() || !x.is_finite() || !all_finite(y) || x.as_slice().contains(&0.) {
        return None;
    }
    let censored = y.iter().any(|t| !t.is_normal());
    if (censored || y.iter().any(|t| t.abs() < 1e-10 || t.abs() > 1e10))
        && let Some(law) = tail(x, y)
    {
        return Some(law);
    }
    if censored {
        return None;
    }
    let l = logs(x);
    let basis = qr(&l).0.t();
    if d >= 2
        && let Some(law) = additive(x, y, &l, &basis)
    {
        return Some(law);
    }
    if y.iter().any(|t| t.signum() != y[0].signum()) && x.as_slice().iter().all(|&v| v > 0.) {
        return None;
    }
    let w: Vec<_> = y.iter().map(|t| t.abs().ln()).collect();
    let mut residual = w.clone();
    reject(&basis, &mut residual);
    let size = norm(&residual);
    if size < 1e-9 * norm(&w) {
        return None;
    }
    let q = index(x, &basis, &residual)?;
    let mut panel = Panel { x, y, l, basis, w, q: vec![0; d], z: vec![0.; n] };
    for k in [1, -1, 2, -2] {
        for (u, t) in panel.q.iter_mut().zip(&q) {
            *u = k * t;
        }
        for (u, row) in panel.z.iter_mut().zip(x.row_iter()) {
            *u = monomial(row, &panel.q);
        }
        if let Some(law) = panel.fit(&residual, size) {
            return Some(law);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(n: usize, offset: usize, order: &[usize], lower: f64, width: f64) -> Mat {
        Mat::from_fn(n, order.len(), |i, j| {
            let t = ((i + offset + 1) * 137 + (order[j] + 1) * 293) as f64;
            lower + width * (t.sin() * 32654.567).rem_euclid(1.)
        })
    }

    fn integral(m: i32, t: f64) -> f64 {
        (0..70).rev().fold(0., |sum, k| 1. / (k + m + 1) as f64 + t * sum / (k + 1) as f64)
    }

    #[test]
    fn products_and_signed_sums_transfer_under_permutation() {
        let ids = [0, 1, 2, 3, 4];
        let train = sample(128, 0, &ids, 0.78, 0.55);
        let test = sample(64, 1000, &ids, 0.6, 1.);
        for (m, r, b, inv) in [(0, -2.36, 0., false), (2, -2.36, 0.0007, true), (4, 1.731, -0.01, true), (1, 3.319, 0.03, false)] {
            let truth = |v: &[f64]| {
                let z = if m == 0 { v[1] / v[4] } else { v[1] * v[2] * v[4] };
                let a = 3.2719 * v[2].powi(2) * v[3].sqrt() / v[0] * integral(m, r * z);
                let y = a + b * v[1] / v[4].powi(2);
                if inv { -1. / y } else { y }
            };
            let y: Vec<_> = train.row_iter().map(truth).collect();
            let expected: Vec<_> = test.row_iter().map(truth).collect();
            for order in [ids, [4, 2, 0, 3, 1]] {
                let x = sample(128, 0, &order, 0.78, 0.55);
                let shifted = sample(64, 1000, &order, 0.6, 1.);
                let law = propose(&x, &y).unwrap_or_else(|| panic!("missing moment {m}"));
                assert!(fvu(&values(&law, &shifted), &expected).unwrap() < 1e-20, "{law}");
            }
        }
    }

    #[test]
    fn extinct_rows_and_signs_veto_the_inverse_fit() {
        let ids = [0, 1, 2, 3, 4];
        let x = sample(128, 0, &ids, 0.78, 0.55);
        let test = sample(64, 1000, &ids, 0.6, 1.);
        let truth = |v: &[f64]| -2.1753 * v[2].powi(2) * (-527.3173 * v[1] * v[3].powi(2) / v[0]).exp() / v[4];
        let mut y: Vec<_> = x.row_iter().map(truth).collect();
        assert!(y.contains(&0.));
        let expected: Vec<_> = test.row_iter().map(truth).collect();
        let law = propose(&x, &y).unwrap();
        assert!(fvu(&values(&law, &test), &expected).unwrap() < 1e-22, "{law}");
        let tiny = y.iter().position(|v| v.is_normal() && v.abs() < 1e-280).unwrap();
        y[tiny] = -y[tiny];
        assert!(propose(&x, &y).is_none());
        y[tiny] = -y[tiny];
        let peak = max_abs(&y);
        let largest = y.iter().position(|t| t.abs() == peak).unwrap();
        y[largest] = 0.;
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn a_weak_log_factor_becomes_visible_after_a_scale_shift() {
        let data = |offset, scale| {
            let mut x = sample(128, offset, &[2, 4, 0, 1, 3], 0.78, 0.55);
            for i in 0..x.rows() {
                x[(i, 3)] *= scale;
            }
            let y = x
                .row_iter()
                .map(|v| -2.27 + 1.7321 * (4. * (v[0] - v[1]).abs().ln() - v[4].ln() + 2. * v[3].ln() + 0.5 * (-v[3].powi(2)).ln_1p()))
                .collect::<Vec<_>>();
            (x, y)
        };
        let (x, y) = data(0, 0.000022);
        let (test, expected) = data(1000, 0.4);
        let law = propose(&x, &y).unwrap();
        assert!(fvu(&values(&law, &test), &expected).unwrap() < 1e-22, "{law}");
    }
}
