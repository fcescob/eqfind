use eqfind_core::check::{fvu, predict};
use eqfind_core::constants::constant;
use eqfind_core::linalg::{all_finite, allclose, axpy, dot, lstsq_gelsy, max_abs, median, norm, qr_complete, qr_pivot_complete, std};
use eqfind_core::{Columns, Expr, Mat};

struct Term {
    e: Expr,
    v: Vec<f64>,
}

type Ray = [f64; 4];

fn parallel(a: Ray, b: Ray) -> bool {
    let (u, v) = (a[0] * b[1], a[1] * b[0]);
    if (u - v).abs() > 1e-5 * (u.abs() + v.abs()) {
        return false;
    }
    let n = dot(&a, &a) * dot(&b, &b);
    n > 0. && dot(&a, &b).powi(2) >= (1. - 1e-12) * n
}

struct Space {
    base: Vec<Term>,
    contrasts: Vec<(usize, Ray)>,
}

impl Space {
    fn new(base: Vec<Term>, data: &Data, axes: impl Iterator<Item = usize> + Clone) -> Option<Self> {
        let p = base.len();
        if base[0].v.len() < p + 8 || base.iter().any(|t| !all_finite(&t.v)) {
            return None;
        }
        let mut ids = Vec::with_capacity(p + 4);
        for i in 0..data.y.len() {
            if ids.iter().any(|&r| axes.clone().all(|j| data.x.col(j)[r] == data.x.col(j)[i])) {
                continue;
            }
            ids.push(i);
            if ids.len() == p + 4 {
                break;
            }
        }
        let n = ids.len();
        let mut a = Mat::from_fn(n, p, |i, j| base[j].v[ids[i]]);
        let q = if n == p + 4 {
            qr_complete(&a).0
        } else {
            let scales = a.col_norms();
            for row in a.as_mut_slice().chunks_exact_mut(p) {
                for (v, s) in row.iter_mut().zip(&scales) {
                    if *s > 0. {
                        *v /= s;
                    }
                }
            }
            let (q, r, _) = qr_pivot_complete(&a);
            let rank = (0..n.min(p)).take_while(|&j| r[(j, j)].abs() > 1e-12).count();
            if rank + 4 > n {
                return Some(Self { base, contrasts: Vec::new() });
            }
            q
        };
        let contrasts = ids.into_iter().zip(q.row_iter().map(|r| r[n - 4..].try_into().unwrap())).collect();
        Some(Self { base, contrasts })
    }

    #[inline]
    fn project(&self, value: impl Fn(usize) -> f64) -> Ray {
        let mut r = [0.; 4];
        for &(i, q) in &self.contrasts {
            let x = value(i);
            for k in 0..4 {
                r[k] += q[k] * x;
            }
        }
        r
    }

    fn fit(&self, y: &[f64], extra: Option<&[f64]>) -> Option<Vec<f64>> {
        if !all_finite(y) || extra.is_some_and(|v| !all_finite(v)) {
            return None;
        }
        let columns: Vec<_> = self.base.iter().map(|t| t.v.as_slice()).chain(extra).collect();
        let scale: Vec<_> = columns.iter().map(|v| norm(v)).collect();
        if scale.contains(&0.) || !all_finite(&scale) {
            return None;
        }
        let a = Mat::from_fn(y.len(), columns.len(), |i, j| columns[j][i] / scale[j]);
        let mut fit = lstsq_gelsy(&a, y, Some(1e-12)).ok()?;
        let cutoff = 1e-10 * max_abs(&fit.x);
        for (c, s) in fit.x.iter_mut().zip(scale) {
            *c = if c.abs() < cutoff { 0. } else { *c / s };
        }
        all_finite(&fit.x).then_some(fit.x)
    }
}

struct Data<'a> {
    x: Columns,
    y: &'a [f64],
    axes: Vec<usize>,
}

impl Data<'_> {
    fn accept(&self, e: Expr) -> Option<Expr> {
        let mut v = predict(&e, &self.x)?;
        let negate = dot(&v, self.y) < 0.;
        if negate {
            for a in &mut v {
                *a = -*a;
            }
        }
        let mid = median(&self.y.iter().map(|t| t.abs()).collect::<Vec<_>>());
        (allclose(&v, self.y, 1e-10, 1e-12 * mid) && fvu(&v, self.y)? < 1e-22).then(|| if negate { -e } else { e })
    }
}

fn log(x: f64) -> f64 {
    x.abs().ln()
}

type Link = (fn(f64) -> f64, fn(Expr) -> Expr, bool);
const LINKS: &[Link] = &[
    (|z| z, |z| z, true),
    (|z| z * z, |z| z.powi(2), true),
    (|z| 1. + z, |z| Expr::one() + z, false),
    (|z| 1. - z, |z| Expr::one() - z, false),
    (|z| 1. + z * z, |z| Expr::one() + z.powi(2), false),
    (|z| 1. - z * z, |z| Expr::one() - z.powi(2), false),
    (|z| (1. + z) / (1. - z), |z| (Expr::one() + &z) / (Expr::one() - z), false),
    (f64::ln, |z| z.log(), false),
    (f64::tanh, |z| z.tanh(), false),
    (f64::sin, |z| z.sin(), false),
    (f64::cos, |z| z.cos(), false),
    (f64::exp_m1, |z| z.exp() - Expr::one(), false),
];

struct Product<'a> {
    d: &'a Data<'a>,
    s: Space,
    target: Vec<f64>,
    ray: Ray,
}

impl Product<'_> {
    fn envelope(&self, b: &[f64]) -> Expr {
        Expr::product(self.s.base.iter().zip(b).skip(1).filter(|(_, c)| **c != 0.).map(|(t, c)| t.e.pow(&constant(*c))))
    }

    fn probe(&self, v: impl Fn(usize) -> f64, e: impl Fn() -> Expr, links: &[Link]) -> Option<Expr> {
        for &(f, g, exp) in links {
            let ray = self.s.project(|i| {
                let t = f(v(i));
                if exp { t } else { log(t) }
            });
            if !parallel(self.ray, ray) {
                continue;
            }
            let mut factor = g(e());
            let mut extra = self.d.x.eval(&factor);
            if !exp {
                if extra.iter().all(|t| *t < 0.) {
                    factor = -factor;
                }
                for t in &mut extra {
                    *t = log(*t);
                }
            }
            if let Some(b) = self.s.fit(&self.target, Some(&extra)) {
                let c = constant(*b.last().unwrap());
                let term = if exp { (c * factor).exp() } else { factor.pow(&c) };
                if let Some(e) = self.d.accept(constant(b[0].exp()) * self.envelope(&b) * term) {
                    return Some(e);
                }
            }
        }
        None
    }

    fn search(&self, rounded: &mut Option<Expr>) -> Option<Expr> {
        let b = self.s.fit(&self.target, None)?;
        let size = norm(&self.target);
        if norm(&self.ray) < 1e-9 * size {
            return self.d.accept(constant(b[0].exp()) * self.envelope(&b));
        }
        for reciprocal in [false, true] {
            let z: Vec<_> = self.d.y.iter().map(|&y| log(if reciprocal { y.recip() } else { y }.ln_1p())).collect();
            if norm(&self.s.project(|i| z[i])) < 1e-9 * norm(&z)
                && let Some(c) = self.s.fit(&z, None)
            {
                let e = (constant(c[0].exp()) * self.envelope(&c)).exp() - Expr::one();
                if let Some(e) = self.d.accept(if reciprocal { e.recip() } else { e }) {
                    return Some(e);
                }
            }
        }
        let grid: Vec<_> = b.iter().map(|c| c.round().clamp(-12., 12.)).collect();
        if grid[1..].iter().any(|v| *v != 0.) {
            *rounded = Some(self.envelope(&grid));
        }
        let x = &self.d.x;
        for &i in &self.d.axes {
            let u = x.col(i);
            if let Some(e) = self.probe(|r| u[r], || Expr::sym(i), LINKS) {
                return Some(e);
            }
            for &j in &self.d.axes {
                if i == j {
                    continue;
                }
                let v = x.col(j);
                if let Some(e) = self.probe(|r| u[r] / v[r], || Expr::sym(i) / Expr::sym(j), LINKS) {
                    return Some(e);
                }
                if i < j
                    && let Some(e) = self.probe(|r| u[r] * v[r], || Expr::sym(i) * Expr::sym(j), LINKS)
                {
                    return Some(e);
                }
            }
        }
        let mut order: Vec<_> = (0..x.dimension()).collect();
        order.sort_by(|&i, &j| b[j + 1].abs().total_cmp(&b[i + 1].abs()));
        order.truncate(8);
        let mut v = vec![1.; self.s.contrasts.last()?.0 + 1];
        for interactions in [false, true] {
            if interactions {
                self.rank_interactions(&mut order, &b);
            }
            for k in 3..=order.len().min(6) {
                for mask in 0..(1 << k) {
                    let power = |i: usize| if mask & (1 << i) == 0 { 1 } else { -1 };
                    v.fill(1.);
                    for (i, &j) in order[..k].iter().enumerate() {
                        for &(r, _) in &self.s.contrasts {
                            let u = &mut v[r];
                            let z = x.col(j)[r];
                            if power(i) == 1 {
                                *u *= z;
                            } else {
                                *u /= z;
                            }
                        }
                    }
                    if let Some(e) = self.probe(|r| v[r], || Expr::product(order[..k].iter().enumerate().map(|(i, &j)| Expr::sym(j).powi(power(i)))), LINKS) {
                        return Some(e);
                    }
                }
            }
        }
        self.phases()
    }

    fn rank_interactions(&self, order: &mut [usize], b: &[f64]) {
        let mut residual = self.target.clone();
        for (t, c) in self.s.base.iter().zip(b) {
            axpy(-c, &t.v, &mut residual);
        }
        let mut scores = vec![0.; b.len() - 1];
        let mut cross = vec![0.; residual.len()];
        let x = |i: usize| &self.s.base[i + 1].v;
        let scales: Vec<_> = order.iter().map(|&i| std(x(i))).collect();
        for (k, &i) in order.iter().enumerate() {
            for ((p, z), u) in cross.iter_mut().zip(&residual).zip(x(i)) {
                *p = z * u;
            }
            for (l, &j) in order[..=k].iter().enumerate() {
                let scale = scales[k] * scales[l];
                if scale > 0. {
                    let energy = (dot(&cross, x(j)) / scale).powi(2);
                    scores[i] += energy;
                    if i != j {
                        scores[j] += energy;
                    }
                }
            }
        }
        order.sort_by(|&i, &j| scores[j].total_cmp(&scores[i]));
    }

    fn phases(&self) -> Option<Expr> {
        use std::f64::consts::{PI, TAU};
        let trig: &[Link] = &[
            (f64::sin, |z| z.sin(), false),
            (f64::cos, |z| z.cos(), false),
            (|z| (z * 0.5).sin(), |z| (z * Expr::half()).sin(), false),
            (|z| z.sin() / z, |z| z.sin() / z, false),
            (|z| (z * 0.5).sin() / z, |z| (&z * Expr::half()).sin() / z, false),
            (|z| (z * PI).sin(), |z| (z * Expr::pi()).sin(), false),
            (|z| (z * TAU).sin(), |z| (z * Expr::int(2) * Expr::pi()).sin(), false),
        ];
        let x = &self.d.x;
        for &i in &self.d.axes {
            let u = x.col(i);
            for &j in &self.d.axes {
                if j >= i {
                    continue;
                }
                let v = x.col(j);
                for &k in &self.d.axes {
                    if k == i || k == j {
                        continue;
                    }
                    let w = x.col(k);
                    if let Some(e) = self.probe(|r| u[r] * v[r] / w[r], || Expr::sym(i) * Expr::sym(j) / Expr::sym(k), trig) {
                        return Some(e);
                    }
                    for sign in [-1, 1] {
                        if let Some(e) =
                            self.probe(|r| (u[r] + sign as f64 * v[r]) * w[r], || (Expr::sym(i) + Expr::int(sign) * Expr::sym(j)) * Expr::sym(k), trig)
                        {
                            return Some(e);
                        }
                    }
                }
            }
        }
        None
    }
}

struct Goal {
    p: i32,
    factor: Expr,
    ray: Ray,
}

struct Sum<'a> {
    d: &'a Data<'a>,
    s: Space,
}

impl Sum<'_> {
    fn goal(&self, p: i32, factor: Expr) -> Goal {
        let f = self.d.x.eval(&factor);
        Goal { p, factor, ray: self.s.project(|i| f[i] * self.d.y[i].powi(p)) }
    }

    fn decode(&self, g: &Goal, extra: Option<(Expr, bool)>) -> Option<Expr> {
        let mut t = self.d.x.eval(&g.factor);
        for (z, y) in t.iter_mut().zip(self.d.y) {
            *z *= y.powi(g.p);
        }
        let v = extra.as_ref().map(|(e, implicit)| {
            let mut v = self.d.x.eval(e);
            if *implicit {
                for (u, y) in v.iter_mut().zip(self.d.y) {
                    *u *= y;
                }
            }
            v
        });
        let b = self.s.fit(&t, v.as_deref())?;
        let mut num = Expr::sum(self.s.base.iter().zip(&b).filter(|(_, c)| **c != 0.).map(|(t, c)| constant(*c) * &t.e));
        let mut den = g.factor.clone();
        if let Some((e, implicit)) = extra {
            let m = constant(*b.last()?) * e;
            if implicit {
                den = den - m;
            } else {
                num = num + m;
            }
        }
        self.d.accept((num / den).powr(1, g.p as i128))
    }

    fn search(&self, rounded: Option<Expr>) -> Option<Expr> {
        let y = self.d.y;
        let goals = [self.goal(1, Expr::one()), self.goal(2, Expr::one())];
        for g in &goals {
            if norm(&g.ray) < 1e-9 * max_abs(y).powi(g.p)
                && let Some(e) = self.decode(g, None)
            {
                return Some(e);
            }
        }
        if let Some(m) = rounded {
            for (p, f) in [(1, m.recip()), (-1, m)] {
                let g = self.goal(p, f);
                if norm(&g.ray) < 1e-8
                    && let Some(e) = self.decode(&g, None)
                {
                    return Some(e);
                }
            }
        }
        if self.s.contrasts.is_empty() {
            return None;
        }
        let x = &self.d.x;
        let mut linear = Vec::<Goal>::new();
        let mut roots = Vec::new();
        for &i in &self.d.axes {
            let g = self.goal(1, Expr::sym(i));
            for h in &linear {
                if parallel(g.ray, h.ray)
                    && let Some(e) = self.decode(&g, Some((h.factor.clone(), true)))
                {
                    return Some(e);
                }
            }
            linear.push(g);
            for &j in &self.d.axes {
                if i == j {
                    continue;
                }
                for sign in [-1, 1] {
                    let ray = self.s.project(|r| y[r] * (1. + sign as f64 * (x.col(i)[r] / x.col(j)[r]).powi(2)).sqrt());
                    if all_finite(&ray) {
                        roots.push((ray, i, j, sign));
                    }
                }
            }
        }
        for &k in &self.d.axes {
            let w = x.col(k);
            for p in [1, 2] {
                for m in &self.s.base {
                    let v = |r: usize| m.v[r] / w[r].powi(p);
                    let atom = || &m.e / Expr::sym(k).powi(p.into());
                    let a = self.s.project(v);
                    for g in &goals {
                        if parallel(g.ray, a)
                            && let Some(e) = self.decode(g, Some((atom(), false)))
                        {
                            return Some(e);
                        }
                    }
                    for &(ray, i, j, sign) in &roots {
                        if parallel(ray, a) {
                            let factor = (Expr::one() + Expr::int(sign) * (Expr::sym(i) / Expr::sym(j)).powi(2)).sqrt();
                            if let Some(e) = self.decode(&Goal { p: 1, factor, ray }, Some((atom(), false))) {
                                return Some(e);
                            }
                        }
                    }
                    if parallel(goals[0].ray, self.s.project(|r| y[r] * v(r)))
                        && let Some(e) = self.decode(&goals[0], Some((atom(), true)))
                    {
                        return Some(e);
                    }
                }
            }
        }
        self.waves(&goals)
    }

    fn waves(&self, goals: &[Goal]) -> Option<Expr> {
        let n = self.s.contrasts.len();
        let mut amplitudes = Vec::new();
        for (i, &j) in self.d.axes.iter().enumerate() {
            for (k, &l) in self.d.axes[..=i].iter().enumerate() {
                let pair = Expr::sym(j) * Expr::sym(l);
                if i != k {
                    amplitudes.push(pair.sqrt());
                }
                for &r in &self.d.axes[..=k] {
                    amplitudes.push(&pair * Expr::sym(r));
                }
            }
        }
        let mut bank = Mat::zeros(self.s.base.len() + amplitudes.len(), n);
        for (i, t) in self.s.base.iter().enumerate() {
            for (dst, &(j, _)) in bank.row_mut(i).iter_mut().zip(&self.s.contrasts) {
                *dst = t.v[j];
            }
        }
        for (i, e) in amplitudes.iter().enumerate() {
            let values = self.d.x.eval(e);
            for (dst, &(j, _)) in bank.row_mut(self.s.base.len() + i).iter_mut().zip(&self.s.contrasts) {
                *dst = values[j];
            }
        }
        let mut q = Mat::zeros(n, 4);
        for &j in &self.d.axes {
            let mut phases = vec![Expr::sym(j)];
            for &k in &self.d.axes {
                if j > k {
                    let (u, v) = (Expr::sym(j), Expr::sym(k));
                    phases.extend([&u - &v, &u + &v, u * v]);
                }
            }
            for t in phases {
                for s in [t.sin(), t.cos()] {
                    let v = self.d.x.eval(&s);
                    let shifted = self.s.project(|r| self.d.y[r] / v[r]);
                    for (i, &(r, c)) in self.s.contrasts.iter().enumerate() {
                        for j in 0..4 {
                            q[(i, j)] = v[r] * c[j];
                        }
                    }
                    let rays = bank.matmul(&q);
                    for (i, r) in rays.row_iter().enumerate() {
                        let a = r.try_into().unwrap();
                        let atom = || self.s.base.get(i).map_or_else(|| &amplitudes[i - self.s.base.len()], |t| &t.e) * &s;
                        if let Some(g) = goals.iter().find(|g| parallel(g.ray, a))
                            && let Some(e) = self.decode(g, Some((atom(), false)))
                        {
                            return Some(e);
                        }
                        if parallel(shifted, a) {
                            let g = Goal { p: 1, factor: s.recip(), ray: shifted };
                            if let Some(e) = self.decode(&g, Some((atom(), false))) {
                                return Some(e);
                            }
                        }
                    }
                }
            }
        }
        None
    }
}

pub(super) fn propose(x: &Mat, y: &[f64]) -> Option<Expr> {
    if y.len() < x.cols() + 9 {
        return None;
    }
    let mut d = Data { x: Columns::new(x), y, axes: (0..x.cols()).collect() };
    let target: Vec<_> = y.iter().map(|v| log(*v)).collect();
    let mut base = vec![Term { e: Expr::one(), v: vec![1.; y.len()] }];
    for &j in &d.axes {
        base.push(Term { e: Expr::sym(j), v: d.x.col(j).iter().map(|t| log(*t)).collect() });
    }
    if d.axes.len() > 12 {
        let mut score = vec![0.; x.cols()];
        for z in [y, &target] {
            if !all_finite(z) {
                continue;
            }
            let mu = z.iter().sum::<f64>() / z.len() as f64;
            let r: Vec<_> = z.iter().map(|t| t - mu).collect();
            let scale = norm(&r);
            if scale == 0. {
                continue;
            }
            for (i, s) in score.iter_mut().enumerate() {
                let sd = std(d.x.col(i));
                if sd > 0. {
                    *s += (dot(&r, d.x.col(i)) / (scale * sd)).abs();
                }
            }
        }
        d.axes.sort_by(|&i, &j| score[j].total_cmp(&score[i]));
        d.axes.truncate(12);
    }
    let mut rounded = None;
    if all_finite(&target)
        && let Some(s) = Space::new(base, &d, 0..x.cols())
    {
        let ray = s.project(|i| target[i]);
        if let Some(e) = (Product { d: &d, s, target, ray }).search(&mut rounded) {
            return Some(e);
        }
    }
    let mut base = vec![Term { e: Expr::one(), v: vec![1.; y.len()] }];
    for (i, &j) in d.axes.iter().enumerate() {
        let u = Expr::sym(j);
        base.push(Term { e: u.clone(), v: d.x.col(j).to_vec() });
        for &k in &d.axes[..=i] {
            let e = &u * Expr::sym(k);
            base.push(Term { v: d.x.eval(&e), e });
        }
    }
    Sum { d: &d, s: Space::new(base, &d, d.axes.iter().copied())? }.search(rounded)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(axes: usize) -> Mat {
        let mut s = 83_u64;
        Mat::from_fn(240, axes, |_, _| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            0.6 + ((s >> 12) as f64) * 2f64.powi(-51)
        })
    }

    fn transfer(x: &Mat, f: impl Fn(&[f64]) -> f64) {
        let y: Vec<_> = x.row_iter().map(f).collect();
        let training = Mat::from_fn(192, x.cols(), |i, j| x[(i, j)]);
        let e = propose(&training, &y[..192]).unwrap();
        let pred = eqfind_core::values(&e, x);
        assert!(allclose(&pred[192..], &y[192..], 1e-10, 1e-12), "{e}");
    }

    #[test]
    fn multiplicative_charts_with_scattered_axes() {
        transfer(&table(64), |r| -2.5 * r[41].sqrt() * r[63].powi(3) / (r[29] * r[4]));
        let x = table(12);
        transfer(&x, |r| r[8] * (-0.75 * (r[11] / r[4]).powi(2)).exp() / r[6].sqrt());
        transfer(&x, |r| 3. * r[10] * (std::f64::consts::PI * r[7] * r[2] / r[5]).sin().powi(3) / r[1]);
        transfer(&x, |r| r[6] * r[11] * (r[9] * r[11] / (r[2] * r[5])).tanh());
        transfer(&table(25), |r| 2. * r[3].powi(-2) * r[8] * (-0.8 * r[7] * r[5] * r[1] / r[2] / r[9]).exp());
    }

    #[test]
    fn additive_charts_preserve_sign_and_denominators() {
        let x = table(11);
        transfer(&x, |r| (r[7] * r[2] - r[10]) / (1. + r[1] * r[6] / r[9].powi(2)));
        transfer(&x, |r| (4. + r[7] * r[8] + r[1].powi(2) - 0.25 * r[9] * r[4] * (r[10] + r[2]).sin()).sqrt());
        let mut y: Vec<_> = x.row_iter().map(|r| r[2] * r[9]).collect();
        y[221] = -y[221];
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn repeats_cannot_hide_a_distinct_phase_or_its_signed_veto() {
        let mut x = table(12);
        for i in 0..3 {
            let copy = x.row(i).to_vec();
            x.row_mut(i + 91).copy_from_slice(&copy);
        }
        let law = |r: &[f64]| r[2] * r[5] + 0.375 * r[7] * r[1] * (r[9] + r[3]).cos();
        transfer(&x, law);
        let mut y = x.row_iter().map(law).collect::<Vec<_>>();
        y[92] += 1.;
        assert!(propose(&x, &y).is_none());
    }

    #[test]
    fn direct_product_remains_visible_with_fewer_than_four_residual_settings() {
        let mut x = table(12);
        for i in 13..x.rows() {
            let row = x.row(i % 13).to_vec();
            x.row_mut(i).copy_from_slice(&row);
        }
        let law = |r: &[f64]| 2. * r[1] * r[7].powi(2) / r[2];
        let expr = propose(&x, &x.row_iter().map(law).collect::<Vec<_>>()).unwrap();
        let fresh = table(12).slice_rows(13, 240);
        assert!(fvu(&Columns::new(&fresh).eval(&expr), &fresh.row_iter().map(law).collect::<Vec<_>>()).unwrap() < 1e-20);
    }

    #[test]
    fn repeated_columns_leave_enough_independent_contrasts_on_a_short_design() {
        let table = table(6);
        let x = Mat::from_fn(160, 12, |i, j| table[(i % 48, j % 6)]);
        let law = |r: &[f64]| r[2] * r[4] + 0.375 * r[0] * (r[1] + r[3]).sin();
        let expr = propose(&x, &x.row_iter().map(law).collect::<Vec<_>>()).unwrap();
        let fresh = Mat::from_fn(64, 12, |i, j| table[(i + 48, j % 6)]);
        assert!(fvu(&Columns::new(&fresh).eval(&expr), &fresh.row_iter().map(law).collect::<Vec<_>>()).unwrap() < 1e-20);
    }
}
