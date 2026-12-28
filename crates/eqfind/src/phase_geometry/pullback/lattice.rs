use super::{Expr, Mat, Node, PI, SHORT, Sheet, Wave, finish, lift};
use eqfind_core::linalg::dot;
use eqfind_linalg::inv;
use std::f64::consts::TAU;

const RADIUS: i32 = 6;
const SIDE: usize = 2 * RADIUS as usize + 1;
const BINS: usize = 128;
const _: () = assert!(SIDE * SIDE <= u8::MAX as usize);

fn bin(t: f64) -> usize {
    ((t * (BINS as f64 / TAU)).floor() as i64 as usize) & (BINS - 1)
}

struct Check<const N: usize> {
    coeff: [f64; N],
    value: f64,
    leverage: f64,
}

struct Join<const N: usize> {
    displacement: [[f64; SIDE]; N],
    checks: [Check<N>; SHORT],
    origin: f64,
}

impl<const N: usize> Join<N> {
    fn search(&self, mut fit: impl FnMut([f64; N]) -> Option<Expr>) -> Option<Expr> {
        let check = &self.checks[0];
        let mut heads = [u8::MAX; BINS];
        let mut next = [u8::MAX; SIDE * SIDE];
        let mut sums = [0.; SIDE * SIDE];
        let split = N / 2;
        let width = |j| if j == 2 { SIDE } else { 1 };
        for (i, &a) in self.displacement[0].iter().enumerate() {
            for j in 0..width(split) {
                let left = self.origin + a * check.coeff[0] + if split == 2 { self.displacement[1][j] * check.coeff[1] } else { 0. };
                let k = i * SIDE + j;
                sums[k] = left;
                next[k] = std::mem::replace(&mut heads[bin(left)], k as u8);
            }
        }
        let angle = check.value.asin();
        for &a in &self.displacement[split] {
            for j in 0..width(N - split) {
                let b = self.displacement[N - 1][j];
                let right = a * check.coeff[split] + if N - split == 2 { b * check.coeff[N - 1] } else { 0. };
                for want in [angle - right, PI - angle - right] {
                    let center = bin(want);
                    for h in [center.wrapping_sub(1), center, center + 1] {
                        let mut q = heads[h & (BINS - 1)];
                        while q != u8::MAX {
                            let k = q as usize;
                            q = next[k];
                            let gap = sums[k] - want;
                            if (gap - TAU * (gap / TAU).round()).abs() > 0.025 {
                                continue;
                            }
                            let mut l = [0.; N];
                            l[0] = self.displacement[0][k / SIDE];
                            if split == 2 {
                                l[1] = self.displacement[1][k % SIDE];
                            }
                            l[split] = a;
                            if N - split == 2 {
                                l[split + 1] = b;
                            }
                            if self.checks[1..6].iter().all(|c| ((self.origin + dot(&c.coeff, &l)).sin() - c.value).abs() < 0.04)
                                && let Some(law) = fit(l)
                            {
                                return Some(law);
                            }
                        }
                    }
                }
            }
        }
        None
    }
}

#[derive(Clone, Copy)]
struct Term(usize, i32);

impl Term {
    fn eval(self, r: &[f64]) -> f64 {
        r[self.0].powi(self.1)
    }

    fn expr(self, floating: bool) -> Expr {
        let x = Expr::sym(self.0);
        if floating && self.1 >= 3 { Expr::raw(Node::Pow(x, Expr::float(self.1 as f64))) } else { x.powi(self.1 as i64) }
    }
}

struct Basis<const N: usize> {
    carrier: Option<usize>,
    terms: [Term; N],
}

impl<const N: usize> Basis<N> {
    fn row(&self, r: &[f64]) -> [f64; N] {
        let u = self.carrier.map_or(1., |i| r[i]);
        self.terms.map(|t| t.eval(r) * u)
    }

    fn recover(&self, sheet: &Sheet<'_>, order: &mut [(f64, usize)]) -> Option<Expr> {
        for (size, i) in order.iter_mut() {
            let row = self.row(sheet.x.row(*i));
            *size = dot(&row, &row);
        }
        let cmp = |a: &(f64, usize), b: &(f64, usize)| a.0.total_cmp(&b.0);
        order.select_nth_unstable_by(SHORT - 1, cmp);
        order[..SHORT].sort_unstable_by(cmp);
        let rows: [_; SHORT] = std::array::from_fn(|i| order[i].1);
        let points = rows.map(|i| self.row(sheet.x.row(i)));
        let values = rows.map(|i| sheet.slab.z[i]);
        let origin = values[0].asin();
        let delta = |i: usize, k: usize| points[i][k] - points[0][k];
        let m = Mat::from_fn(N, N, |i, j| delta(i + 1, j));
        if !m.is_finite() {
            return None;
        }
        let inv = inv(&m).ok()?;
        let displacement = std::array::from_fn(|i| {
            let angle = values[i + 1].asin();
            std::array::from_fn(|j| lift(angle, j as i32 - RADIUS) - origin)
        });
        let mut checks: [_; SHORT] = std::array::from_fn(|i| {
            let coeff = std::array::from_fn(|j| (0..N).map(|k| delta(i, k) * inv[(k, j)]).sum::<f64>());
            let leverage = if i <= N { f64::INFINITY } else { coeff.iter().map(|t| t.abs()).sum() };
            Check { coeff, value: values[i], leverage }
        });
        checks.sort_unstable_by(|a, b| a.leverage.total_cmp(&b.leverage));
        if !checks[5].leverage.is_finite() {
            return None;
        }
        let join = Join::<N> { displacement, checks, origin };
        join.search(|l| {
            let p = std::array::from_fn(|i| dot(inv.row(i), &l));
            let shift = origin - dot(&points[0], &p);
            let (wave, coeff) = sheet.refine(&rows, shift, p, |i, r| {
                let v = self.row(sheet.x.row(i));
                (dot(&v, &r), v)
            })?;
            self.emit(sheet, wave, coeff)
        })
    }

    fn emit(&self, sheet: &Sheet<'_>, wave: Wave, coeff: [f64; N]) -> Option<Expr> {
        let scale = coeff.iter().copied().max_by(|a, b| a.abs().total_cmp(&b.abs()))?;
        if !scale.is_normal() {
            return None;
        }
        for grouped in [true, false] {
            let g = if grouped { scale } else { 1. };
            let law = finish(sheet.x, sheet.y, sheet.slab.trend[2], |num| {
                let mut sum = Expr::zero();
                for (term, c) in self.terms.iter().zip(coeff) {
                    let v = term.expr(grouped);
                    let k = c / g;
                    if k.abs() > 1e-13 {
                        sum = sum + if (k.abs() - 1.).abs() < 1e-13 { Expr::int(k.signum() as i128) * v } else { num(k) * v };
                    }
                }
                let carrier = self.carrier.map_or_else(|| num(g), |i| num(g) * Expr::sym(i));
                let phase = if grouped { Expr::raw(Node::Mul(Box::new([carrier, sum]))) } else { carrier * sum };
                wave.expr(sheet.slab.axis, phase, num)
            });
            if law.is_some() {
                return law;
            }
        }
        None
    }
}

pub(super) fn recover(sheet: &Sheet<'_>, rows: &[usize], loading: Option<usize>) -> Option<Expr> {
    let mut order: Vec<_> = rows.iter().map(|&i| (0., i)).collect();
    let d = sheet.x.cols();
    let mut attempt = |terms, carrier| Basis { terms, carrier }.recover(sheet, &mut order);
    for i in 0..d {
        for j in 0..i {
            if let Some(law) = attempt([Term(i, 1), Term(j, 1), Term(i, 2), Term(j, 2)], None) {
                return Some(law);
            }
        }
    }
    for i in 0..d {
        for j in 0..i {
            for p in 1..=6 {
                for q in 1..=6 {
                    if p + q <= 3 {
                        continue;
                    }
                    let basis = Basis { terms: [Term(i, p), Term(j, q)], carrier: None };
                    if let Some(law) = basis.recover(sheet, &mut order) {
                        return Some(law);
                    }
                }
            }
        }
    }
    for shared in 0..=usize::from(loading.is_some()) {
        for carrier in (0..d).map(Some).chain([None]) {
            for i in 0..d {
                for j in 0..i {
                    for k in 0..d {
                        let contains = |a| [i, j, k].contains(&a);
                        if k == i || k == j || carrier.is_some_and(contains) {
                            continue;
                        }
                        if usize::from(loading.is_some_and(|u| contains(u) || carrier == Some(u))) != shared {
                            continue;
                        }
                        for n in 1..=6 {
                            if n == 1 && k < i {
                                continue;
                            }
                            let basis = Basis { terms: [Term(i, 1), Term(j, 1), Term(k, n)], carrier };
                            if let Some(law) = basis.recover(sheet, &mut order) {
                                return Some(law);
                            }
                        }
                    }
                }
            }
        }
    }
    None
}
