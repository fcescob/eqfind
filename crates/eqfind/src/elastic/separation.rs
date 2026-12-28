//! In a chart z = y M, a sign-changing factor h multiplying a positive
//! envelope partitions z at its unknown origin: all negative lobes lie on
//! one side and all positive lobes on the other. Index the partitions,
//! not the Cartesian product of envelopes, scales and shifts.
use super::{Expr, Generator, PILOT, Plane, center, dot, line, median, round, simple};
use crate::covariants::{Power, product, visit};
use std::array::from_fn;

const N: usize = u32::BITS as usize;

struct Opening<'a> {
    z: &'a [f64],
    h: &'a [f64],
    lo: f64,
    hi: f64,
}

impl Opening<'_> {
    // For a fixed exponent eliminate *all* input elasticities first. Only
    // two unknowns remain, the origins before and after the power map.
    fn fit(&self, plane: &Plane, q: i32, side: f64) -> Option<(f64, Expr)> {
        let n = self.z.len();
        let mut a = self.lo.midpoint(self.hi);
        let transform = |i: usize, level: f64| ((self.z[i] - level) / self.h[i]).abs().powi(q);
        let mut v = [0.; PILOT];
        let mut da = [0.; PILOT];
        let mut db = [0.; PILOT];
        let mut r = [0.; PILOT];
        let (v, da, db, r) = (&mut v[..n], &mut da[..n], &mut db[..n], &mut r[..n]);
        for (i, u) in v.iter_mut().enumerate() {
            *u = transform(i, a);
        }
        let edge = v.iter().map(|t| t * side).fold(f64::INFINITY, f64::min);
        let mut b = side * (edge - 0.01 * median(v));
        for iteration in 0..28 {
            for i in 0..n {
                v[i] = transform(i, a);
                let gap = v[i] - b;
                if !(gap * side > 0. && gap.is_normal()) {
                    return None;
                }
                r[i] = gap.abs().ln();
                db[i] = -1. / gap;
                da[i] = f64::from(q) * v[i] * db[i] / (self.z[i] - a);
            }
            center(r);
            let energy = dot(r, r);
            let slopes = plane.project(r);
            let loss = dot(r, r);
            if !loss.is_finite() || (iteration >= 4 && loss > 0.25 * energy) {
                return None;
            }
            if loss <= 1e-16 * energy {
                let p = round(plane.solve(slopes));
                let w = plane.product(&p, 0)?;
                if let Some((origin, gain)) = line(&w, v) {
                    let envelope = simple(origin) + simple(gain) * plane.expr(&p, 0);
                    return Some((a, envelope.powr(1, q.into())));
                }
            }
            center(da);
            center(db);
            plane.project(da);
            plane.project(db);
            let (aa, ab, bb) = (dot(da, da), dot(da, db), dot(db, db));
            let (ya, yb) = (dot(r, da), dot(r, db));
            let det = aa * bb - ab * ab;
            if !(det > 1e-16 * aa * bb && det.is_finite()) {
                return None;
            }
            let dx = (ab * yb - bb * ya) / det;
            let dy = (ab * ya - aa * yb) / det;
            let mut step = 1.;
            loop {
                let (x, y) = (a + step * dx, b + step * dy);
                if step < 1e-6 || (x == a && y == b) {
                    return None;
                }
                if self.lo < x && x < self.hi && (0..n).all(|i| side * (transform(i, x) - y) > 0.) {
                    (a, b) = (x, y);
                    break;
                }
                step *= 0.5;
            }
        }
        None
    }
}

fn opening<'a>(
    plane: &Plane,
    y: &[f64],
    powers: &Power,
    factor: Generator,
    orientation: f64,
    z: &'a mut [f64; PILOT],
    h: &'a mut [f64; PILOT],
) -> Option<Opening<'a>> {
    let mut lo = f64::NEG_INFINITY;
    let mut hi = f64::INFINITY;
    for (i, &id) in plane.data.rows.iter().enumerate() {
        let row = plane.data.x.row(id);
        let mut v = y[i];
        for (&p, &x) in powers.iter().zip(row) {
            if p != 0 {
                v *= x.powi(i32::from(p));
            }
        }
        z[i] = v;
        h[i] = orientation * factor.value(row);
        if !v.is_normal() || !h[i].is_normal() {
            return None;
        }
        if h[i] < 0. {
            lo = lo.max(v);
        } else {
            hi = hi.min(v);
        }
        if lo >= hi {
            return None;
        }
    }
    Some(Opening { z: &z[..y.len()], h: &h[..y.len()], lo, hi })
}

fn recover(plane: &Plane, y: &[f64], powers: &Power, factor: Generator, orientation: f64) -> Option<Expr> {
    let mut z = [0.; PILOT];
    let mut h = [0.; PILOT];
    let opening = opening(plane, y, powers, factor, orientation, &mut z, &mut h)?;
    for q in [1, 2, -1, -2] {
        for side in [1., -1.] {
            if let Some((a, w)) = opening.fit(plane, q, side) {
                let law = (simple(a) + Expr::int(orientation as i128) * factor.expr() * w) / product(powers);
                if let Some(law) = plane.data.verify(law) {
                    return Some(law);
                }
            }
        }
    }
    None
}

pub(super) fn find(plane: &Plane, y: &[f64]) -> Option<Expr> {
    let data = plane.data;
    let d = data.x.cols();
    if !(2..=8).contains(&d) || y.len() < 2 * N || plane.columns.is_empty() {
        return None;
    }
    let rows: [usize; N] = from_fn(|i| data.rows[i]);
    let mut codes = Vec::new();
    let signature = |v: &[f64]| v.iter().enumerate().fold(0u128, |m, (i, &a)| m | u128::from(a < 0.) << i);
    let active = (1u128 << y.len()) - 1;
    let target = signature(y);
    let signs: [u128; 8] = from_fn(|j| if j < d { data.rows.iter().enumerate().fold(0u128, |m, (i, &r)| m | u128::from(data.x[(r, j)] < 0.) << i) } else { 0 });
    let mut present = [0u64; 64];
    let bit = |code: u32| (code.wrapping_mul(0x9e3779b9) >> 20) as usize;
    for i in 0..d {
        for j in 0..=i {
            for prod in [false, true] {
                if prod && i == j {
                    continue;
                }
                for cosine in [false, true] {
                    let factor = Generator::Wave(i, j, prod, cosine);
                    let mut code = 0u128;
                    for (k, &r) in data.rows.iter().enumerate() {
                        code |= u128::from(factor.value(data.x.row(r)) < 0.) << k;
                    }
                    let full = code;
                    let code = code as u32;
                    if (5..=27).contains(&code.count_ones()) {
                        let tag = code.min(!code);
                        present[bit(tag) / 64] |= 1 << (bit(tag) % 64);
                        codes.push((tag, code, full, factor));
                    }
                }
            }
        }
    }
    if codes.is_empty() {
        return None;
    }
    codes.sort_unstable_by_key(|s| s.0);
    // At zero offset, multiplying by another positive scale gives
    // exactly the same partition. Require an identifiable shift, then
    // rank the remaining charts by their distance from a log plane.
    let mut best = [(0., [0; 8], Generator::Axis(0), 0.); 8];
    let mut probe = |m: &[f64; N], powers: Power| {
        // Sort a packed value and row id. Ties are harmless: the complete
        // ordering, including excluded samples, is checked in recover().
        let mut order: [u64; N] = from_fn(|j| {
            let x = (y[j] * m[j]).to_bits();
            let key = if x >> 63 == 0 { x ^ (1 << 63) } else { !x };
            (key & !31) | j as u64
        });
        order.sort_unstable();
        let mut sign = None;
        let mut mask = 0u32;
        for (i, item) in order[..27].iter().enumerate() {
            mask |= 1 << (item & 31);
            if i < 4 {
                continue;
            }
            let tag = mask.min(!mask);
            let h = bit(tag);
            if present[h / 64] & (1 << (h % 64)) == 0 {
                continue;
            }
            let start = codes.partition_point(|s| s.0 < tag);
            for &(id, code, full, factor) in &codes[start..] {
                if id != tag {
                    break;
                }
                let signature = *sign.get_or_insert_with(|| powers.iter().zip(signs).fold(target, |s, (&p, h)| if p & 1 != 0 { s ^ h } else { s }));
                if (signature == full || signature == full ^ active) && powers != [0; 8] {
                    continue;
                }
                let orientation = if code == mask { 1. } else { -1. };
                let (mut z, mut h) = ([0.; PILOT], [0.; PILOT]);
                let Some(span) = opening(plane, y, &powers, factor, orientation, &mut z, &mut h) else {
                    continue;
                };
                let a = span.lo.midpoint(span.hi);
                for (u, &v) in z[..y.len()].iter_mut().zip(&h) {
                    *u = ((*u - a) / v).abs().ln();
                }
                let r = &mut z[..y.len()];
                center(r);
                plane.project(r);
                let score = (1e-12 + dot(r, r)).recip();
                if score > best[7].0 {
                    let at = best.partition_point(|v| v.0 > score);
                    best[at..].rotate_right(1);
                    best[at] = (score, powers, factor, orientation);
                }
            }
        }
        None
    };
    probe(&[1.; N], [0; 8]);
    visit(data.x, rows, 4, probe);
    best.into_iter().take_while(|t| t.0 > 0.).find_map(|(_, m, f, s)| recover(plane, y, &m, f, s))
}
