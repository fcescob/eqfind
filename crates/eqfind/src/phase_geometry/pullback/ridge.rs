use super::{Expr, Mat, PI, SHORT, Sheet, finish, lift};
use eqfind_linalg::inv;
use std::f64::consts::TAU;

#[derive(Clone, Copy)]
struct Row {
    u: f64,
    s: f64,
    t: f64,
}

impl Row {
    fn monomials(self) -> [f64; 4] {
        let Self { u, s, t } = self;
        [u, u * s * s, 2. * u * s * t, u * t * t]
    }

    fn eval(self, [a, g, h]: [f64; 3]) -> (f64, [f64; 3]) {
        let r = self.s + h * self.t;
        (self.u * (a + g * r * r), [self.u, self.u * r * r, 2. * self.u * g * r * self.t])
    }
}

struct Chart<'a> {
    axes: [usize; 3],
    units: [f64; 3],
    columns: [&'a [f64]; 3],
    cos: f64,
    sin: f64,
}

impl Chart<'_> {
    fn turn(&self, u: f64, v: f64, w: f64) -> Row {
        Row { u, s: self.cos * v + self.sin * w, t: self.cos * w - self.sin * v }
    }

    fn point(&self, i: usize) -> Row {
        let [u, v, w] = self.columns.map(|c| c[i]);
        self.turn(u, v, w)
    }

    fn refine(&self, sheet: &Sheet<'_>, rows: &[usize], shift: f64, seed: [f64; 3]) -> Option<Expr> {
        let (wave, [b, g, h]) = sheet.refine(rows, shift, seed, |i, p| self.point(i).eval(p))?;
        let [du, dv, dw] = self.units;
        let v = (self.cos - h * self.sin) * dv;
        let w = (self.sin + h * self.cos) * dw;
        let unit = if v.abs() > w.abs() { v } else { w };
        finish(sheet.x, sheet.y, sheet.slab.trend[2], |num| {
            let [x, y, z] = self.axes.map(Expr::sym);
            let direction = if unit == v { y + num(w / v) * z } else { num(v / w) * y + z };
            let phase = x * (num(b * du) + num(g * du * unit * unit) * direction.powi(2));
            wave.expr(sheet.slab.axis, phase, num)
        })
    }

    fn sector(&self, sheet: &Sheet<'_>, order: &mut [(f64, usize)], heights: &mut [f64], budget: Budget) -> Option<Expr> {
        let Budget { slope, curve, width, turns } = budget;
        let [u, v, w] = self.columns;
        for (((height, &u), &v), &w) in heights.iter_mut().zip(u).zip(v).zip(w) {
            let Row { u, s, t } = self.turn(u, v, w);
            *height = u.abs() * (slope + curve * (s.abs() + width * t.abs()).powi(2));
        }
        for (height, i) in order.iter_mut() {
            *height = heights[*i];
        }
        let by_height = |a: &(f64, usize), b: &(f64, usize)| a.0.total_cmp(&b.0);
        order.select_nth_unstable_by(SHORT - 1, by_height);
        order[..SHORT].sort_unstable_by(by_height);
        let rows: [_; SHORT] = std::array::from_fn(|k| order[k].1);
        let points = rows.map(|i| self.point(i));
        let anchor = points[0].monomials();
        let theta = sheet.slab.z[rows[0]].asin();
        let mut basis = Mat::zeros(3, 3);
        let mut last = [0.; 3];
        let mut limits = [0; 3];
        let caps = [slope, curve, curve * width, curve * width * width];
        for j in 0..3 {
            let p = points[j + 1].monomials();
            let diff: [_; 4] = std::array::from_fn(|i| p[i] - anchor[i]);
            basis.row_mut(j).copy_from_slice(&diff[..3]);
            last[j] = diff[3];
            let size: f64 = diff.iter().zip(caps).map(|(t, c)| t.abs() * c).sum();
            limits[j] = ((size / PI).ceil() as i32).clamp(1, turns);
        }
        let inverse = inv(&basis).ok()?;
        let z: [_; 3] = std::array::from_fn(|j| (0..3).map(|i| last[i] * inverse[(j, i)]).sum::<f64>());
        let bounds: [_; 3] = std::array::from_fn(|j| caps[j] + caps[3] * z[j].abs());
        let mut strip = [0.; 3];
        let mut inner = 2;
        if turns > 4 {
            for i in 0..3 {
                let j = (i + 1) % 3;
                let width = caps[i] * z[j].abs() + caps[j] * z[i].abs();
                for w in
                    [std::array::from_fn(|r| inverse[(i, r)] / bounds[i]), std::array::from_fn(|r| (inverse[(i, r)] * z[j] - inverse[(j, r)] * z[i]) / width)]
                {
                    for r in 0..3 {
                        if w[r].is_finite() && w[r].abs() > f64::abs(strip[inner]) {
                            strip = w;
                            inner = r;
                        }
                    }
                }
            }
        }
        let mut angles = [[[0.; 4]; 2 * MAX + 1]; 3];
        for (j, entries) in angles.iter_mut().enumerate() {
            let t = sheet.slab.z[rows[j + 1]].asin();
            for k in -limits[j]..=limits[j] {
                let a = lift(t, k) - theta;
                entries[(k + limits[j]) as usize] = [inverse[(0, j)] * a, inverse[(1, j)] * a, inverse[(2, j)] * a, strip[j] * a];
            }
        }
        angles.swap(inner, 2);
        limits.swap(inner, 2);
        let [p, q, r] = std::array::from_fn(|i| &angles[i][..=2 * limits[i] as usize]);
        let gains = [inverse[(0, inner)], inverse[(1, inner)], inverse[(2, inner)], strip[inner]];
        let reach = [bounds[0], bounds[1], bounds[2], 1.];
        let active = |i: usize| gains[i].is_normal() && (i < 3 || reach[i] < PI * f64::from(limits[2]) * gains[i].abs());
        let radius: [_; 4] = std::array::from_fn(|i| if active(i) { (reach[i] / gains[i]).abs() / PI * (1. + 1e-9) + 1e-9 } else { f64::INFINITY });
        let center = |e: &[f64; 4]| -> [f64; 4] { std::array::from_fn(|i| if active(i) { -e[i] / gains[i] / PI } else { 0. }) };
        let mut inside = [[0.; 4]; 2 * MAX + 1];
        for (c, e) in inside.iter_mut().zip(q) {
            *c = center(e);
        }
        let bend = 1. - z[1].abs() * width * width;
        let cone = if bend > 0. { (width + z[2].abs() * width * width) / bend * (1. + 1e-9) } else { f64::INFINITY };
        let origin = f64::from(limits[2]) + theta / PI;
        let add = |a: &[f64; 4], b: &[f64; 4]| -> [f64; 4] { std::array::from_fn(|i| a[i] + b[i]) };
        let checks = 4..9;
        let check = checks.clone().min_by(|&i, &j| sheet.slab.z[rows[i]].abs().total_cmp(&sheet.slab.z[rows[j]].abs())).unwrap();
        let m = points[check].monomials();
        let window = phase_window(std::array::from_fn(|i| m[i] - anchor[i]), z, bounds, budget, theta, sheet.slab.z[rows[check]]);
        let mut keep = [(0, 0u64); 2 * MAX + 1];
        for p in p {
            let outside = center(p).map(|c| origin + c);
            let mut n = 0;
            for (j, (q, c)) in q.iter().zip(&inside).enumerate() {
                let c = add(&outside, c);
                let lo: [f64; 4] = std::array::from_fn(|i| c[i] - radius[i]);
                let hi: [f64; 4] = std::array::from_fn(|i| c[i] + radius[i]);
                let a = lo[0].max(lo[1]).max(lo[2].max(lo[3])) - 0.5;
                let b = hi[0].min(hi[1]).min(hi[2].min(hi[3])) + 0.5;
                if a > b || b < 0. {
                    continue;
                }
                let range = (a.ceil() as usize)..((b + 1.) as usize).min(r.len());
                if range.is_empty() {
                    continue;
                }
                let first = add(p, q);
                let mut mask = 0u64;
                for i in range {
                    mask |= u64::from(window(add(&first, &r[i]))) << i;
                }
                keep[n] = (j, mask);
                n += usize::from(mask != 0);
            }
            // Replay only surviving lifts, in their original search order.
            for &(j, mut mask) in &keep[..n] {
                let first = add(p, &q[j]);
                while mask != 0 {
                    let i = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let [b, c, f, _] = add(&first, &r[i]);
                    if b.abs() > bounds[0] || c.abs() > bounds[1] || f.abs() > bounds[2] || f.abs() > cone * c.abs() {
                        continue;
                    }
                    let k = c * z[2] - f * z[1];
                    let disc = c * c + 4. * f * k;
                    if disc < 0. {
                        continue;
                    }
                    let root = 0.5 * (c + disc.sqrt().copysign(c));
                    for h in [f / root, -root / k] {
                        if !(h.abs() <= width) {
                            continue;
                        }
                        let g = c / (1. + z[1] * h * h);
                        let a = b - z[0] * g * h * h;
                        if !(g.abs() <= curve && a.abs() <= slope) {
                            continue;
                        }
                        let pars = [a, g, h];
                        let shift = theta - points[0].eval(pars).0;
                        if (rough_sine(shift + points[4].eval(pars).0) - sheet.slab.z[rows[4]]).abs() < 0.031
                            && checks.clone().all(|j| ((shift + points[j].eval(pars).0).sin() - sheet.slab.z[rows[j]]).abs() < TOL)
                            && let Some(law) = self.refine(sheet, &rows, shift, pars)
                        {
                            return Some(law);
                        }
                    }
                }
            }
        }
        None
    }
}

const MAX: usize = 16;
const _: () = assert!(2 * MAX < u64::BITS as usize);
const TOL: f64 = 0.03;

// At a lifted triple [b,c,f], let s = g*h². The true monomial coefficients
// are [b,c,f] - z*s and s. Eliminating g and h gives
//   2*(z₁+z₂²)*s = c+2*z₂*f ± sqrt(c²+4*f*(c*z₂-f*z₁)).
// Project both roots straight onto a check row in turns. Folding about a
// quarter turn makes the sine test a single interval, with no division per root.
fn phase_window(delta: [f64; 4], z: [f64; 3], bounds: [f64; 3], budget: Budget, theta: f64, target: f64) -> impl Fn([f64; 4]) -> bool {
    let [u, v, w, t] = delta.map(|d| d / TAU);
    let gain = (t - u * z[0] - v * z[1] - w * z[2]) / (2. * z[2].mul_add(z[2], z[1]));
    let origin = theta / TAU - 0.25;
    let lo = (target + TOL).min(1.).acos() / TAU;
    let hi = (target - TOL).max(-1.).acos() / TAU;
    let center = (hi + lo) / 2.;

    // The original root formula divides by 1+z₁*h², whose magnitude is at
    // least |c|/curve for accepted roots. Bound the quadratic residual over
    // |h| <= width; near a pole or a singular projection leave both roots to
    // the original check rather than trusting a rounded phase.
    let Budget { width, curve, .. } = budget;
    let [b, c, f] = bounds;
    let size = f + width * (c + width * (c * z[2].abs() + f * z[1].abs()));
    let sensitivity = w.abs() + 2. * gain.abs() * (z[2].abs() + width * z[1].abs());
    let error = 256. * f64::EPSILON * (curve + b * u.abs() + c * v.abs() + f * w.abs() + size * (gain.abs() / width + sensitivity));
    let guard = 1e-4;
    let pole = curve * error / guard;
    let radius = (hi - lo) / 2. + error + guard;
    let outside = move |x: f64| ((x - x.round_ties_even()).abs() - center).abs() > radius;
    let v = v + gain;
    let w = w + 2. * z[2] * gain;
    move |[b, c, f, _]| {
        let disc = c * c + 4. * f * (c * z[2] - f * z[1]);
        let mid = origin + u * b + v * c + w * f;
        let shift = gain * disc.sqrt();
        (disc >= 0.) & !((c.abs() > pole) & outside(mid - shift) & outside(mid + shift))
    }
}

fn rough_sine(t: f64) -> f64 {
    let half = (t / PI).round();
    let u = t - PI * half;
    let v = u * u;
    let s = u * (1. - v / 6. * (1. - v / 20. * (1. - v / 42.)));
    if half as i64 % 2 == 0 { s } else { -s }
}

#[derive(Clone, Copy)]
struct Budget {
    slope: f64,
    curve: f64,
    width: f64,
    turns: i32,
}

pub(super) fn recover(sheet: &Sheet<'_>, rows: &[usize]) -> Option<Expr> {
    let x = sheet.x;
    if x.cols() < 3 {
        return None;
    }
    let scale: Vec<_> = (0..x.cols()).map(|j| x.col_iter(j).map(f64::abs).fold(0., f64::max).recip()).collect();
    let mut order: Vec<_> = rows.iter().map(|&i| (0., i)).collect();
    let scaled: Vec<Vec<_>> = scale.iter().enumerate().map(|(j, s)| x.col_iter(j).map(|v| v * s).collect()).collect();
    let mut heights = vec![0.; x.rows()];
    for (count, slope, curve, width, turns) in [(12, 96., 4096., 0.2, 4), (24, 128., 131072., 0.09, MAX as i32)] {
        let budget = Budget { slope, curve, width, turns };
        for i in 0..x.cols() {
            for j in 0..x.cols() {
                for k in j + 1..x.cols() {
                    if i == j || i == k {
                        continue;
                    }
                    let axes = [i, j, k];
                    let units = axes.map(|j| scale[j]);
                    if !units.iter().all(|u| u.is_normal()) {
                        continue;
                    }
                    for h in 0..count {
                        let (sin, cos) = (PI * h as f64 / count as f64).sin_cos();
                        let chart = Chart { axes, units, columns: axes.map(|j| &scaled[j][..]), sin, cos };
                        if let Some(law) = chart.sector(sheet, &mut order, &mut heights, budget) {
                            return Some(law);
                        }
                    }
                }
            }
        }
    }
    None
}
