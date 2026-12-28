use super::super::{Atom, PI, fit};
use super::{Chart, Expr, Mat, Term, dot, finish, max_abs, norm, polynomial, qr, relation, solve};

fn strip(x: &[f64], y: &[f64]) -> Option<(f64, f64)> {
    let mut b = 0.;
    for _ in 0..16 {
        let mut hi = (f64::NEG_INFINITY, 0., 0.);
        let mut lo = (f64::INFINITY, 0., 0.);
        for (&v, &t) in x.iter().zip(y) {
            let z = t * v.signum();
            let r = z - b * v.abs();
            if r > hi.0 {
                hi = (r, z, v.abs());
            }
            if r < lo.0 {
                lo = (r, z, v.abs());
            }
        }
        let next = (hi.1 + lo.1) / (hi.2 + lo.2);
        if (next - b).abs() <= 1e-14 * b.abs() {
            let height = hi.0.max(-lo.0);
            return height.is_normal().then_some((b, height));
        }
        b = next;
    }
    None
}

fn cone(z: &[f64], r: &[f64]) -> Option<(f64, f64)> {
    let mut order: Vec<_> = (0..z.len()).collect();
    order.sort_unstable_by(|&i, &j| z[i].total_cmp(&z[j]));
    let side = z.len() / 12;
    let mut splits: Vec<_> = (side..=z.len() - side)
        .map(|k| {
            let (i, j) = (order[k - 1], order[k]);
            ((r[i].abs() + r[j].abs()) / (z[j] - z[i]), k)
        })
        .collect();
    splits.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut best = f64::INFINITY;
    let mut intercept = 0.;
    for (mut m, k) in splits {
        if m >= best {
            break;
        }
        let (left, right) = order.split_at(k);
        for _ in 0..16 {
            let contact = |rows: &[usize], sign: f64| {
                let height = |i: usize| r[i].abs() + sign * m * z[i];
                *rows.iter().max_by(|&&i, &&j| height(i).total_cmp(&height(j))).unwrap()
            };
            let (i, j) = (contact(left, 1.), contact(right, -1.));
            let next = (r[i].abs() + r[j].abs()) / (z[j] - z[i]);
            if next >= best {
                break;
            }
            if next <= m * (1. + 1e-13) {
                best = m;
                intercept = r[j].abs() - m * z[j];
                break;
            }
            m = next;
        }
    }
    best.is_normal().then_some((best, intercept))
}

fn arcsine_law(r: &[f64]) -> bool {
    let n = r.len() as f64;
    let power = dot(r, r) / n;
    (0.39..0.61).contains(&power) && r.iter().sum::<f64>().abs() < 0.22 * n && r.iter().filter(|v| v.abs() > 0.95).count() as f64 > 0.1 * n
}

impl Chart<'_> {
    pub(super) fn sections(&self, axes: &Mat) -> Option<Expr> {
        let (x, y) = (self.x, self.y);
        let size = norm(y);
        let mut ly: Vec<_> = y.iter().map(|t| t.abs().ln()).collect();
        let mean = ly.iter().sum::<f64>() / y.len() as f64;
        for t in &mut ly {
            *t -= mean;
        }
        let length = norm(&ly);
        for i in 0..x.cols() {
            let v = axes.row(i);
            if dot(v, y).abs() > 0.55 * norm(v) * size
                && let Some((b, h)) = strip(v, y)
            {
                let z: Vec<_> = y.iter().zip(v).map(|(t, s)| (t - b * s) / h).collect();
                if arcsine_law(&z)
                    && let Some(law) = self.shifted_pole(i, b, h, &z)
                {
                    return Some(law);
                }
            }
            if v.contains(&0.) || !length.is_normal() {
                continue;
            }
            let mut lx: Vec<_> = v.iter().map(|t| t.abs().ln()).collect();
            let avg = lx.iter().sum::<f64>() / lx.len() as f64;
            for t in &mut lx {
                *t -= avg;
            }
            if dot(&lx, &ly) <= 0.35 * length * norm(&lx) {
                continue;
            }
            let r: Vec<_> = y.iter().zip(v).map(|(t, s)| t / s).collect();
            let crest = max_abs(&r) * (y.len() as f64).sqrt() / norm(&r);
            if crest > 5. {
                if let Some(law) = self.harmonic_quotient(i) {
                    return Some(law);
                }
            } else if (1.65..4.5).contains(&crest) {
                for j in (0..x.cols()).filter(|&j| j != i) {
                    let t = axes.row(j);
                    let Some((m, b)) = cone(t, &r) else { continue };
                    let z: Vec<_> = r.iter().zip(t).map(|(v, s)| v / (m * s + b)).collect();
                    if arcsine_law(&z)
                        && let Some(law) = self.two_clocks(i, j, m, b, &z)
                    {
                        return Some(law);
                    }
                }
            }
        }
        None
    }

    fn shifted_pole(&self, trend: usize, beta: f64, height: f64, z: &[f64]) -> Option<Expr> {
        let x = self.x;
        let mut order: Vec<_> = (0..z.len()).collect();
        for j in (0..x.cols()).filter(|&j| j != trend) {
            for log in [false, true] {
                if log && x.col_iter(j).any(|s| s <= 0.) {
                    continue;
                }
                let t: Vec<_> = x.col_iter(j).map(|s| if log { s.ln() } else { s }).collect();
                order.sort_unstable_by(|&a, &b| t[a].abs().total_cmp(&t[b].abs()));
                let contact = order[..6].iter().map(|&i| z[i]).sum::<f64>() / 6.;
                if contact.abs() < 0.86 {
                    continue;
                }
                let polarity = contact.signum();
                let mut anchors: Vec<_> = order.iter().copied().filter(|&i| z[i].abs() < 0.995 && t[i] != 0.).collect();
                if anchors.len() < 3 {
                    continue;
                }
                for (w, side) in (0..x.cols()).filter(|&w| w != j && w != trend).flat_map(|w| [(w, 1.), (w, -1.)]) {
                    let span = x.col_iter(w).map(f64::abs).fold(0., f64::max);
                    let radius = |i: usize| t[i].abs() / (span + side * x[(i, w)]);
                    anchors.select_nth_unstable_by(2, |&a, &b| radius(a).total_cmp(&radius(b)));
                    let ids = &anchors[..3];
                    let free = || (0..x.cols()).filter(|&k| k != w && k != j && k != trend);
                    for u in free() {
                        for v in free().filter(|&k| k > u) {
                            for mask in 0..4 {
                                let angles = std::array::from_fn::<_, 3, _>(|k| {
                                    let a = (polarity * z[ids[k]]).acos();
                                    if mask & (1 << k) == 0 { a } else { -a }
                                });
                                let mut a = Mat::from_fn(3, 3, |i, k| {
                                    let l = ids[i];
                                    [t[l] * x[(l, u)], t[l] * x[(l, v)], -angles[i]][k]
                                });
                                let rhs = std::array::from_fn::<_, 3, _>(|k| angles[k] * x[(ids[k], w)]);
                                let Some(seed) = solve(&mut a, &rhs) else { continue };
                                let loss = order[..24]
                                    .iter()
                                    .map(|&i| {
                                        let phase = t[i] * (seed[0] * x[(i, u)] + seed[1] * x[(i, v)]) / (x[(i, w)] + seed[2]);
                                        (phase.cos() - polarity * z[i]).abs().min(0.1)
                                    })
                                    .sum::<f64>();
                                if loss > 0.45 {
                                    continue;
                                }
                                let init = [beta, height * polarity, seed[0], seed[1], seed[2]];
                                let Some([b, h, p, q, d]) = fit(z.len(), 9, init, |i, [b, h, p, q, d]| {
                                    let r = x.row(i);
                                    let den = r[w] + d;
                                    let top = t[i] * (p * r[u] + q * r[v]);
                                    let (s, c) = (top / den).sin_cos();
                                    let wt = den * den;
                                    let g = -h * s * t[i] * den;
                                    (wt * (self.y[i] - b * r[trend] - h * c), [wt * r[trend], wt * c, g * r[u], g * r[v], h * s * top])
                                }) else {
                                    continue;
                                };
                                if let Some(law) = finish(x, self.y, self.scale, |n| {
                                    let clock = if log { Expr::sym(j).log() } else { Expr::sym(j) };
                                    let phase = clock * (n(p) * Expr::sym(u) + n(q) * Expr::sym(v)) / (Expr::sym(w) + n(d));
                                    n(b) * Expr::sym(trend) + n(h) * phase.cos()
                                }) {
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

    fn two_clocks(&self, axis: usize, tilt: usize, m: f64, b: f64, z: &[f64]) -> Option<Expr> {
        let x = self.x;
        let free = || (0..x.cols()).filter(|&k| k != axis && k != tilt);
        let mut atoms = Vec::new();
        for i in free() {
            atoms.push(Atom::Axis(i));
            atoms.extend(free().filter(|&j| j >= i).map(|j| Atom::Product(i, j)));
            if !x.col_iter(i).any(|t| t == 0.) {
                atoms.extend(free().filter(|&j| j != i).map(|j| Atom::Ratio(j, i)));
            }
        }
        let values = Mat::from_fn(atoms.len(), z.len(), |j, i| atoms[j].value(x.row(i)));
        let mut order: Vec<_> = (0..z.len()).collect();
        for (k, &first) in atoms.iter().enumerate() {
            let u = values.row(k);
            for (j, &second) in atoms[..k].iter().enumerate() {
                let v = values.row(j);
                let radius = |i: usize| u[i].abs() + v[i].abs();
                order.select_nth_unstable_by(20, |&i, &j| radius(i).total_cmp(&radius(j)));
                let near = &mut order[..20];
                near.sort_unstable_by(|&i, &j| radius(i).total_cmp(&radius(j)));
                let a = near[0];
                let det = |i: usize| u[a] * v[i] - u[i] * v[a];
                let Some(&c) = near[1..].iter().find(|&&i| det(i).abs() > 0.05 * radius(a) * radius(i)) else { continue };
                for (offset, gain) in [(0., 1.), (PI / 2., 1.), (PI / 2., -1.)] {
                    for mask in 0..4 {
                        let angle = |i: usize, flip| {
                            let s = (gain * z[i]).clamp(-1., 1.).asin();
                            (if flip { PI.copysign(s) - s } else { s }) - offset
                        };
                        let (l, r) = (angle(a, mask & 1 != 0), angle(c, mask & 2 != 0));
                        let p = (l * v[c] - r * v[a]) / det(c);
                        let q = (r * u[a] - l * u[c]) / det(c);
                        if near.iter().filter(|&&i| ((p * u[i] + q * v[i] + offset).sin() - gain * z[i]).abs() > 0.08).take(4).count() == 4 {
                            continue;
                        }
                        let Some([m, b, p, q]) = fit(z.len(), 10, [m * gain, b * gain, p, q], |i, [m, b, p, q]| {
                            let a = x[(i, axis)] / (1. + radius(i));
                            let t = x[(i, tilt)];
                            let (s, c) = (p * u[i] + q * v[i] + offset).sin_cos();
                            let h = a * (m * t + b);
                            (self.y[i] / (1. + radius(i)) - h * s, [a * t * s, a * s, h * c * u[i], h * c * v[i]])
                        }) else {
                            continue;
                        };
                        if let Some(law) = finish(x, self.y, self.scale, |n| {
                            let phase = n(p) * first.expr() + n(q) * second.expr();
                            let wave = if offset == 0. { phase.sin() } else { phase.cos() };
                            Expr::sym(axis) * (n(m) * Expr::sym(tilt) + n(b)) * wave
                        }) {
                            return Some(law);
                        }
                    }
                }
            }
        }
        None
    }

    fn harmonic_quotient(&self, axis: usize) -> Option<Expr> {
        let (x, y) = (self.x, self.y);
        let n = y.len();
        let waves = Mat::from_fn(2 * x.cols(), n, |k, i| {
            let t = x[(i, k / 2)];
            if k % 2 == 0 { t.sin() } else { t.cos() }
        });
        let weights: Vec<_> = x.col_iter(axis).zip(y).map(|(s, &t)| s.hypot(t).recip()).collect();
        for u in (0..x.cols()).filter(|&j| j != axis) {
            for v in (0..x.cols()).filter(|&j| j != axis && j != u) {
                let mut terms = vec![Term::One];
                terms.extend((0..x.cols()).filter(|&j| j != axis && j != u && j != v).map(Term::Axis));
                let m = terms.len();
                let design = |count: usize| {
                    Mat::from_fn(count, 4 * m, |l, j| {
                        let i = l * n / count;
                        let (h, angle) = if j < 2 * m { (x[(i, axis)], u) } else { (-y[i], v) };
                        weights[i] * h * terms[j % m].value(x.row(i)) * waves[(2 * angle + (j / m) % 2, i)]
                    })
                };
                let small = design(4 * m + 16);
                let diag = qr(&small).1;
                if !(2 * m..4 * m).any(|j| diag[(j, j)].abs() < 1e-10 * small.col_iter(j).map(f64::abs).fold(0., f64::max)) {
                    continue;
                }
                let full = design(n);
                let scales = full.col_norms();
                let r = qr(&full).1;
                let Some(j) = (2 * m..4 * m).find(|&j| r[(j, j)].abs() < 1e-11 * scales[j]) else { continue };
                let mut coeffs = relation(&r, j);
                let peak = max_abs(&coeffs);
                for t in &mut coeffs {
                    *t = if t.abs() < 1e-11 * peak { 0. } else { *t / peak };
                }
                coeffs.resize(4 * m, 0.);
                if let Some(law) = finish(x, y, self.scale, |num| {
                    let poly = |k| polynomial(&terms, &coeffs[k * m..(k + 1) * m], &scales[k * m..], num);
                    let top = poly(0) * Expr::sym(u).sin() + poly(1) * Expr::sym(u).cos();
                    let bottom = poly(2) * Expr::sym(v).sin() + poly(3) * Expr::sym(v).cos();
                    Expr::sym(axis) * top / bottom
                }) {
                    return Some(law);
                }
            }
        }
        None
    }
}
