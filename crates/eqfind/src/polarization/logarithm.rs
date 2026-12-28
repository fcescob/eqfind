use super::*;
use crate::profiled::real_roots;
use eqfind_core::linalg::qr;

fn gaps(q: &[f64], d: &[f64]) -> Vec<f64> {
    let mut numerator = vec![0.; q.len()];
    let mut denominator = vec![0.; q.len() + 1];
    denominator[0] = 1.;
    for (i, (&a, &b)) in q.iter().zip(d).enumerate() {
        denominator[i + 1] = 1.;
        for j in (0..=i).rev() {
            let prev = |p: &[f64]| if j == 0 { 0. } else { p[j - 1] };
            numerator[j] = b * numerator[j] + prev(&numerator) + a * denominator[j];
            denominator[j] = b * denominator[j] + prev(&denominator);
        }
    }
    let value = |t: f64| q.iter().zip(d).map(|(a, b)| a * (b / t).ln_1p()).sum::<f64>();
    let turns = real_roots(&numerator[..q.len() - 1]);
    let mut out = Vec::new();
    let mut lo = 1e-12;
    let mut left = value(lo);
    for hi in turns.into_iter().filter(|x| (1e-12..1e8).contains(x)).chain([1e8]) {
        let right = value(hi);
        if left.is_sign_negative() != right.is_sign_negative() {
            let (mut a, mut b) = (lo, hi);
            for _ in 0..42 {
                let m = (a * b).sqrt();
                if value(m).is_sign_negative() == left.is_sign_negative() {
                    a = m;
                } else {
                    b = m;
                }
            }
            out.push((a * b).sqrt());
        }
        (lo, left) = (hi, right);
    }
    out
}

#[derive(Clone, Copy)]
struct Direction<'a> {
    u: &'a Feature,
    v: &'a Feature,
    sign: f64,
    weight: f64,
    shift: f64,
}

impl Direction<'_> {
    fn argument(&self, i: usize) -> f64 {
        self.sign * self.u.v[i] + self.weight * self.v.v[i] + self.shift
    }
}

struct Profile {
    z: Vec<f64>,
    q: Mat,
    signal: Vec<f64>,
    size: f64,
}

impl Profile {
    fn score(&self, direction: Direction<'_>, v: &mut [f64]) -> f64 {
        for (i, t) in v.iter_mut().enumerate() {
            *t = direction.argument(i).ln();
        }
        reject(v, self.q.as_slice());
        dot(v, &self.signal).powi(2) / dot(v, v)
    }

    fn refine(&self, panel: &Panel<'_>, mut dir: Direction<'_>) -> Option<Expr> {
        let n = self.z.len();
        let mut f = vec![0.; n];
        let mut d = vec![0.; n];
        let mut g = vec![0.; n];
        let mut r = vec![0.; n];
        let mut bound = f64::INFINITY;
        let tolerance = 2e-14 * norm(&self.z);
        let mut best = dir;
        for _ in 0..20 {
            for i in 0..n {
                let t = dir.argument(i);
                f[i] = t.ln();
                d[i] = 1. / t;
                g[i] = d[i] * dir.v.v[i];
            }
            reject(&mut f, self.q.as_slice());
            let ff = dot(&f, &f);
            let a = dot(&f, &self.signal) / ff;
            r.copy_from_slice(&self.signal);
            axpy(-a, &f, &mut r);
            let loss = norm(&r);
            if !loss.is_finite() || loss >= bound {
                dir.shift = 0.5 * (best.shift + dir.shift);
                dir.weight = 0.5 * (best.weight + dir.weight);
                continue;
            }
            if loss <= tolerance {
                let h = panel.affine.len();
                let design = Mat::from_fn(n, h + 1, |i, j| if j == h { dir.argument(i).ln() } else { panel.affine[j].v[i] });
                let weights = sparse(design, &self.z)?;
                return panel.emit(|num| {
                    let inner = num(dir.sign) * &dir.u.expr + num(dir.weight) * &dir.v.expr + num(dir.shift);
                    (linear(&panel.affine, &weights, num) + num(weights[h]) * inner.log()).log()
                });
            }
            if loss > 0.99999 * bound {
                return None;
            }
            best = dir;
            bound = loss;
            for v in [&mut d, &mut g] {
                reject(v, self.q.as_slice());
                axpy(-dot(v, &f) / ff, &f, v);
            }
            let (dd, dg, gg) = (dot(&d, &d), dot(&d, &g), dot(&g, &g));
            let (dr, gr) = (dot(&d, &r), dot(&g, &r));
            let det = dd * gg - dg * dg;
            if det <= 1e-12 * dd * gg || a == 0. {
                return None;
            }
            dir.shift += (gg * dr - dg * gr) / (a * det);
            dir.weight += (dd * gr - dg * dr) / (a * det);
        }
        None
    }
}

impl Panel<'_> {
    pub(super) fn nested(&self) -> Option<Expr> {
        if max_abs(self.y) > 40. {
            return None;
        }
        let n = self.y.len();
        let h = self.affine.len();
        let z: Vec<_> = self.y.iter().map(|t| t.exp()).collect();
        let base = Mat::from_fn(n, h, |i, j| self.affine[j].v[i]);
        let q = qr(&base).0.t();
        let mut signal = z.clone();
        reject(&mut signal, q.as_slice());
        let size = norm(&signal);
        if size < 1e-10 * norm(&z) || size > 0.6 * norm(&z) {
            return None;
        }
        let contrast = contrasts(&Mat::from_fn(h + 2, h + 1, |i, j| if j == h { z[i] } else { base[(i, j)] }), 1);
        let fit = Profile { z, q, signal, size };
        let features: Vec<_> = self.affine[1..].iter().chain(&self.unary).collect();
        let mut shortlist = Vec::new();
        let mut buf = vec![0.; n];
        for (i, &v) in features.iter().enumerate() {
            for &u in &features[..i] {
                for sign in [-1., 1.] {
                    for weight in [-1., 1.] {
                        let mut dir = Direction { u, v, sign, weight, shift: 0. };
                        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
                        for (j, t) in buf.iter_mut().enumerate() {
                            *t = dir.argument(j);
                            lo = lo.min(*t);
                            hi = hi.max(*t);
                        }
                        dir.shift = eqfind_core::linalg::std(&buf) - lo;
                        let score = fit.score(dir, &mut buf);
                        if score > 0.2 * fit.size * fit.size {
                            shortlist.push((score, dir, lo, hi - lo));
                        }
                    }
                }
            }
        }
        shortlist.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        shortlist.truncate(20);
        for (score, dir, lo, span) in &mut shortlist {
            for (j, t) in buf.iter_mut().take(h + 2).enumerate() {
                *t = (dir.argument(j) - dir.shift - *lo) / *span;
            }
            for t in gaps(contrast.row(0), &buf) {
                let next = Direction { shift: t * *span - *lo, ..*dir };
                let gain = fit.score(next, &mut buf);
                if gain > *score {
                    *score = gain;
                    *dir = next;
                }
            }
        }
        shortlist.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        shortlist.into_iter().take(10).find_map(|(_, dir, ..)| fit.refine(self, dir))
    }
}
