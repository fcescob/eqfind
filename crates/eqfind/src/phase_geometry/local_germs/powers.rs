use super::{Arc, Expr, Jet, N, constant};
use eqfind_core::linalg::dot;

struct Monomial {
    j: i32,
    k: i32,
    v: Jet,
    norm2: f64,
}

impl Monomial {
    fn expr(&self) -> Expr {
        let x = Expr::sym(0);
        let p = x.sqrt().sqrt().powi(i64::from(self.j));
        if self.k == 0 { p } else { p * x.log().sqrt().powi(i64::from(self.k)) }
    }
}

struct Pencil<'a> {
    arc: &'a Arc<'a>,
    words: &'a [Monomial],
    denominator: Option<(usize, f64)>,
    tol2: f64,
}

impl Pencil<'_> {
    fn finish(&self, prefix: &[(usize, f64)], last: (usize, f64)) -> Option<Expr> {
        let numerator = prefix.iter().chain([&last]).map(|&(i, a)| constant(a) * self.words[i].expr()).reduce(|a, b| a + b)?;
        let law = match self.denominator {
            None => numerator,
            Some((i, a)) => numerator / (Expr::one() + constant(a) * self.words[i].expr()),
        };
        self.arc.replay(law)
    }

    fn deflate(&self, r: Jet, depth: usize, prefix: &mut Vec<(usize, f64)>) -> Option<Expr> {
        let energy = dot(&r, &r);
        let mut next = [(0.23 * energy, 0, 0.); 4];
        for (i, w) in self.words.iter().enumerate() {
            if prefix.iter().any(|&(j, _)| i == j) {
                continue;
            }
            let projection = dot(&r, &w.v);
            let gain = projection / w.norm2;
            if energy - gain * projection <= self.tol2 + 1e-14 * energy {
                let integer = gain.round();
                for a in [integer, gain] {
                    if a != 0.
                        && (0..N).all(|k| (r[k] - a * w.v[k]).powi(2) <= self.tol2)
                        && let Some(law) = self.finish(prefix, (i, a))
                    {
                        return Some(law);
                    }
                }
            }
            if depth <= 1 {
                continue;
            }
            let a = gain.round().clamp(-4., 4.);
            let cost = energy - a * (2. * projection - a * w.norm2);
            if cost < next[3].0 {
                let j = next.partition_point(|p| p.0 < cost);
                next[j..].rotate_right(1);
                next[j] = (cost, i, a);
            }
        }
        for (_, i, a) in next {
            if a == 0. {
                break;
            }
            prefix.push((i, a));
            let step = std::array::from_fn(|k| r[k] - a * self.words[i].v[k]);
            let law = self.deflate(step, depth - 1, prefix);
            prefix.pop();
            if law.is_some() {
                return law;
            }
        }
        None
    }
}

pub(super) fn recover(arc: &Arc<'_>) -> Option<Expr> {
    if arc.t[0] <= 0. {
        return None;
    }
    let p = arc.t.map(|v| v.sqrt().sqrt());
    let r = arc.t.map(|v| v.ln().sqrt());
    let mut words = Vec::new();
    for k in 0..=4 {
        for j in -8_i32..=8 {
            if j.abs() + 2 * k > 12 || ((k != 0 || j.abs() > 4) && j % 2 != 0) {
                continue;
            }
            let v: Jet = std::array::from_fn(|i| p[i].powi(j) * r[i].powi(k));
            let norm2 = dot(&v, &v);
            if norm2.is_normal() {
                words.push(Monomial { j, k, v, norm2 });
            }
        }
    }
    let mut prefix = Vec::with_capacity(5);
    let search = |target: Jet, denominator, depth, prefix: &mut Vec<_>| {
        let pencil = Pencil { arc, words: &words, denominator, tol2: 1e-27 * dot(&target, &target) };
        pencil.deflate(target, depth, prefix)
    };
    if let Some(law) = search(arc.z, None, 5, &mut prefix) {
        return Some(law);
    }
    for (i, w) in words.iter().enumerate() {
        if w.j == 0 && w.k == 0 {
            continue;
        }
        for c in [-1., 1., -2., 2., -3., 3., -4., 4.] {
            let target = std::array::from_fn(|k| arc.z[k] * (1. + c * w.v[k]));
            if let Some(law) = search(target, Some((i, c)), 4, &mut prefix) {
                return Some(law);
            }
        }
    }
    None
}
