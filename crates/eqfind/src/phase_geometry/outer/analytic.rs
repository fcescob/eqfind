use super::{Expr, Mat, Problem, Word, all_finite, axpy, dot, solve};

#[derive(Clone, Copy)]
pub(super) enum Op {
    Power(i32),
    Log,
    Exp,
    Root,
    Tan,
    Asin,
    Atan,
    Sin,
    Cos,
}

impl Op {
    pub(super) fn value(self, x: f64) -> f64 {
        match self {
            Self::Power(n) => x.powi(n),
            Self::Log => x.abs().ln(),
            Self::Exp => x.exp(),
            Self::Root => x.sqrt(),
            Self::Tan => x.tan(),
            Self::Asin => x.asin(),
            Self::Atan => x.atan(),
            Self::Sin => x.sin(),
            Self::Cos => x.cos(),
        }
    }

    pub(super) fn apply(self, t: Expr) -> Expr {
        match self {
            Self::Power(n) => t.powi(i64::from(n)),
            Self::Log => t.abs().log(),
            Self::Exp => t.exp(),
            Self::Root => t.sqrt(),
            Self::Tan => t.tan(),
            Self::Asin => t.asin(),
            Self::Atan => t.atan(),
            Self::Sin => t.sin(),
            Self::Cos => t.cos(),
        }
    }
}

struct Walk<'a> {
    problem: &'a Problem<'a>,
    word: Word,
    t: &'a [f64],
    target: Vec<f64>,
    energy: f64,
}

fn project(q: &Mat, z: &mut [f64]) {
    for r in q.row_iter() {
        axpy(-dot(r, z), r, z);
    }
}

impl Walk<'_> {
    fn reconstruct(&self, path: &[Op], wave: bool) -> Option<Expr> {
        let d = &self.problem.panel.design;
        let m = d.cols();
        let mut a = Mat::zeros(d.rows(), m + 1 + usize::from(wave));
        for (i, &v) in self.t.iter().enumerate() {
            let u = path.iter().fold(v, |v, op| op.value(v));
            let row = a.row_mut(i);
            row[..m].copy_from_slice(d.row(i));
            if wave {
                (row[m], row[m + 1]) = u.sin_cos();
            } else {
                row[m] = u;
            }
        }
        let coeff = solve(&mut a, &self.problem.z)?;
        let node = path.iter().fold(self.word.expr(), |u, op| op.apply(u));
        self.problem.finish(&coeff[..m], 0., |num| {
            if !wave {
                return num(coeff[m]) * &node;
            }
            let (s, c) = (coeff[m], coeff[m + 1]);
            if s.abs() < 1e-12 * c.abs() {
                return num(c) * node.cos();
            }
            if c.abs() < 1e-12 * s.abs() {
                return num(s) * node.sin();
            }
            let gain = s.hypot(c).copysign(c);
            let phase = (-s / gain).atan2(c / gain);
            num(gain) * (&node + num(phase)).cos()
        })
    }

    fn arc(&self, reciprocal: bool) -> Option<Expr> {
        let q = &self.problem.panel.projection;
        let value = |u: f64| if reciprocal { u.recip() } else { u };
        let peak = self.t.iter().map(|&v| value(v).abs()).fold(0., f64::max);
        if !peak.is_normal() {
            return None;
        }
        let n = q.cols();
        let (mut f, mut df) = ([0.; 96], [0.; 96]);
        let (g, dg) = (&mut f[..n], &mut df[..n]);
        let mut h = 0.8;
        for step in 0..22 {
            for (i, &v) in self.t[..n].iter().enumerate() {
                let t = value(v) / peak;
                let z = h * t;
                if z.abs() >= 1. {
                    return None;
                }
                g[i] = z.asin();
                dg[i] = t / (1. - z * z).sqrt();
            }
            project(q, g);
            let gg = dot(g, g);
            let gy = dot(g, &self.target);
            if !(gy * gy > 0.95 * gg * self.energy) {
                return None;
            }
            project(q, dg);
            axpy(-dot(g, dg) / gg, g, dg);
            let delta = dot(dg, &self.target) * gg / (gy * dot(dg, dg));
            if !delta.is_finite() {
                return None;
            }
            if delta.abs() < 5e-14 || step == 21 {
                break;
            }
            h += delta.clamp(-0.8 * h, 0.87 * (1. - h));
        }
        let rate = h / peak;
        let d = &self.problem.panel.design;
        let m = d.cols();
        let mut a = Mat::from_fn(d.rows(), m + 1, |i, j| if j == m { (rate * value(self.t[i])).asin() } else { d[(i, j)] });
        let c = solve(&mut a, &self.problem.z)?;
        self.problem.finish(&c[..m], 0., |num| {
            let t = self.word.expr();
            let p = if reciprocal { num(rate) / t } else { num(rate) * t };
            num(c[m]) * p.asin()
        })
    }

    fn search(&self, path: &mut Vec<Op>, v: &[f64]) -> Option<Expr> {
        let q = &self.problem.panel.projection;
        let n = v.len();
        let mut a = [0.; 96];
        let mut b = [0.; 96];
        let (s, c) = (&mut a[..n], &mut b[..n]);
        for (i, &t) in v.iter().enumerate() {
            (s[i], c[i]) = t.sin_cos();
        }
        project(q, s);
        project(q, c);
        let (ss, cc, sc) = (dot(s, s), dot(c, c), dot(s, c));
        let (sy, cy) = (dot(s, &self.target), dot(c, &self.target));
        let det = ss * cc - sc * sc;
        if det > 1e-12 * ss * cc
            && sy * sy * cc + cy * cy * ss - 2. * sy * cy * sc >= (1. - 1e-8) * det * self.energy
            && let Some(law) = self.reconstruct(path, true)
        {
            return Some(law);
        }
        for op in [Op::Power(2), Op::Power(3), Op::Power(4), Op::Log, Op::Exp, Op::Root, Op::Tan, Op::Asin, Op::Atan, Op::Sin, Op::Cos] {
            if !path.is_empty() && matches!(op, Op::Power(_) | Op::Exp | Op::Log | Op::Sin | Op::Cos) {
                continue;
            }
            if matches!(op, Op::Asin) && v.iter().any(|u| u.abs() > 1.) {
                continue;
            }
            for (p, &x) in c.iter_mut().zip(v) {
                *p = op.value(x);
            }
            if !all_finite(c) {
                continue;
            }
            let scale = dot(c, c);
            if !scale.is_normal() {
                continue;
            }
            path.push(op);
            s.copy_from_slice(c);
            project(q, s);
            let norm2 = dot(s, s);
            if norm2 > 1e-18 * scale
                && dot(s, &self.target).powi(2) >= (1. - 1e-8) * norm2 * self.energy
                && let Some(law) = self.reconstruct(path, false)
            {
                return Some(law);
            }
            if path.len() == 1
                && let Some(law) = self.search(path, c)
            {
                return Some(law);
            }
            path.pop();
        }
        None
    }
}

pub(super) fn recover(problem: &Problem<'_>, word: Word, t: &[f64]) -> Option<Expr> {
    let q = &problem.panel.projection;
    let mut target = problem.z[..q.cols()].to_vec();
    project(q, &mut target);
    let energy = dot(&target, &target);
    if !(energy > 0.) {
        return None;
    }
    let walk = Walk { problem, word, t, target, energy };
    walk.search(&mut Vec::with_capacity(2), &t[..q.cols()]).or_else(|| walk.arc(false)).or_else(|| walk.arc(true))
}
