use super::*;

impl Panel<'_> {
    pub(super) fn compressed(&self, degree: usize) -> Option<Expr> {
        let h = self.degree(degree);
        let n = self.y.len();
        let mut a = Mat::from_fn(n, h.len(), |i, j| h[j].v[i]);
        let norms = a.col_norms();
        if norms.iter().any(|v| !v.is_normal()) {
            return None;
        }
        for row in a.as_mut_slice().chunks_exact_mut(h.len()) {
            for (p, s) in row.iter_mut().zip(&norms) {
                *p /= s;
            }
        }
        let fit = lstsq_gelsy(&a, self.y, Some(1e-10)).ok()?;
        let floor = 1e-4 * max_abs(&fit.x);
        let mut selected = vec![&h[0]];
        selected.extend(h[1..].iter().zip(&fit.x[1..]).filter(|(_, w)| w.abs() > floor).map(|(x, _)| x));
        if !(2..=9).contains(&selected.len()) || selected.len() >= h.len() {
            return None;
        }
        let mut q: Vec<Term> = Vec::new();
        for (i, u) in selected.iter().enumerate() {
            for v in &selected[..=i] {
                let a = u.product(v);
                if !q.iter().any(|b| b.e == a.e) {
                    q.push(a);
                }
            }
        }
        self.root(&selected, &q, 0, &[])
    }

    pub(super) fn rational(&self, m: usize) -> Option<Expr> {
        self.ratio(&self.degree(m).iter().collect::<Vec<_>>(), &self.degree(2 * m).iter().collect::<Vec<_>>(), self.y, |e| e)
    }

    pub(super) fn root_quotient(&self) -> Option<Expr> {
        let h = self.degree(1).iter().collect::<Vec<_>>();
        let q = self.degree(2);
        if 2 * q.len() + h.len() + 5 > self.y.len() {
            return None;
        }
        for axis in &h[1..] {
            if axis.v.iter().any(|&v| v < 0.) {
                continue;
            }
            let root = Term { e: axis.e.sqrt(), v: axis.v.iter().map(|t| t.sqrt()).collect() };
            let extra: Vec<_> = q.iter().map(|p| p.product(&root)).collect();
            let terms = q.iter().chain(&extra).collect::<Vec<_>>();
            if let Some(e) = self.ratio(&h, &terms, self.y, |e| e) {
                return Some(e);
            }
        }
        None
    }

    pub(super) fn ratio(&self, h: &[&Term], q: &[&Term], y: &[f64], restore: impl Fn(Expr) -> Expr) -> Option<Expr> {
        let n = y.len();
        if h.len() + q.len() + 5 > n {
            return None;
        }
        let a = Mat::from_fn(n, h.len() - 1 + q.len(), |i, j| {
            if j < q.len() {
                q[j].v[i]
            } else {
                let f = &h[1 + j - q.len()];
                y[i] * (f.v[0] - f.v[i])
            }
        });
        let mut fit = sparse(a, y)?;
        let (num, den) = fit.split_at_mut(q.len());
        let c = 1. - den.iter().zip(&h[1..]).map(|(w, h)| w * h.v[0]).sum::<f64>();
        let norm = den.iter().zip(&h[1..]).map(|(w, h)| (w * h.v[0]).abs()).sum::<f64>().max(1.);
        let c = if c.abs() < 1e-10 * norm { 0. } else { c };
        let pivot = if c != 0. { c } else { *den.iter().max_by(|a, b| a.abs().total_cmp(&b.abs()))? };
        if !pivot.is_normal() {
            return None;
        }
        for t in num.iter_mut().chain(den.iter_mut()) {
            *t /= pivot;
        }
        let build = |f: Number| restore(linear(q.iter().copied(), num, f) / (f(c / pivot) + linear(h[1..].iter().copied(), den, f)));
        let snap = |t: f64| match limit_denominator(t, 32) {
            Some(r) if (r.to_f64() - t).abs() <= 1e-6 * t.abs() => Expr::num(Num::Rat(r)),
            _ => number(t),
        };
        self.emit_with(&[snap, number, Expr::float], build)
    }

    pub(super) fn shared_branch(&self) -> Option<Expr> {
        let h = self.degree(1);
        let p = self.degree(3.min(self.ends.len() - 1));
        let width = p.len() + h.len();
        if width + 6 > self.y.len() {
            return None;
        }
        for (j, a) in h.iter().enumerate().skip(1) {
            if !a.v.iter().any(|&v| v < 0.) || !a.v.iter().any(|&v| v > 0.) {
                continue;
            }
            for b in &h[1..j] {
                if a.v.iter().zip(&b.v).any(|(x, y)| x * y < 0.) {
                    continue;
                }
                let root: Vec<_> = a.v.iter().zip(&b.v).map(|(x, y)| (x * y).sqrt()).collect();
                let design = Mat::from_fn(self.y.len(), width, |i, j| if j < h.len() { h[j].v[i] } else { root[i] * p[j - h.len()].v[i] });
                if let Some(fit) = sparse(design, self.y)
                    && let Some(law) = self.emit(|f| linear(h, &fit, f) + (&a.e * &b.e).sqrt() * linear(p, &fit[h.len()..], f))
                {
                    return Some(law);
                }
            }
        }
        None
    }
}
