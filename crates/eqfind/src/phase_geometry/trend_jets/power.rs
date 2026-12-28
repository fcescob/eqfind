use super::{Data, Expr, Mat, Wave, axis, dot, solve};

impl Wave {
    pub(super) fn power(&self, data: &Data<'_>, c: &[f64]) -> Option<Expr> {
        let (z, h0) = self.pole?;
        let head = self.background.len();
        let r = &c[head + 2 * self.amplitude.len()..];
        let stride = self.residue.len();
        if !r[0].is_normal() {
            return None;
        }
        let coef = |t| self.background.iter().position(|&m| m == t).map_or(0., |i| c[i]);
        let residue = |t| self.residue.iter().position(|&m| m == t).map_or(0., |i| r[i]);
        let transverse: Vec<_> = (0..data.x.cols()).filter(|&j| residue(axis(j)) != 0.).collect();
        if transverse.len() != 2 {
            return None;
        }
        for (u, v) in [(transverse[0], transverse[1]), (transverse[1], transverse[0])] {
            let x = axis(u);
            let c1 = coef(x);
            if !c1.is_normal() {
                continue;
            }
            for m in [2, 3] {
                let a = 2. * coef(2 * x) / (f64::from(m - 1) * c1);
                if !a.is_normal() || (residue(x) / r[0] / a - f64::from(m)).abs() > 0.05 {
                    continue;
                }
                let g = c1 / (a * f64::from(m));
                let d = r[0] / (g * f64::from(m));
                let b = -residue(axis(v)) / r[0];
                let h = h0 + r[stride] / r[0] - 0.5 * f64::from(m - 1) * d;
                let mut p = vec![g, a, d, b, h, self.rate, c[head], c[head + 1], coef(0) - g];
                let others: Vec<_> = (0..data.x.cols()).filter(|&j| j != u && j != self.clock).collect();
                p.extend(others.iter().map(|&j| coef(axis(j))));
                let mut jac = Mat::zeros(data.y.len(), p.len());
                let mut err = vec![0.; data.y.len()];
                for _ in 0..8 {
                    for (i, row) in data.x.row_iter().enumerate() {
                        let r = jac.row_mut(i);
                        let t = 1. / (row[z] - p[4]);
                        let w = 1. / (1. + p[3] * row[v]);
                        let outer = 1. + p[1] * row[u];
                        let inner = 1. + p[2] * w * t;
                        let f = (outer * inner).powi(m - 1);
                        let s = f * f64::from(m) * p[0];
                        r[0] = f * outer * inner;
                        r[1] = s * inner * row[u];
                        r[2] = s * outer * w * t;
                        r[3] = -r[2] * p[2] * w * row[v];
                        r[4] = r[2] * p[2] * t;
                        (r[6], r[7]) = (p[5] * row[self.clock]).sin_cos();
                        r[5] = row[self.clock] * (p[6] * r[7] - p[7] * r[6]);
                        r[8] = 1.;
                        for (s, &j) in r[9..].iter_mut().zip(&others) {
                            *s = row[j];
                        }
                        err[i] = data.y[i] - p[0] * r[0] - dot(&r[6..], &p[6..]);
                    }
                    let Some(step) = solve(&mut jac, &err) else { break };
                    for (t, s) in p.iter_mut().zip(step) {
                        *t += s;
                    }
                }
                if !p.iter().all(|t| t.is_finite()) {
                    continue;
                }
                let sym = Expr::sym;
                let n = Expr::float;
                let phase = n(p[5]) * sym(self.clock);
                let top = Expr::one() + n(p[1]) * sym(u);
                let bottom = Expr::one() + n(p[2]) / ((sym(z) - n(p[4])) * (Expr::one() + n(p[3]) * sym(v)));
                let affine = others.iter().zip(&p[9..]).fold(n(p[8]), |s, (&j, &k)| s + n(k) * sym(j));
                let law = n(p[0]) * (top * bottom).powi(i64::from(m)) + affine + n(p[6]) * phase.sin() + n(p[7]) * phase.cos();
                if let Some(law) = data.accept(law) {
                    return Some(law);
                }
            }
        }
        None
    }
}
