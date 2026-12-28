use super::*;

fn wave(k: usize, t: f64) -> (f64, f64) {
    if k == 0 {
        return (1., 0.);
    }
    let order = (1 + (k - 1) % ORDER) as f64;
    let (s, c) = (order * t).sin_cos();
    if k <= ORDER { (s, order * c) } else { (c, -order * s) }
}

impl Curve<'_> {
    pub(super) fn factor(&self, panel: &Panel, p: i32, mut a: f64, mut w: f64, matrix: &[f64]) -> Option<Expr> {
        let d = self.basis.cols();
        let row = matrix.chunks_exact(d).max_by(|a, b| max_abs(a).total_cmp(&max_abs(b)))?;
        let col = (0..d).max_by(|&i, &j| row[i].abs().total_cmp(&row[j].abs()))?;
        let mut direction: Vec<_> = row.iter().map(|t| t / row[col]).collect();
        let cutoff = 1e-5 * row[col].abs();
        if matrix.chunks_exact(d).any(|h| h.iter().zip(&direction).any(|(&t, b)| (t - h[col] * b).abs() > cutoff)) {
            return None;
        }
        let mut terms: Vec<_> = matrix.chunks_exact(d).enumerate().filter(|(_, r)| r[col].abs() > cutoff).map(|(i, r)| (i, r[col])).collect();
        let n = self.x.len();
        let mut jac = Mat::zeros(n, d + terms.len() + 1);
        let mut residual = vec![0.; n];
        for _ in 0..8 {
            for (i, &x) in self.x.iter().enumerate() {
                let mut value = 0.;
                let mut rate = 0.;
                let row = jac.row_mut(i);
                let u = self.basis.row(i);
                let amp = dot(u, &direction);
                let scale = x.powi(p) * (a * x).exp();
                for ((k, b), r) in terms.iter().zip(&mut row[d + 1..]) {
                    let (h, j) = wave(*k, x * w);
                    *r = h * scale * amp;
                    value += b * h;
                    rate += b * j;
                }
                row[0] = x * scale * amp * value;
                row[1] = x * scale * amp * rate;
                for (j, &v) in u.iter().enumerate() {
                    if j != col {
                        row[j + 2 - usize::from(j > col)] = scale * value * v;
                    }
                }
                residual[i] = panel.y[i] - scale * amp * value;
            }
            let step = regress(&mut jac, &residual)?;
            a += step[0];
            w += step[1];
            for (j, v) in direction.iter_mut().enumerate() {
                if j != col {
                    *v += step[j + 2 - usize::from(j > col)];
                }
            }
            for ((_, b), s) in terms.iter_mut().zip(&step[d + 1..]) {
                *b += s;
            }
            if max_abs(&step) < 1e-14 {
                break;
            }
        }
        let x = Expr::sym(self.axis);
        for f in [constant as fn(f64) -> Expr, Expr::float] {
            let amplitude = Expr::sum(direction.iter().zip(&self.names).filter(|(u, _)| u.abs() > 1e-13).map(|(&u, z)| f(u) * z));
            let angle = f(w) * &x;
            let envelope = x.powi(p.into()) * (f(a) * &x).exp() * amplitude;
            let series = Expr::sum(terms.iter().map(|&(k, b)| {
                let h = if k == 0 {
                    Expr::one()
                } else if k <= ORDER {
                    (constant(k as f64) * &angle).sin()
                } else {
                    (constant((k - ORDER) as f64) * &angle).cos()
                };
                f(b) * h
            }));
            let law = envelope * series;
            if panel.error(&law) < 1e-25 {
                return Some(law);
            }
        }
        None
    }
}
