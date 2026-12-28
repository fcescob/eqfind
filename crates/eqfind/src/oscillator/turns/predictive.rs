use super::*;

impl Search<'_> {
    pub(super) fn predict_noisy(&self, mut p: Params) -> Option<Expr> {
        let n = self.u.len();
        let mut order: Vec<_> = (0..n).collect();
        let mut exposure = vec![0.; n];
        let mut best = 0.36;
        let mut seed = None;
        let mut count = 17;
        loop {
            for (i, t) in exposure.iter_mut().enumerate() {
                let (u, v) = (self.u[i], self.v[i]);
                let angle = p[0] * u + p[1] * v;
                *t = v.abs() * (u.abs() + 0.5 * v.abs()) / angle.cos().powi(2);
            }
            order.sort_unstable_by(|&a, &b| exposure[a].total_cmp(&exposure[b]));
            self.update(&mut p, &order[..count])?;
            if count <= 64 {
                let score = order[..count]
                    .iter()
                    .map(|&i| {
                        let v = self.v[i];
                        let t = p[0] * self.u[i] + p[1] * v;
                        let error = p[3] * (p[2] * v * t.tan()).sin() - self.panel.y[i];
                        1. / (1. + (error / (0.14 * self.amp)).powi(2))
                    })
                    .sum::<f64>();
                if score < 0.6 * count as f64 {
                    return None;
                }
            }
            if count >= n / 2 {
                let mut price = 0.;
                for (i, &v) in self.v.iter().enumerate() {
                    let angle = p[0] * self.u[i] + p[1] * v;
                    let residual = (p[3] * (p[2] * v * angle.tan()).sin() - self.panel.y[i]) / self.amp;
                    let r = residual * residual;
                    price += r / (0.01 + r);
                }
                price /= n as f64;
                if price < best {
                    best = price;
                    seed = Some(p);
                }
                if count * 4 >= n * 3 && price > 0.72 {
                    return None;
                }
            }
            if count == n {
                break;
            }
            count += (count * 3 / 7).min((n - count).div_ceil(2));
        }
        let [a, b, c, amplitude] = seed?;
        let v = Expr::sym(1 - self.axis);
        let u = Expr::sym(self.axis).powi(self.degree.into());
        let argument = Expr::float(a) * &u + Expr::float(b) * &v;
        let cos = argument.cos();
        let d = cos.powi(2) + Expr::float(1e-18);
        let carrier = argument.sin() * cos * &v / &d;
        let phase = Expr::float(c) * &carrier;
        let common = Expr::float(c) * &v / d;
        let law = diffusion::estimate(self.panel, amplitude, phase, true, &[&common * u, common * v, carrier])?;
        (self.panel.error(&law) < 0.12).then_some(law)
    }
}
