use super::{Join, Op, rational, signature};
use eqfind_core::Expr;
use eqfind_core::linalg::{dot, mean, norm, ptp};

impl Join<'_> {
    fn double_log(&self) -> Option<Expr> {
        let y = self.y;
        let p = &self.pool;
        let d = self.cols.dimension();
        let avg = mean(y);
        let spread = y.iter().map(|t| (t - avg).powi(2)).sum::<f64>();
        let mut v = vec![0.; y.len()];
        let mut dx = v.clone();
        for &id in &p.core {
            if !matches!(p.nodes[id].op, Op::Log) {
                continue;
            }
            let axis = p.nodes[id].a;
            let l = p.row(id);
            let center = mean(l);
            let var = l.iter().map(|u| (u - center).powi(2)).sum::<f64>();
            let cross = l.iter().zip(y).map(|(u, t)| (u - center) * (t - avg)).sum::<f64>();
            if cross * cross < 0.35 * var * spread || cross == 0. {
                continue;
            }
            for power in [1i64, 2, -1, -2] {
                let guess = power as f64 * var / cross;
                for inner in 0..=d {
                    let u = p.row(inner);
                    if u.contains(&0.) {
                        continue;
                    }
                    let mut seeds = Vec::new();
                    for k in -10..=10 {
                        let rate = guess * 2f64.powf(k as f64 / 8.);
                        if !(0..y.len()).all(|i| {
                            let log = rate * y[i] - power as f64 * l[i];
                            if !(-40.0..3.7).contains(&log) {
                                return false;
                            }
                            v[i] = log.exp().exp() / u[i];
                            true
                        }) {
                            continue;
                        }
                        let loss = norm(&signature(&self.q, &v)) / norm(&v);
                        if loss < 0.12 {
                            seeds.push((loss, rate));
                        }
                    }
                    seeds.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                    for (_, mut rate) in seeds.into_iter().take(2) {
                        let mut last = 1.;
                        for _ in 0..16 {
                            for i in 0..y.len() {
                                let t = (rate * y[i] - power as f64 * l[i]).exp();
                                v[i] = t.exp() / u[i];
                                dx[i] = t * y[i] * v[i];
                            }
                            let size = norm(&v);
                            let r = signature(&self.q, &v);
                            let loss = norm(&r) / size;
                            if !(loss < last && size < 1e35) {
                                break;
                            }
                            if loss < 1e-13 {
                                if let Some(law) = self.reconstruct(&v, &[], &|z| {
                                    let m = p.expr(axis).abs().powi(power);
                                    eqfind_core::constants::constant(rate.recip()) * (m * (p.expr(inner) * z).log()).log()
                                }) {
                                    return Some(law);
                                }
                                break;
                            }
                            last = loss;
                            let mut slope = signature(&self.q, &dx);
                            let along = dot(&dx, &v) / (size * size);
                            for (s, r) in slope.iter_mut().zip(r) {
                                *s -= along * r;
                            }
                            let step = dot(&slope, &r) / dot(&slope, &slope);
                            rate -= step.clamp(-0.15 * rate.abs(), 0.15 * rate.abs());
                        }
                    }
                }
            }
        }
        None
    }

    fn positive_sum(&self) -> Option<Expr> {
        let d = self.cols.dimension();
        let p = &self.pool;
        let n = self.y.len();
        let mut v = vec![0.; n];
        let mut waves = Vec::new();
        for &id in &p.core {
            if matches!(p.nodes[id].op, Op::Sin | Op::Cos) {
                waves.push(id);
            }
        }
        let mut hidden = Vec::new();
        for h in 1..=d {
            let a = p.row(h);
            if a.iter().filter(|v| **v < 0.).count() < n / 12 {
                continue;
            }
            for &wave in &waves {
                let f = p.row(wave);
                for &carrier in &p.factors {
                    if !matches!(p.nodes[carrier].op, Op::X(_) | Op::Mul | Op::One) {
                        continue;
                    }
                    let m = p.row(carrier);
                    for l in 0..=d {
                        let den = p.row(l);
                        for s in [1i64, -1] {
                            if !(0..n).all(|i| {
                                let argument = a[i] + s as f64 * m[i] * f[i] / den[i];
                                if !(argument > 0. && argument.is_finite()) {
                                    return false;
                                }
                                v[i] = argument;
                                true
                            }) {
                                continue;
                            }
                            if hidden.len() == 12 {
                                return None;
                            }
                            let expr = (p.expr(h) + s * &p.expr(carrier) * p.expr(wave) / p.expr(l)).log();
                            hidden.push((expr, v.iter().map(|t| t.ln()).collect::<Vec<_>>()));
                        }
                    }
                }
            }
        }
        if hidden.is_empty() {
            return None;
        }
        let mut extra = Vec::new();
        let mut traces = Vec::new();
        for &id in &p.extras {
            let t = &p.nodes[id];
            if (matches!(t.op, Op::Mul) && matches!(p.nodes[t.a].op, Op::Mul) && matches!(p.nodes[t.b].op, Op::X(_))) || matches!(t.op, Op::Pow(3, 1)) {
                extra.push(id);
                traces.push(signature(&self.q, p.row(id)));
            }
        }
        let mut z = vec![0.; n];
        let mut diff = vec![0.; n];
        for (expr, g) in hidden {
            for u in 0..=d {
                for i in 0..n {
                    v[i] = g[i] * p.row(u)[i];
                }
                let a = signature(&self.q, &v);
                let aa = dot(&a, &a);
                if !(aa > 1e-20) {
                    continue;
                }
                for h in 0..=d {
                    for sign in [1i64, -1] {
                        if h == 0 && sign == -1 {
                            continue;
                        }
                        for m in 0..=d {
                            for i in 0..n {
                                z[i] = (self.y[i] - if h == 0 { 0. } else { sign as f64 * p.row(h)[i] }).exp() / p.row(m)[i];
                            }
                            let t = signature(&self.q, &z);
                            let at = dot(&a, &t);
                            let size = norm(&t);
                            if !(size > 1e-12 && size < 1e26) {
                                continue;
                            }
                            for (j, b) in traces.iter().enumerate() {
                                let bb = dot(b, b);
                                let ab = dot(&a, b);
                                let det = aa * bb - ab * ab;
                                if det <= 1e-10 * aa * bb {
                                    continue;
                                }
                                let bt = dot(b, &t);
                                let scale = (at * bb - bt * ab) / det;
                                let c = (bt * aa - at * ab) / det;
                                if !t.iter().zip(a).zip(b).all(|((&t, a), b)| (t - scale * a - c * b).abs() < 1e-8 * size) {
                                    continue;
                                }
                                let gain = rational(scale);
                                let value = gain.to_f64();
                                for i in 0..n {
                                    diff[i] = z[i] - value * v[i];
                                }
                                let finish = |inner: Expr| {
                                    let shift = if h == 0 { Expr::zero() } else { sign * &p.expr(h) };
                                    shift + (p.expr(m) * (inner + &gain * p.expr(u) * &expr)).log()
                                };
                                if let Some(law) = self.reconstruct(&diff, &[extra[j]], &finish) {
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
    pub(super) fn hidden_logs(&self) -> Option<Expr> {
        if ptp(self.y) > 80. {
            return None;
        }
        self.double_log().or_else(|| self.positive_sum())
    }
}

#[cfg(test)]
mod tests {
    use eqfind_core::check::agrees;
    use eqfind_core::expr::parse;
    use eqfind_core::{Columns, Mat};
    use eqfind_npyrand::Generator;

    #[test]
    fn unknown_outer_temperature_and_a_signed_inner_gate() {
        for formula in ["1.34815*log(x1**2*log(x2*(x1*x0+x2+x3+log(x0))))", "x2+log(x0*(0.738*x1**2*x3+x0+x1*log(x3+x1*x2*cos(x0)/x4)))"] {
            let truth = parse(formula).unwrap();
            let sample = |seed| {
                let mut rng = Generator::new(seed);
                let mut data = Vec::new();
                while data.len() < 640 {
                    let row = rng.uniform_vec(-4., 5., 5);
                    if truth.eval_at(&row).is_finite() {
                        data.extend(row);
                    }
                }
                Mat::from_vec(128, 5, data)
            };
            let x = sample(654);
            let y = Columns::new(&x).eval(&truth);
            let got = super::super::propose(&x, &y).unwrap_or_else(|| panic!("lost {formula}"));
            let fresh = Columns::new(&sample(489));
            assert!(agrees(&got, &fresh, &fresh.eval(&truth), 1e-10, 1e-12), "{got}");
        }
    }
}
