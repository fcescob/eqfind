use super::*;

impl Data {
    pub(super) fn secondary(&self, model: &State) -> Option<State> {
        let n = self.y.len();
        let m = model.c.len();
        let mut jac = Mat::zeros(n, m);
        let mut r = vec![0.; n];
        let mut g = vec![0.; n];
        for (i, (x, y)) in self.x.row_iter().zip(&self.y).enumerate() {
            (r[i], g[i]) = model.residual(x, *y, Some(jac.row_mut(i)));
        }
        if !jac.is_finite() || !all_finite(&r) {
            return None;
        }
        let (q, _) = qr(&jac);
        let project = |v: &mut [f64]| axpy(-1., &q.matvec(&q.tmatvec(v)), v);
        let mut residual = r.clone();
        project(&mut residual);
        let energy = dot(&residual, &residual);
        if !energy.is_normal() {
            return None;
        }
        let mut prospects = Vec::new();
        let mut a = Mat::zeros(n, 3 * m + 2);
        let mut rhs = vec![0.; n];
        let mut col = vec![0.; n];
        for i in 1..self.x.cols() {
            for j in i + 1..self.x.cols() {
                for (k, x) in self.x.row_iter().enumerate() {
                    let row = a.row_mut(k);
                    let gradient = jac.row(k);
                    row[..m].copy_from_slice(gradient);
                    for l in 0..m {
                        row[m + l] = x[i] * gradient[l];
                        row[2 * m + l] = x[j] * gradient[l];
                    }
                    row[3 * m] = -r[k];
                    row[3 * m + 1] = -r[k] * x[j];
                    rhs[k] = r[k] * x[i];
                }
                let Some(b) = regress(&mut a, &rhs, false) else { continue };
                let (offset, slope) = (b[3 * m], b[3 * m + 1]);
                let (u, v, offset, slope) = if slope.abs() > 1. { (j, i, offset / slope, 1. / slope) } else { (i, j, offset, slope) };
                for (k, x) in self.x.row_iter().enumerate() {
                    col[k] = g[k] / (x[u] + offset + slope * x[v]);
                }
                if !all_finite(&col) {
                    continue;
                }
                project(&mut col);
                let size = dot(&col, &col);
                let alignment = dot(&col, &residual);
                let gain = alignment * alignment / size;
                if gain > 0.5 * energy {
                    prospects.push((gain, (u, v), [offset, slope, -alignment / size]));
                }
            }
        }
        prospects.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        let mut best = energy;
        let mut answer = None;
        for (_, axes, seed) in prospects.into_iter().take(3) {
            let mut c = model.c.clone();
            c.extend(seed);
            let chart = Chart { weak: Some(axes), ..model.chart };
            let Some(state) = self.fit(State { chart, c }, None) else { continue };
            let loss = self.x.row_iter().zip(&self.y).map(|(x, t)| state.residual(x, *t, None).0.powi(2)).sum::<f64>();
            if loss < best {
                best = loss;
                answer = Some(state);
            }
            if best < 1e-25 * n as f64 {
                break;
            }
        }
        answer
    }
}
