use super::super::with_trend;
use super::{Expr, Mat, Panel, axpy, dot, finish, max_abs, scaled, solve};

struct Branch {
    slope: Vec<f64>,
    amplitude: Vec<f64>,
}

impl Branch {
    fn seed(x: &Mat, log: &[f64], side: &[usize]) -> Option<Self> {
        let d = x.cols();
        if side.len() < (log.len() / 7).max(2 * d + 4) {
            return None;
        }
        let z: Vec<_> = side.iter().map(|&i| log[i]).collect();
        let mut a = Mat::from_fn(side.len(), d + 1, |i, j| if j == d { 1. } else { x[(side[i], j)] });
        let mut slope = solve(&mut a, &z)?;
        let offset = slope.pop()?;
        let loss = side.iter().map(|&i| (log[i] - offset - dot(x.row(i), &slope)).powi(2)).sum::<f64>() / side.len() as f64;
        if loss > 3. {
            return None;
        }
        let amplitude = vec![0.; if loss < 1e-3 { 1 } else { d + 1 }];
        Some(Self { slope, amplitude })
    }

    fn expr(&self, x: &Mat, num: fn(f64) -> Expr) -> Expr {
        let a = if self.amplitude.len() == 1 { num(self.amplitude[0]) } else { with_trend(Expr::zero(), x, &self.amplitude, max_abs(&self.amplitude), num) };
        a * with_trend(Expr::zero(), x, &self.slope, 1., num).exp()
    }
}

fn discriminate(x: &Mat, log: &[f64], rows: &[usize]) -> Option<[Branch; 2]> {
    let d = x.cols();
    let n = rows.len();
    let b = d + 1;
    let size = b + b * (b + 1) / 2;
    if n < 3 * size {
        return None;
    }
    let mut base = Mat::from_fn(n, b, |i, j| if j == d { 1. } else { x[(rows[i], j)] });
    let mut r: Vec<_> = rows.iter().map(|&i| log[i]).collect();
    let affine = solve(&mut base, &r)?;
    for (&i, t) in rows.iter().zip(&mut r) {
        *t -= dot(x.row(i), &affine[..d]) + affine[d];
    }
    if dot(&r, &r) < 4. * n as f64 {
        return None;
    }
    let mut lift = Mat::zeros(n, size);
    for (i, &id) in rows.iter().enumerate() {
        let row = x.row(id);
        let out = lift.row_mut(i);
        let mut k = b;
        for (j, a) in row.iter().copied().chain([1.]).enumerate() {
            out[j] = 2. * r[i] * a;
            for t in row.iter().copied().chain([1.]).take(j + 1) {
                out[k] = t * a;
                k += 1;
            }
        }
        r[i] *= r[i];
    }
    let c = solve(&mut lift, &r)?;
    let entry = |i: usize, j: usize| {
        let k = i.max(j);
        let m = c[b + k * (k + 1) / 2 + i.min(j)];
        c[i] * c[j] + if i == j { m } else { 0.5 * m }
    };
    let mut pivot = 0;
    let mut strength = 0.;
    for j in 0..d {
        let mid = x.col_iter(j).sum::<f64>() / log.len() as f64;
        let score = entry(j, j) * x.col_iter(j).map(|v| (v - mid).powi(2)).sum::<f64>();
        if score > strength {
            pivot = j;
            strength = score;
        }
    }
    if strength < log.len() as f64 {
        return None;
    }
    let scale = entry(pivot, pivot).sqrt();
    let v: Vec<_> = (0..b).map(|j| entry(pivot, j) / scale).collect();
    let mut sides = [Vec::new(), Vec::new()];
    for &i in rows {
        let delta = dot(x.row(i), &v[..d]) + v[d];
        if delta.abs() > 1.5 {
            sides[usize::from(delta > 0.)].push(i);
        }
    }
    Some([Branch::seed(x, log, &sides[0])?, Branch::seed(x, log, &sides[1])?])
}

impl Panel<'_> {
    pub(super) fn pair(&self, log: &[f64], rows: &[usize]) -> Option<Expr> {
        let d = self.x.cols();
        let mut branches = discriminate(self.x, log, rows)?;
        let linear = branches.iter().map(|p| p.amplitude.len()).sum::<usize>();
        let mut jac = Mat::zeros(self.y.len(), linear);
        let mut rhs = vec![0.; self.y.len()];
        let mut last = f64::INFINITY;
        for it in 0..12 {
            if it == 1 {
                jac = Mat::zeros(self.y.len(), linear + 2 * d);
            }
            let mut err = 0_f64;
            for (i, x) in self.x.row_iter().enumerate() {
                let phase = branches.each_ref().map(|p| dot(x, &p.slope));
                let shift = phase[0].max(phase[1]);
                rhs[i] = scaled(self.y[i], -shift);
                let mut residual = rhs[i];
                let mut at = 0;
                let row = jac.row_mut(i);
                for (j, p) in branches.iter().enumerate() {
                    let scale = (phase[j] - shift).exp();
                    let end = at + p.amplitude.len();
                    for (t, u) in row[at..end - 1].iter_mut().zip(x) {
                        *t = scale * u;
                    }
                    row[end - 1] = scale;
                    if it != 0 {
                        let h = dot(&row[at..end], &p.amplitude);
                        residual -= h;
                        for (t, u) in row[linear + j * d..].iter_mut().zip(x) {
                            *t = h * u;
                        }
                    }
                    at = end;
                }
                err = err.max(residual.abs());
            }
            let loss = err / max_abs(&rhs);
            if loss < 2e-13 {
                return finish(self.x, self.y, self.unit, |num| branches[0].expr(self.x, num) + branches[1].expr(self.x, num));
            }
            if !loss.is_finite() || loss > 1.3 * last {
                return None;
            }
            last = loss;
            let step = solve(&mut jac, &rhs)?;
            let mut at = 0;
            for (j, p) in branches.iter_mut().enumerate() {
                let end = at + p.amplitude.len();
                p.amplitude.copy_from_slice(&step[at..end]);
                if it != 0 {
                    axpy(1., &step[linear + j * d..linear + (j + 1) * d], &mut p.slope);
                }
                at = end;
            }
        }
        None
    }
}
