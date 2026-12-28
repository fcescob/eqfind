use super::*;

struct Response {
    values: Vec<f64>,
    power: i64,
    projections: Vec<Vec<f64>>,
}

impl Panel<'_> {
    pub(super) fn quotient(&self) -> Option<Expr> {
        let n = self.y.len();
        let p = self.products.len();
        let h = self.affine.len();
        if n < p + h + 5 || h < 3 {
            return None;
        }
        let base = Mat::from_fn(n, p, |i, j| self.products[j].v[i]);
        let q = contrasts(&base, h + 6);
        let mut responses = Vec::new();
        for power in [1, 2, 4] {
            if power > 1 && self.y.iter().any(|t| t.signum() != self.y[0].signum()) {
                break;
            }
            let values: Vec<_> = self.y.iter().map(|t| t.powi(power)).collect();
            if !all_finite(&values) || max_abs(&values) > 1e100 {
                continue;
            }
            let projections = self
                .affine
                .iter()
                .map(|a| {
                    let mut v = vec![0.; n];
                    multiply(&values, &a.v, &mut v);
                    q.matvec(&v)
                })
                .collect();
            responses.push(Response { values, power: i64::from(power), projections });
        }
        for (i, u) in self.affine.iter().enumerate().skip(1) {
            for v in self.affine[1..=i].iter().map(|v| u.times(v)).chain(
                self.affine
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| *j != i && !u.v.contains(&0.))
                    .map(|(_, a)| Feature { expr: &a.expr / &u.expr, v: a.v.iter().zip(&u.v).map(|(x, y)| x / y).collect() }),
            ) {
                let mut space = Vec::with_capacity((h + 1) * q.rows());
                let mut extra = Vec::with_capacity(h + 1);
                for a in self.affine.iter().chain([&v]) {
                    let t = v.times(a);
                    let mut z = q.matvec(&t.v);
                    if dot(&z, &z) > 1e-20 * dot(&t.v, &t.v) {
                        let old = space.len();
                        extend(&mut space, &mut z);
                        if space.len() > old {
                            extra.push(t);
                        }
                    }
                }
                for r in &responses {
                    let mut residual = r.projections[0].clone();
                    reject(&mut residual, &space);
                    let energy = dot(&residual, &residual);
                    if energy < 1e-18 * dot(&r.values, &r.values) {
                        if let Some(law) = self.readout(r, &extra, 0, 0.) {
                            return Some(law);
                        }
                        continue;
                    }
                    for (j, proj) in r.projections.iter().enumerate().skip(1) {
                        let mut v = proj.clone();
                        reject(&mut v, &space);
                        let shift = dot(&residual, &v) / energy;
                        axpy(-shift, &residual, &mut v);
                        if norm(&v) <= 1e-8 * norm(proj)
                            && let Some(law) = self.readout(r, &extra, j, shift)
                        {
                            return Some(law);
                        }
                    }
                }
            }
        }
        None
    }

    fn readout(&self, r: &Response, extra: &[Feature], j: usize, mut shift: f64) -> Option<Expr> {
        let axis = &self.affine[j];
        if shift.abs() <= 1e-11 * max_abs(&axis.v) {
            shift = 0.;
        }
        let y: Vec<_> = axis.v.iter().zip(&r.values).map(|(x, t)| (x - shift) * t).collect();
        let p = self.products.len();
        let a = Mat::from_fn(y.len(), p + extra.len(), |i, k| if k < p { self.products[k].v[i] } else { extra[k - p].v[i] });
        let b = sparse(a, &y)?;
        self.emit(|num| {
            let z = (linear(&self.products, &b[..p], num) + linear(extra, &b[p..], num)) / (&axis.expr - num(shift));
            if r.power == 1 {
                z
            } else {
                let root = z.powr(1, r.power.into());
                if self.y[0] < 0. { -root } else { root }
            }
        })
    }
}
