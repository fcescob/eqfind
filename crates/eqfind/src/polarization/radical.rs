use super::*;

impl Panel<'_> {
    pub(super) fn roots(&self) -> Option<Expr> {
        let (p, n) = (self.products.len(), self.y.len());
        if n < p + 7 {
            return None;
        }
        let diagonal = Mat::from_fn(n, p, |i, j| self.products[j].v[i].powi(2));
        let q = contrasts(&diagonal, 9);
        let k = q.rows();
        let mut v = vec![0.; n];
        let mut tmp = vec![0.; k];
        let mut crosses = Vec::new();
        for (i, a) in self.products.iter().enumerate() {
            for (j, b) in self.products[..i].iter().enumerate() {
                multiply(&a.v, &b.v, &mut v);
                project(&q, &v, &mut tmp);
                let energy = dot(&tmp, &tmp);
                if energy > 1e-22 * dot(&v, &v) {
                    crosses.push(((i, j), tmp.clone(), 1e-14 * energy));
                }
            }
        }
        let mut basis = Vec::with_capacity(k * 5);
        let mut residual = vec![0.; k];
        let mut inv = vec![0.; n];
        let mut contrast = vec![0.; k];
        for h in &self.affine {
            if h.v.contains(&0.) {
                continue;
            }
            for (w, &a) in inv.iter_mut().zip(&h.v) {
                *w = 1. / (a * a);
            }
            for ((x, w), y) in v.iter_mut().zip(&inv).zip(self.y) {
                *x = w * y * y;
            }
            let mut target = q.matvec(&v);
            let size = norm(&target);
            if !size.is_finite() || size <= 1e-12 * norm(&v) {
                continue;
            }
            target.iter_mut().for_each(|t| *t /= size);
            basis.clear();
            for (i, m) in self.products.iter().enumerate() {
                let shared = basis.len();
                for f in [&self.products[0].v[..], self.y, &m.v][..if i == 0 { 2 } else { 3 }].iter() {
                    for r in 0..n {
                        v[r] = inv[r] * m.v[r] * f[r];
                    }
                    project(&q, &v, &mut tmp);
                    if dot(&tmp, &tmp) > 1e-22 * dot(&v, &v) {
                        extend(&mut basis, &mut tmp);
                    }
                }
                if i == 0 {
                    continue;
                }
                residual.copy_from_slice(&target);
                reject(&mut residual, &basis);
                let energy = dot(&residual, &residual);
                if energy < 1e-18 {
                    if let Some(law) = self.radical(h, m, None) {
                        return Some(law);
                    }
                } else {
                    for j in 0..k {
                        contrast.fill(0.);
                        contrast[j] = 1.;
                        reject(&mut contrast, &basis);
                        axpy(-dot(&contrast, &residual) / energy, &residual, &mut contrast);
                        if dot(&contrast, &contrast) > 0.05 {
                            break;
                        }
                    }
                    for &(pair, ref column, bound) in &crosses {
                        if dot(&contrast, column).powi(2) <= bound
                            && aligned(&residual, column, &basis, &mut tmp)
                            && let Some(law) = self.radical(h, m, Some(pair))
                        {
                            return Some(law);
                        }
                    }
                }
                basis.truncate(shared);
            }
        }
        None
    }

    fn radical(&self, h: &Feature, m: &Feature, pair: Option<(usize, usize)>) -> Option<Expr> {
        let p = self.products.len();
        let width = p + usize::from(pair.is_some());
        let gram = |r: usize, j: usize| {
            let t = if j < p {
                self.products[j].v[r].powi(2)
            } else {
                let (a, b) = pair.unwrap();
                self.products[a].v[r] * self.products[b].v[r]
            };
            h.v[r].powi(2) * t
        };
        let y2: Vec<_> = self.y.iter().map(|t| t * t).collect();
        let design =
            Mat::from_fn(
                y2.len(),
                width + 5,
                |r, j| {
                    if j < width { gram(r, j) } else { [1., self.y[r], m.v[r], self.y[r] * m.v[r], m.v[r].powi(2)][j - width] }
                },
            );
        let fit = sparse(design, &y2)?;
        let (a, b) = (0.5 * fit[width + 1], 0.5 * fit[width + 3]);
        let mut delta: Vec<_> = self.y.iter().zip(&m.v).map(|(y, t)| y - (a + b * t)).collect();
        let sign = if delta.iter().all(|d| *d <= 0.) {
            -1_i64
        } else if delta.iter().all(|d| *d >= 0.) {
            1
        } else {
            return None;
        };
        delta.iter_mut().for_each(|d| *d *= *d);
        let mut c = sparse(Mat::from_fn(y2.len(), width, gram), &delta)?;
        let mut mixed = None;
        if let Some((mut i, mut j)) = pair {
            if c[i] < c[j] {
                std::mem::swap(&mut i, &mut j);
            }
            if c[i] <= 0. {
                return None;
            }
            let ratio = c[p] / (2. * c[i]);
            let rest = c[j] - c[i] * ratio * ratio;
            mixed = Some((i, j, c[i], ratio));
            c[i] = 0.;
            c[j] = if rest.abs() <= 1e-10 * c[j].abs() { 0. } else { rest };
        }
        if c[..p].iter().any(|t| *t < 0.) {
            return None;
        }
        self.emit(|num| {
            let mut inside = Expr::sum((0..p).filter(|&j| c[j] != 0.).map(|j| num(c[j]) * self.products[j].expr.powi(2)));
            if let Some((i, j, weight, ratio)) = mixed {
                inside = inside + num(weight) * (&self.products[i].expr + num(ratio) * &self.products[j].expr).powi(2);
            }
            num(a) + num(b) * &m.expr + sign * &(h.expr.powi(2) * inside).sqrt()
        })
    }
}
