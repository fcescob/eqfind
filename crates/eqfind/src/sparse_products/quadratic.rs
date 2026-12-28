use super::*;

struct Prior {
    active: Vec<bool>,
    links: Vec<u128>,
}

impl Prior {
    fn priority(&self, i: usize, j: usize) -> f64 {
        if j == 0 || i == j {
            2.
        } else if self.links[i] & self.links[j] != 0 {
            2.5
        } else if self.active[i] && self.active[j] {
            1.5
        } else {
            1.
        }
    }

    fn include(&mut self, i: usize, j: usize) {
        self.active[i] = true;
        if j != 0 && i != j {
            self.active[j] = true;
            self.links[i] |= 1 << (j - 1);
            self.links[j] |= 1 << (i - 1);
        }
    }

    fn pivot(&self, t: &Table) -> Option<(usize, usize)> {
        let p = t.atoms.cols();
        let mut best = 0.;
        let mut edge = None;
        for i in 1..p {
            for j in 0..=i {
                let k = i * p + j;
                let remaining = t.remaining[k];
                if remaining <= 1e-10 * t.total[k] {
                    continue;
                }
                let score = t.corr[k].powi(2) * self.priority(i, j);
                if score > best * remaining {
                    best = score / remaining;
                    edge = Some((i, j));
                }
            }
        }
        edge
    }
}

pub(crate) fn quadratic(x: &Mat, y: &[f64]) -> Option<Expr> {
    let (n, d) = x.shape();
    if !(11..=128).contains(&d) || n < 96 || y.len() != n {
        return None;
    }
    let center = mean(y);
    let mut residual: Vec<_> = y.iter().map(|t| t - center).collect();
    let size = norm(&residual);
    if !(1e-60..1e60).contains(&size) {
        return None;
    }
    let cols = Columns::new(x);
    let mut table = Table::new(&cols, &residual, false)?;
    let p = table.atoms.cols();
    let mut prior = Prior { active: vec![false; p], links: vec![0; p] };
    let mut basis = vec![table.factors[0].values.clone()];
    let mut products = Vec::new();
    let mut support = vec![0];
    let mut weighted = Mat::zeros(n, p);
    for k in 0..(2 * n / 3).min(320) {
        if k == n / 4 && norm(&residual) > 0.25 * size {
            return None;
        }
        let (i, j) = prior.pivot(&table)?;
        prior.include(i, j);
        let next = if j == 0 {
            support.push(i);
            &table.factors[i]
        } else {
            support.push(p + products.len());
            products.push(table.factors[i].times(&table.factors[j])?);
            products.last()?
        };
        let mut q = next.values.clone();
        let gain = orthogonalize(&mut q, &basis, &mut residual)?;
        if norm(&residual) <= 1e-12 * size {
            table.factors.extend(products);
            return finish(&cols, y, &table.factors, &support);
        }
        for ((row, z), &w) in weighted.as_mut_slice().chunks_exact_mut(p).zip(table.atoms.row_iter()).zip(&q) {
            for (out, v) in row.iter_mut().zip(z) {
                *out = w * v;
            }
        }
        let projection = table.atoms.t_matmul(&weighted);
        table.deflate(&projection, gain);
        basis.push(q);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_npyrand::Generator;
    #[test]
    fn dense_cliques_with_missing_edges_and_nuisance_axes() {
        let mut rng = Generator::new(34097);
        let x = Mat::from_vec(449, 128, rng.uniform_vec(-1., 1., 449 * 128));
        let truth = |r: &[f64]| {
            let mut value = 0.15;
            for group in [[127, 0, 44, 37], [17, 11, 101, 28], [72, 78, 25, 48], [36, 80, 7, 90]] {
                let [a, b, c, d] = group.map(|j| r[j]);
                value += 1.35 * (a + b - 0.65 * c + d) * (a - 0.22 * b - 0.78 * d) + 0.4 * b * c - 0.18 * c;
            }
            value
        };
        let y: Vec<_> = x.row_iter().map(truth).collect();
        let e = quadratic(&x.slice_rows(0, 365), &y[..365]).unwrap();
        assert!(fvu(&eqfind_core::values(&e, &x.slice_rows(365, 449)), &y[365..]).unwrap() < 1e-23);
        let random = rng.uniform_vec(-1., 1., 449);
        assert!(quadratic(&x, &random).is_none());
    }
}
