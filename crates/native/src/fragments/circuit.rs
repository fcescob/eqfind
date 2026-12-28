use eqfind_core::Mat;
use eqfind_core::linalg::{LinAlgError, argmax, argpartition, dot, mean, qr, solve};

pub(crate) struct Circuit {
    pub p: Vec<f64>,
    pub q: Vec<f64>,
    pub error: f64,
}

#[derive(Clone, Copy)]
pub(crate) struct Columns<'a> {
    pub rows: usize,
    pub bank: &'a [std::sync::Arc<[f64]>],
}

impl Columns<'_> {
    pub(crate) fn width(&self) -> usize {
        1 + self.bank.len()
    }

    fn combine(&self, c: &[f64]) -> Vec<f64> {
        let mut out = vec![0.; self.rows];
        for (j, &v) in c.iter().enumerate() {
            if v == 0. {
                continue;
            }
            match j.checked_sub(1) {
                None => out.iter_mut().for_each(|sum| *sum += v),
                Some(at) => out.iter_mut().zip(self.bank[at].iter()).for_each(|(sum, &f)| *sum += f * v),
            }
        }
        out
    }
}

#[derive(Default)]
pub(crate) struct Scratch {
    z: Vec<f64>,
    norms: Vec<f64>,
}

impl Scratch {
    fn extend(&mut self, rows: usize, columns: impl Iterator<Item = f64>) {
        let start = self.z.len();
        self.z.extend(columns);
        for column in self.z[start..].chunks_exact_mut(rows) {
            let size = column.iter().fold(0., |sum, &v| sum + v * v).sqrt();
            self.norms.push(size);
            let scale = if size.is_nan() || size >= 1e-100 { size } else { 1e-100 };
            column.iter_mut().for_each(|v| *v /= scale);
        }
    }
}

fn norm(v: &[f64]) -> f64 {
    dot(v, v).sqrt()
}

pub(crate) fn circuit(f: Columns<'_>, t: &[f64], weight: &[f64], ratio: bool, scratch: &mut Scratch, prepared: bool) -> Result<Option<Circuit>, LinAlgError> {
    let (n, width) = (f.rows, f.width());
    let cols = if ratio { 2 * width - 1 } else { width };
    if !prepared {
        scratch.z.clear();
        scratch.norms.clear();
        scratch.extend(n, weight.iter().copied());
        for column in f.bank {
            scratch.extend(n, column.iter().zip(weight).map(|(&value, &w)| value * w));
        }
    }
    scratch.z.truncate(width * n);
    scratch.norms.truncate(width);
    if ratio {
        for column in f.bank {
            let scaled = column.iter().zip(t).zip(weight).map(|((&value, &t), &w)| (-t * value) * w);
            scratch.extend(n, scaled);
        }
    }
    let (z, norms) = (&scratch.z, &scratch.norms);
    let column = |j: usize| &z[j * n..(j + 1) * n];
    let y: Vec<f64> = weight.iter().zip(t).map(|(&w, &v)| w * v).collect();
    let center = mean(t);
    let variance = norm(&t.iter().map(|&v| v - center).collect::<Vec<_>>());
    if variance == 0. {
        return Ok(None);
    }
    let mut selected = vec![0usize];
    let mut best: Option<Circuit> = None;
    for _ in 0..10 {
        let u = Mat::from_fn(n, selected.len(), |i, c| column(selected[c])[i]);
        let (q_factor, r) = qr(&u);
        if r.rows() == 0 {
            return Err(LinAlgError::Shape);
        }
        let mut smallest = r[(0, 0)].abs();
        for k in 1..r.rows().min(r.cols()) {
            let size = r[(k, k)].abs();
            if size < smallest {
                smallest = size;
            }
        }
        if smallest < 1e-10 {
            break;
        }
        let basis = q_factor.t();
        let sol = solve(&r, &basis.matvec(&y))?;
        let fitted = u.matvec(&sol);
        let residual: Vec<f64> = y.iter().zip(&fitted).map(|(&a, &b)| a - b).collect();
        if selected.len() > 1 {
            let mut coeff = vec![0.; cols];
            for (&at, &value) in selected.iter().zip(&sol) {
                coeff[at] = value / norms[at];
            }
            let p = coeff[..width].to_vec();
            let mut q = vec![0.; width];
            q[0] = 1.;
            if ratio {
                q[1..].copy_from_slice(&coeff[width..]);
            }
            let (numerator, denominator) = (f.combine(&p), f.combine(&q));
            let miss: Vec<f64> = numerator.iter().zip(&denominator).zip(t).map(|((&a, &b), &v)| a / b - v).collect();
            let error = crate::libm::pow(norm(&miss) / variance, 2.);
            if error.is_finite() && best.as_ref().is_none_or(|b| error < b.error) {
                best = Some(Circuit { p, q, error });
                if error < 1e-24 {
                    break;
                }
            }
        }
        let corr: Vec<f64> = (0..cols).map(|j| dot(column(j), &residual).abs()).collect();
        let take = corr.len().min(28);
        let order = argpartition(&corr, corr.len() - take);
        let top = &order[order.len() - take..];
        let gain: Vec<f64> = top
            .iter()
            .map(|&j| {
                let explained = basis.row_iter().fold(0., |sum, b| {
                    let along = dot(b, column(j));
                    sum + along * along
                });
                let left = 1. - explained;
                let left = if left.is_nan() || left >= 1e-12 { left } else { 1e-12 };
                corr[j] * corr[j] / left
            })
            .collect();
        let j = top[argmax(&gain)];
        if selected.contains(&j) {
            break;
        }
        selected.push(j);
    }
    Ok(best)
}
