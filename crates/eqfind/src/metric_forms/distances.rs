use super::*;

type Length = Vec<(usize, Option<usize>)>;

fn radial(mask: usize) -> Length {
    axes(mask).map(|j| (j, None)).collect()
}

fn matchings(a: usize, b: usize, pairs: &mut Length, out: &mut Vec<Length>) {
    if a == 0 {
        out.push(pairs.clone());
        return;
    }
    let i = a.trailing_zeros() as usize;
    for j in axes(b) {
        pairs.push((i, Some(j)));
        matchings(a & (a - 1), b ^ (1 << j), pairs, out);
        pairs.pop();
    }
}

fn length_expr(axes: &Length) -> Expr {
    if axes.is_empty() {
        return Expr::one();
    }
    Expr::sum(axes.iter().map(|&(i, j)| {
        let x = Expr::sym(i);
        j.map_or_else(|| x.powi(2), |j| (&x - Expr::sym(j)).powi(2))
    }))
    .sqrt()
}

impl Panel<'_> {
    fn chart(&self, lengths: &[Length]) -> Option<Expr> {
        let d = self.x.cols();
        let width = d + 1;
        let base = lengths.len() * width;
        let p = base + lengths.len();
        let mut a = Mat::zeros(p + 8, p);
        for (i, row) in a.as_mut_slice().chunks_exact_mut(p).enumerate() {
            let x = self.x.row(i);
            let (top, bottom) = row.split_at_mut(base);
            for ((r, b), f) in top.chunks_exact_mut(width).zip(bottom).zip(lengths) {
                let length = if f.is_empty() { 1. } else { f.iter().map(|&(i, j)| (x[i] - j.map_or(0., |j| x[j])).powi(2)).sum::<f64>().sqrt() };
                r[0] = length;
                for (u, t) in r[1..].iter_mut().zip(x) {
                    *u = t * length;
                }
                *b = -self.y[i] * length;
            }
        }
        let r = qr_r(&a);
        let mut dependent = (base..p).filter(|&j| r[(j, j)].abs() <= 1e-11 * r.col_iter(j).map(f64::abs).fold(0., f64::max));
        let pivot = dependent.next()?;
        if dependent.next().is_some() {
            return None;
        }
        let rhs: Vec<_> = a.col_iter(pivot).map(|t| -t).collect();
        let mut fit = sparse(Mat::from_fn(a.rows(), p - 1, |i, j| a[(i, j + usize::from(j >= pivot))]), &rhs)?;
        fit.insert(pivot, 1.);
        let (affines, weights) = fit.split_at(base);
        let gauge = weights.iter().copied().max_by(|a, b| a.abs().total_cmp(&b.abs()))?;
        if affines[width..].iter().chain(&weights[1..]).all(|&c| c == 0.) {
            return None;
        }
        self.emit(|num| {
            let mut top = Vec::new();
            let mut bottom = Vec::new();
            for ((w, &b), length) in affines.chunks_exact(width).zip(weights).zip(lengths) {
                if b == 0. && w.iter().all(|&v| v == 0.) {
                    continue;
                }
                let l = length_expr(length);
                let affine = Expr::sum((0..d).filter(|&j| w[j + 1] != 0.).map(|j| num(w[j + 1] / gauge) * Expr::sym(j)));
                top.push(&l * (num(w[0] / gauge) + affine));
                if b != 0. {
                    bottom.push(l * num(b / gauge));
                }
            }
            Expr::sum(top) / Expr::sum(bottom)
        })
    }

    pub(super) fn distances(&self) -> Option<Expr> {
        let d = self.x.cols();
        let affordable = |width: usize, count: usize| width + 10 <= self.y.len() && count * width.pow(3) <= 12_000_000;
        let end = 1usize << d;
        for k in 2..=d {
            let masks: Vec<_> = (1..end).filter(|m| m.count_ones() as usize == k).collect();
            if affordable((masks.len() + 1) * (d + 2), 1) {
                let mut chart = vec![vec![]];
                chart.extend(masks.iter().copied().map(radial));
                if let Some(law) = self.chart(&chart) {
                    return Some(law);
                }
            }
            if 2 * k > d {
                continue;
            }
            let width = (3 + (1..=k).product::<usize>()) * (d + 2);
            let pairs = masks.iter().enumerate().map(|(i, a)| masks[..i].iter().filter(|&&b| a & b == 0).count()).sum::<usize>();
            if !affordable(width, pairs) {
                continue;
            }
            for (i, &a) in masks.iter().enumerate() {
                for &b in &masks[..i] {
                    if a & b != 0 {
                        continue;
                    }
                    let mut chart = vec![vec![], radial(a), radial(b)];
                    matchings(a, b, &mut Vec::with_capacity(k), &mut chart);
                    if let Some(law) = self.chart(&chart) {
                        return Some(law);
                    }
                }
            }
        }
        None
    }
}
