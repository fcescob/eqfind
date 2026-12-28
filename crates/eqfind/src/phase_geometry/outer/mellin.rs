use super::super::{PI, spectrum::strongest_real};
use super::{Expr, Mat, Panel, axpy, dot, finish, max_abs, median, norm, ptp, qr, solve, with_trend};

struct Gap<'a> {
    x: &'a Mat,
    y: &'a [f64],
    axis: usize,
    left: f64,
    right: f64,
}

impl Gap<'_> {
    fn fit(&self) -> Option<Expr> {
        let d = self.x.cols();
        let end = d + 1;
        let width = self.right - self.left;
        let mut p = vec![0.; end + 5];
        p[end + 3] = self.left;
        p[end + 4] = self.right;
        let mut rows: Vec<_> = (0..self.x.rows()).collect();
        let distance = |i: usize| {
            let v = self.x[(i, self.axis)];
            (self.left - v).max(v - self.right)
        };
        rows.sort_unstable_by(|&i, &j| distance(j).total_cmp(&distance(i)));
        let mut size = 0.;
        for (stage, margin) in [0.6, 0.12, 0.].into_iter().enumerate() {
            let n = rows.partition_point(|&i| distance(i) >= margin * width);
            if n < 4 * p.len() {
                return None;
            }
            let rows = &rows[..n];
            let mut a = Mat::zeros(n, p.len());
            let mut rhs: Vec<_> = rows.iter().map(|&i| self.y[i]).collect();
            for (j, &i) in rows.iter().enumerate() {
                let r = a.row_mut(j);
                r[..d].copy_from_slice(self.x.row(i));
                r[d] = 1.;
            }
            if stage == 0 {
                let affine = Mat::from_fn(n, end, |i, j| a[(i, j)]);
                for q in qr(&affine).0.t().row_iter() {
                    axpy(-dot(&rhs, q), q, &mut rhs);
                }
                size = norm(&rhs) / (n as f64).sqrt();
                if !size.is_normal() {
                    return None;
                }
                let t: Vec<_> = rows
                    .iter()
                    .map(|&i| {
                        let v = self.x[(i, self.axis)];
                        ((v - self.left) * (v - self.right)).ln()
                    })
                    .collect();
                let line = strongest_real::<97>(PI / (2. * ptp(&t)), 2, t.iter().zip(&rhs).map(|(&v, &r)| (v, r)))?;
                if line.strength < 0.35 * size {
                    return None;
                }
                p[end + 2] = line.rate.abs();
                let mut start = Mat::from_fn(n, end + 2, |i, j| match j {
                    k if k == end => (line.rate * t[i]).sin(),
                    k if k == end + 1 => (line.rate * t[i]).cos(),
                    _ => a[(i, j)],
                });
                let target: Vec<_> = rows.iter().map(|&i| self.y[i]).collect();
                p[..end + 2].copy_from_slice(&solve(&mut start, &target)?);
            }
            for iter in 0..10 {
                let (s, c, k, h, b) = (p[end], p[end + 1], p[end + 2], p[end + 3], p[end + 4]);
                for (j, &i) in rows.iter().enumerate() {
                    let v = self.x[(i, self.axis)];
                    let t = ((v - h) * (v - b)).ln();
                    let (sn, cs) = (t * k).sin_cos();
                    let g = s * cs - c * sn;
                    let r = a.row_mut(j);
                    r[end..].copy_from_slice(&[sn, cs, g * t, -g * k / (v - h), -g * k / (v - b)]);
                    rhs[j] = self.y[i] - dot(&r[..end + 2], &p[..end + 2]);
                }
                if max_abs(&rhs) < 1e-14 * size {
                    break;
                }
                if iter >= 4 && max_abs(&rhs) > 0.1 * size {
                    return None;
                }
                let step = super::super::lstsq_gelsy(&a, &rhs, Some(1e-13)).ok()?;
                if step.rank != p.len() {
                    return None;
                }
                axpy(1., &step.x, &mut p);
                if p[end + 3] >= p[end + 4] {
                    return None;
                }
            }
        }
        let (s, c, k) = (p[end], p[end + 1], p[end + 2]);
        let size = median(&self.y.iter().map(|t| t.abs()).collect::<Vec<_>>());
        finish(self.x, self.y, size, |num| {
            let at = |b: f64| if b.abs() < 1e-13 * width { Expr::sym(self.axis) } else { Expr::sym(self.axis) - num(b) };
            let mut phase = num(k) * (at(p[end + 3]) * at(p[end + 4])).log();
            let shift = c.atan2(s);
            if shift.abs() > 1e-13 {
                phase = phase + num(shift);
            }
            with_trend(num(s.hypot(c)) * phase.sin(), self.x, &p[..end], size, num)
        })
    }
}

pub(super) fn recover(panel: &Panel<'_>, y: &[f64]) -> Option<Expr> {
    let x = panel.x;
    for key in &panel.orders {
        let Some(axis) = key.word.left else { continue };
        if key.word.right.is_some() || key.word.under.is_some() {
            continue;
        }
        let order = &key.rows;
        let range = x[(order[order.len() - 1], axis)] - x[(order[0], axis)];
        let gap = |p: &[usize]| x[(p[1], axis)] - x[(p[0], axis)];
        let Some(pair) = order.windows(2).max_by(|a, b| gap(a).total_cmp(&gap(b))) else { continue };
        if gap(pair) * 32. < range {
            continue;
        }
        let (mut left, mut right) = (x[(pair[0], axis)], x[(pair[1], axis)]);
        let mid = 0.5 * (left + right);
        for v in x.col_iter(axis).skip(order.len()) {
            if v < mid {
                left = left.max(v);
            } else {
                right = right.min(v);
            }
        }
        if (right - left) * 40. >= range
            && let Some(law) = (Gap { x, y, axis, left, right }).fit()
        {
            return Some(law);
        }
    }
    None
}
