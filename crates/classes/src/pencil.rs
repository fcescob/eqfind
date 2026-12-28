use eqfind_core::iter::combinations_with_replacement;
use eqfind_core::linalg::{argmax, max_abs, median, svd};
use eqfind_core::{Expr, Mat};
use eqfind_repair::numeric::{cos, dot, norm, sin};

use crate::Failure;
use crate::panel::{Cut, Panel};
use crate::support::{all_nonzero, difference, ls_mat, min_max, norms, peak_abs, round2, short, sign, signature, square, sum, unit_columns, valid, weigh_rows};

fn pivot(q: &[f64]) -> f64 {
    q[argmax(&q.iter().map(|v| v.abs()).collect::<Vec<_>>())]
}

fn slope(p: &Mat, v: &[f64], sizes: &[f64], q: &[f64]) -> f64 {
    let mixed: Vec<f64> = (0..q.len()).map(|i| dot(p.row(i), v) / sizes[i]).collect();
    dot(&mixed, q) / (2. * dot(q, q))
}

#[allow(clippy::too_many_arguments)]
fn transport(panel: &mut Panel, f: &Cut, h: &[f64], anchor: &Expr, frame: &Mat, terms: &[Expr], q: &[f64], a: f64) -> Result<(), Failure> {
    let lead = pivot(q);
    let q: Vec<f64> = q.iter().map(|v| v / lead).collect();
    let lattice: Vec<f64> = q.iter().map(|v| v.round_ties_even()).collect();
    if max_abs(&q.iter().zip(&lattice).map(|(q, l)| q - l).collect::<Vec<_>>()) > 0.05 || !(1e-4 < a.abs() && a.abs() < 100.) {
        return Ok(());
    }
    let den: Vec<f64> = frame.row_iter().map(|row| dot(&row[..lattice.len()], &lattice)).collect();
    if !all_nonzero(&den) {
        return Ok(());
    }
    let (x, s) = (panel.x, panel.symbols.clone());
    if max_abs(x.as_slice()) > 60. {
        return Ok(());
    }
    let (n, d) = x.shape();
    let shifts = Mat::from_fn(n, 1 + 2 * d, |r, c| match c {
        0 => 0.,
        c if c <= d => x[(r, c - 1)],
        c => -x[(r, c - 1 - d)],
    });
    let basis = Mat::from_fn(n, 1 + 5 * d, |r, c| {
        let v = if c == 0 { 0. } else { x[(r, (c - 1) % d)] };
        match c.div_ceil(d) {
            0 => 1.,
            1 => v,
            2 => v.exp(),
            3 => (-v).exp(),
            4 => sin(v),
            _ => cos(v),
        }
    });
    let sizes = norms(&basis);
    let scaled = unit_columns(&basis, &sizes);
    let names = || -> Vec<Expr> {
        let mut names = vec![Expr::one()];
        names.extend(s.iter().cloned());
        names.extend(s.iter().map(Expr::exp));
        names.extend(s.iter().map(|x| (-x).exp()));
        names.extend(s.iter().map(Expr::sin));
        names.extend(s.iter().map(Expr::cos));
        names
    };
    let offset = |j: usize| -> Expr {
        match j {
            0 => Expr::zero(),
            j if j <= d => s[j - 1].clone(),
            j => -&s[j - 1 - d],
        }
    };
    let first = sign(a) * square(round2(a.abs().sqrt()));
    let second = round2(a);
    for gain in [Some(first), (second != first).then_some(second)].into_iter().flatten() {
        if gain == 0. {
            continue;
        }
        let z: Vec<f64> = f.t.iter().zip(h).map(|(t, h)| t / gain - h).collect();
        let u: Vec<f64> = z.iter().zip(&den).map(|(z, d)| z * z * d).collect();
        let (lo, hi) = min_max(&z);
        if (lo < 0. && 0. < hi) || !(max_abs(&u) < 70.) {
            continue;
        }
        for side in [1i64, -1] {
            let image = Mat::from_fn(n, 1 + 2 * d, |r, c| (side as f64 * u[r] - shifts[(r, c)]).exp());
            let mut c = ls_mat(&scaled, &image)?;
            for (row, size) in c.as_mut_slice().chunks_exact_mut(1 + 2 * d).zip(&sizes) {
                row.iter_mut().for_each(|v| *v /= size);
            }
            let miss = norms(&difference(&basis.matmul(&c), &image));
            let reach = norms(&image);
            for j in (0..1 + 2 * d).filter(|&j| miss[j] < 1e-7 * reach[j]) {
                let mut p = c.col(j);
                let floor = 1e-8 * norm(&image.col(j));
                for (v, size) in p.iter_mut().zip(&sizes) {
                    if v.abs() * size < floor {
                        *v = 0.;
                    }
                }
                let count = p.iter().filter(|v| **v != 0.).count();
                if !(0 < count && count <= 8) {
                    continue;
                }
                let top = side * (sum(&names(), &p)?.log() + offset(j));
                let root = (if hi > 0. { 1 } else { -1 }) * (top / sum(terms, &lattice)?).sqrt();
                panel.offer(&f.lift(&(short(gain)? * (anchor + root))));
                if panel.limit < 1e-11 {
                    return Ok(());
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn pencil(panel: &mut Panel, f: &Cut, h: &[f64], anchor: &Expr) -> Result<(), Failure> {
    let (x, s) = (panel.x, panel.symbols.clone());
    let t = &f.t;
    if !valid(t) || signature(h) == signature(t) {
        return Ok(());
    }
    let (n, d) = x.shape();
    let pairs = combinations_with_replacement(d, 2);
    let mut terms = vec![Expr::one()];
    terms.extend(s.iter().cloned());
    terms.extend(pairs.iter().map(|p| &s[p[0]] * &s[p[1]]));
    let width = terms.len();
    let frame = Mat::from_fn(n, width, |r, c| match c {
        0 => 1.,
        c if c <= d => x[(r, c - 1)],
        c => x[(r, pairs[c - 1 - d][0])] * x[(r, pairs[c - 1 - d][1])],
    });
    let level = median(&t.iter().map(|v| v.abs()).collect::<Vec<_>>());
    let w: Vec<f64> = t
        .iter()
        .zip(h)
        .map(|(t, h)| {
            let size = t.hypot(*h);
            let size = if size.is_nan() || level.is_nan() { f64::NAN } else { level.max(size) };
            1. / (size * size)
        })
        .collect();
    let weighted = weigh_rows(&frame, &w);
    let reach = norms(&weighted);
    let span = unit_columns(&weighted, &reach);
    for k in [1 + d, width] {
        if (3 * k + width) as f64 >= 0.7 * n as f64 {
            break;
        }
        let m = Mat::from_fn(n, 2 * k + width, |r, c| {
            if c < k {
                w[r] * t[r] * h[r] * frame[(r, c)]
            } else if c < 2 * k {
                w[r] * h[r] * h[r] * frame[(r, c - k)]
            } else {
                weighted[(r, c - 2 * k)]
            }
        });
        let l = Mat::from_fn(n, k, |r, c| w[r] * t[r] * t[r] * frame[(r, c)]);
        if !m.is_finite() || !l.is_finite() {
            return Ok(());
        }
        let sizes = norms(&m);
        let scales = norms(&l);
        let (m, l) = (unit_columns(&m, &sizes), unit_columns(&l, &scales));
        let p = ls_mat(&m, &l)?;
        let relation = svd(&difference(&l, &m.matmul(&p)))?;
        let sv = &relation.s;
        if sv[k - 1] > 1e-7 {
            if sv[k - 1] < 0.1 * sv[k - 2] {
                let v = relation.vt.row(k - 1);
                let q: Vec<f64> = v.iter().zip(&scales).map(|(v, d)| v / d).collect();
                let a = slope(&p, v, &sizes, &q);
                transport(panel, f, h, anchor, &frame, &terms, &q, a)?;
                if panel.limit < 1e-11 {
                    return Ok(());
                }
            }
            continue;
        }
        for i in (0..k).filter(|&i| sv[i] < 1e-7).take(4) {
            let v = relation.vt.row(i);
            let q: Vec<f64> = v.iter().zip(&scales).map(|(v, d)| v / d).collect();
            let a = slope(&p, v, &sizes, &q);
            if !(1e-6 < a.abs() && a.abs() < 100.) {
                continue;
            }
            let z: Vec<f64> = t.iter().zip(h).map(|(t, h)| t - a * h).collect();
            let (lo, hi) = min_max(&z);
            if lo < 0. && 0. < hi {
                continue;
            }
            let numerator = Mat::from_fn(n, k, |r, c| w[r] * z[r] * z[r] * frame[(r, c)]);
            let units = norms(&numerator);
            let numerator = unit_columns(&numerator, &units);
            let coeff = ls_mat(&span, &numerator)?;
            let inner = svd(&difference(&numerator, &span.matmul(&coeff)))?;
            if inner.s[k - 1] > 1e-7 {
                continue;
            }
            let null = inner.vt.row(k - 1);
            let mut q: Vec<f64> = null.iter().zip(&units).map(|(v, d)| v / d).collect();
            let mut p: Vec<f64> = coeff.row_iter().zip(&reach).map(|(row, size)| dot(row, null) / size).collect();
            let gain = pivot(&q);
            let floor = 1e-9 * peak_abs(&p);
            p.iter_mut().filter(|v| v.abs() < floor).for_each(|v| *v = 0.);
            q.iter_mut().filter(|v| v.abs() < 1e-9 * gain.abs()).for_each(|v| *v = 0.);
            if p.iter().all(|v| *v == 0.) {
                continue;
            }
            let top = sum(&terms, &p.iter().map(|v| v / gain).collect::<Vec<_>>())?;
            let bottom = sum(&terms, &q.iter().map(|v| v / gain).collect::<Vec<_>>())?;
            let branch = (if hi > 0. { 1 } else { -1 }) * (top / bottom).sqrt();
            panel.offer(&f.lift(&(short(a)? * anchor + branch)));
            if panel.limit < 1e-11 {
                return Ok(());
            }
        }
    }
    Ok(())
}
