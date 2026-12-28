use crate::error::LinAlgError;
use crate::kernels::{ColMat, LAPACK_PREC, SAFE_MIN, for_each_column, iamax, scal};
use crate::mat::{Mat, axpy, dot};

#[cfg(all(target_os = "macos", feature = "accelerate"))]
const SYSTEM_TRIANGULAR_MIN_COLUMNS: usize = 4;

fn check_triangular(a: &Mat, rows: usize) -> Result<usize, LinAlgError> {
    let n = a.rows();
    if a.cols() != n || rows != n {
        return Err(LinAlgError::Shape);
    }
    if (0..n).any(|i| a[(i, i)] == 0.) {
        return Err(LinAlgError::Singular);
    }
    Ok(n)
}

#[cfg(all(target_os = "macos", feature = "accelerate"))]
pub(crate) fn triangle_is_finite(a: &Mat, lower: bool) -> bool {
    a.row_iter().enumerate().all(|(i, row)| crate::mat::all_finite(if lower { &row[..=i] } else { &row[i..] }))
}

fn substitute(a: &Mat, x: &mut [f64], lower: bool, trans: bool) {
    let n = a.rows();
    match (lower, trans) {
        (false, false) => {
            for i in (0..n).rev() {
                let row = a.row(i);
                x[i] = (x[i] - dot(&row[i + 1..], &x[i + 1..])) / row[i];
            }
        }
        (true, false) => {
            for i in 0..n {
                let row = a.row(i);
                x[i] = (x[i] - dot(&row[..i], &x[..i])) / row[i];
            }
        }
        (false, true) => {
            for j in 0..n {
                let row = a.row(j);
                let (head, tail) = x.split_at_mut(j + 1);
                head[j] /= row[j];
                axpy(-head[j], &row[j + 1..], tail);
            }
        }
        (true, true) => {
            for j in (0..n).rev() {
                let row = a.row(j);
                let (head, tail) = x.split_at_mut(j);
                tail[0] /= row[j];
                axpy(-tail[0], &row[..j], head);
            }
        }
    }
}

pub fn solve_triangular(a: &Mat, b: &[f64], lower: bool, trans: bool) -> Result<Vec<f64>, LinAlgError> {
    check_triangular(a, b.len())?;
    let mut x = b.to_vec();
    substitute(a, &mut x, lower, trans);
    Ok(x)
}

pub fn solve_triangular_mat(a: &Mat, b: &Mat, lower: bool, trans: bool) -> Result<Mat, LinAlgError> {
    check_triangular(a, b.rows())?;
    let mut out = b.clone();
    system_blas! {
        let (n, w) = b.shape();
        if n >= 8
            && w >= SYSTEM_TRIANGULAR_MIN_COLUMNS
            && crate::backend::system()
            && b.is_finite()
            && triangle_is_finite(a, lower)
        {
            let mut columns = vec![0.; n * w];
            crate::kernels::transpose_into(b.as_slice(), n, w, &mut columns);
            if crate::accelerate::dtrtrs(lower, !trans, n, w, a.as_slice(), &mut columns) != 0 {
                return Err(LinAlgError::Singular);
            }
            crate::kernels::transpose_into(&columns, w, n, out.as_mut_slice());
            return Ok(out);
        }
    }
    for_each_column(&mut out, |col| substitute(a, col, lower, trans));
    Ok(out)
}

fn asum(x: &[f64]) -> f64 {
    x.iter().fold(0., |s, v| s + v.abs())
}

pub(crate) fn norm1_estimate(n: usize, mut apply: impl FnMut(&mut [f64], bool) -> bool) -> Option<f64> {
    const ITMAX: usize = 5;
    let sign = |v: f64| if v >= 0. { 1f64 } else { -1. };
    let mut x = vec![1. / n as f64; n];
    if !apply(&mut x, false) {
        return None;
    }
    if n == 1 {
        return Some(x[0].abs());
    }
    let mut est = asum(&x);
    let mut isgn: Vec<f64> = x.iter().map(|&v| sign(v)).collect();
    x.copy_from_slice(&isgn);
    if !apply(&mut x, true) {
        return None;
    }
    let mut j = iamax(&x);
    let mut iter = 2;
    loop {
        x.fill(0.);
        x[j] = 1.;
        if !apply(&mut x, false) {
            return None;
        }
        let estold = est;
        est = asum(&x);
        if x.iter().zip(&isgn).all(|(&v, &s)| sign(v) == s) || est <= estold {
            break;
        }
        for (v, s) in x.iter_mut().zip(&mut isgn) {
            *s = sign(*v);
            *v = *s;
        }
        if !apply(&mut x, true) {
            return None;
        }
        let jlast = j;
        j = iamax(&x);
        if x[jlast] != x[j].abs() && iter < ITMAX {
            iter += 1;
        } else {
            break;
        }
    }
    let mut altsgn = 1.;
    for (i, v) in x.iter_mut().enumerate() {
        *v = altsgn * (1. + i as f64 / (n - 1) as f64);
        altsgn = -altsgn;
    }
    if !apply(&mut x, false) {
        return None;
    }
    let temp = 2. * (asum(&x) / (3 * n) as f64);
    Some(if temp > est { temp } else { est })
}

pub(crate) fn rscl(sa: f64, x: &mut [f64]) {
    let smlnum = SAFE_MIN;
    let bignum = 1. / smlnum;
    let (mut cden, mut cnum) = (sa, 1f64);
    loop {
        let cden1 = cden * smlnum;
        let cnum1 = cnum / bignum;
        let (mul, done);
        if cden1.abs() > cnum.abs() && cnum != 0. {
            mul = smlnum;
            done = false;
            cden = cden1;
        } else if cnum1.abs() > cden.abs() {
            mul = bignum;
            done = false;
            cnum = cnum1;
        } else {
            mul = cnum / cden;
            done = true;
        }
        scal(mul, x);
        if done {
            break;
        }
    }
}

fn trsv(upper: bool, trans: bool, a: &ColMat, x: &mut [f64]) {
    let n = a.n;
    match (upper, trans) {
        (true, false) => {
            for j in (0..n).rev() {
                if x[j] != 0. {
                    let col = a.col(j);
                    x[j] /= col[j];
                    let t = x[j];
                    axpy(-t, &col[..j], &mut x[..j]);
                }
            }
        }
        (false, false) => {
            for j in 0..n {
                if x[j] != 0. {
                    let col = a.col(j);
                    x[j] /= col[j];
                    let t = x[j];
                    axpy(-t, &col[j + 1..], &mut x[j + 1..]);
                }
            }
        }
        (true, true) => {
            for j in 0..n {
                let col = a.col(j);
                x[j] = (x[j] - dot(&col[..j], &x[..j])) / col[j];
            }
        }
        (false, true) => {
            for j in (0..n).rev() {
                let col = a.col(j);
                x[j] = (x[j] - dot(&col[j + 1..], &x[j + 1..])) / col[j];
            }
        }
    }
}

pub(crate) fn latrs(upper: bool, trans: bool, a: &ColMat, x: &mut [f64], cnorm: &mut [f64], have_cnorm: &mut bool) -> f64 {
    let n = a.n;
    let mut scale = 1f64;
    if n == 0 {
        return scale;
    }
    let smlnum = SAFE_MIN / LAPACK_PREC;
    let bignum = 1. / smlnum;
    let off = |j: usize| -> &[f64] { if upper { &a.col(j)[..j] } else { &a.col(j)[j + 1..] } };
    if !*have_cnorm {
        for (j, c) in cnorm.iter_mut().enumerate() {
            *c = asum(off(j));
        }
        *have_cnorm = true;
    }
    let mut tmax = cnorm[iamax(cnorm)];
    let tscal;
    if tmax <= bignum {
        tscal = 1.;
    } else if tmax <= f64::MAX {
        tscal = 1. / (smlnum * tmax);
        scal(tscal, cnorm);
    } else {
        tmax = 0.;
        for j in 0..n {
            for &v in off(j) {
                let v = v.abs();
                if tmax < v || v.is_nan() {
                    tmax = v;
                }
            }
        }
        if tmax <= f64::MAX {
            tscal = 1. / (smlnum * tmax);
            for (j, c) in cnorm.iter_mut().enumerate() {
                if *c <= f64::MAX {
                    *c *= tscal;
                } else {
                    *c = off(j).iter().fold(0., |s, v| s + tscal * v.abs());
                }
            }
        } else {
            trsv(upper, trans, a, x);
            return scale;
        }
    }
    let mut xmax = x[iamax(x)].abs();
    let mut xbnd = xmax;
    let descending = upper != trans;
    let order = |step: usize| if descending { n - 1 - step } else { step };
    let mut grow;
    if tscal != 1. {
        grow = 0.;
    } else if !trans {
        grow = 1. / xbnd.max(smlnum);
        xbnd = grow;
        let mut early = false;
        for step in 0..n {
            let j = order(step);
            if grow <= smlnum {
                early = true;
                break;
            }
            let tjj = a.at(j, j).abs();
            xbnd = xbnd.min(tjj.min(1.) * grow);
            if tjj + cnorm[j] >= smlnum {
                grow *= tjj / (tjj + cnorm[j]);
            } else {
                grow = 0.;
            }
        }
        if !early {
            grow = xbnd;
        }
    } else {
        grow = 1. / xbnd.max(smlnum);
        xbnd = grow;
        let mut early = false;
        for step in 0..n {
            let j = order(step);
            if grow <= smlnum {
                early = true;
                break;
            }
            let xj = 1. + cnorm[j];
            grow = grow.min(xbnd / xj);
            let tjj = a.at(j, j).abs();
            if xj > tjj {
                xbnd *= tjj / xj;
            }
        }
        if !early {
            grow = grow.min(xbnd);
        }
    }
    if grow * tscal > smlnum {
        trsv(upper, trans, a, x);
    } else {
        if xmax > bignum {
            scale = bignum / xmax;
            scal(scale, x);
            xmax = bignum;
        }
        if !trans {
            for step in 0..n {
                let j = order(step);
                let mut xj = x[j].abs();
                let tjjs = a.at(j, j) * tscal;
                let tjj = tjjs.abs();
                if tjj > smlnum {
                    if tjj < 1. && xj > tjj * bignum {
                        let rec = 1. / xj;
                        scal(rec, x);
                        scale *= rec;
                        xmax *= rec;
                    }
                    x[j] /= tjjs;
                    xj = x[j].abs();
                } else if tjj > 0. {
                    if xj > tjj * bignum {
                        let mut rec = (tjj * bignum) / xj;
                        if cnorm[j] > 1. {
                            rec /= cnorm[j];
                        }
                        scal(rec, x);
                        scale *= rec;
                        xmax *= rec;
                    }
                    x[j] /= tjjs;
                    xj = x[j].abs();
                } else {
                    x.fill(0.);
                    x[j] = 1.;
                    xj = 1.;
                    scale = 0.;
                    xmax = 0.;
                }
                if xj > 1. {
                    let rec = 1. / xj;
                    if cnorm[j] > (bignum - xmax) * rec {
                        let rec = rec * 0.5;
                        scal(rec, x);
                        scale *= rec;
                    }
                } else if xj * cnorm[j] > bignum - xmax {
                    scal(0.5, x);
                    scale *= 0.5;
                }
                let t = -x[j] * tscal;
                if upper {
                    if j > 0 {
                        axpy(t, &a.col(j)[..j], &mut x[..j]);
                        xmax = x[iamax(&x[..j])].abs();
                    }
                } else if j + 1 < n {
                    axpy(t, &a.col(j)[j + 1..], &mut x[j + 1..]);
                    xmax = x[j + 1 + iamax(&x[j + 1..])].abs();
                }
            }
        } else {
            for step in 0..n {
                let j = order(step);
                let xj = x[j].abs();
                let mut uscal = tscal;
                let mut rec = 1. / xmax.max(1.);
                let mut tjjs = a.at(j, j) * tscal;
                if cnorm[j] > (bignum - xj) * rec {
                    rec *= 0.5;
                    let tjj = tjjs.abs();
                    if tjj > 1. {
                        rec = (rec * tjj).min(1.);
                        uscal /= tjjs;
                    }
                    if rec < 1. {
                        scal(rec, x);
                        scale *= rec;
                        xmax *= rec;
                    }
                }
                let (col, xs): (&[f64], &[f64]) = if upper { (&a.col(j)[..j], &x[..j]) } else { (&a.col(j)[j + 1..], &x[j + 1..]) };
                let sumj = if uscal == 1. { dot(col, xs) } else { col.iter().zip(xs).fold(0., |s, (&c, &v)| s + (c * uscal) * v) };
                if uscal == tscal {
                    x[j] -= sumj;
                    let xj = x[j].abs();
                    tjjs = a.at(j, j) * tscal;
                    let tjj = tjjs.abs();
                    if tjj > smlnum {
                        if tjj < 1. && xj > tjj * bignum {
                            let rec = 1. / xj;
                            scal(rec, x);
                            scale *= rec;
                            xmax *= rec;
                        }
                        x[j] /= tjjs;
                    } else if tjj > 0. {
                        if xj > tjj * bignum {
                            let rec = (tjj * bignum) / xj;
                            scal(rec, x);
                            scale *= rec;
                            xmax *= rec;
                        }
                        x[j] /= tjjs;
                    } else {
                        x.fill(0.);
                        x[j] = 1.;
                        scale = 0.;
                        xmax = 0.;
                    }
                } else {
                    x[j] = x[j] / tjjs - sumj;
                }
                xmax = xmax.max(x[j].abs());
            }
        }
        scale /= tscal;
    }
    if tscal != 1. {
        scal(1. / tscal, cnorm);
    }
    scale
}

pub(crate) fn triangle_colmajor(a: &Mat, lower: bool) -> ColMat {
    let n = a.rows();
    let mut out = ColMat::zeros(n, n);
    for i in 0..n {
        let row = a.row(i);
        let cols = if lower { 0..i + 1 } else { i..n };
        for j in cols {
            out.data[j * n + i] = row[j];
        }
    }
    out
}

pub fn trcon(a: &Mat, lower: bool) -> Result<f64, LinAlgError> {
    let n = a.rows();
    if a.cols() != n {
        return Err(LinAlgError::Shape);
    }
    if n == 0 {
        return Ok(1.);
    }
    let t = triangle_colmajor(a, lower);
    let upper = !lower;
    let smlnum = SAFE_MIN * n as f64;
    let mut anorm = 0f64;
    for j in 0..n {
        let s = asum(t.col(j));
        if anorm < s || s.is_nan() {
            anorm = s;
        }
    }
    if anorm.is_nan() || anorm <= 0. {
        return Ok(0.);
    }
    let mut cnorm = vec![0.; n];
    let mut have_cnorm = false;
    let est = norm1_estimate(n, |x, transpose| {
        let scale = latrs(upper, transpose, &t, x, &mut cnorm, &mut have_cnorm);
        if scale != 1. {
            let xnorm = x[iamax(x)].abs();
            if scale < xnorm * smlnum || scale == 0. {
                return false;
            }
            rscl(scale, x);
        }
        true
    });
    Ok(match est {
        Some(ainvnm) if ainvnm != 0. => (1. / anorm) / ainvnm,
        _ => 0.,
    })
}
