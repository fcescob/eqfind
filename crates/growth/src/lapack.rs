#![allow(clippy::needless_range_loop)]

use eqfind_core::Mat;
use eqfind_core::linalg::LinAlgError;

const EPS: f64 = f64::EPSILON / 2.;
const SAFMIN: f64 = f64::MIN_POSITIVE;

fn lapy2(x: f64, y: f64) -> f64 {
    let (w, z) = if x.abs() > y.abs() { (x.abs(), y.abs()) } else { (y.abs(), x.abs()) };
    if z == 0. || w > f64::MAX { w } else { w * (1. + (z / w) * (z / w)).sqrt() }
}

fn nrm2(x: &[f64]) -> f64 {
    let peak = x.iter().fold(0f64, |m, v| m.max(v.abs()));
    if peak == 0. || !peak.is_finite() {
        return peak;
    }
    peak * x.iter().map(|v| (v / peak) * (v / peak)).sum::<f64>().sqrt()
}

fn larfg(mut alpha: f64, x: &mut [f64]) -> (f64, f64) {
    if x.is_empty() {
        return (alpha, 0.);
    }
    let mut xnorm = nrm2(x);
    if xnorm == 0. {
        return (alpha, 0.);
    }
    let mut beta = -lapy2(alpha, xnorm).copysign(alpha);
    let safmin = SAFMIN / EPS;
    let mut knt = 0;
    if beta.abs() < safmin {
        let rsafmn = 1. / safmin;
        loop {
            knt += 1;
            x.iter_mut().for_each(|v| *v *= rsafmn);
            beta *= rsafmn;
            alpha *= rsafmn;
            if !(beta.abs() < safmin && knt < 20) {
                break;
            }
        }
        xnorm = nrm2(x);
        beta = -lapy2(alpha, xnorm).copysign(alpha);
    }
    let tau = (beta - alpha) / beta;
    let scale = 1. / (alpha - beta);
    x.iter_mut().for_each(|v| *v *= scale);
    for _ in 0..knt {
        beta *= safmin;
    }
    (beta, tau)
}

fn lartg(f: f64, g: f64) -> (f64, f64, f64) {
    if g == 0. {
        return (1., 0., f);
    }
    if f == 0. {
        return (0., 1f64.copysign(g), g.abs());
    }
    let safmax = 1. / SAFMIN;
    let (rtmin, rtmax) = (SAFMIN.sqrt(), (safmax / 2.).sqrt());
    let (f1, g1) = (f.abs(), g.abs());
    if rtmin < f1 && f1 < rtmax && rtmin < g1 && g1 < rtmax {
        let d = (f * f + g * g).sqrt();
        let r = d.copysign(f);
        (f1 / d, g / r, r)
    } else {
        let u = safmax.min(SAFMIN.max(f1).max(g1));
        let (fs, gs) = (f / u, g / u);
        let d = (fs * fs + gs * gs).sqrt();
        let r = d.copysign(f);
        (fs.abs() / d, gs / r, r * u)
    }
}

fn laev2(a: f64, b: f64, c: f64) -> (f64, f64, f64, f64) {
    let sm = a + c;
    let df = a - c;
    let adf = df.abs();
    let tb = b + b;
    let ab = tb.abs();
    let (acmx, acmn) = if a.abs() > c.abs() { (a, c) } else { (c, a) };
    let rt = if adf > ab {
        adf * (1. + (ab / adf) * (ab / adf)).sqrt()
    } else if adf < ab {
        ab * (1. + (adf / ab) * (adf / ab)).sqrt()
    } else {
        ab * 2f64.sqrt()
    };
    let (rt1, rt2, sgn1) = if sm < 0. {
        let rt1 = 0.5 * (sm - rt);
        (rt1, (acmx / rt1) * acmn - (b / rt1) * b, -1)
    } else if sm > 0. {
        let rt1 = 0.5 * (sm + rt);
        (rt1, (acmx / rt1) * acmn - (b / rt1) * b, 1)
    } else {
        (0.5 * rt, -0.5 * rt, 1)
    };
    let (cs, sgn2) = if df >= 0. { (df + rt, 1) } else { (df - rt, -1) };
    let (mut cs1, mut sn1);
    if cs.abs() > ab {
        let ct = -tb / cs;
        sn1 = 1. / (1. + ct * ct).sqrt();
        cs1 = ct * sn1;
    } else if ab == 0. {
        cs1 = 1.;
        sn1 = 0.;
    } else {
        let tn = -cs / tb;
        cs1 = 1. / (1. + tn * tn).sqrt();
        sn1 = tn * cs1;
    }
    if sgn1 == sgn2 {
        (cs1, sn1) = (-sn1, cs1);
    }
    (rt1, rt2, cs1, sn1)
}

fn lascl(from: f64, to: f64, values: &mut [f64]) {
    let smlnum = SAFMIN;
    let bignum = 1. / smlnum;
    let (mut from, mut to) = (from, to);
    loop {
        let from1 = from * smlnum;
        let (mul, done);
        if from1 == from {
            (mul, done) = (to / from, true);
        } else {
            let to1 = to / bignum;
            if to1 == to {
                (mul, done) = (to, true);
            } else if from1.abs() > to.abs() && to != 0. {
                (mul, done) = (smlnum, false);
                from = from1;
            } else if to1.abs() > from.abs() {
                (mul, done) = (bignum, false);
                to = to1;
            } else {
                (mul, done) = (to / from, true);
            }
        }
        values.iter_mut().for_each(|v| *v *= mul);
        if done {
            break;
        }
    }
}

fn lasr(backward: bool, c: &[f64], s: &[f64], z: &mut [Vec<f64>], first: usize) {
    let mut rotate = |j: usize| {
        let (ctemp, stemp) = (c[j], s[j]);
        if ctemp != 1. || stemp != 0. {
            let (left, right) = z.split_at_mut(first + j + 1);
            for (p, q) in left[first + j].iter_mut().zip(right[0].iter_mut()) {
                let temp = *q;
                *q = ctemp * temp - stemp * *p;
                *p = stemp * temp + ctemp * *p;
            }
        }
    };
    if backward { (0..c.len()).rev().for_each(&mut rotate) } else { (0..c.len()).for_each(&mut rotate) }
}

fn steqr(d: &mut [f64], e: &mut [f64], z: &mut [Vec<f64>]) -> Result<(), LinAlgError> {
    let n = d.len();
    if n <= 1 {
        return Ok(());
    }
    let eps2 = EPS * EPS;
    let safmax = 1. / SAFMIN;
    let ssfmax = safmax.sqrt() / 3.;
    let ssfmin = SAFMIN.sqrt() / eps2;
    let nmaxit = n * 30;
    let mut jtot = 0;
    let mut cosines = vec![0.; n];
    let mut sines = vec![0.; n];
    let mut l1 = 0;
    'blocks: while l1 < n {
        if l1 > 0 {
            e[l1 - 1] = 0.;
        }
        let mut m = n - 1;
        for k in l1..n - 1 {
            let tst = e[k].abs();
            if tst == 0. {
                m = k;
                break;
            }
            if tst <= (d[k].abs().sqrt() * d[k + 1].abs().sqrt()) * EPS {
                e[k] = 0.;
                m = k;
                break;
            }
        }
        let (lsv, lendsv) = (l1, m);
        let (mut l, mut lend) = (l1, m);
        l1 = m + 1;
        if lend == l {
            continue;
        }
        let anorm = d[l..=lend].iter().chain(&e[l..lend]).fold(0f64, |peak, v| peak.max(v.abs()));
        if anorm == 0. {
            continue;
        }
        let scaled = if anorm > ssfmax {
            Some(ssfmax)
        } else if anorm < ssfmin {
            Some(ssfmin)
        } else {
            None
        };
        if let Some(target) = scaled {
            lascl(anorm, target, &mut d[l..=lend]);
            lascl(anorm, target, &mut e[l..lend]);
        }
        if d[lend].abs() < d[l].abs() {
            (lend, l) = (lsv, lendsv);
        }
        if lend > l {
            loop {
                let mut m = lend;
                for k in l..lend {
                    let tst = e[k].abs() * e[k].abs();
                    if tst <= (eps2 * d[k].abs()) * d[k + 1].abs() + SAFMIN {
                        m = k;
                        break;
                    }
                }
                if m < lend {
                    e[m] = 0.;
                }
                let mut p = d[l];
                if m == l {
                    d[l] = p;
                    l += 1;
                    if l <= lend {
                        continue;
                    }
                    break;
                }
                if m == l + 1 {
                    let (rt1, rt2, c, s) = laev2(d[l], e[l], d[l + 1]);
                    lasr(true, &[c], &[s], z, l);
                    d[l] = rt1;
                    d[l + 1] = rt2;
                    e[l] = 0.;
                    l += 2;
                    if l <= lend {
                        continue;
                    }
                    break;
                }
                if jtot == nmaxit {
                    break;
                }
                jtot += 1;
                let mut g = (d[l + 1] - p) / (2. * e[l]);
                let mut r = lapy2(g, 1.);
                g = d[m] - p + (e[l] / (g + r.copysign(g)));
                let (mut s, mut c) = (1., 1.);
                p = 0.;
                for i in (l..m).rev() {
                    let f = s * e[i];
                    let b = c * e[i];
                    (c, s, r) = lartg(g, f);
                    if i != m - 1 {
                        e[i + 1] = r;
                    }
                    g = d[i + 1] - p;
                    r = (d[i] - g) * s + 2. * c * b;
                    p = s * r;
                    d[i + 1] = g + p;
                    g = c * r - b;
                    cosines[i] = c;
                    sines[i] = -s;
                }
                lasr(true, &cosines[l..m], &sines[l..m], z, l);
                d[l] -= p;
                e[l] = g;
            }
        } else {
            loop {
                let mut m = lend;
                for k in (lend + 1..=l).rev() {
                    let tst = e[k - 1].abs() * e[k - 1].abs();
                    if tst <= (eps2 * d[k].abs()) * d[k - 1].abs() + SAFMIN {
                        m = k;
                        break;
                    }
                }
                if m > lend {
                    e[m - 1] = 0.;
                }
                let mut p = d[l];
                if m == l {
                    d[l] = p;
                    if l == lend {
                        break;
                    }
                    l -= 1;
                    continue;
                }
                if m + 1 == l {
                    let (rt1, rt2, c, s) = laev2(d[l - 1], e[l - 1], d[l]);
                    lasr(false, &[c], &[s], z, l - 1);
                    d[l - 1] = rt1;
                    d[l] = rt2;
                    e[l - 1] = 0.;
                    if l < lend + 2 {
                        break;
                    }
                    l -= 2;
                    continue;
                }
                if jtot == nmaxit {
                    break;
                }
                jtot += 1;
                let mut g = (d[l - 1] - p) / (2. * e[l - 1]);
                let mut r = lapy2(g, 1.);
                g = d[m] - p + (e[l - 1] / (g + r.copysign(g)));
                let (mut s, mut c) = (1., 1.);
                p = 0.;
                for i in m..l {
                    let f = s * e[i];
                    let b = c * e[i];
                    (c, s, r) = lartg(g, f);
                    if i != m {
                        e[i - 1] = r;
                    }
                    g = d[i] - p;
                    r = (d[i + 1] - g) * s + 2. * c * b;
                    p = s * r;
                    d[i] = g + p;
                    g = c * r - b;
                    cosines[i] = c;
                    sines[i] = s;
                }
                lasr(false, &cosines[m..l], &sines[m..l], z, m);
                d[l] -= p;
                e[l - 1] = g;
            }
        }
        if let Some(target) = scaled {
            lascl(target, anorm, &mut d[lsv..=lendsv]);
            lascl(target, anorm, &mut e[lsv..lendsv]);
        }
        if jtot >= nmaxit {
            break 'blocks;
        }
    }
    if jtot >= nmaxit && e.iter().any(|&v| v != 0.) {
        return Err(LinAlgError::NotConverged);
    }
    for i in 0..n - 1 {
        let mut k = i;
        let mut p = d[i];
        for j in i + 1..n {
            if d[j] < p {
                k = j;
                p = d[j];
            }
        }
        if k != i {
            d[k] = d[i];
            d[i] = p;
            z.swap(i, k);
        }
    }
    Ok(())
}

pub(crate) fn eigh_upper(a: &Mat) -> Result<(Vec<f64>, Mat), LinAlgError> {
    let n = a.rows();
    let finite = (0..n).all(|i| a.row(i)[i..].iter().all(|v| v.is_finite()));
    if a.cols() != n || n == 0 || n > 25 || !finite {
        return eqfind_core::linalg::eigh_upper(a);
    }
    let mut u: Vec<Vec<f64>> = (0..n).map(|j| (0..=j).map(|i| a[(i, j)]).collect()).collect();
    if n == 1 {
        return Ok((vec![u[0][0]], Mat::identity(1)));
    }
    let smlnum = SAFMIN / f64::EPSILON;
    let (rmin, rmax) = (smlnum.sqrt(), (1. / smlnum).sqrt());
    let anrm = u.iter().flatten().fold(0f64, |peak, v| peak.max(v.abs()));
    let sigma = if anrm > 0. && anrm < rmin {
        Some(rmin / anrm)
    } else if anrm > rmax {
        Some(rmax / anrm)
    } else {
        None
    };
    if let Some(sigma) = sigma {
        u.iter_mut().for_each(|column| lascl(1., sigma, column));
    }
    let mut d = vec![0.; n];
    let mut e = vec![0.; n - 1];
    let mut tau = vec![0.; n - 1];
    let mut x = vec![0.; n];
    for i in (0..n - 1).rev() {
        let alpha = u[i + 1][i];
        let (beta, taui) = larfg(alpha, &mut u[i + 1][..i]);
        e[i] = beta;
        if taui != 0. {
            u[i + 1][i] = 1.;
            x[..=i].fill(0.);
            for j in 0..=i {
                let temp1 = taui * u[i + 1][j];
                let mut temp2 = 0.;
                for k in 0..j {
                    x[k] += temp1 * u[j][k];
                    temp2 += u[j][k] * u[i + 1][k];
                }
                x[j] += temp1 * u[j][j] + taui * temp2;
            }
            let dot: f64 = (0..=i).map(|k| x[k] * u[i + 1][k]).sum();
            let shift = -0.5 * taui * dot;
            for k in 0..=i {
                x[k] += shift * u[i + 1][k];
            }
            for j in 0..=i {
                let (vj, wj) = (u[i + 1][j], x[j]);
                if vj != 0. || wj != 0. {
                    for k in 0..=j {
                        let update = u[i + 1][k] * -wj + x[k] * -vj;
                        u[j][k] += update;
                    }
                }
            }
            u[i + 1][i] = e[i];
        }
        d[i + 1] = u[i + 1][i + 1];
        tau[i] = taui;
    }
    d[0] = u[0][0];
    let mut z: Vec<Vec<f64>> = (0..n).map(|j| (0..n).map(|i| f64::from(i == j)).collect()).collect();
    steqr(&mut d, &mut e, &mut z)?;
    for i in 0..n - 1 {
        let v = &u[i + 1];
        for column in z.iter_mut() {
            let w: f64 = (0..i).map(|k| v[k] * column[k]).sum::<f64>() + column[i];
            if w != 0. {
                let scale = tau[i] * w;
                for k in 0..i {
                    column[k] -= scale * v[k];
                }
                column[i] -= scale;
            }
        }
    }
    if let Some(sigma) = sigma {
        d.iter_mut().for_each(|v| *v *= 1. / sigma);
    }
    Ok((d, Mat::from_fn(n, n, |i, j| z[j][i])))
}
