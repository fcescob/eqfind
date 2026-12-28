use crate::util::{EPS, fmadd};

const DWARF: f64 = f64::MIN_POSITIVE;

#[inline]
fn vectorised_sum(len: usize, term: impl Fn(usize) -> (f64, f64)) -> f64 {
    let blocked = len - len % 8;
    let mut acc = 0.;
    for i in 0..blocked {
        let (a, b) = term(i);
        acc += a * b;
    }
    for i in blocked..len {
        let (a, b) = term(i);
        acc = fmadd(a, b, acc);
    }
    acc
}

#[inline(always)]
fn vectorised_sums<const N: usize>(a: &[f64], b: [&[f64]; N]) -> [f64; N] {
    let (blocks, rest) = a.as_chunks::<8>();
    let split = b.map(|b| {
        let (whole, rest) = b[..a.len()].as_chunks::<8>();
        (&whole[..blocks.len()], rest)
    });
    let mut acc = [0f64; N];
    for (at, a) in blocks.iter().enumerate() {
        let terms: [[f64; 8]; N] = split.map(|(whole, _)| std::array::from_fn(|i| a[i] * whole[at][i]));
        for i in 0..8 {
            for (acc, terms) in acc.iter_mut().zip(&terms) {
                *acc += terms[i];
            }
        }
    }
    for (acc, (_, b)) in acc.iter_mut().zip(split) {
        for (x, y) in rest.iter().zip(b) {
            *acc = fmadd(*x, *y, *acc);
        }
    }
    acc
}

#[inline]
fn fused_dot(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = 0.;
    for (x, y) in a.iter().zip(b) {
        acc = fmadd(*x, *y, acc);
    }
    acc
}

pub(crate) trait LmCallbacks<E> {
    fn fun(&mut self, x: &[f64], fvec: &mut [f64]) -> Result<(), E>;
    fn jac(&mut self, x: &[f64], fjac: &mut [f64]) -> Result<(), E>;
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Derivative {
    Analytic,
    Forward { epsfcn: f64 },
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct LmConfig {
    pub ftol: f64,
    pub xtol: f64,
    pub gtol: f64,
    pub maxfev: usize,
    pub mode: i32,
    pub factor: f64,
    pub derivative: Derivative,
}

#[derive(Clone, Debug)]
pub(crate) struct LmOutput {
    pub info: i32,
    pub nfev: usize,
    pub njev: usize,
    pub fvec: Vec<f64>,
    pub fjac: Vec<f64>,
    pub ipvt: Vec<usize>,
    pub qtf: Vec<f64>,
}

const RGIANT: f64 = std::f64::consts::SQRT_2 * 9223372036854775808.0;
const RDWARF: f64 = 0.5 / RGIANT;

#[inline(always)]
fn plain_norms<const N: usize>(x: [&[f64]; N]) -> [Option<f64>; N] {
    let len = x[0].len();
    let agiant = RGIANT / len as f64;
    let x = x.map(|x| &x[..len]);
    let (mut sums, mut plain) = ([0f64; N], [true; N]);
    for i in 0..len {
        for ((x, sum), plain) in x.iter().zip(&mut sums).zip(&mut plain) {
            let v = x[i];
            *sum = fmadd(v, v, *sum);
            *plain &= (v.abs() < agiant) & ((v.abs() > RDWARF) | (v == 0.));
        }
    }
    std::array::from_fn(|c| plain[c].then(|| sums[c].sqrt()))
}

pub(crate) fn enorm(x: &[f64]) -> f64 {
    if let [Some(norm)] = plain_norms([x]) {
        return norm;
    }
    let agiant = RGIANT / x.len() as f64;
    let (mut s1, mut s2, mut s3) = (0f64, 0f64, 0f64);
    let (mut x1max, mut x3max) = (0f64, 0f64);

    for &xi in x {
        let xabs = xi.abs();
        if xabs <= RDWARF || xabs >= agiant {
            if xabs > RDWARF {
                if xabs > x1max {
                    let r = x1max / xabs;
                    s1 = fmadd(s1, r * r, 1.);
                    x1max = xabs;
                } else {
                    let r = xabs / x1max;
                    s1 += r * r;
                }
            } else if xabs > x3max {
                let r = x3max / xabs;
                s3 = fmadd(s3, r * r, 1.);
                x3max = xabs;
            } else if xabs != 0. {
                let r = xabs / x3max;
                s3 += r * r;
            }
        } else {
            s2 = fmadd(xabs, xabs, s2);
        }
    }

    if s1 != 0. {
        return x1max * (s1 + (s2 / x1max) / x1max).sqrt();
    }
    if s2 != 0. {
        return if s2 >= x3max { (s2 * fmadd(x3max / s2, x3max * s3, 1.)).sqrt() } else { (x3max * fmadd(x3max, s3, s2 / x3max)).sqrt() };
    }
    x3max * s3.sqrt()
}

fn qrfac(m: usize, n: usize, a: &mut [f64], ipvt: &mut [usize], rdiag: &mut [f64], acnorm: &mut [f64], wa: &mut [f64]) {
    for j in 0..n {
        let column = |j: usize| &a[j * m..(j + 1) * m];
        if j % 4 == 0 && j + 4 <= n {
            let norms = plain_norms([column(j), column(j + 1), column(j + 2), column(j + 3)]);
            acnorm[j..j + 4].iter_mut().zip(norms).for_each(|(slot, norm)| *slot = norm.unwrap_or(f64::NAN));
        } else if j % 4 == 0 {
            acnorm[j..n].fill(f64::NAN);
        }
        if acnorm[j].is_nan() {
            acnorm[j] = enorm(column(j));
        }
        rdiag[j] = acnorm[j];
        wa[j] = rdiag[j];
        ipvt[j] = j;
    }

    for j in 0..m.min(n) {
        let mut kmax = j;
        for k in j..n {
            if rdiag[k] > rdiag[kmax] {
                kmax = k;
            }
        }
        if kmax != j {
            for i in 0..m {
                a.swap(i + m * j, i + m * kmax);
            }
            rdiag[kmax] = rdiag[j];
            wa[kmax] = wa[j];
            ipvt.swap(j, kmax);
        }

        let mut ajnorm = enorm(&a[m * j + j..m * (j + 1)]);
        if ajnorm == 0. {
            rdiag[j] = -ajnorm;
            continue;
        }
        if a[m * j + j] < 0. {
            ajnorm = -ajnorm;
        }
        for v in &mut a[m * j + j..m * (j + 1)] {
            *v /= ajnorm;
        }
        a[m * j + j] += 1.;

        let (left, right) = a.split_at_mut(m * (j + 1));
        let pivot = &left[m * j + j..];
        let mut sums = [0f64; 4];
        for (at, k) in (j + 1..n).enumerate() {
            if at % 4 == 0 {
                let rows = |c: usize| &right[m * (at + c) + j..m * (at + c + 1)];
                match n - k {
                    1 => [sums[0]] = vectorised_sums(pivot, [rows(0)]),
                    2 => [sums[0], sums[1]] = vectorised_sums(pivot, [rows(0), rows(1)]),
                    3 => [sums[0], sums[1], sums[2]] = vectorised_sums(pivot, [rows(0), rows(1), rows(2)]),
                    _ => sums = vectorised_sums(pivot, [rows(0), rows(1), rows(2), rows(3)]),
                }
            }
            let target = &mut right[m * at + j..m * (at + 1)];
            let temp = sums[at % 4] / pivot[0];
            for (p, t) in pivot.iter().zip(target.iter_mut()) {
                *t = fmadd(-temp, *p, *t);
            }
            if rdiag[k] != 0. {
                let temp = target[0] / rdiag[k];
                rdiag[k] *= fmadd(-temp, temp, 1.).max(0.).sqrt();
                let r = rdiag[k] / wa[k];
                if 0.05 * (r * r) <= EPS {
                    rdiag[k] = enorm(&target[1..]);
                    wa[k] = rdiag[k];
                }
            }
        }
        rdiag[j] = -ajnorm;
    }
}

#[allow(clippy::too_many_arguments)]
fn qrsolv(n: usize, r: &mut [f64], ldr: usize, ipvt: &[usize], diag: &[f64], qtb: &[f64], x: &mut [f64], sdiag: &mut [f64], wa: &mut [f64]) {
    for j in 0..n {
        for i in j..n {
            r[i + j * ldr] = r[j + i * ldr];
        }
        x[j] = r[j + j * ldr];
        wa[j] = qtb[j];
    }

    for j in 0..n {
        let l = ipvt[j];
        if diag[l] != 0. {
            for s in &mut sdiag[j..n] {
                *s = 0.;
            }
            sdiag[j] = diag[l];

            let mut qtbpj = 0.;
            for k in j..n {
                if sdiag[k] == 0. {
                    continue;
                }
                let rkk = r[ldr * k + k];
                let (ccos, ssin);
                if rkk.abs() < sdiag[k].abs() {
                    let ccotan = rkk / sdiag[k];
                    ssin = 0.5 / fmadd(0.25, ccotan * ccotan, 0.25).sqrt();
                    ccos = ssin * ccotan;
                } else {
                    let ttan = sdiag[k] / rkk;
                    ccos = 0.5 / fmadd(0.25, ttan * ttan, 0.25).sqrt();
                    ssin = ccos * ttan;
                }

                r[ldr * k + k] = fmadd(ssin, sdiag[k], rkk * ccos);
                let temp = fmadd(ccos, wa[k], ssin * qtbpj);
                qtbpj = fmadd(-ssin, wa[k], ccos * qtbpj);
                wa[k] = temp;

                for i in k + 1..n {
                    let rik = r[i + ldr * k];
                    let temp = fmadd(ccos, rik, ssin * sdiag[i]);
                    sdiag[i] = fmadd(-ssin, rik, ccos * sdiag[i]);
                    r[i + ldr * k] = temp;
                }
            }
        }
        sdiag[j] = r[ldr * j + j];
        r[ldr * j + j] = x[j];
    }

    let mut nsing = n;
    for j in 0..n {
        if sdiag[j] == 0. && nsing == n {
            nsing = j;
        }
        if nsing < n {
            wa[j] = 0.;
        }
    }
    for j in (0..nsing).rev() {
        let ssum = fused_dot(&r[j * ldr + j + 1..j * ldr + nsing], &wa[j + 1..nsing]);
        wa[j] = (wa[j] - ssum) / sdiag[j];
    }

    for j in 0..n {
        x[ipvt[j]] = wa[j];
    }
}

#[allow(clippy::too_many_arguments)]
fn lmpar(
    n: usize,
    r: &mut [f64],
    ldr: usize,
    ipvt: &[usize],
    diag: &[f64],
    qtb: &[f64],
    delta: f64,
    par: &mut f64,
    x: &mut [f64],
    sdiag: &mut [f64],
    wa1: &mut [f64],
    wa2: &mut [f64],
) {
    let mut nsing = n;
    for j in 0..n {
        wa1[j] = qtb[j];
        if r[j + j * ldr] == 0. && nsing == n {
            nsing = j;
        }
        if nsing < n {
            wa1[j] = 0.;
        }
    }
    for j in (0..nsing).rev() {
        wa1[j] /= r[j + j * ldr];
        let temp = wa1[j];
        for i in 0..j {
            wa1[i] = fmadd(-r[i + j * ldr], temp, wa1[i]);
        }
    }
    for j in 0..n {
        x[ipvt[j]] = wa1[j];
    }

    for j in 0..n {
        wa2[j] = diag[j] * x[j];
    }
    let mut dxnorm = enorm(&wa2[..n]);
    let mut fp = dxnorm - delta;
    if fp <= 0.1 * delta {
        *par = 0.;
        return;
    }

    let mut parl = 0.;
    if nsing == n {
        for j in 0..n {
            let l = ipvt[j];
            wa1[j] = diag[l] * (wa2[l] / dxnorm);
        }
        for j in 0..n {
            let ssum = fused_dot(&r[j * ldr..j * ldr + j], &wa1[..j]);
            wa1[j] = (wa1[j] - ssum) / r[j + j * ldr];
        }
        let temp = enorm(&wa1[..n]);
        parl = ((fp / delta) / temp) / temp;
    }

    for j in 0..n {
        let ssum = fused_dot(&r[j * ldr..=j * ldr + j], &qtb[..=j]);
        wa1[j] = ssum / diag[ipvt[j]];
    }
    let gnorm = enorm(&wa1[..n]);
    let mut paru = gnorm / delta;
    if paru == 0. {
        paru = DWARF / delta.min(0.1);
    }

    *par = par.max(parl).min(paru);
    if *par == 0. {
        *par = gnorm / dxnorm;
    }

    let mut iter = 0;
    loop {
        iter += 1;

        if *par == 0. {
            *par = DWARF.max(paru * 0.001);
        }
        let temp = par.sqrt();
        for j in 0..n {
            wa1[j] = temp * diag[j];
        }

        qrsolv(n, r, ldr, ipvt, wa1, qtb, x, sdiag, wa2);

        for j in 0..n {
            wa2[j] = diag[j] * x[j];
        }
        dxnorm = enorm(&wa2[..n]);
        let temp = fp;
        fp = dxnorm - delta;

        if fp.abs() <= 0.1 * delta || (parl == 0. && fp <= temp && temp < 0.) || iter == 10 {
            return;
        }

        for j in 0..n {
            let l = ipvt[j];
            wa1[j] = diag[l] * (wa2[l] / dxnorm);
        }
        for j in 0..n {
            wa1[j] /= sdiag[j];
            let temp = wa1[j];
            for i in j + 1..n {
                wa1[i] = fmadd(-r[i + j * ldr], temp, wa1[i]);
            }
        }
        let temp = enorm(&wa1[..n]);
        let parc = ((fp / delta) / temp) / temp;

        if fp > 0. {
            parl = parl.max(*par);
        }
        if fp < 0. {
            paru = paru.min(*par);
        }
        *par = parl.max(*par + parc);
    }
}

fn fdjac2<E>(cb: &mut impl LmCallbacks<E>, m: usize, x: &mut [f64], fvec: &[f64], fjac: &mut [f64], epsfcn: f64, wa: &mut [f64]) -> Result<(), E> {
    let eps = epsfcn.max(EPS).sqrt();
    for j in 0..x.len() {
        let temp = x[j];
        let mut h = eps * temp.abs();
        if h == 0. {
            h = eps;
        }
        x[j] = temp + h;
        cb.fun(x, wa)?;
        x[j] = temp;
        for i in 0..m {
            fjac[i + m * j] = (wa[i] - fvec[i]) / h;
        }
    }
    Ok(())
}

pub(crate) fn lm<E>(cb: &mut impl LmCallbacks<E>, x: &mut [f64], mut fvec: Vec<f64>, diag: &mut [f64], cfg: &LmConfig) -> Result<LmOutput, E> {
    let n = x.len();
    let m = fvec.len();
    let LmConfig { ftol, xtol, gtol, maxfev, mode, factor, derivative } = *cfg;

    let mut info = 0;
    let mut nfev = 0;
    let mut njev = 0;
    let mut fjac = vec![0.; m * n];
    let mut ipvt = vec![0; n];
    let mut qtf = vec![0.; n];

    let improper = n == 0 || m < n || ftol < 0. || xtol < 0. || gtol < 0. || maxfev == 0 || factor <= 0. || (mode == 2 && diag.iter().any(|&d| d <= 0.));
    if improper {
        return Ok(LmOutput { info, nfev, njev, fvec, fjac, ipvt, qtf });
    }

    cb.fun(x, &mut fvec)?;
    nfev = 1;
    let mut fnorm = enorm(&fvec);

    let mut par = 0.;
    let mut iter = 1usize;
    let mut delta = 0.;
    let mut xnorm = 0.;
    let mut wa1 = vec![0.; n];
    let mut wa2 = vec![0.; n];
    let mut wa3 = vec![0.; n];
    let mut wa4 = vec![0.; m];

    'outer: loop {
        match derivative {
            Derivative::Analytic => {
                cb.jac(x, &mut fjac)?;
                njev += 1;
            }
            Derivative::Forward { epsfcn } => {
                fdjac2(cb, m, x, &fvec, &mut fjac, epsfcn, &mut wa4)?;
                nfev += n;
            }
        }

        qrfac(m, n, &mut fjac, &mut ipvt, &mut wa1, &mut wa2, &mut wa3);

        if iter == 1 {
            if mode != 2 {
                for j in 0..n {
                    diag[j] = if wa2[j] == 0. { 1. } else { wa2[j] };
                }
            }
            for j in 0..n {
                wa3[j] = diag[j] * x[j];
            }
            xnorm = enorm(&wa3);
            delta = factor * xnorm;
            if delta == 0. {
                delta = factor;
            }
        }

        wa4.copy_from_slice(&fvec);
        for j in 0..n {
            let col = &fjac[m * j..m * (j + 1)];
            if col[j] != 0. {
                let temp = -fused_dot(&col[j..], &wa4[j..]) / col[j];
                for i in j..m {
                    wa4[i] = fmadd(col[i], temp, wa4[i]);
                }
            }
            fjac[j + m * j] = wa1[j];
            qtf[j] = wa4[j];
        }

        let mut gnorm = 0f64;
        if fnorm != 0. {
            for j in 0..n {
                let l = ipvt[j];
                if wa2[l] != 0. {
                    let ssum = vectorised_sum(j + 1, |i| (fjac[i + m * j], qtf[i] / fnorm));
                    gnorm = gnorm.max((ssum / wa2[l]).abs());
                }
            }
        }

        if gnorm <= gtol {
            info = 4;
            break 'outer;
        }

        if mode != 2 {
            for j in 0..n {
                diag[j] = diag[j].max(wa2[j]);
            }
        }

        loop {
            lmpar(n, &mut fjac, m, &ipvt, diag, &qtf, delta, &mut par, &mut wa1, &mut wa2, &mut wa3, &mut wa4);

            for j in 0..n {
                wa1[j] = -wa1[j];
                wa2[j] = x[j] + wa1[j];
                wa3[j] = diag[j] * wa1[j];
            }
            let pnorm = enorm(&wa3);

            if iter == 1 {
                delta = delta.min(pnorm);
            }

            cb.fun(&wa2, &mut wa4)?;
            nfev += 1;
            let fnorm1 = enorm(&wa4);

            let actred = if 0.1 * fnorm1 < fnorm {
                let r = fnorm1 / fnorm;
                1. - r * r
            } else {
                -1.
            };

            for j in 0..n {
                wa3[j] = 0.;
                let temp = wa1[ipvt[j]];
                for i in 0..=j {
                    wa3[i] = fmadd(fjac[i + m * j], temp, wa3[i]);
                }
            }
            let temp1 = enorm(&wa3) / fnorm;
            let temp2 = (par.sqrt() * pnorm) / fnorm;
            let prered = fmadd(temp1, temp1, temp2 * temp2 / 0.5);
            let dirder = -fmadd(temp1, temp1, temp2 * temp2);

            let ratio = if prered != 0. { actred / prered } else { 0. };

            if ratio <= 0.25 {
                let mut temp = if actred < 0. { (0.5 * dirder) / fmadd(0.5, actred, dirder) } else { 0.5 };
                if 0.1 * fnorm1 >= fnorm || temp < 0.1 {
                    temp = 0.1;
                }
                delta = temp * delta.min(pnorm / 0.1);
                par /= temp;
            } else if par == 0. || ratio >= 0.75 {
                delta = pnorm / 0.5;
                par *= 0.5;
            }

            if ratio >= 0.0001 {
                for j in 0..n {
                    x[j] = wa2[j];
                    wa2[j] = diag[j] * x[j];
                }
                fvec.copy_from_slice(&wa4);
                xnorm = enorm(&wa2);
                fnorm = fnorm1;
                iter += 1;
            }

            let small_reduction = actred.abs() <= ftol && prered <= ftol && 0.5 * ratio <= 1.;
            if small_reduction {
                info = 1;
            }
            if delta <= xtol * xnorm {
                info = 2;
            }
            if small_reduction && info == 2 {
                info = 3;
            }
            if info != 0 {
                break 'outer;
            }

            if nfev >= maxfev {
                info = 5;
            }
            if actred.abs() <= EPS && prered <= EPS && 0.5 * ratio <= 1. {
                info = 6;
            }
            if delta <= EPS * xnorm {
                info = 7;
            }
            if gnorm <= EPS {
                info = 8;
            }
            if info != 0 {
                break 'outer;
            }

            if ratio < 0.0001 {
                continue;
            }
            break;
        }
    }

    Ok(LmOutput { info, nfev, njev, fvec, fjac, ipvt, qtf })
}

#[cfg(test)]
mod tests {
    use super::enorm;

    #[test]
    fn enorm_survives_extreme_magnitudes() {
        assert_eq!(enorm(&[3., 4.]), 5.);
        assert_eq!(enorm(&[]), 0.);
        assert_eq!(enorm(&[0., 0.]), 0.);
        let big = enorm(&[3e200, 4e200]);
        assert!((big / 5e200 - 1.).abs() < 1e-15);
        let small = enorm(&[3e-200, 4e-200]);
        assert!((small / 5e-200 - 1.).abs() < 1e-15);
        assert!(enorm(&[1., f64::NAN]).is_nan());
    }
}
