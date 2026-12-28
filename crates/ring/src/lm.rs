use crate::kernel::{axpy, axpy_to4, dot, dot4, norm};

pub trait Residuals {
    fn residuals(&mut self, x: &[f64], out: &mut [f64]);

    fn jacobian(&mut self, out: &mut [f64]);
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub ftol: f64,
    pub xtol: f64,
    pub gtol: f64,
    pub max_nfev: usize,
}

#[derive(Clone, Debug)]
pub struct Solution {
    pub x: Vec<f64>,
    pub fun: Vec<f64>,
    pub cost: f64,
}

const EPS: f64 = f64::EPSILON;
const DWARF: f64 = f64::MIN_POSITIVE;

fn qrfac(m: usize, n: usize, a: &mut [f64], ipvt: &mut [usize], rdiag: &mut [f64], acnorm: &mut [f64], wa: &mut [f64]) {
    for j in 0..n {
        acnorm[j] = norm(&a[j * m..(j + 1) * m]);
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
            let (left, right) = a.split_at_mut(m * kmax);
            left[m * j..m * (j + 1)].swap_with_slice(&mut right[..m]);
            rdiag[kmax] = rdiag[j];
            wa[kmax] = wa[j];
            ipvt.swap(j, kmax);
        }

        let mut ajnorm = norm(&a[m * j + j..m * (j + 1)]);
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
        let downdate = |k: usize, target: &[f64], rdiag: &mut [f64], wa: &mut [f64]| {
            if rdiag[k] != 0. {
                let temp = target[0] / rdiag[k];
                rdiag[k] *= (1. - temp * temp).max(0.).sqrt();
                let r = rdiag[k] / wa[k];
                if 0.05 * (r * r) <= EPS {
                    rdiag[k] = norm(&target[1..]);
                    wa[k] = rdiag[k];
                }
            }
        };
        let (quads, singles) = right.split_at_mut((n - j - 1) / 4 * 4 * m);
        let mut k = j + 1;
        for block in quads.chunks_exact_mut(4 * m) {
            let (c0, rest) = block.split_at_mut(m);
            let (c1, rest) = rest.split_at_mut(m);
            let (c2, c3) = rest.split_at_mut(m);
            let (c0, c1, c2, c3) = (&mut c0[j..], &mut c1[j..], &mut c2[j..], &mut c3[j..]);
            let sums = dot4([&*c0, &*c1, &*c2, &*c3], pivot);
            axpy_to4(sums.map(|s| -(s / pivot[0])), pivot, [&mut *c0, &mut *c1, &mut *c2, &mut *c3]);
            for (offset, column) in [&*c0, &*c1, &*c2, &*c3].into_iter().enumerate() {
                downdate(k + offset, column, rdiag, wa);
            }
            k += 4;
        }
        for column in singles.chunks_exact_mut(m) {
            let target = &mut column[j..];
            let temp = dot(pivot, target) / pivot[0];
            axpy(-temp, pivot, target);
            downdate(k, target, rdiag, wa);
            k += 1;
        }
        rdiag[j] = -ajnorm;
    }
}

#[inline(always)]
fn rotation(r: f64, s: f64) -> (f64, f64) {
    if r.abs() < s.abs() {
        let ccotan = r / s;
        let ssin = 0.5 / (0.25 + 0.25 * (ccotan * ccotan)).sqrt();
        (ssin * ccotan, ssin)
    } else {
        let ttan = s / r;
        let ccos = 0.5 / (0.25 + 0.25 * (ttan * ttan)).sqrt();
        (ccos, ccos * ttan)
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
            sdiag[j..n].fill(0.);
            sdiag[j] = diag[l];

            let mut qtbpj = 0.;
            for k in j..n {
                if sdiag[k] == 0. {
                    continue;
                }
                let rkk = r[ldr * k + k];
                let (ccos, ssin) = rotation(rkk, sdiag[k]);

                r[ldr * k + k] = ccos * rkk + ssin * sdiag[k];
                let temp = ccos * wa[k] + ssin * qtbpj;
                qtbpj = -ssin * wa[k] + ccos * qtbpj;
                wa[k] = temp;

                let column = &mut r[ldr * k + k + 1..ldr * k + n];
                for (rik, s) in column.iter_mut().zip(&mut sdiag[k + 1..n]) {
                    let temp = ccos * *rik + ssin * *s;
                    *s = -ssin * *rik + ccos * *s;
                    *rik = temp;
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
        let mut ssum = 0.;
        for i in j + 1..nsing {
            ssum += r[i + j * ldr] * wa[i];
        }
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
            wa1[i] -= r[i + j * ldr] * temp;
        }
    }
    for j in 0..n {
        x[ipvt[j]] = wa1[j];
    }

    for j in 0..n {
        wa2[j] = diag[j] * x[j];
    }
    let mut dxnorm = norm(&wa2[..n]);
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
            let mut ssum = 0.;
            for i in 0..j {
                ssum += r[i + j * ldr] * wa1[i];
            }
            wa1[j] = (wa1[j] - ssum) / r[j + j * ldr];
        }
        let temp = norm(&wa1[..n]);
        parl = ((fp / delta) / temp) / temp;
    }

    for j in 0..n {
        let mut ssum = 0.;
        for i in 0..=j {
            ssum += r[i + j * ldr] * qtb[i];
        }
        wa1[j] = ssum / diag[ipvt[j]];
    }
    let gnorm = norm(&wa1[..n]);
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
        dxnorm = norm(&wa2[..n]);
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
                wa1[i] -= r[i + j * ldr] * temp;
            }
        }
        let temp = norm(&wa1[..n]);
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

pub fn least_squares<P: Residuals>(problem: &mut P, x0: &[f64], m: usize, options: &Options) -> Option<Solution> {
    let n = x0.len();
    let Options { ftol, xtol, gtol, max_nfev: maxfev } = *options;
    if n == 0 || m < n || maxfev == 0 || ftol < EPS || xtol < EPS || gtol < EPS {
        return None;
    }
    const FACTOR: f64 = 100.;

    let mut x = x0.to_vec();
    let mut fvec = vec![0.; m];
    problem.residuals(&x, &mut fvec);
    if !fvec.iter().all(|v| v.is_finite()) {
        return None;
    }
    let mut nfev = 1;
    let mut fnorm = norm(&fvec);

    let mut fjac = vec![0.; m * n];
    let mut ipvt = vec![0; n];
    let mut qtf = vec![0.; n];
    let mut diag = vec![0.; n];
    let mut wa1 = vec![0.; n];
    let mut wa2 = vec![0.; n];
    let mut wa3 = vec![0.; n];
    let mut wa4 = vec![0.; m];

    let mut par = 0.;
    let mut iter = 1usize;
    let mut delta = 0.;
    let mut xnorm = 0.;

    'outer: loop {
        problem.jacobian(&mut fjac);

        qrfac(m, n, &mut fjac, &mut ipvt, &mut wa1, &mut wa2, &mut wa3);

        if iter == 1 {
            for j in 0..n {
                diag[j] = if wa2[j] == 0. { 1. } else { wa2[j] };
                wa3[j] = diag[j] * x[j];
            }
            xnorm = norm(&wa3);
            delta = FACTOR * xnorm;
            if delta == 0. {
                delta = FACTOR;
            }
        }

        wa4.copy_from_slice(&fvec);
        for j in 0..n {
            let col = &fjac[m * j..m * (j + 1)];
            if col[j] != 0. {
                let temp = -dot(&col[j..], &wa4[j..]) / col[j];
                axpy(temp, &col[j..], &mut wa4[j..]);
            }
            fjac[j + m * j] = wa1[j];
            qtf[j] = wa4[j];
        }

        let mut gnorm = 0f64;
        if fnorm != 0. {
            for j in 0..n {
                let l = ipvt[j];
                if wa2[l] != 0. {
                    let mut ssum = 0.;
                    for i in 0..=j {
                        ssum += fjac[i + m * j] * (qtf[i] / fnorm);
                    }
                    gnorm = gnorm.max((ssum / wa2[l]).abs());
                }
            }
        }

        if gnorm <= gtol {
            break 'outer;
        }

        for j in 0..n {
            diag[j] = diag[j].max(wa2[j]);
        }

        loop {
            lmpar(n, &mut fjac, m, &ipvt, &diag, &qtf, delta, &mut par, &mut wa1, &mut wa2, &mut wa3, &mut wa4);

            for j in 0..n {
                wa1[j] = -wa1[j];
                wa2[j] = x[j] + wa1[j];
                wa3[j] = diag[j] * wa1[j];
            }
            let pnorm = norm(&wa3);

            if iter == 1 {
                delta = delta.min(pnorm);
            }

            problem.residuals(&wa2, &mut wa4);
            nfev += 1;
            let fnorm1 = norm(&wa4);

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
                    wa3[i] += fjac[i + m * j] * temp;
                }
            }
            let temp1 = norm(&wa3) / fnorm;
            let temp2 = (par.sqrt() * pnorm) / fnorm;
            let prered = temp1 * temp1 + temp2 * temp2 / 0.5;
            let dirder = -(temp1 * temp1 + temp2 * temp2);

            let ratio = if prered != 0. { actred / prered } else { 0. };

            if ratio <= 0.25 {
                let mut temp = if actred < 0. { (0.5 * dirder) / (dirder + 0.5 * actred) } else { 0.5 };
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
                xnorm = norm(&wa2);
                fnorm = fnorm1;
                iter += 1;
            }

            if (actred.abs() <= ftol && prered <= ftol && 0.5 * ratio <= 1.) || delta <= xtol * xnorm {
                break 'outer;
            }
            if nfev >= maxfev || (actred.abs() <= EPS && prered <= EPS && 0.5 * ratio <= 1.) || delta <= EPS * xnorm || gnorm <= EPS {
                break 'outer;
            }

            if ratio < 0.0001 {
                continue;
            }
            break;
        }
    }

    let cost = 0.5 * dot(&fvec, &fvec);
    Some(Solution { x, fun: fvec, cost })
}
