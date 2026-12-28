#[cfg(all(target_os = "macos", feature = "accelerate"))]
use crate::buffer::Buffer;
use crate::error::LinAlgError;
use crate::kernels::{ColMat, LAPACK_EPS, LAPACK_PREC, SAFE_MIN, column_nrm2s, larfg, scal};
use crate::mat::{Mat, axpy, dot, max_abs};
use crate::qr::Reflectors;
use crate::svd::svd_colmajor;
use faer::MatRef;

#[cfg(all(target_os = "macos", feature = "accelerate"))]
const SYSTEM_GELSD_MIN_ENTRIES: usize = 1024;
#[cfg(all(target_os = "macos", feature = "accelerate"))]
const SYSTEM_GELSY_MIN_WORK: usize = 1_800_000;

#[cfg(all(target_os = "macos", feature = "accelerate"))]
fn system_route(large: bool, a: &Mat, b: &[f64]) -> bool {
    large && !b.is_empty() && crate::backend::system() && a.is_finite() && crate::mat::all_finite(b)
}

#[cfg(all(target_os = "macos", feature = "accelerate"))]
fn gelsd_size(a: &Mat) -> bool {
    a.rows() * a.cols() >= SYSTEM_GELSD_MIN_ENTRIES
}

#[cfg(all(target_os = "macos", feature = "accelerate"))]
fn gelsy_size(a: &Mat) -> bool {
    let work = a.rows() * a.cols() * a.rows().min(a.cols());
    work >= SYSTEM_GELSY_MIN_WORK && (a.rows() >= 256 || work >= 6_000_000)
}

#[cfg(all(target_os = "macos", feature = "accelerate"))]
fn system_operands(a: &Mat, b: &[f64], nrhs: usize) -> (Buffer, Buffer) {
    let (m, n) = a.shape();
    let ldb = m.max(n);
    let mut a_cm = Buffer::stale(m * n);
    crate::kernels::transpose_into(a.as_slice(), m, n, &mut a_cm);
    let mut b_cm = Buffer::zeroed(ldb * nrhs);
    for (j, column) in b_cm.chunks_exact_mut(ldb).enumerate() {
        for (dst, row) in column.iter_mut().zip(b.chunks_exact(nrhs)) {
            *dst = row[j];
        }
    }
    (a_cm, b_cm)
}

#[cfg(all(target_os = "macos", feature = "accelerate"))]
fn system_gelsd(a: &Mat, b: &[f64], nrhs: usize, rcond: f64) -> Result<LstsqMat, LinAlgError> {
    let (m, n) = a.shape();
    let ldb = m.max(n);
    let (mut a_cm, mut b_cm) = system_operands(a, b, nrhs);
    let mut sv = vec![0.; m.min(n)];
    let rank = crate::accelerate::dgelsd(m, n, nrhs, &mut a_cm, &mut b_cm, &mut sv, rcond).ok_or(LinAlgError::NotConverged)?;
    let residual_ss = (m > n && rank == n).then(|| {
        let sum = |column: &[f64]| column[n..m].iter().fold(0., |s, &v| crate::kernels::fused(v, v, s));
        b_cm.chunks_exact(ldb).map(sum).collect()
    });
    let x = Mat::from_fn(n, nrhs, |i, j| b_cm[j * ldb + i]);
    Ok(LstsqMat { x, residual_ss, rank, sv })
}

#[cfg(all(target_os = "macos", feature = "accelerate"))]
fn system_gelsy(a: &Mat, b: &[f64], nrhs: usize, cond: f64) -> LstsqMat {
    let (m, n) = a.shape();
    let ldb = m.max(n);
    let (mut a_cm, mut b_cm) = system_operands(a, b, nrhs);
    let rank = crate::accelerate::dgelsy(m, n, nrhs, &mut a_cm, &mut b_cm, cond);
    let x = Mat::from_fn(n, nrhs, |i, j| b_cm[j * ldb + i]);
    LstsqMat { x, residual_ss: None, rank, sv: Vec::new() }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Lstsq {
    pub x: Vec<f64>,
    pub residual_ss: Option<f64>,
    pub rank: usize,
    pub sv: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LstsqMat {
    pub x: Mat,
    pub residual_ss: Option<Vec<f64>>,
    pub rank: usize,
    pub sv: Vec<f64>,
}

fn safe_scaling(norm: f64) -> Option<(f64, f64)> {
    let smlnum = SAFE_MIN / LAPACK_PREC;
    let bignum = 1. / smlnum;
    if norm > 0. && norm < smlnum {
        Some((norm, smlnum))
    } else if norm > bignum {
        Some((norm, bignum))
    } else {
        None
    }
}

struct Gelsd {
    m: usize,
    n: usize,
    qr: Reflectors,
    sv: Vec<f64>,
    p: Vec<f64>,
    q: Vec<f64>,
    inv_sv: Vec<f64>,
    rank: usize,
    a_scale: Option<(f64, f64)>,
}

impl Gelsd {
    fn new(a: &Mat, rcond: f64) -> Result<Self, LinAlgError> {
        let (m, n) = a.shape();
        if !a.is_finite() {
            return Err(LinAlgError::NotConverged);
        }
        let tall = m >= n;
        let mut work = if tall { ColMat::from_mat(a) } else { ColMat::from_mat_transposed(a) };
        let a_scale = safe_scaling(max_abs(&work.data));
        if let Some((cfrom, cto)) = a_scale {
            lascl(cfrom, cto, &mut work.data);
        }
        let qr = Reflectors::new(work);
        let k = qr.k();
        let mut sv = vec![0.; k];
        let (mut p, mut q) = (vec![0.; k * k], vec![0.; k * k]);
        if k == 1 {
            let r = qr.a.at(0, 0);
            sv[0] = r.abs();
            p[0] = 1.;
            q[0] = if r < 0. { -1. } else { 1. };
        } else if k > 1 {
            let mut r = vec![0.; k * k];
            for j in 0..k {
                r[j * k..j * k + j + 1].copy_from_slice(&qr.a.col(j)[..j + 1]);
            }
            svd_colmajor(MatRef::from_column_major_slice(&r, k, k), &mut sv, Some((&mut p, k)), Some((&mut q, k)))?;
        }
        let rcnd = if rcond <= 0. || rcond >= 1. { LAPACK_EPS } else { rcond };
        let tol = rcnd * sv.first().copied().unwrap_or(0.);
        let rank = sv.iter().filter(|&&s| s > tol).count();
        let inv_sv = sv[..rank].iter().map(|&s| 1. / s).collect();
        if let Some((cfrom, cto)) = a_scale {
            lascl(cto, cfrom, &mut sv);
        }
        Ok(Self { m, n, qr, sv, p, q, inv_sv, rank, a_scale })
    }

    fn solve(&self, b: &[f64], x: &mut [f64], work: &mut [f64]) -> Option<f64> {
        let (m, n) = (self.m, self.n);
        let k = self.sv.len();
        x.fill(0.);
        let c = &mut work[..m];
        c.copy_from_slice(b);
        let b_scale = safe_scaling(max_abs(c));
        if let Some((cfrom, cto)) = b_scale {
            lascl(cfrom, cto, c);
        }
        let residual_ss = if m >= n {
            self.qr.apply_qt(c);
            for (i, &inv) in self.inv_sv.iter().enumerate() {
                let t = dot(&self.p[i * k..(i + 1) * k], &c[..k]) * inv;
                axpy(t, &self.q[i * k..(i + 1) * k], x);
            }
            (m > n && self.rank == n).then(|| c[n..].iter().fold(0., |s, v| s + v * v))
        } else {
            for (i, &inv) in self.inv_sv.iter().enumerate() {
                let t = dot(&self.q[i * k..(i + 1) * k], c) * inv;
                axpy(t, &self.p[i * k..(i + 1) * k], &mut x[..k]);
            }
            self.qr.apply_q(x);
            None
        };
        if let Some((cfrom, cto)) = self.a_scale {
            lascl(cfrom, cto, x);
        }
        if let Some((cfrom, cto)) = b_scale {
            lascl(cto, cfrom, x);
        }
        residual_ss
    }
}

pub fn lstsq(a: &Mat, b: &[f64], rcond: Option<f64>) -> Result<Lstsq, LinAlgError> {
    let (m, n) = a.shape();
    if b.len() != m {
        return Err(LinAlgError::Shape);
    }
    if m == 0 || n == 0 {
        let residual_ss = (m > n).then(|| b.iter().fold(0., |s, v| s + v * v));
        return Ok(Lstsq { x: vec![0.; n], residual_ss, rank: 0, sv: Vec::new() });
    }
    system_blas! {
        if system_route(gelsd_size(a), a, b) {
            let f = system_gelsd(a, b, 1, rcond.unwrap_or(f64::EPSILON * m.max(n) as f64))?;
            let residual_ss = f.residual_ss.map(|ss| ss[0]);
            return Ok(Lstsq { x: f.x.into_vec(), residual_ss, rank: f.rank, sv: f.sv });
        }
    }
    let f = Gelsd::new(a, rcond.unwrap_or(f64::EPSILON * m.max(n) as f64))?;
    let mut x = vec![0.; n];
    let mut work = vec![0.; m.max(n)];
    let residual_ss = f.solve(b, &mut x, &mut work);
    Ok(Lstsq { x, residual_ss, rank: f.rank, sv: f.sv })
}

pub fn lstsq_mat(a: &Mat, b: &Mat, rcond: Option<f64>) -> Result<LstsqMat, LinAlgError> {
    let (m, n) = a.shape();
    let nrhs = b.cols();
    if b.rows() != m {
        return Err(LinAlgError::Shape);
    }
    if m == 0 || n == 0 {
        let residual_ss = (m > n).then(|| {
            let mut ss = vec![0.; nrhs];
            for row in b.row_iter() {
                ss.iter_mut().zip(row).for_each(|(s, v)| *s += v * v);
            }
            ss
        });
        return Ok(LstsqMat { x: Mat::zeros(n, nrhs), residual_ss, rank: 0, sv: Vec::new() });
    }
    system_blas! {
        if system_route(gelsd_size(a), a, b.as_slice()) {
            return system_gelsd(a, b.as_slice(), nrhs, rcond.unwrap_or(f64::EPSILON * m.max(n) as f64));
        }
    }
    let f = Gelsd::new(a, rcond.unwrap_or(f64::EPSILON * m.max(n) as f64))?;
    let mut x = Mat::zeros(n, nrhs);
    let mut ss = Vec::with_capacity(nrhs);
    let (mut bj, mut xj, mut work) = (vec![0.; m], vec![0.; n], vec![0.; m.max(n)]);
    for j in 0..nrhs {
        bj.iter_mut().zip(b.col_iter(j)).for_each(|(d, v)| *d = v);
        if let Some(r) = f.solve(&bj, &mut xj, &mut work) {
            ss.push(r);
        }
        x.set_col(j, &xj);
    }
    let residual_ss = (m > n && f.rank == n).then_some(ss);
    Ok(LstsqMat { x, residual_ss, rank: f.rank, sv: f.sv })
}

fn lascl(cfrom: f64, cto: f64, x: &mut [f64]) {
    if cfrom == 0. || cfrom.is_nan() || cto.is_nan() {
        return;
    }
    let smlnum = SAFE_MIN;
    let bignum = 1. / smlnum;
    let (mut cfromc, mut ctoc) = (cfrom, cto);
    loop {
        let cfrom1 = cfromc * smlnum;
        let (mul, done);
        if cfrom1 == cfromc {
            mul = ctoc / cfromc;
            done = true;
        } else {
            let cto1 = ctoc / bignum;
            if cto1 == ctoc {
                mul = ctoc;
                done = true;
                cfromc = 1.;
            } else if cfrom1.abs() > ctoc.abs() && ctoc != 0. {
                mul = smlnum;
                done = false;
                cfromc = cfrom1;
            } else if cto1.abs() > cfromc.abs() {
                mul = bignum;
                done = false;
                ctoc = cto1;
            } else {
                mul = ctoc / cfromc;
                done = true;
                if mul == 1. {
                    return;
                }
            }
        }
        scal(mul, x);
        if done {
            return;
        }
    }
}

fn laic1(largest: bool, x: &[f64], sest: f64, w: &[f64], gamma: f64) -> (f64, f64, f64) {
    let eps = LAPACK_EPS;
    let alpha = dot(x, w);
    let (absalp, absgam, absest) = (alpha.abs(), gamma.abs(), sest.abs());
    let sign = |v: f64| 1f64.copysign(v);
    if largest {
        if sest == 0. {
            let s1 = absgam.max(absalp);
            if s1 == 0. {
                return (0., 0., 1.);
            }
            let (s, c) = (alpha / s1, gamma / s1);
            let tmp = (s * s + c * c).sqrt();
            (s1 * tmp, s / tmp, c / tmp)
        } else if absgam <= eps * absest {
            let tmp = absest.max(absalp);
            let (s1, s2) = (absest / tmp, absalp / tmp);
            (tmp * (s1 * s1 + s2 * s2).sqrt(), 1., 0.)
        } else if absalp <= eps * absest {
            if absgam <= absest { (absest, 1., 0.) } else { (absgam, 0., 1.) }
        } else if absest <= eps * absalp || absest <= eps * absgam {
            let (s1, s2) = (absgam, absalp);
            if s1 <= s2 {
                let tmp = s1 / s2;
                let s = (1. + tmp * tmp).sqrt();
                (s2 * s, sign(alpha) / s, (gamma / s2) / s)
            } else {
                let tmp = s2 / s1;
                let c = (1. + tmp * tmp).sqrt();
                (s1 * c, (alpha / s1) / c, sign(gamma) / c)
            }
        } else {
            let (zeta1, zeta2) = (alpha / absest, gamma / absest);
            let b = (1. - zeta1 * zeta1 - zeta2 * zeta2) * 0.5;
            let c = zeta1 * zeta1;
            let t = if b > 0. { c / (b + (b * b + c).sqrt()) } else { (b * b + c).sqrt() - b };
            let sine = -zeta1 / t;
            let cosine = -zeta2 / (1. + t);
            let tmp = (sine * sine + cosine * cosine).sqrt();
            ((t + 1.).sqrt() * absest, sine / tmp, cosine / tmp)
        }
    } else if sest == 0. {
        let (sine, cosine) = if absgam.max(absalp) == 0. { (1., 0.) } else { (-gamma, alpha) };
        let s1 = sine.abs().max(cosine.abs());
        let (s, c) = (sine / s1, cosine / s1);
        let tmp = (s * s + c * c).sqrt();
        (0., s / tmp, c / tmp)
    } else if absgam <= eps * absest {
        (absgam, 0., 1.)
    } else if absalp <= eps * absest {
        if absgam <= absest { (absgam, 0., 1.) } else { (absest, 1., 0.) }
    } else if absest <= eps * absalp || absest <= eps * absgam {
        let (s1, s2) = (absgam, absalp);
        if s1 <= s2 {
            let tmp = s1 / s2;
            let c = (1. + tmp * tmp).sqrt();
            (absest * (tmp / c), -(gamma / s2) / c, sign(alpha) / c)
        } else {
            let tmp = s2 / s1;
            let s = (1. + tmp * tmp).sqrt();
            (absest / s, -sign(gamma) / s, (alpha / s1) / s)
        }
    } else {
        let (zeta1, zeta2) = (alpha / absest, gamma / absest);
        let norma = (1. + zeta1 * zeta1 + (zeta1 * zeta2).abs()).max((zeta1 * zeta2).abs() + zeta2 * zeta2);
        let test = 1. + 2. * (zeta1 - zeta2) * (zeta1 + zeta2);
        let (sine, cosine, sestpr);
        if test >= 0. {
            let b = (zeta1 * zeta1 + zeta2 * zeta2 + 1.) * 0.5;
            let c = zeta2 * zeta2;
            let t = c / (b + (b * b - c).abs().sqrt());
            sine = zeta1 / (1. - t);
            cosine = -zeta2 / t;
            sestpr = (t + 4. * eps * eps * norma).sqrt() * absest;
        } else {
            let b = (zeta2 * zeta2 + zeta1 * zeta1 - 1.) * 0.5;
            let c = zeta1 * zeta1;
            let t = if b >= 0. { -c / (b + (b * b + c).sqrt()) } else { b - (b * b + c).sqrt() };
            sine = -zeta1 / t;
            cosine = -zeta2 / (1. + t);
            sestpr = (1. + t + 4. * eps * eps * norma).sqrt() * absest;
        }
        let tmp = (sine * sine + cosine * cosine).sqrt();
        (sestpr, sine / tmp, cosine / tmp)
    }
}

struct Gelsy {
    m: usize,
    n: usize,
    qr: Reflectors,
    perm: Vec<usize>,
    rank: usize,
    tau_z: Vec<f64>,
    a_scale: Option<(f64, f64)>,
}

impl Gelsy {
    fn new(a: &Mat, rcond: f64) -> Self {
        let (m, n) = a.shape();
        let mn = m.min(n);
        let mut work = ColMat::from_mat(a);
        let mut norms = Some(column_nrm2s(&work.data, m));
        let longest = norms.iter().flatten().fold(0f64, |peak, &v| if v > peak || v.is_nan() { v } else { peak });
        let anrm = if (1e-200..1e200).contains(&longest) { longest } else { max_abs(&work.data) };
        let a_scale = safe_scaling(anrm);
        if let Some((cfrom, cto)) = a_scale {
            lascl(cfrom, cto, &mut work.data);
            norms = None;
        }
        if anrm == 0. {
            let qr = Reflectors { a: work, tau: vec![0.; mn] };
            return Self { m, n, qr, perm: (0..n).collect(), rank: 0, tau_z: Vec::new(), a_scale: None };
        }
        let (mut qr, perm) = Reflectors::new_pivoted_from(work, norms);
        let mut rank = 0;
        let smax0 = qr.a.at(0, 0).abs();
        if smax0 != 0. {
            rank = 1;
            let (mut xmin, mut xmax) = (vec![0.; mn], vec![0.; mn]);
            xmin[0] = 1.;
            xmax[0] = 1.;
            let (mut smin, mut smax) = (smax0, smax0);
            while rank < mn {
                let col = qr.a.col(rank);
                let (w, gamma) = (&col[..rank], col[rank]);
                let (sminpr, s1, c1) = laic1(false, &xmin[..rank], smin, w, gamma);
                let (smaxpr, s2, c2) = laic1(true, &xmax[..rank], smax, w, gamma);
                if smaxpr * rcond <= sminpr {
                    scal(s1, &mut xmin[..rank]);
                    scal(s2, &mut xmax[..rank]);
                    xmin[rank] = c1;
                    xmax[rank] = c2;
                    smin = sminpr;
                    smax = smaxpr;
                    rank += 1;
                } else {
                    break;
                }
            }
        }
        let mut tau_z = vec![0.; rank];
        if rank > 0 && rank < n {
            latrz(&mut qr.a, rank, &mut tau_z);
        }
        Self { m, n, qr, perm, rank, tau_z, a_scale }
    }

    fn solve(&self, b: &[f64], x: &mut [f64], work: &mut [f64]) {
        let (m, n, rank) = (self.m, self.n, self.rank);
        if rank == 0 {
            x.fill(0.);
            return;
        }
        work[..m].copy_from_slice(b);
        work[m..].fill(0.);
        let b_scale = safe_scaling(max_abs(&work[..m]));
        if let Some((cfrom, cto)) = b_scale {
            lascl(cfrom, cto, &mut work[..m]);
        }
        self.qr.apply_qt(&mut work[..m]);
        for k in (0..rank).rev() {
            if work[k] != 0. {
                let col = self.qr.a.col(k);
                work[k] /= col[k];
                let t = work[k];
                axpy(-t, &col[..k], &mut work[..k]);
            }
        }
        work[rank..n].fill(0.);
        if rank < n {
            let am = self.qr.a.m;
            for i in 0..rank {
                let tau = self.tau_z[i];
                if tau != 0. {
                    let mut w = work[i];
                    for p in rank..n {
                        w += self.qr.a.data[p * am + i] * work[p];
                    }
                    let s = -tau * w;
                    work[i] += s;
                    for p in rank..n {
                        work[p] += s * self.qr.a.data[p * am + i];
                    }
                }
            }
        }
        for (i, &p) in self.perm.iter().enumerate() {
            x[p] = work[i];
        }
        if let Some((cfrom, cto)) = self.a_scale {
            lascl(cfrom, cto, x);
        }
        if let Some((cfrom, cto)) = b_scale {
            lascl(cto, cfrom, x);
        }
    }
}

fn latrz(a: &mut ColMat, rank: usize, tau: &mut [f64]) {
    let (m, n) = (a.m, a.n);
    let l = n - rank;
    let mut v = vec![0.; l];
    let mut work = vec![0.; rank];
    for i in (0..rank).rev() {
        for (p, vp) in v.iter_mut().enumerate() {
            *vp = a.data[(rank + p) * m + i];
        }
        let mut alpha = a.data[i * m + i];
        let t = larfg(&mut alpha, &mut v);
        a.data[i * m + i] = alpha;
        for (p, vp) in v.iter().enumerate() {
            a.data[(rank + p) * m + i] = *vp;
        }
        tau[i] = t;
        if t != 0. && i > 0 {
            let w = &mut work[..i];
            w.copy_from_slice(&a.col(i)[..i]);
            for (p, &vp) in v.iter().enumerate() {
                axpy(vp, &a.col(rank + p)[..i], w);
            }
            axpy(-t, w, &mut a.col_mut(i)[..i]);
            for (p, &vp) in v.iter().enumerate() {
                axpy(-t * vp, w, &mut a.col_mut(rank + p)[..i]);
            }
        }
    }
}

pub fn lstsq_gelsy(a: &Mat, b: &[f64], cond: Option<f64>) -> Result<Lstsq, LinAlgError> {
    let (m, n) = a.shape();
    if b.len() != m {
        return Err(LinAlgError::Shape);
    }
    let mut x = vec![0.; n];
    if m == 0 || n == 0 {
        return Ok(Lstsq { x, residual_ss: None, rank: 0, sv: Vec::new() });
    }
    system_blas! {
        if system_route(gelsy_size(a), a, b) {
            let f = system_gelsy(a, b, 1, cond.unwrap_or(f64::EPSILON));
            return Ok(Lstsq { x: f.x.into_vec(), residual_ss: None, rank: f.rank, sv: f.sv });
        }
    }
    let f = Gelsy::new(a, cond.unwrap_or(f64::EPSILON));
    let mut work = vec![0.; m.max(n)];
    f.solve(b, &mut x, &mut work);
    Ok(Lstsq { x, residual_ss: None, rank: f.rank, sv: Vec::new() })
}

pub fn lstsq_gelsy_mat(a: &Mat, b: &Mat, cond: Option<f64>) -> Result<LstsqMat, LinAlgError> {
    let (m, n) = a.shape();
    let nrhs = b.cols();
    if b.rows() != m {
        return Err(LinAlgError::Shape);
    }
    let mut x = Mat::zeros(n, nrhs);
    if m == 0 || n == 0 {
        return Ok(LstsqMat { x, residual_ss: None, rank: 0, sv: Vec::new() });
    }
    system_blas! {
        if system_route(gelsy_size(a), a, b.as_slice()) {
            return Ok(system_gelsy(a, b.as_slice(), nrhs, cond.unwrap_or(f64::EPSILON)));
        }
    }
    let f = Gelsy::new(a, cond.unwrap_or(f64::EPSILON));
    let (mut bj, mut xj, mut work) = (vec![0.; m], vec![0.; n], vec![0.; m.max(n)]);
    for j in 0..nrhs {
        bj.iter_mut().zip(b.col_iter(j)).for_each(|(d, v)| *d = v);
        f.solve(&bj, &mut xj, &mut work);
        x.set_col(j, &xj);
    }
    Ok(LstsqMat { x, residual_ss: None, rank: f.rank, sv: Vec::new() })
}
