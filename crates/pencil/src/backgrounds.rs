use std::collections::BTreeSet;

use eqfind_core::Mat;
use eqfind_core::linalg::{median, pairwise_sum};
use eqfind_lift::support::argsort;

use crate::support::{argpartition_head, axpy, combine, dot, maximum, norm, order_statistic};

#[derive(Default)]
pub(crate) struct Trimmer {
    sizes: Vec<f64>,
}

impl Trimmer {
    pub fn trim(&mut self, residual: &[f64], out: &mut Vec<f64>) {
        self.sizes.clear();
        self.sizes.extend(residual.iter().map(|v| v.abs()));
        let k = 2 * residual.len() / 3;
        let cut = 2. * order_statistic(&mut self.sizes, k);
        let radius = if 1e-15 > cut { 1e-15 } else { cut };
        out.clear();
        out.extend(residual.iter().map(|v| {
            let size = v.abs();
            radius / maximum(radius, size)
        }));
    }
}

#[derive(Clone, Debug, PartialEq)]
struct Background {
    ids: Vec<usize>,
    beta: Vec<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Plan {
    pub ids: Vec<usize>,
    pub beta: Vec<f64>,
    pub width: usize,
    pub window: usize,
    pub best: bool,
}

fn lasv2(f: f64, g: f64, h: f64) -> (f64, f64, f64, f64, f64, f64) {
    let sign = |a: f64, b: f64| a.abs().copysign(b);
    let (mut ft, mut fa, mut ht, mut ha) = (f, f.abs(), h, h.abs());
    let mut pmax = 1;
    let swap = ha > fa;
    if swap {
        pmax = 3;
        std::mem::swap(&mut ft, &mut ht);
        std::mem::swap(&mut fa, &mut ha);
    }
    let (gt, ga) = (g, g.abs());
    let (ssmin, ssmax, clt, crt, slt, srt);
    if ga == 0. {
        (ssmin, ssmax, clt, crt, slt, srt) = (ha, fa, 1., 1., 0., 0.);
    } else {
        let mut gasmal = true;
        let mut out = (0., 0., 0., 0., 0., 0.);
        if ga > fa {
            pmax = 2;
            if fa / ga < f64::EPSILON * 0.5 {
                gasmal = false;
                let small = if ha > 1. { fa / (ga / ha) } else { (fa / ga) * ha };
                out = (small, ga, 1., ft / gt, ht / gt, 1.);
            }
        }
        if gasmal {
            let d = fa - ha;
            let mut l = if d == fa { 1. } else { d / fa };
            let m = gt / ft;
            let mut t = 2. - l;
            let (mm, tt) = (m * m, t * t);
            let s = (tt + mm).sqrt();
            let r = if l == 0. { m.abs() } else { (l * l + mm).sqrt() };
            let a = 0.5 * (s + r);
            t = if mm == 0. { if l == 0. { sign(2., ft) * sign(1., gt) } else { gt / sign(d, ft) + m / t } } else { (m / (s + t) + m / (r + l)) * (1. + a) };
            l = (t * t + 4.).sqrt();
            let (crt, srt) = (2. / l, t / l);
            out = (ha / a, fa * a, (crt + srt * m) / a, crt, (ht / ft) * srt / a, srt);
        }
        (ssmin, ssmax, clt, crt, slt, srt) = out;
    }
    let (csl, snl, csr, snr) = if swap { (srt, crt, slt, clt) } else { (clt, slt, crt, srt) };
    let tsign = match pmax {
        1 => sign(1., csr) * sign(1., csl) * sign(1., f),
        2 => sign(1., snr) * sign(1., csl) * sign(1., g),
        _ => sign(1., snr) * sign(1., snl) * sign(1., h),
    };
    (sign(ssmin, tsign * sign(1., f) * sign(1., h)), sign(ssmax, tsign), snr, csr, snl, csl)
}

#[derive(Default)]
struct Fitter {
    first: Vec<f64>,
    second: Vec<f64>,
    rhs: Vec<f64>,
}

fn reflect(tail: &[f64], tau: f64, c: &mut [f64]) {
    let Some((head, rest)) = c.split_first_mut() else { return };
    let s = -tau * (*head + dot(tail, rest));
    *head += s;
    axpy(s, tail, rest);
}

fn householder(x: &mut [f64]) -> (f64, f64) {
    let Some((alpha, tail)) = x.split_first_mut() else { return (0., 0.) };
    let xnorm = norm(tail);
    if xnorm == 0. {
        return (*alpha, 0.);
    }
    let beta = -alpha.hypot(xnorm).copysign(*alpha);
    let tau = (beta - *alpha) / beta;
    let scale = 1. / (*alpha - beta);
    tail.iter_mut().for_each(|v| *v *= scale);
    (beta, tau)
}

impl Fitter {
    fn solve(&mut self, h: &[&[f64]], w: &[f64], y: &[f64]) -> Vec<f64> {
        const RCOND: f64 = 1e-12;
        let weighted = |out: &mut Vec<f64>, v: &[f64]| {
            out.clear();
            out.extend(w.iter().zip(v).map(|(a, b)| a * b));
        };
        weighted(&mut self.rhs, y);
        weighted(&mut self.first, h[0]);
        if h.len() == 1 {
            let scale = dot(&self.first, &self.first);
            return vec![if scale == 0. { 0. } else { dot(&self.first, &self.rhs) / scale }];
        }
        weighted(&mut self.second, h[1]);
        let (r11, tau) = householder(&mut self.first);
        if tau != 0. {
            reflect(&self.first[1..], tau, &mut self.second);
            reflect(&self.first[1..], tau, &mut self.rhs);
        }
        let r12 = self.second[0];
        let (r22, tau) = householder(&mut self.second[1..]);
        if tau != 0. {
            reflect(&self.second[2..], tau, &mut self.rhs[1..]);
        }
        let (c1, c2) = (self.rhs[0], self.rhs[1]);
        let (ssmin, ssmax, snr, csr, snl, csl) = lasv2(r11, r12, r22);
        let floor = RCOND * ssmax.abs().max(ssmin.abs());
        let t1 = if ssmax.abs() <= floor { 0. } else { (csl * c1 + snl * c2) / ssmax };
        let t2 = if ssmin.abs() <= floor { 0. } else { (csl * c2 - snl * c1) / ssmin };
        vec![csr * t1 - snr * t2, snr * t1 + csr * t2]
    }
}

fn backgrounds(bank: &Mat, y: &[f64], unary: usize) -> Vec<Background> {
    let (rows, n) = bank.shape();
    let mut trimmer = Trimmer::default();
    let center = median(y);
    let centered: Vec<f64> = y.iter().map(|v| v - center).collect();
    let mut trimmed = Vec::new();
    trimmer.trim(&centered, &mut trimmed);

    let mut choices: BTreeSet<Vec<usize>> = BTreeSet::from([vec![0]]);
    let (mut mean, mut energy, mut variance, mut target) = (vec![0.; rows], vec![0.; rows], vec![0.; rows], vec![0.; rows]);
    let mut score = vec![0.; rows];
    let mut gain = vec![0.; rows];
    let mut order = Vec::new();
    let mut lifted = vec![0.; n];
    for pass in 0..2 {
        let mut weight: Vec<f64> = if pass == 0 { vec![1.; n] } else { trimmed.iter().map(|t| t * t).collect() };
        let total = pairwise_sum(&weight);
        weight.iter_mut().for_each(|v| *v /= total);
        let level = dot(&weight, y);
        let response: Vec<f64> = weight.iter().zip(y).map(|(w, v)| w * (v - level)).collect();
        for i in 0..rows {
            let row = bank.row(i);
            mean[i] = dot(row, &weight);
            energy[i] = row.iter().zip(&weight).map(|(b, w)| (b * b) * w).sum::<f64>();
            variance[i] = energy[i] - mean[i] * mean[i];
            target[i] = dot(row, &response);
            score[i] = if variance[i] > 1e-12 * energy[i] { -(target[i].abs() / variance[i].sqrt()) } else { -0. };
        }
        let mut anchors: Vec<usize> = argsort(&score).into_iter().take(8).collect();
        anchors.extend(argsort(&score[..unary.min(rows)]).into_iter().take(5));
        anchors.sort_unstable();
        anchors.dedup();
        anchors.retain(|&i| -score[i] > 0.);
        for &anchor in &anchors {
            for ((l, w), b) in lifted.iter_mut().zip(&weight).zip(bank.row(anchor)) {
                *l = w * b;
            }
            for i in 0..rows {
                let cross = dot(bank.row(i), &lifted) - mean[i] * mean[anchor];
                let slope = cross / variance[anchor];
                let free = variance[i] - cross * slope;
                gain[i] = if free <= 1e-11 * energy[i] { -0. } else { -((target[i] - slope * target[anchor]).abs() / free.sqrt()) };
            }
            choices.insert(vec![anchor]);
            choices.insert(vec![0, anchor]);
            let mut partners: Vec<usize> = argpartition_head(&gain, 3, &mut order).to_vec();
            partners.extend_from_slice(argpartition_head(&gain[..unary.min(rows)], 2, &mut order));
            for j in partners {
                if j != anchor && j != 0 {
                    choices.insert(vec![anchor.min(j), anchor.max(j)]);
                }
            }
        }
    }

    let mut fitter = Fitter::default();
    let (mut w, mut residual, mut fitted) = (Vec::new(), vec![0.; n], vec![0.; n]);
    let mut scored: Vec<(f64, Background)> = Vec::with_capacity(choices.len());
    for ids in choices {
        let h: Vec<&[f64]> = ids.iter().map(|&i| bank.row(i)).collect();
        w.clone_from(&trimmed);
        let mut beta = Vec::new();
        for _ in 0..3 {
            beta = fitter.solve(&h, &w, y);
            combine(h.iter().copied(), &beta, &mut fitted);
            residual.iter_mut().zip(y).zip(&fitted).for_each(|((r, v), f)| *r = v - f);
            trimmer.trim(&residual, &mut w);
        }
        let weighted: Vec<f64> = w.iter().zip(&residual).map(|(a, b)| a * b).collect();
        let complexity = ids.len() as f64 + 0.25 * ids.iter().filter(|&&i| i >= unary).count() as f64;
        scored.push((norm(&weighted) * (1. + 0.05 * complexity), Background { ids, beta }));
    }
    scored.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut left = [0usize, 4, 8];
    let mut out = Vec::with_capacity(13);
    for (_, background) in scored {
        let slot = &mut left[background.ids.len()];
        if *slot > 0 {
            *slot -= 1;
            out.push(background);
        }
    }
    out.push(Background { ids: Vec::new(), beta: Vec::new() });
    out
}

fn comb(n: usize, k: usize) -> usize {
    (0..k).fold(1, |c, i| c * (n - i) / (i + 1))
}

pub(crate) fn plans(bank: &Mat, target: &[f64], unary: usize, d: usize) -> Vec<Plan> {
    let cubic = comb(d + 3, 3);
    let mut out = Vec::new();
    for (rank, Background { ids, beta }) in backgrounds(bank, target, unary).into_iter().enumerate() {
        let width = cubic.min(target.len().saturating_sub(10) / (1 + ids.len()));
        if width < 1 + d {
            continue;
        }
        let second = rank == 0 && comb(d + 2, 2) + d < width && width < cubic;
        if second {
            out.push(Plan { ids: ids.clone(), beta: beta.clone(), width, window: 0, best: true });
            out.push(Plan { ids, beta, width, window: 1, best: false });
        } else {
            out.push(Plan { ids, beta, width, window: 0, best: rank == 0 });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use eqfind_core::linalg::lstsq;

    #[test]
    fn trimming_keeps_the_bulk_and_damps_the_tail() {
        let mut out = Vec::new();
        Trimmer::default().trim(&[1., -1., 1., 1., -1., 8.], &mut out);
        assert_eq!(out, [1., 1., 1., 1., 1., 0.25]);
        Trimmer::default().trim(&[0.; 6], &mut out);
        assert_eq!(out, [1.; 6]);
    }

    #[test]
    fn small_fits_match_the_general_solver() {
        let n = 40;
        let wave = |k: f64| -> Vec<f64> { (0..n).map(|t| (k * t as f64 * 0.21 + k).sin()).collect() };
        let (a, b, y, w) = (wave(1.), wave(1.7), wave(2.9), wave(0.3).iter().map(|v| 1. + 0.5 * v).collect::<Vec<_>>());
        let nearly: Vec<f64> = a.iter().zip(&b).map(|(p, q)| p + 1e-13 * q).collect();
        let mut fitter = Fitter::default();
        for columns in [vec![&a[..]], vec![&a[..], &b[..]], vec![&a[..], &a[..]], vec![&a[..], &nearly[..]]] {
            let design = Mat::from_fn(n, columns.len(), |t, j| w[t] * columns[j][t]);
            let rhs: Vec<f64> = w.iter().zip(&y).map(|(p, q)| p * q).collect();
            let expected = lstsq(&design, &rhs, Some(1e-12)).unwrap().x;
            let got = fitter.solve(&columns, &w, &y);
            for (p, q) in got.iter().zip(&expected) {
                assert!((p - q).abs() < 1e-12 * (1. + q.abs()), "{got:?} {expected:?}");
            }
        }
        let zero = vec![0.; n];
        assert_eq!(fitter.solve(&[&zero], &w, &y), [0.]);
        assert_eq!(fitter.solve(&[&zero, &zero], &w, &y), [0., 0.]);
    }

    #[test]
    fn plans_follow_the_basis_that_fits() {
        assert_eq!((comb(10, 3), comb(4, 2), comb(3, 3), comb(5, 0)), (120, 6, 1, 1));
    }
}
