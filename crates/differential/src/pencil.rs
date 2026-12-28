use std::cmp::Ordering;
use std::sync::LazyLock;

use eqfind_core::Mat;
use eqfind_core::linalg::{LinAlgError, all_finite, argsort, lstsq, norm, qr, sub};

use crate::flow::{Flow, Word, flow, flow_jet};
use crate::support::{Kernel, gram, least_eigenvalue, product, transposed_product};

#[derive(Debug)]
pub(crate) struct Abort;

impl From<LinAlgError> for Abort {
    fn from(_: LinAlgError) -> Abort {
        Abort
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Start {
    pub loss: f64,
    pub word: Word,
    pub ts: Vec<f64>,
    pub constant: bool,
}

fn order(a: &Start, b: &Start) -> Ordering {
    a.loss
        .partial_cmp(&b.loss)
        .unwrap_or(Ordering::Equal)
        .then_with(|| a.word.cmp(&b.word))
        .then_with(|| a.ts.partial_cmp(&b.ts).unwrap_or(Ordering::Equal))
        .then_with(|| a.constant.cmp(&b.constant))
}

pub(crate) struct Refined {
    pub ts: Vec<f64>,
    pub p: Vec<f64>,
    pub q: Vec<f64>,
}

pub(crate) struct Pencil<'a> {
    v: &'a Mat,
    weights: Vec<f64>,
    w: Mat,
    a: Mat,
    b: Mat,
    gram: Vec<f64>,
    diagonal: Vec<f64>,
    off: Vec<f64>,
}

impl<'a> Pencil<'a> {
    pub fn new(v: &'a Mat) -> Pencil<'a> {
        let (n, m) = v.shape();
        Pencil {
            v,
            weights: Vec::new(),
            w: Mat::zeros(n, m),
            a: Mat::zeros(m, m),
            b: Mat::zeros(n, m),
            gram: vec![0.; m * m],
            diagonal: vec![0.; m],
            off: vec![0.; m],
        }
    }

    fn residual(&mut self, f: &[f64]) -> &Mat {
        if self.weights != f {
            let m = self.v.cols();
            for ((row, source), &f) in self.w.as_mut_slice().chunks_exact_mut(m).zip(self.v.as_slice().chunks_exact(m)).zip(f) {
                for (w, v) in row.iter_mut().zip(source) {
                    *w = f * v;
                }
            }
            transposed_product(self.v, &self.w, &mut self.a);
            product(self.v, &self.a, &mut self.b);
            for (b, w) in self.b.as_mut_slice().iter_mut().zip(self.w.as_slice()) {
                *b = w - *b;
            }
            self.weights.clear();
            self.weights.extend_from_slice(f);
        }
        &self.b
    }

    pub fn score(&mut self, f: &[f64]) -> f64 {
        if !all_finite(f) {
            return f64::INFINITY;
        }
        self.residual(f);
        gram(&self.b, &mut self.gram);
        least_eigenvalue(&mut self.gram, self.v.cols(), &mut self.diagonal, &mut self.off).max(0.).sqrt()
    }

    fn constant_residual(&self, f: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let w: Vec<f64> = f.iter().zip(self.v.col_iter(0)).map(|(f, v)| f * v).collect();
        let a = self.v.tmatvec(&w);
        let b = sub(&w, &self.v.matvec(&a));
        (b, a)
    }

    pub fn rational(&mut self, f: &[f64]) -> Result<bool, Abort> {
        Ok(Kernel::new(self.residual(f))?.least < 2e-14)
    }

    fn project_jet(&self, factors: Option<&Kernel>, q_values: &[f64], jets: &mut [Vec<f64>]) {
        for jet in jets {
            for (j, q) in jet.iter_mut().zip(q_values) {
                *j *= q;
            }
            let back = self.v.matvec(&self.v.tmatvec(jet));
            for (j, b) in jet.iter_mut().zip(&back) {
                *j -= b;
            }
            if let Some(factors) = factors {
                factors.remove_others(jet);
            }
        }
    }

    pub fn refine(&mut self, z: &[f64], word: Word, initial: &[f64], constant: bool) -> Result<Option<Refined>, Abort> {
        let m = self.v.cols();
        let mut ts = initial.to_vec();
        let mut last = f64::INFINITY;
        for _ in 0..14 {
            let mut jet = flow_jet(z, word, &ts);
            if !all_finite(&jet.f) || !jet.tangent.iter().all(|column| all_finite(column)) {
                return Ok(None);
            }
            let done = |err: f64| err < 5e-15 || (err < 2e-12 && err >= last * 0.95);
            let (err, target);
            if constant {
                let (b, a) = self.constant_residual(&jet.f);
                err = norm(&b);
                if done(err) {
                    let mut p: Vec<f64> = a.iter().map(|a| jet.scale * a).collect();
                    p[0] += jet.offset;
                    let mut q = vec![0.; m];
                    q[0] = 1.;
                    return Ok(Some(Refined { ts, p, q }));
                }
                self.project_jet(None, &self.v.col(0), &mut jet.tangent);
                target = b.iter().map(|b| -b).collect::<Vec<f64>>();
            } else {
                let factors = Kernel::new(self.residual(&jet.f))?;
                err = factors.least;
                let q = &factors.right;
                if done(err) {
                    let p = self.a.matvec(q).iter().zip(q).map(|(aq, q)| jet.scale * aq + jet.offset * q).collect();
                    return Ok(Some(Refined { ts, p, q: factors.right }));
                }
                self.project_jet(Some(&factors), &self.v.matvec(q), &mut jet.tangent);
                target = factors.last_left().iter().map(|u| -u * err).collect();
            }
            if err > last * 1.01 {
                return Ok(None);
            }
            last = err;
            let mut delta = lstsq(&Mat::from_cols(&jet.tangent), &target, Some(1e-10))?.x;
            if !all_finite(&delta) {
                return Ok(None);
            }
            let ratio = delta.iter().zip(&ts).map(|(d, t)| d.abs() / (0.25 + 0.75 * t.abs())).fold(f64::NEG_INFINITY, f64::max);
            if ratio > 1. {
                delta.iter_mut().for_each(|d| *d /= ratio);
            }
            if err > 2e-12 && delta.iter().fold(0f64, |m, d| m.max(d.abs())) < 1e-12 {
                return Ok(None);
            }
            let mut accepted = false;
            for _ in 0..4 {
                let trial: Vec<f64> = ts.iter().zip(&delta).map(|(t, d)| t + d).collect();
                if trial.iter().all(|t| t.abs() >= 1e-4 && t.abs() < 15.) {
                    let f = flow(z, word, &trial);
                    let loss = if constant { norm(&self.constant_residual(&f).0) } else { self.score(&f) };
                    if loss < err || err < 1e-7 {
                        ts = trial;
                        accepted = true;
                        break;
                    }
                }
                delta.iter_mut().for_each(|d| *d *= 0.5);
            }
            if !accepted {
                return Ok(None);
            }
        }
        Ok(None)
    }

    pub fn single(&mut self, z: &[f64], allow_constant: bool) -> Vec<Start> {
        const GRID: [f64; 9] = [0.22, 0.62, 1.15, 1.8, 2.7, 4.1, 6.4, 10.0, 14.0];
        let mut starts = Vec::new();
        let mut fixed = Vec::new();
        for (last, sign) in [(Flow::E, 1.), (Flow::L, 1.), (Flow::L, -1.)] {
            let word = Word::single(last);
            let mut samples: Vec<(f64, f64)> = Vec::with_capacity(GRID.len());
            let mut direct: Vec<(f64, f64)> = Vec::new();
            for t in GRID {
                let t = sign * t;
                let f = flow(z, word, &[t]);
                if all_finite(&f) {
                    samples.push((self.score(&f), t));
                    if allow_constant && last == Flow::L {
                        direct.push((norm(&self.b.col(0)), t));
                    }
                }
            }
            let best = direct.iter().min_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
            if let Some(&(loss, t)) = best
                && loss < 0.18
            {
                fixed.push(Start { loss, word, ts: vec![t], constant: true });
            }
            for (i, &(loss, t)) in samples.iter().enumerate() {
                if (i == 0 || loss <= samples[i - 1].0) && (i == samples.len() - 1 || loss <= samples[i + 1].0) {
                    starts.push(Start { loss, word, ts: vec![t], constant: false });
                }
            }
        }
        fixed.sort_by(order);
        starts.sort_by(order);
        starts.truncate(4);
        fixed.append(&mut starts);
        fixed
    }

    pub fn mixed(&mut self, z: &[f64], h: f64, g: f64) -> Vec<Start> {
        let shots = &*SHOTS;
        let mut starts = Vec::new();
        let mut second = Vec::with_capacity(shots.grid.len());
        let mut mismatch = Vec::with_capacity(shots.grid.len());
        for (first, jets) in [Flow::L, Flow::E, Flow::M].into_iter().zip(&shots.jets) {
            for sign in [0., 1., -1.] {
                if first == Flow::M && sign < 0. {
                    continue;
                }
                let word = Word::pair(first, if sign == 0. { Flow::E } else { Flow::L });
                second.clear();
                mismatch.clear();
                for &[value, slope, bend, k, dk] in jets {
                    let d = h - k;
                    let (u, b) = if sign == 0. {
                        (0., (-d).sqrt() / slope)
                    } else {
                        let u = sign * d.sqrt();
                        (u, (u / (slope - u * value)).atanh())
                    };
                    let miss = (g - dk - 2. * (bend - u) * d).abs();
                    mismatch.push(if b.abs() > 0.001 && b.abs() < 12. { miss } else { f64::INFINITY });
                    second.push(b);
                }
                let count = mismatch.len();
                let minima: Vec<usize> = (0..count)
                    .filter(|&i| (i == 0 || mismatch[i] <= mismatch[i - 1]) && (i == count - 1 || mismatch[i] <= mismatch[i + 1]) && mismatch[i].is_finite())
                    .collect();
                let depths: Vec<f64> = minima.iter().map(|&i| mismatch[i]).collect();
                for &k in argsort(&depths).iter().take(2) {
                    let ts = vec![shots.grid[minima[k]], second[minima[k]]];
                    let loss = self.score(&flow(z, word, &ts));
                    starts.push(Start { loss, word, ts, constant: false });
                }
            }
        }
        starts.sort_by(order);
        starts.truncate(6);
        starts
    }
}

struct Shots {
    grid: Vec<f64>,
    jets: [Vec<[f64; 5]>; 3],
}

static SHOTS: LazyLock<Shots> = LazyLock::new(|| {
    let (start, stop, step) = (-4.995f64, 5f64, 0.01f64);
    let count = ((stop - start) / step).ceil() as usize;
    let delta = (start + step) - start;
    let grid: Vec<f64> = (0..count).map(|i| start + i as f64 * delta).collect();
    let jets = |first: Flow| -> Vec<[f64; 5]> {
        grid.iter()
            .map(|&a| {
                let t = a.tanh();
                match first {
                    Flow::L => [a.cosh().ln() / a, t / a, -t, t * t, -2. * t.powf(3.)],
                    Flow::E => [-(a / 2.).tanh(), a / a.sinh(), a, -a * a, 0.],
                    Flow::M => [t, 1. - t * t, -2. * t, 0., 0.],
                }
            })
            .collect()
    };
    let jets = [jets(Flow::L), jets(Flow::E), jets(Flow::M)];
    Shots { grid, jets }
});

pub(crate) fn curvature(v: &Mat, z: &[f64]) -> Result<Option<(f64, f64)>, Abort> {
    let m = v.cols();
    let need = 48.max(4 * m);
    let mut radius = 1.;
    let mut interior = None;
    if need < z.len() {
        let mut sizes: Vec<f64> = z.iter().map(|z| z.abs()).collect();
        sizes.sort_by(f64::total_cmp);
        radius = if sizes[need - 1] > 0.42 { sizes[need - 1] } else { 0.42 };
        if radius < 1. {
            let rows: Vec<usize> = (0..z.len()).filter(|&i| z[i].abs() <= radius).collect();
            let (basis, r) = qr(&v.select_rows(&rows));
            if (0..m).map(|i| r[(i, i)].abs()).fold(f64::INFINITY, f64::min) < 1e-10 {
                return Ok(None);
            }
            interior = Some((basis, rows.iter().map(|&i| z[i] / radius).collect::<Vec<f64>>()));
        }
    }
    let (v, z) = match &interior {
        Some((basis, scaled)) => (basis, scaled.as_slice()),
        None => (v, z),
    };
    let mut pencil = Pencil::new(v);
    let powers = Mat::from_fn(z.len(), 7, |i, k| z[i].powf((k + 3) as f64));
    let mut coeff = [0.; 7];
    let mut initial = 0.;
    for step in 0..2 {
        let f: Vec<f64> = z.iter().zip(powers.matvec(&coeff)).map(|(z, bend)| z + bend).collect();
        let factors = Kernel::new(pencil.residual(&f))?;
        let least = factors.least;
        if step == 0 {
            initial = least;
        } else if least > 0.48 * initial {
            return Ok(None);
        }
        let mut jets = powers.columns();
        pencil.project_jet(Some(&factors), &v.matvec(&factors.right), &mut jets);
        let target: Vec<f64> = factors.last_left().iter().map(|u| -u * least).collect();
        let delta = lstsq(&Mat::from_cols(&jets), &target, Some(1e-10))?.x;
        for (c, d) in coeff.iter_mut().zip(&delta) {
            *c += d;
        }
    }
    let (h, g) = (12. * coeff[0] / radius.powf(2.), 48. * coeff[1] / radius.powf(3.));
    Ok((h.abs() < 20. && g.abs() < 100.).then_some((h, g)))
}
