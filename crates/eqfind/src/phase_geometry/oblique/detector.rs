use super::{Atom, Channel, Expr, Map, Mat, Model, Rate, Wave, axpy, dot, max_abs, warp};
use eqfind_core::linalg::qr;

const BINS: usize = 24;
const SIZE: usize = 2 * BINS + 1;

struct Lane<'a> {
    axis: &'a Channel,
    step: f64,
    rotations: Mat,
}

impl<'a> Lane<'a> {
    fn new(axis: &'a Channel) -> Self {
        let step = 1.2 / max_abs(&axis.t);
        let mut rotations = Mat::zeros(axis.t.len(), SIZE);
        for (i, &v) in axis.t.iter().enumerate() {
            let (s, c) = (v * step).sin_cos();
            let row = rotations.row_mut(i);
            let (mut a, mut b) = (1., 0.);
            row[0] = 1.;
            for pair in row[1..].as_chunks_mut::<2>().0 {
                (a, b) = (a * c - b * s, a * s + b * c);
                pair[0] = a;
                pair[1] = b;
            }
        }
        Self { axis, step, rotations }
    }
}

#[derive(Clone, Copy, Default)]
struct Vote {
    total: f64,
    peak: f64,
    load: usize,
}

impl Vote {
    fn add(&mut self, k: usize, power: f64) {
        self.total += power;
        if power > self.peak {
            self.load = k;
            self.peak = power;
        }
    }
}

struct Peak {
    score: f64,
    bins: [i32; 6],
    load: usize,
}

impl Peak {
    fn overlaps(&self, b: &Peak) -> bool {
        let radius = if self.load != 0 && self.load == b.load { 4.493409 } else { std::f64::consts::PI };
        [-1, 1].into_iter().any(|sign| {
            let distance: i32 = self.bins.iter().zip(b.bins).map(|(&x, y)| (x - sign * y).pow(2)).sum();
            (distance as f64) * 1.2 * 1.2 <= radius * radius
        })
    }
}

fn weights(x: &Mat, y: &[f64]) -> Option<(Mat, f64)> {
    let (n, d) = x.shape();
    let basis = Mat::from_fn(n, d + 1, |i, j| if j == 0 { 1. } else { x[(i, j - 1)] });
    let q = qr(&basis).0.t();
    let mut residual = y.to_vec();
    for r in q.row_iter() {
        axpy(-dot(y, r), r, &mut residual);
    }
    let energy = dot(&residual, &residual);
    let mass = residual.iter().map(|t| t.abs()).sum::<f64>();
    if !(energy.is_normal() && mass * mass > 0.42 * n as f64 * energy) {
        return None;
    }
    let mut weights = q;
    for r in weights.as_mut_slice().chunks_exact_mut(n) {
        for (a, b) in r.iter_mut().zip(&residual) {
            *a *= b;
        }
    }
    Some((weights, energy))
}

fn peaks(weights: Mat, energy: f64, lanes: &[Lane<'_>]) -> Vec<Peak> {
    let n = weights.cols();
    let d = lanes.len();
    let diagonal = dot(weights.as_slice(), weights.as_slice());
    let mut scores = vec![vec![Vote::default(); SIZE * (BINS + 1)]; d - 1];
    let mut weighted = Mat::zeros(n, SIZE);
    let mut list = Vec::new();
    for i in 0..d - 1 {
        let scores = &mut scores[..d - i - 1];
        for votes in &mut *scores {
            votes.fill(Vote::default());
        }
        for (load, q) in weights.row_iter().enumerate() {
            for (k, (&w, row)) in q.iter().zip(lanes[i].rotations.row_iter()).enumerate() {
                for (dst, x) in weighted.row_mut(k).iter_mut().zip(row) {
                    *dst = w * x;
                }
            }
            for (j, votes) in (i + 1..d).zip(&mut *scores) {
                let a = weighted.t_matmul(&lanes[j].rotations);
                for p in 1..=BINS {
                    let (c, s) = (a.row(2 * p - 1), a.row(2 * p));
                    let row = &mut votes[p * SIZE..(p + 1) * SIZE];
                    row[0].add(load, c[0] * c[0] + s[0] * s[0]);
                    votes[2 * p - 1].add(load, a[(0, 2 * p - 1)].powi(2) + a[(0, 2 * p)].powi(2));
                    for k in 1..=BINS {
                        let (cc, cs, sc, ss) = (c[2 * k - 1], c[2 * k], s[2 * k - 1], s[2 * k]);
                        votes[p * SIZE + 2 * k - 1].add(load, (cc - ss).powi(2) + (sc + cs).powi(2));
                        votes[p * SIZE + 2 * k].add(load, (cc + ss).powi(2) + (sc - cs).powi(2));
                    }
                }
            }
        }
        for (j, votes) in (i + 1..d).zip(scores) {
            for (k, v) in votes.iter().enumerate() {
                let score = (v.total - diagonal) / energy;
                if score < 0.055 {
                    continue;
                }
                let mut bins = [0; 6];
                bins[i] = (k / SIZE) as i32;
                let t = (k % SIZE) as i32;
                bins[j] = if t % 2 == 0 { -t / 2 } else { (t + 1) / 2 };
                if bins[i].abs().max(bins[j].abs()) >= 3 {
                    list.push(Peak { score, bins, load: v.load });
                }
            }
        }
    }
    list.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
    let mut keep = Vec::new();
    for p in list {
        if !keep.iter().any(|v| p.overlaps(v)) {
            keep.push(p);
            if keep.len() == 3 {
                break;
            }
        }
    }
    keep
}

pub(super) fn recover(x: &Mat, y: &[f64], axes: &[Channel]) -> Option<Expr> {
    if y.len() < 192 {
        return None;
    }
    let (weights, energy) = weights(x, y)?;
    let lanes: Vec<_> = axes.iter().filter(|a| matches!(a.map, Map::Power(Atom::Axis(_)))).map(Lane::new).collect();
    if lanes.len() != x.cols() {
        return None;
    }
    let peaks = peaks(weights, energy, &lanes);
    if peaks.len() < 2 || peaks[0].score + peaks[1].score < 0.17 {
        return None;
    }
    let mut waves = Vec::new();
    for p in &peaks {
        let mut terms = lanes.iter().zip(p.bins).filter(|(_, b)| *b != 0).map(|(lane, k)| Rate { axis: lane.axis, k: lane.step * k as f64 });
        let g = if p.load == 0 { &axes[0] } else { lanes[p.load - 1].axis };
        waves.push(Wave { g, v: terms.next()?, u: terms.next() });
    }
    let rows: Vec<_> = (0..y.len()).collect();
    let mut residual = vec![0.; y.len()];
    let mut model = Model { x, y, waves: Vec::with_capacity(2) };
    for j in 1..waves.len() {
        for i in 0..j {
            if peaks[i].score + peaks[j].score < 0.17 {
                continue;
            }
            model.waves.clear();
            model.waves.extend([waves[i], waves[j]]);
            let Some(beta) = model.refine(&rows, &axes[0]) else { continue };
            let mut row = vec![0.; beta.len()];
            for (i, t) in residual.iter_mut().enumerate() {
                model.design(i, &mut row);
                *t = y[i] - dot(&row, &beta);
            }
            let loss = dot(&residual, &residual);
            if loss < 1e-18 * dot(y, y)
                && let Some(law) = model.emit(&beta)
            {
                return Some(law);
            }
            if let Some(law) = warp::recover(&model, &residual, loss) {
                return Some(law);
            }
        }
    }
    None
}
