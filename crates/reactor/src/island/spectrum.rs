use eqfind_evolve::{Data, Model, NODES, Op, PARAMS, Tree};

use super::Bank;
use crate::population::Population;
use crate::support::{dot_fused, valid};

pub(super) const LANES: usize = 4;
type Phase = [[f64; LANES]; 2];

// Rotate all rows by the same frequency increment. Reductions have four
// independent lanes; zero-padding contributes nothing, including to cos.
fn peak(rotations: &[Phase], phase: &mut [Phase], response: &[f64], n: f64, mut best: f64) -> Option<(f64, usize, f64, f64)> {
    phase.fill([[0.0; LANES], [1.0; LANES]]);
    let mut peak = None;
    for i in 1..=64 {
        let mut sums = [[0.0; LANES]; 6];
        for (([sin, cos], [ds, dc]), y) in phase.iter_mut().zip(rotations).zip(response.as_chunks::<LANES>().0) {
            for j in 0..LANES {
                let s = sin[j] * dc[j] + cos[j] * ds[j];
                let c = cos[j] * dc[j] - sin[j] * ds[j];
                sin[j] = s;
                cos[j] = c;
                sums[0][j] += s;
                sums[1][j] += c;
                sums[2][j] += s * s;
                sums[3][j] += s * c;
                sums[4][j] += s * y[j];
                sums[5][j] += c * y[j];
            }
        }
        // Fit amplitude and phase together after projecting out the intercept.
        let [s, c, ss, sc, sy, cy] = sums.map(|v| v.into_iter().sum::<f64>());
        let cc = n - ss - c * c / n;
        let ss = ss - s * s / n;
        let sc = sc - s * c / n;
        let det = ss * cc - sc * sc;
        let a = sy * cc - cy * sc;
        let b = cy * ss - sy * sc;
        let dot = a * sy + b * cy;
        if det > 1e-8 && dot > best * det {
            best = dot / det;
            peak = Some((best, i, a / det, b / det));
        }
    }
    peak
}

fn initialize(rotations: &mut [Phase], values: impl Iterator<Item = f64>, step: f64) {
    for (i, v) in values.enumerate() {
        let (s, c) = (v * step).sin_cos();
        rotations[i / LANES][0][i % LANES] = s;
        rotations[i / LANES][1][i % LANES] = c;
    }
}

// Profile a branch after projecting out earlier terms. Center the phase
// before applying the rate, so that a large input offset doesn't couple
// the frequency and phase derivatives. The response is zero-padded.
pub(super) fn profile(tree: &Tree, centered: &[f64], mean: f64, response: &[f64], floor: f64) -> Option<Tree> {
    if tree.len() + 3 > NODES || tree.params() + 2 > PARAMS {
        return None;
    }
    let (lo, hi) = centered.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    let step = 2.1 / (hi - lo);
    let blocks = centered.len().div_ceil(LANES);
    let mut scratch = vec![[[0.0; LANES]; 2]; 2 * blocks];
    let (rotations, phase) = scratch.split_at_mut(blocks);
    initialize(rotations, centered.iter().copied(), step);
    let (_, i, a, b) = peak(rotations, phase, response, centered.len() as f64, floor)?;
    let rate = i as f64 * step;
    Some(tree.unary(Op::Shift, b.atan2(a) / rate - mean).unary(Op::Gain, rate).unary(Op::Sin, 1.0))
}

pub(super) fn seed(data: &mut Data, bank: &Bank, pop: &mut Population) {
    let n = data.rows();
    let blocks = n.div_ceil(LANES);
    let mut phase = vec![[[0.0; LANES]; 2]; blocks];
    let mut response = vec![0.0; blocks * LANES];
    response[..n].copy_from_slice(data.target());
    let mut basis = Vec::new();
    let mut rotations = Vec::new();
    for (i, atom) in bank.atoms.iter().enumerate() {
        let t = &atom.tree;
        if t.len() > 4 || (t.len() > 2 && !t.genes()[t.len() - 1].op.is_binary()) {
            continue;
        }
        if t.genes().iter().any(|g| matches!(g.op, Op::Abs | Op::Tanh)) {
            continue;
        }
        let (lo, hi) = bank.values(i).fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| (lo.min(v), hi.max(v)));
        // About three samples per additional cycle across the input span.
        let step = 2.1 / (hi - lo);
        if !step.is_finite() || !(step > 0.0) {
            continue;
        }
        let start = rotations.len();
        rotations.resize(start + blocks, [[0.0; LANES]; 2]);
        initialize(&mut rotations[start..], bank.values(i), step);
        basis.push((t, step));
    }

    let mut peaks: Vec<(f64, Tree)> = Vec::new();
    let mut scan = |data: &mut Data, pop: &mut Population, parent: Option<&Model>| {
        if let Some(m) = parent {
            data.eval(&m.tree);
            for ((r, &z), &y) in response.iter_mut().zip(data.value(m.tree.len() - 1)).zip(data.target()) {
                *r = (-m.fit.gain).mul_add(z, y - m.fit.bias);
            }
        }
        let floor = dot_fused(&response, &response) * 0.10;
        peaks.clear();
        for (&(t, step), rotation) in basis.iter().zip(rotations.chunks_exact(blocks)) {
            let Some((score, i, a, b)) = peak(rotation, &mut phase, &response, n as f64, floor) else { continue };
            let wave = t.unary(Op::Gain, i as f64 * step).unary(Op::Shift, b.atan2(a)).unary(Op::Sin, 1.0);
            let tree = parent.map_or(wave, |m| m.tree.binary(&wave, Op::Add, a.hypot(b) / m.fit.gain));
            if valid(&tree) {
                peaks.push((score, tree));
            }
        }
        peaks.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        for &(_, tree) in peaks.iter().take(6) {
            let mut model = Model::new(tree);
            data.refine(&mut model, 12);
            pop.offer(&model.tree, model.fit);
        }
    };
    scan(data, pop, None);
    if let Some(m) = pop.frontier(6).iter().rev().find(|m| m.tree.len() <= 6 && m.fit.loss < 0.7) {
        scan(data, pop, Some(m));
    }
}
