use std::collections::VecDeque;

use crate::data::{Data, Fit, Model, Sums, std_max, whole_blocks};
use crate::simd::{F2, M2};
use crate::tree::{NODES, Op, PARAMS, Tree};

pub(crate) const LANES: usize = 4;

pub(crate) struct Refinement {
    model: Model,
    left: usize,
    ix: [usize; PARAMS],
    p: usize,
    active: [bool; NODES],
    normal: [[f64; PARAMS + 1]; PARAMS],
    scale: [f64; PARAMS],
    damping: f64,
    rebuild: bool,
    trial: Tree,
    stage: Stage,
    gate: Option<f64>,
    rejected: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    Fit,
    Trial,
    Done,
}

impl Refinement {
    pub(crate) fn start(data: &mut Data, model: Model, iterations: usize, gate: Option<f64>) -> Self {
        data.eval(&model.tree);
        Self {
            model,
            left: iterations,
            ix: [0; PARAMS],
            p: 0,
            active: [false; NODES],
            normal: [[0.0; PARAMS + 1]; PARAMS],
            scale: [0.0; PARAMS],
            damping: 1e-3,
            rebuild: true,
            trial: model.tree,
            stage: Stage::Fit,
            gate,
            rejected: false,
        }
    }

    pub(crate) fn pending(&self) -> Option<Sums> {
        match self.stage {
            Stage::Fit => Some(Sums::Blocked),
            Stage::Trial => Some(Sums::Fused),
            Stage::Done => None,
        }
    }

    pub(crate) fn root(&self) -> usize {
        self.model.tree.len() - 1
    }

    pub(crate) fn outcome(&self) -> Option<Model> {
        (!self.rejected).then_some(self.model)
    }

    pub(crate) fn resume(&mut self, data: &mut Data, fit: Fit) {
        match self.stage {
            Stage::Fit => {
                self.model.fit = fit;
                if let Some(limit) = self.gate {
                    self.rejected = fit.loss > limit;
                    if self.rejected || !(fit.loss > 1e-24) {
                        self.stage = Stage::Done;
                        return;
                    }
                }
                let tree = &self.model.tree;
                if tree.params() == 0 || !(fit.loss < 1.0) {
                    self.stage = Stage::Done;
                    return;
                }
                assert!(tree.params() <= PARAMS, "too many fitted constants");
                for (j, gene) in tree.genes().iter().enumerate() {
                    if gene.op.is_parameter() {
                        self.ix[self.p] = j;
                        self.p += 1;
                    }
                    self.active[j] = self.p != 0 && j - self.ix[self.p - 1] < gene.span as usize;
                }
            }
            Stage::Trial => {
                self.left -= 1;
                self.rebuild = fit.loss < self.model.fit.loss;
                if self.rebuild {
                    let previous = self.model.fit.loss;
                    self.model.tree = self.trial;
                    self.model.fit = fit;
                    if fit.loss > previous * (1.0 - 1e-10) {
                        self.stage = Stage::Done;
                        return;
                    }
                    self.damping = std_max(1e-12, self.damping * 0.2);
                } else {
                    self.damping *= 8.0;
                    if self.damping > 1e7 {
                        self.stage = Stage::Done;
                        return;
                    }
                }
            }
            Stage::Done => return,
        }
        self.stage = if self.step(data) { Stage::Trial } else { Stage::Done };
    }

    fn step(&mut self, data: &mut Data) -> bool {
        let p = self.p;
        if self.left == 0 || !(self.model.fit.loss > 1e-30) {
            return false;
        }
        if self.rebuild {
            data.backprop(&self.model.tree, &self.active);
            if !data.normal_equations(&self.model, &self.ix[..p], &mut self.normal, &mut self.scale) {
                return false;
            }
        }
        match p {
            1 => self.solve::<1>(),
            2 => self.solve::<2>(),
            3 => self.solve::<3>(),
            4 => self.solve::<4>(),
            5 => self.solve::<5>(),
            6 => self.solve::<6>(),
            _ => self.solve::<7>(),
        }
        data.evaluate(&self.trial, false);
        true
    }

    fn solve<const P: usize>(&mut self) {
        let mut h = self.normal;
        let mut step = [0.0; P];
        for c in 0..P {
            h[c][c] += self.damping;
            for a in 0..c {
                let k = h[c][a] / h[a][a];
                for b in a + 1..=P {
                    h[c][b] = (-k).mul_add(h[a][b], h[c][b]);
                }
            }
        }
        for c in (0..P).rev() {
            let mut s = h[c][P];
            for a in c + 1..P {
                s = (-h[c][a]).mul_add(step[a], s);
            }
            step[c] = s / h[c][c];
            let j = self.ix[c];
            *self.trial.constant_mut(j) = step[c].mul_add(self.scale[c], self.model.tree.genes()[j].k);
        }
    }
}

pub(crate) struct Job<T> {
    pub(crate) tag: T,
    pub(crate) model: Model,
    pub(crate) iterations: usize,
    pub(crate) gate: Option<f64>,
}

pub(crate) fn refine_jobs<T>(lanes: &mut [&mut Data], queue: &mut VecDeque<Job<T>>, done: impl FnMut(T, Option<Model>, &mut VecDeque<Job<T>>)) {
    drive(lanes, queue, VecDeque::pop_front, done);
}

fn drive<T, Q>(lanes: &mut [&mut Data], queue: &mut Q, mut next: impl FnMut(&mut Q) -> Option<Job<T>>, mut done: impl FnMut(T, Option<Model>, &mut Q)) {
    assert!((1..=LANES).contains(&lanes.len()), "one to four workspaces");
    let mut runs: [Option<(Refinement, T)>; LANES] = [const { None }; LANES];
    loop {
        for (run, data) in runs.iter_mut().zip(lanes.iter_mut()) {
            if run.is_none()
                && let Some(job) = next(queue)
            {
                let start = Refinement::start(data, job.model, job.iterations, job.gate);
                *run = Some((start, job.tag));
            }
        }
        let busy = runs.iter().flatten().count();
        if busy == 0 {
            return;
        }
        let mut fits = [Fit::default(); LANES];
        if busy == 1 {
            for ((run, data), fit) in runs.iter().zip(lanes.iter()).zip(&mut fits) {
                if let Some((run, _)) = run
                    && let Some(sums) = run.pending()
                {
                    *fit = data.fit(data.value(run.root()), sums);
                }
            }
        } else {
            let filler = runs.iter().position(Option::is_some).unwrap_or(0);
            let lane = |k: usize| if runs[k].is_some() { k } else { filler };
            let column = |k: usize| {
                let k = lane(k);
                let root = runs[k].as_ref().map_or(0, |(run, _)| run.root());
                lanes[k].value(root)
            };
            let sums = |k: usize| {
                let run = runs[lane(k)].as_ref();
                run.and_then(|(run, _)| run.pending()).unwrap_or(Sums::Fused)
            };
            let columns = [column(0), column(1), column(2), column(3)];
            let sums = [sums(0), sums(1), sums(2), sums(3)];
            fits = fit_lanes(lanes[0].target(), lanes[0].target_square(), columns, sums);
        }
        for ((slot, data), fit) in runs.iter_mut().zip(lanes.iter_mut()).zip(fits) {
            let Some((run, _)) = slot else {
                continue;
            };
            run.resume(data, fit);
            if run.pending().is_none()
                && let Some((run, tag)) = slot.take()
            {
                done(tag, run.outcome(), queue);
            }
        }
    }
}

pub fn refine_together(lanes: &mut [&mut Data], models: &mut [(&mut Model, usize)]) {
    if models.is_empty() {
        return;
    }
    let mut jobs = models.iter_mut().map(|(model, iterations)| Job { model: **model, tag: &mut **model, iterations: *iterations, gate: None });
    drive(lanes, &mut jobs, Iterator::next, |model, outcome, _| {
        if let Some(refined) = outcome {
            *model = refined;
        }
    });
}

pub(crate) fn prune(lanes: &mut [&mut Data], model: &mut Model) {
    for _ in 0..4 {
        let t = model.tree;
        let genes = t.genes();
        let limit = std_max(1e-14, model.fit.loss * 1.1);
        let mut queue = VecDeque::new();
        let mut attempt = |tree: Tree| {
            if !tree.is_empty() {
                queue.push_back(Job { tag: queue.len(), model: Model::new(tree), iterations: 8, gate: Some(limit) });
            }
        };
        for j in 1..genes.len() {
            let op = genes[j].op;
            if op == Op::Var {
                continue;
            }
            attempt(t.replace(j, &t.branch(j - 1)));
            if op.is_binary() {
                let left = j - 1 - genes[j - 1].span as usize;
                attempt(t.replace(j, &t.branch(left)));
            }
            if (op == Op::Sin || op == Op::Cos) && genes[j - 1].op == Op::Shift {
                let swapped = if op == Op::Sin { Op::Cos } else { Op::Sin };
                attempt(t.replace(j, &t.branch(j - 2).unary(swapped, 1.0)));
            }
        }
        let mut candidates = vec![None; queue.len()];
        refine_jobs(lanes, &mut queue, |tag, outcome, _| candidates[tag] = outcome);
        let mut best = *model;
        for candidate in candidates.into_iter().flatten() {
            if candidate.rank(0.01) < best.rank(0.01) {
                best = candidate;
            }
        }
        if best.tree.len() == t.len() {
            break;
        }
        *model = best;
    }
}

pub(crate) fn fit_lanes(y: &[f64], yy: f64, z: [&[f64]; LANES], sums: [Sums; LANES]) -> [Fit; LANES] {
    let m = y.len();
    let rows = m as f64;
    let [z0, z1, z2, z3] = z.map(|z| &z[..m]);
    let lanes = || {
        let rows = z0.iter().zip(z1).zip(z2).zip(z3);
        rows.map(|(((&a, &b), &c), &d)| [F2::load(&[a, b]), F2::load(&[c, d])])
    };

    let mut total = [F2::zero(); 2];
    for z in lanes() {
        for k in 0..2 {
            total[k] = total[k] + z[k];
        }
    }
    let mean = total.map(|total| total / F2::splat(rows));

    let blocked = sums.map(|sums| sums == Sums::Blocked);
    let head = if blocked.contains(&true) { whole_blocks(m, 4) } else { 0 };
    let mixed = head != 0 && blocked.contains(&false);
    let (mut ss, mut dot) = ([F2::zero(); 2], [F2::zero(); 2]);
    let (mut square, mut product) = ([F2::zero(); 2], [F2::zero(); 2]);
    for (z, &y) in lanes().zip(y).take(head) {
        let y = F2::splat(y);
        for k in 0..2 {
            let u = z[k] - mean[k];
            ss[k] = ss[k] + u * u;
            dot[k] = dot[k] + u * y;
            if mixed {
                square[k] = u.mul_add(u, square[k]);
                product[k] = u.mul_add(y, product[k]);
            }
        }
    }
    if mixed {
        let unfused = [M2::new([blocked[0], blocked[1]]), M2::new([blocked[2], blocked[3]])];
        for k in 0..2 {
            ss[k] = F2::select(unfused[k], ss[k], square[k]);
            dot[k] = F2::select(unfused[k], dot[k], product[k]);
        }
    }
    // Trial steps are fused for every row. Keep the four independent
    // accumulators in column order instead of packing pairs on every load.
    let [mean, mut ss, mut dot] = [mean, ss, dot].map(spread);
    for i in head..m {
        for k in 0..LANES {
            let u = z[k][i] - mean[k];
            ss[k] = u.mul_add(u, ss[k]);
            dot[k] = u.mul_add(y[i], dot[k]);
        }
    }

    let mut fits = [Fit::default(); LANES];
    let mut gain = [0.0; LANES];
    let mut close = false;
    for k in 0..LANES {
        if !(ss[k] > 1e-28 * rows * mean[k] * mean[k] && ss[k].is_finite()) {
            continue;
        }
        gain[k] = dot[k] / ss[k];
        fits[k] = Fit { loss: 1.0 - gain[k] * dot[k] / yy, gain: gain[k], bias: -mean[k] * gain[k], variance: ss[k] };
        close |= fits[k].loss < 1e-5;
    }
    if !close {
        return fits;
    }
    let head = whole_blocks(m, 8);
    let descent = [-F2::load(&[gain[0], gain[1]]), -F2::load(&[gain[2], gain[3]])];
    let centre = [F2::load(&[mean[0], mean[1]]), F2::load(&[mean[2], mean[3]])];
    let mut residual = [F2::zero(); 2];
    for (z, &y) in lanes().zip(y).take(head) {
        let y = F2::splat(y);
        for k in 0..2 {
            let e = descent[k].mul_add(z[k] - centre[k], y);
            residual[k] = residual[k] + e * e;
        }
    }
    for (z, &y) in lanes().zip(y).skip(head) {
        let y = F2::splat(y);
        for k in 0..2 {
            let e = descent[k].mul_add(z[k] - centre[k], y);
            residual[k] = e.mul_add(e, residual[k]);
        }
    }
    let residual = spread(residual);
    for k in 0..LANES {
        if fits[k].loss < 1e-5 {
            fits[k].loss = residual[k] / yy;
        }
    }
    fits
}

fn spread(pairs: [F2; 2]) -> [f64; LANES] {
    let [[a, b], [c, d]] = pairs.map(F2::array);
    [a, b, c, d]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(state: &mut u64) -> f64 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*state >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }

    #[test]
    fn lanes_fit_like_single_columns() {
        let mut state = 7;
        for m in 1..=41 {
            let y: Vec<f64> = (0..m).map(|_| noise(&mut state)).collect();
            let columns = [
                (0..m).map(|_| noise(&mut state)).collect::<Vec<f64>>(),
                y.iter().map(|y| 3.0 * y + 0.25 + 1e-9 * noise(&mut state)).collect(),
                vec![0.5; m],
                y.iter().map(|y| -0.5 * y + 1e-4 * noise(&mut state)).collect(),
            ];
            let inputs = [y.clone()];
            let data = Data::new(&y, &inputs);
            for kinds in 0..16 {
                let sums = [0, 1, 2, 3].map(|lane| if kinds >> lane & 1 == 1 { Sums::Blocked } else { Sums::Fused });
                let together = fit_lanes(&y, data.target_square(), columns.each_ref().map(Vec::as_slice), sums);
                for lane in 0..LANES {
                    let alone = data.fit(&columns[lane], sums[lane]);
                    let bits = |fit: &Fit| [fit.loss, fit.gain, fit.bias, fit.variance].map(f64::to_bits);
                    assert_eq!(bits(&together[lane]), bits(&alone), "{m} rows, lane {lane}, {sums:?}");
                }
            }
        }
    }
}
